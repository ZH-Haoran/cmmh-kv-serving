"""M1: prefill cost T_comp(m, n) and full-prefill (recompute) time.

Launches one SGLang server per mode, sends batch-1 requests of random token ids
with max_new_tokens=1, and writes one CSV row per measured request.

  resume: turn 1 = n fresh tokens (prefix lands in the GPU radix cache),
          turn 2 = the same n tokens + m new tokens; turn 2 is measured.
  full:   --disable-radix-cache; one request of `length` tokens is measured.

Every shape is run once unmeasured first (JIT / autotune warm-up), and every
repeat uses fresh token ids so turn 1 never hits an earlier repeat.

Usage:
  python microbench/prefill_cost.py --mode resume --out results/<dir>
  python microbench/prefill_cost.py --mode full --out results/<dir>
"""

import argparse
import csv
import json
import os
import random
import signal
import subprocess
import sys
import time

import requests

VOCAB_LO, VOCAB_HI = 1000, 100000


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["resume", "full"], required=True)
    p.add_argument("--model", default="/storage/cao48/models/Qwen3.5-9B")
    p.add_argument("--model-label", default="Qwen3.5-9B")
    p.add_argument("--n", type=int, nargs="+", default=[8192, 32768, 65536, 131072])
    p.add_argument("--m", type=int, nargs="+", default=[256, 1024, 4096, 8192])
    p.add_argument(
        "--lengths", type=int, nargs="+", default=[8192, 16384, 32768, 65536, 131072]
    )
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--port", type=int, default=30111)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--server-arg",
        action="append",
        default=[],
        help="extra server argument, repeatable (e.g. --server-arg=--mem-fraction-static=0.85)",
    )
    return p.parse_args()


class Server:
    def __init__(self, model, port, extra, log_path):
        self.url = f"http://127.0.0.1:{port}"
        self.cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--port",
            str(port),
            "--random-seed",
            "0",
        ] + extra
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen(
            self.cmd, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True
        )

    def wait_ready(self, timeout_s=900):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited with {self.proc.returncode}")
            try:
                if requests.get(self.url + "/health", timeout=2).status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(3)
        raise TimeoutError("server did not become ready")

    def server_info(self):
        return requests.get(self.url + "/get_server_info", timeout=10).json()

    def flush(self):
        r = requests.post(self.url + "/flush_cache", timeout=60)
        r.raise_for_status()

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.log.close()


def generate(url, ids):
    t0 = time.perf_counter()
    r = requests.post(
        url + "/generate",
        json={
            "input_ids": ids,
            "sampling_params": {"temperature": 0, "max_new_tokens": 1},
        },
        timeout=600,
    )
    client_ms = (time.perf_counter() - t0) * 1e3
    r.raise_for_status()
    meta = r.json()["meta_info"]
    return {
        "ttft_ms": round(client_ms, 3),
        "server_ms": round(meta["e2e_latency"] * 1e3, 3),
        "cached_tokens": meta["cached_tokens"],
        "prompt_tokens": meta["prompt_tokens"],
    }


def tokens(rng, k):
    return [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(k)]


def run_resume(srv, args, rng, writer):
    for n in args.n:
        for m in args.m:
            for rep in range(-1, args.repeats):  # rep -1 is the warm-up
                srv.flush()
                prefix = tokens(rng, n)
                t1 = generate(srv.url, prefix)
                t2 = generate(srv.url, prefix + tokens(rng, m))
                if rep < 0:
                    continue
                if t2["cached_tokens"] != n:
                    print(f"WARN n={n} m={m} rep={rep} cached={t2['cached_tokens']}")
                writer.writerow(
                    dict(
                        model=args.model_label,
                        n=n,
                        m=m,
                        cached_tokens=t2["cached_tokens"],
                        ttft_ms=t2["ttft_ms"],
                        server_ms=t2["server_ms"],
                        turn1_ms=t1["ttft_ms"],
                        repeat=rep,
                    )
                )
                print(f"n={n} m={m} rep={rep} ttft={t2['ttft_ms']:.1f}ms")


def run_full(srv, args, rng, writer):
    for length in args.lengths:
        for rep in range(-1, args.repeats):
            r = generate(srv.url, tokens(rng, length))
            if rep < 0:
                continue
            writer.writerow(
                dict(
                    model=args.model_label,
                    n=0,
                    m=length,
                    cached_tokens=r["cached_tokens"],
                    ttft_ms=r["ttft_ms"],
                    server_ms=r["server_ms"],
                    turn1_ms="",
                    repeat=rep,
                )
            )
            print(f"full len={length} rep={rep} ttft={r['ttft_ms']:.1f}ms")


def git_describe(path):
    return subprocess.run(
        ["git", "-C", path, "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def gpu_info():
    q = "name,driver_version,clocks.max.sm,power.limit"
    return subprocess.run(
        ["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    extra = list(args.server_arg)
    if args.mode == "full":
        extra.append("--disable-radix-cache")
    tag = f"{args.mode}_{args.model_label}"
    srv = Server(
        args.model, args.port, extra, os.path.join(args.out, "logs", f"{tag}.log")
    )
    try:
        srv.wait_ready()
        info = srv.server_info()
        import sglang
        import torch

        meta = dict(
            experiment="M1 prefill_cost",
            mode=args.mode,
            argv=sys.argv,
            server_cmd=srv.cmd,
            repo=git_describe(repo),
            sglang_submodule=git_describe(os.path.join(repo, "third_party/sglang")),
            sglang_version=sglang.__version__,
            torch=torch.__version__,
            torch_cuda=torch.version.cuda,
            gpu=gpu_info(),
            host=os.uname().nodename,
            max_total_num_tokens=info.get("max_total_num_tokens"),
            chunked_prefill_size=info.get("chunked_prefill_size"),
            page_size=info.get("page_size"),
            params={k: v for k, v in vars(args).items() if k != "server_arg"},
            start=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        )
        rng = random.Random(args.seed)
        csv_path = os.path.join(args.out, f"{tag}.csv")
        with open(csv_path, "w", newline="") as fh:
            writer = csv.DictWriter(
                fh,
                fieldnames=[
                    "model",
                    "n",
                    "m",
                    "cached_tokens",
                    "ttft_ms",
                    "server_ms",
                    "turn1_ms",
                    "repeat",
                ],
            )
            writer.writeheader()
            (run_resume if args.mode == "resume" else run_full)(srv, args, rng, writer)
        meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(os.path.join(args.out, f"meta_{tag}.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
