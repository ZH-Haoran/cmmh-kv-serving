"""Shared helpers for microbenchmarks that drive an SGLang server over HTTP."""

import json
import os
import random
import re
import signal
import subprocess
import sys
import time

import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_MODEL = "/storage/cao48/models/Qwen3.5-9B"
VOCAB_LO, VOCAB_HI = 1000, 100000


class Server:
    def __init__(self, model, port, extra, log_path, env=None):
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
        ] + list(extra)
        self.log_path = log_path
        self.log = open(log_path, "w")
        self.proc = subprocess.Popen(
            self.cmd,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, **(env or {})},
        )

    def wait_ready(self, timeout_s=900):
        t0 = time.time()
        while time.time() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"server exited with {self.proc.returncode}, see {self.log_path}"
                )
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
        for _ in range(30):
            r = requests.post(self.url + "/flush_cache", timeout=60)
            if r.status_code == 200:
                return
            time.sleep(1)
        r.raise_for_status()

    def metrics(self, names):
        """Sum of each named Prometheus sample over all label sets."""
        text = requests.get(self.url + "/metrics", timeout=10).text
        out = {name: 0.0 for name in names}
        for line in text.splitlines():
            m = re.match(r"^([a-zA-Z_:]+)(\{[^}]*\})? ([0-9.eE+-]+)$", line)
            if m and m.group(1) in out:
                out[m.group(1)] += float(m.group(3))
        return out

    def generate(self, ids, max_new_tokens=1, ignore_eos=False):
        """Streamed greedy request; returns timings, cache hits and output ids.

        ttft_ms is server-side: first response sent minus request received
        (needs --enable-metrics). A non-streamed request cannot give it: the
        tokenizer then sees the first token only at finish.
        """
        t0 = time.perf_counter()
        first_chunk_ms, meta, output_ids = None, None, []
        with requests.post(
            self.url + "/generate",
            json={
                "input_ids": ids,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": max_new_tokens,
                    "ignore_eos": ignore_eos,
                },
                "stream": True,
            },
            stream=True,
            timeout=1200,
        ) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                    continue
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - t0) * 1e3
                chunk = json.loads(line[5:])
                meta = chunk["meta_info"]
                output_ids = chunk.get("output_ids", output_ids)
        client_ms = (time.perf_counter() - t0) * 1e3
        e2e_ms = meta["e2e_latency"] * 1e3
        if "response_sent_to_client_ts" in meta:
            ttft_ms = (
                meta["response_sent_to_client_ts"] - meta["request_received_ts"]
            ) * 1e3
        else:
            ttft_ms = float("nan")
        details = meta.get("cached_tokens_details") or {}
        return {
            "client_ms": round(client_ms, 3),
            "client_ttft_ms": round(first_chunk_ms, 3),
            "e2e_ms": round(e2e_ms, 3),
            "ttft_ms": round(ttft_ms, 3),
            "cached_tokens": meta["cached_tokens"],
            "cached_device": details.get("device", ""),
            "cached_host": details.get("host", ""),
            "completion_tokens": meta["completion_tokens"],
            "decode_throughput": meta.get("decode_throughput"),
            "output_ids": output_ids,
        }

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
        self.log.close()


def tokens(rng, k):
    return [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(k)]


def point_rng(*key):
    """Deterministic RNG per measurement point, shared across conditions/servers."""
    return random.Random(hash(tuple(key)) & 0xFFFFFFFF)


def git_describe(path):
    return subprocess.run(
        ["git", "-C", path, "describe", "--always", "--dirty"],
        capture_output=True,
        text=True,
    ).stdout.strip()


def git_branch(path):
    return subprocess.run(
        ["git", "-C", path, "rev-parse", "--abbrev-ref", "HEAD"],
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


def base_meta(args, server_cmd, extra=None):
    import sglang
    import torch

    sub = os.path.join(REPO, "third_party/sglang")
    meta = dict(
        argv=sys.argv,
        args=vars(args),
        server_cmd=server_cmd,
        repo=git_describe(REPO),
        sglang_submodule=git_describe(sub),
        sglang_branch=git_branch(sub),
        sglang_version=sglang.__version__,
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        gpu=gpu_info(),
        host=os.uname().nodename,
        start=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )
    meta.update(extra or {})
    return meta
