"""Phase-3 evaluation runs (docs/03-evaluation.md): one fresh server per config, TraceLab slot replay.

  python scripts/gnr2/eval_run.py --configs B6 --slots 96 --measure 600          # smoke
  python scripts/gnr2/eval_run.py --configs B1 B4 B6 B7 B2 B5 --slots 96 --deadline 06:40

Per run: wait until the GPU is free (no compute process, < 2 GiB used; the previous scheduler can hold ~64 GiB for
a while after srv.stop()) -> start server -> --warmup s of replay (excluded by analysis) -> --measure s, then stop the
server. A config whose server flags contain --enable-session-radix-cache replays with --close-sessions.
Writes results/<date>_eval_<sglang sha>_<config>[_<suffix>]_N<slots>/ with the replay CSV, paused-KV samples,
the server log, CMMH_STATS lines (stats.jsonl) and meta.json. A failed run is retried once, then skipped.
"""

import argparse
import datetime as dt
import json
import os
import re
import socket
import subprocess
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "microbench"))
from serverlib import DEFAULT_MODEL, Server, base_meta, git_describe  # noqa: E402

PORT = 30111
COMMON = ["--enable-metrics", "--enable-cache-report", "--page-size", "64",
          # Keep only the newest GDN states per session path; with -1 every 8k-token chunk checkpoint stays and
          # the 16 GB host Mamba pool (311 states) churns, so long-paused sessions recompute regardless of KV.
          "--mamba-max-states-per-path", "2"]
HICACHE = ["--enable-hierarchical-cache", "--hicache-mem-layout", "page_first_direct",
           "--hicache-io-backend", "direct", "--hicache-write-policy", "write_through"]
TOUCH = ["--cmmh-touch-threads", "32", "--cmmh-touch-cpu-node", "0"]
WBUF = ["--cmmh-write-buffer-size", "8", "--cmmh-flush-rate", "0.25", "--cmmh-write-buffer-numa-node", "0"]
# docs/05-session-retention.md: upstream's session-reference-aware eviction (the replay then closes ended sessions).
RETAIN = ["--enable-session-radix-cache"]
# docs/04-stage-before-admit.md; limits at their defaults (min 0.125 GiB, 2 in flight, 24 GiB, 3 s, look-ahead 8).
STAGE = ["--cmmh-stage-before-admit"]
GPU_FREE_MIB = 2048


def scaled_table(scale):
    """Quantile table (p50/p75/p90/p99 per tool) with every gap multiplied by the replay's --time-scale."""
    src = os.path.join(REPO, "configs/tool_gap_q.json")
    if scale == 1:
        return src
    dst = os.path.join(REPO, f"configs/tool_gap_q_x{scale:g}.json")
    with open(src) as f:
        d = json.load(f)
    d["q_s"] = {k: [round(x * scale, 3) for x in v] for k, v in d["q_s"].items()}
    d["p50_s"] = {k: round(v * scale, 3) for k, v in d["p50_s"].items()}
    d["time_scale"] = scale
    with open(dst + ".tmp", "w") as f:
        json.dump(d, f, indent=1)
    os.replace(dst + ".tmp", dst)
    return dst


def cmmh_kv(size):
    return ["--hicache-size", str(size), "--hicache-numa-node", "1"]


def configs(kv_size, scale):
    def warm(pred):
        # Expire (slack after the last quantile) is a session-time constant, so it scales with the replay; the lead
        # is bandwidth-bound and does not.
        out = ["--cmmh-warm-predictor", pred, "--cmmh-warm-expire", f"{30 * scale:g}"]
        return out + (["--cmmh-warm-quantile-table", scaled_table(scale)] if pred == "quantile" else [])

    split = cmmh_kv(kv_size) + ["--hicache-mamba-size", "16", "--hicache-mamba-numa-node", "0"]
    b4 = HICACHE + split + TOUCH + WBUF
    return {
        "B0": [],
        "B1": HICACHE + ["--hicache-size", "16", "--hicache-numa-node", "0",
                         "--hicache-mamba-size", "8", "--hicache-mamba-numa-node", "0"],
        "B2": HICACHE + cmmh_kv(kv_size) + ["--hicache-mamba-size", "16", "--hicache-mamba-numa-node", "1"],
        "B3": HICACHE + split + TOUCH,
        "B4": b4,
        "B5": b4 + warm("reactive"),
        "B6": b4 + warm("quantile"),
        "B7": b4 + warm("oracle"),
        # State-placement A/B: only the GDN state pool differs from B4.
        "S16C": HICACHE + cmmh_kv(kv_size) + ["--hicache-mamba-size", "16", "--hicache-mamba-numa-node", "1"] + TOUCH + WBUF,
        "S64C": HICACHE + cmmh_kv(kv_size) + ["--hicache-mamba-size", "64", "--hicache-mamba-numa-node", "1"] + TOUCH + WBUF,
        "S64D": HICACHE + cmmh_kv(kv_size) + ["--hicache-mamba-size", "64", "--hicache-mamba-numa-node", "0"] + TOUCH + WBUF,
        # Warming where state is kept for long-paused sessions.
        "S64DW": HICACHE + cmmh_kv(kv_size) + ["--hicache-mamba-size", "64", "--hicache-mamba-numa-node", "0"]
                 + TOUCH + WBUF + warm("oracle"),
        # Session-aware retention (B4R) and stage before admit (B4S), alone and together (B4RS).
        "B4R": b4 + RETAIN,
        "B4S": b4 + STAGE,
        "B4RS": b4 + RETAIN + STAGE,
    }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--slots", type=int, required=True)
    p.add_argument("--warmup", type=float, default=1200)
    p.add_argument("--measure", type=float, default=900)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--kv-size", type=int, default=300, help="--hicache-size (GB) for the CMM-H configs")
    p.add_argument("--extra", default="", help="extra server args for every config (space separated)")
    p.add_argument("--suffix", default="", help="appended to the config name in the result dir")
    p.add_argument("--time-scale", type=float, default=10.0, help="replay gap multiplier (quantile table scaled too)")
    p.add_argument("--replay-args", default="--max-context 131072 --max-output 128 --max-gap 300 --ramp 720 "
                   "--fast-forward --min-rounds 20")
    p.add_argument("--deadline", default=None, help="HH:MM local; do not start a run that would end after it")
    p.add_argument("--est-start", type=float, default=900, help="assumed server start time (s) for the deadline")
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--model", default=DEFAULT_MODEL)
    return p.parse_args()


DEADLINE_OVERRIDE = os.path.join(REPO, "results/eval_logs/DEADLINE")


def deadline_ts(hhmm):
    if os.path.exists(DEADLINE_OVERRIDE):  # lets a running queue get a new deadline
        with open(DEADLINE_OVERRIDE) as f:
            hhmm = f.read().strip() or hhmm
    if hhmm is None:
        return None
    now = dt.datetime.now()
    h, m = map(int, hhmm.split(":"))
    d = now.replace(hour=h, minute=m, second=0, microsecond=0)
    if d < now:
        d += dt.timedelta(days=1)
    return d.timestamp()


def port_free(port):
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def extract_stats(log_path, out_path):
    n = 0
    with open(log_path, errors="replace") as f, open(out_path, "w") as o:
        for line in f:
            m = re.search(r"CMMH_STATS (\{.*\})", line)
            if m:
                ts = line[:40]
                o.write(json.dumps({"log_prefix": ts.strip(), "stats": json.loads(m.group(1))}) + "\n")
                n += 1
    return n


def server_facts(log_path):
    facts = {}
    with open(log_path, errors="replace") as f:
        text = f.read()
    for key, pat in [("kv_tokens", r"KV Cache is allocated\. #tokens: (\d+)"),
                     ("max_total_num_tokens", r"max_total_num_tokens=(\d+)"),
                     ("max_running_requests", r"max_running_requests=(\d+)"),
                     ("mamba_cache_size", r"[Mm]amba [Cc]ache.*?(?:size|#slots)[=: ]+(\d+)")]:
        m = re.search(pat, text)
        if m:
            facts[key] = int(m.group(1))
    facts["host_pool_lines"] = re.findall(r"[^\n]*(?:host pool|HostKVCache|MambaPoolHost|Allocating)[^\n]*", text)[:20]
    facts["errors"] = len(re.findall(r"Traceback|CUDA error|out of memory", text))
    return facts


def gpu_usage():
    """(compute processes, MiB used) on GPU 0, or None if nvidia-smi fails."""
    try:
        procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                               capture_output=True, text=True, timeout=30, check=True).stdout.split()
        used = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, timeout=30, check=True).stdout.split()
        return len(procs), int(used[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return None


def wait_gpu_free(timeout_s=600):
    t0 = time.time()
    while True:
        u = gpu_usage()
        if u is None:
            log("nvidia-smi failed; not waiting for the GPU")
            return
        if u[0] == 0 and u[1] < GPU_FREE_MIB:
            if time.time() - t0 > 1:
                log(f"GPU free after {time.time() - t0:.0f} s")
            return
        if time.time() - t0 > timeout_s:
            raise RuntimeError(f"GPU still busy after {timeout_s} s: {u[0]} processes, {u[1]} MiB used")
        time.sleep(5)


def run_one(args, name, flags, out):
    os.makedirs(out, exist_ok=True)
    extra = COMMON + flags + (args.extra.split() if args.extra else [])
    log(f"[{name}] start server -> {out}")
    if "1" in [flags[i + 1] for i, f in enumerate(flags) if f.endswith("numa-node")]:
        with open("/sys/devices/system/node/has_memory") as f:
            if f.read().strip() in ("0", ""):
                raise RuntimeError("NUMA node 1 (CMM-H) is not online; run sudo -n /usr/local/sbin/online_cxl_mem")
    if not port_free(PORT):
        raise RuntimeError(f"port {PORT} busy before start")
    wait_gpu_free()
    t0 = time.time()
    srv = Server(args.model, PORT, extra, os.path.join(out, "server.log"),
                 env={"CUDA_HOME": "/usr/local/cuda"})
    meta = base_meta(args, srv.cmd, dict(config=name, slots=args.slots, seed=args.seed, out=out))
    try:
        srv.wait_ready(timeout_s=2400)
        meta["server_start_s"] = round(time.time() - t0, 1)
        meta["server_info"] = srv.server_info()
        log(f"[{name}] ready after {meta['server_start_s']} s; replay {args.warmup}+{args.measure} s")
        dur = args.warmup + args.measure
        cmd = [sys.executable, os.path.join(REPO, "replay/agent_replay.py"), "--url", srv.url,
               "--slots", str(args.slots), "--duration", str(dur), "--warmup", str(args.warmup),
               "--seed", str(args.seed), "--time-scale", f"{args.time_scale:g}", "--out", out, "--tag", "replay"] + args.replay_args.split()
        if "--enable-session-radix-cache" in extra:
            cmd.append("--close-sessions")
        meta["replay_cmd"] = cmd
        t1 = time.time()
        meta["replay_start_epoch"] = t1
        with open(os.path.join(out, "replay.log"), "w") as rl:
            rp = subprocess.Popen(cmd, stdout=rl, stderr=subprocess.STDOUT, cwd=REPO)
            while rp.poll() is None:
                if srv.proc.poll() is not None:
                    rp.kill()
                    raise RuntimeError(f"server died during replay (rc {srv.proc.returncode})")
                time.sleep(5)
        meta["replay_rc"] = rp.returncode
        meta["replay_s"] = round(time.time() - t1, 1)
        if rp.returncode != 0:
            raise RuntimeError(f"replay exited {rp.returncode}")
    finally:
        srv.stop()
        meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        meta["stats_lines"] = extract_stats(os.path.join(out, "server.log"), os.path.join(out, "stats.jsonl"))
        meta["server_facts"] = server_facts(os.path.join(out, "server.log"))
        with open(os.path.join(out, "meta.json"), "w") as f:
            json.dump(meta, f, indent=1, default=str)
        try:
            wait_gpu_free()
        except RuntimeError as e:  # the next run_one checks again before it starts a server
            log(f"[{name}] {e}")
    log(f"[{name}] done in {time.time() - t0:.0f} s")


def main():
    args = parse_args()
    table = configs(args.kv_size, args.time_scale)
    end = deadline_ts(args.deadline)
    log(f"deadline {time.strftime('%H:%M', time.localtime(end)) if end else None}")
    sha = git_describe(os.path.join(REPO, "third_party/sglang"))[:7]
    date = time.strftime("%Y%m%d")
    results = {}
    for name in args.configs:
        base = name.split("_")[0]
        flags = table[base]
        tag = name + (f"_{args.suffix}" if args.suffix else "")
        for attempt in range(1 + args.retries):
            need = args.est_start + args.warmup + args.measure + 120
            if end is not None and time.time() + need > end:
                log(f"[{tag}] skipped: would end after the deadline")
                results[tag] = "skipped-deadline"
                break
            out = os.path.join(REPO, "results", f"{date}_eval_{sha}_{tag}_N{args.slots}"
                               + (f"_retry{attempt}" if attempt else ""))
            try:
                run_one(args, tag, flags, out)
                results[tag] = out
                break
            except Exception as e:
                log(f"[{tag}] attempt {attempt} failed: {e!r}")
                traceback.print_exc()
                results[tag] = f"failed: {e!r}"
                subprocess.run(["pkill", "-f", "^" + re.escape(sys.executable) + " -m sglang[.]launch"])
                time.sleep(20)
                try:
                    wait_gpu_free()
                except RuntimeError as e2:
                    log(f"[{tag}] {e2}")
    log("summary " + json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
