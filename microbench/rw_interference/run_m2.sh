#!/usr/bin/env bash
# Start the M2 v2 daemon in the background (fills CMM-H once, then executes <OUT>/queue/*.cmd in name order).
#   microbench/rw_interference/run_m2.sh [OUT_DIR] [extra rw_interference args...]
# Queue work with e.g.:  echo "run config=b N=80 L=0.6" > $OUT/queue/20_b_L0.6.cmd
set -euo pipefail
cd "$(dirname "$0")/../.."
make -s -C microbench/rw_interference
test -f data/tracelab/sessions.txt || python3 microbench/rw_interference/extract_trace.py

SG_SHA=$(git -C third_party/sglang rev-parse --short=7 HEAD)
OUT=${1:-results/$(date +%Y%m%d)_m2v2_${SG_SHA}_janux-cmmh-node2}
shift || true
mkdir -p "$OUT/logs" "$OUT/queue"
numactl -H > "$OUT/numactl.txt"
cp microbench/rw_interference/rw_interference.c "$OUT/"

python3 - "$OUT" "$@" <<'EOF'
import hashlib, json, platform, subprocess, sys, datetime
out, extra = sys.argv[1], sys.argv[2:]
def sh(c):
    try: return subprocess.check_output(c, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception: return None
json.dump({
    "experiment": "M2 v2: read/write interference on CMM-H, trace-driven session model",
    "time": datetime.datetime.now().isoformat(timespec="seconds"),
    "host": platform.node(), "kernel": platform.release(),
    "repo_describe": sh("git describe --always --dirty"),
    "sglang_describe": sh("git -C third_party/sglang describe --always --dirty"),
    "cpu": sh("lscpu | grep 'Model name' | sed 's/.*: *//'"),
    "cxl_memdevs": sh("cxl list -M"), "gcc": sh("gcc --version | head -1"),
    "trace_sha256": hashlib.sha256(open("data/tracelab/syfi_coding_trace.jsonl.gz", "rb").read()).hexdigest(),
    "args": extra,
}, open(f"{out}/meta_launch.json", "w"), indent=2)
EOF

LOG="$OUT/logs/daemon_$(date +%Y%m%d_%H%M%S).log"
setsid nohup microbench/rw_interference/rw_interference --out "$OUT" "$@" > "$LOG" 2>&1 < /dev/null &
echo "pid $! out $OUT log $LOG"
