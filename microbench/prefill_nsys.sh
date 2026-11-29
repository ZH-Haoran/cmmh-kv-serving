#!/bin/bash
# M1 kernel-time split: nsys-profile one full prefill (radix cache off) and dump
# the per-kernel summary. analysis/m1_prefill_cost.py groups it into
# GEMM / attention / GDN / other.
# Usage: microbench/prefill_nsys.sh <out_dir> [length] [model]
set -euo pipefail
OUT=$1
LEN=${2:-32768}
MODEL=${3:-/storage/cao48/models/Qwen3.5-9B}
PORT=30111
mkdir -p "$OUT/logs"

nsys profile -o "$OUT/logs/full${LEN}" --force-overwrite true --trace=cuda,nvtx \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --trace-fork-before-exec=true --cuda-graph-trace=node \
  python -m sglang.launch_server --model-path "$MODEL" --port $PORT \
  --disable-radix-cache --random-seed 0 < /dev/null > "$OUT/logs/nsys_server.log" 2>&1 &
NSYS_PID=$!

# Write the client to a file: a heredoc on stdin races with the backgrounded nsys.
cat > "$OUT/logs/nsys_client.py" <<'EOF'
import random, sys, time, requests
url, length = f"http://127.0.0.1:{sys.argv[1]}", int(sys.argv[2])
for _ in range(200):
    try:
        if requests.get(url + "/health", timeout=2).status_code == 200:
            break
    except requests.RequestException:
        pass
    time.sleep(5)
rng = random.Random(5)
def run():
    ids = [rng.randrange(1000, 100000) for _ in range(length)]
    requests.post(url + "/generate", json={"input_ids": ids, "sampling_params": {"max_new_tokens": 1}})
run(); run()  # warm-up
requests.post(url + "/start_profile", json={"activities": ["CUDA_PROFILER"]})
run()
requests.post(url + "/stop_profile")
EOF
python "$OUT/logs/nsys_client.py" "$PORT" "$LEN" < /dev/null

sleep 20
pkill -f "sglang[.]launch_server .*--port $PORT" || true
wait $NSYS_PID || true
nsys stats -q --report cuda_gpu_kern_sum --format csv \
  -o "$OUT/nsys_full${LEN}" "$OUT/logs/full${LEN}.nsys-rep" > /dev/null
mv "$OUT/nsys_full${LEN}_cuda_gpu_kern_sum.csv" "$OUT/nsys_full${LEN}_kern_sum.csv"
