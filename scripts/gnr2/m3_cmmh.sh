#!/bin/bash
# Phase-2 bring-up: two-point M3 on CMM-H (direct + page_first_direct), warm vs cold, touch-ahead on/off.
# Usage: scripts/gnr2/m3_cmmh.sh <out dir> [repeats]
set -euo pipefail
OUT=$1; REP=${2:-3}
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda
COMMON=(--filler 139000 --n 32768 131072 --m 1024 --repeats "$REP" --out "$OUT"
  --server-arg=--enable-hierarchical-cache --server-arg=--hicache-mem-layout=page_first_direct
  --server-arg=--hicache-io-backend=direct --server-arg=--page-size=64 --server-arg=--hicache-size=16
  --server-arg=--hicache-mamba-size=8 --server-arg=--hicache-numa-node=1 --server-arg=--hicache-mamba-numa-node=0
  --server-arg=--hicache-write-policy=write_through --server-arg=--max-total-tokens=140000)
python microbench/resume_latency.py --conditions gpu ddr cold --tag touch32 "${COMMON[@]}" \
  --server-arg=--cmmh-touch-threads=32 --server-arg=--cmmh-touch-cpu-node=0
python microbench/resume_latency.py --conditions ddr cold --tag notouch "${COMMON[@]}"
