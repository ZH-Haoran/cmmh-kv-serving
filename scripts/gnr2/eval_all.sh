#!/bin/bash
# Phase-3 evaluation queue (docs/03-evaluation.md "What to run"), priority order, one deadline for all.
# Usage: scripts/gnr2/eval_all.sh <N at L1> <N at L2> [deadline HH:MM]
set -uo pipefail
shopt -s nullglob
N1=$1; N2=$2; DL=${3:-06:40}
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda
LOG=results/eval_logs; mkdir -p $LOG
run() { python scripts/gnr2/eval_run.py --deadline "$DL" "$@"; }
summ() { python analysis/eval_summary.py "$@" || true; }

# 1. Smoke = the L1 B6 run (same protocol); check it before trusting the rest of the queue.
run --configs B6 --slots "$N1" --retries 0 2>&1 | tee -a $LOG/item1.log
touch $LOG/item1.done
# 2. L1 main figure (B6 from item 1)
run --configs B1 B4 B7 B2 B5 --slots "$N1" 2>&1 | tee -a $LOG/item2.log
summ results/2026*_eval_*_B[0-7]_N"$N1"{,_retry1} --out results/eval_summary/L1_interim
touch $LOG/item2.done
# 3. L1 ladder
run --configs B0 B3 --slots "$N1" 2>&1 | tee -a $LOG/item3.log
summ results/2026*_eval_*_B[0-7]_N"$N1"{,_retry1} --out results/eval_summary/L1
# 4. L2 trend
run --configs B1 B4 B6 B7 --slots "$N2" --kv-size 450 --est-start 1100 --warmup 1500 --replay-args "--max-context 131072 --max-output 128 --max-gap 300 --ramp 1200 --fast-forward --min-rounds 20" 2>&1 | tee -a $LOG/item4.log
summ results/2026*_eval_*_B[0-7]_N"$N2"{,_retry1} --out results/eval_summary/L2
# 5. sensitivity on B6 at L1
run --configs B6 --slots "$N1" --suffix C16 --extra "--cmmh-warm-budget 16" 2>&1 | tee -a $LOG/item5.log
run --configs B6 --slots "$N1" --suffix C48 --extra "--cmmh-warm-budget 48" 2>&1 | tee -a $LOG/item5.log
run --configs B6 --slots "$N1" --suffix R0.1 --extra "--cmmh-flush-rate 0.1" 2>&1 | tee -a $LOG/item5.log
run --configs B6 --slots "$N1" --suffix R0.5 --extra "--cmmh-flush-rate 0.5" 2>&1 | tee -a $LOG/item5.log
summ results/2026*_eval_*_B6_{C16,C48,R0.1,R0.5}_N"$N1" results/2026*_eval_*_B6_N"$N1" --out results/eval_summary/sens
touch $LOG/all.done
echo "eval_all finished $(date)"
