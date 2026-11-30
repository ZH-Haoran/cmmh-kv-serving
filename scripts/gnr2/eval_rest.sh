#!/bin/bash
# Rest of the phase-3 queue after the DDR-only runs (B1, B0 at L1, unit cmmh-eval-ddr): commits those, onlines
# CMM-H, then B7 B4 B6 B2 B5 -> B3 -> L2 -> sensitivity, committing and pushing each run as soon as it finishes.
# Usage: scripts/gnr2/eval_rest.sh <N1> <N2> <deadline HH:MM>
# Push uses the agent at $PUSH_SOCK (default /run/user/$UID/cmmh-agent.sock); without it, commits stay local.
set -uo pipefail
shopt -s nullglob
N1=$1; N2=$2; DL=$3
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda
export SSH_AUTH_SOCK=${PUSH_SOCK:-/run/user/$(id -u)/cmmh-agent.sock}
LOG=results/eval_logs
TRAILER="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"

push() {
  for i in 1 2 3 4; do
    git push -q origin main 2>>$LOG/git.log && { echo "$(date +%T) pushed" >>$LOG/git.log; return 0; }
    if grep -q "rejected\|fetch first" <(tail -3 $LOG/git.log); then git pull -q --rebase --autostash origin main 2>>$LOG/git.log; fi
    sleep $((i * 15))
  done
  echo "$(date +%T) push failed (agent at $SSH_AUTH_SOCK?); commits stay local" >>$LOG/git.log
}
summ() { python analysis/eval_summary.py "$@" >/dev/null 2>&1 || true; }
commit_results() {  # $1 = message
  summ results/2026*_eval_*_B[0-7]_N"$N1"{,_retry1} --out results/eval_summary/L1
  summ results/2026*_eval_*_B[0-7]_N"$N2"{,_retry1} --out results/eval_summary/L2
  summ results/2026*_eval_*_B6_{C16,C48,R0.1,R0.5}_N"$N1" results/2026*_eval_*_B6_N"$N1" --out results/eval_summary/sens
  local paths=(results/2026*_eval_* results/eval_summary results/eval_logs/*.log results/eval_logs/*.out)
  git add -- "${paths[@]}" 2>>$LOG/git.log
  git commit -q -m "$1" -m "$TRAILER" -- "${paths[@]}" 2>>$LOG/git.log
  # Push in the background so a missing agent never holds the GPU queue; flock serializes git.
  ( flock 9; push ) 9>$LOG/.git.lock &
}
run1() {  # <label> <config> <eval_run args...>; one server per config, commit right after
  local label=$1 c=$2; shift 2
  python scripts/gnr2/eval_run.py --deadline "$DL" --configs "$c" "$@" 2>&1 | tee -a $LOG/rest_runs.log
  commit_results "Eval results: $c $label"
}

while systemctl --user is-active --quiet cmmh-eval-ddr; do sleep 30; done
commit_results "Eval results: B1 at L1 (N=$N1)"
sudo -n /usr/local/sbin/online_cxl_mem
until [ "$(cat /sys/devices/system/node/has_memory)" = "0-1" ] && \
      [ "$(numastat -m | awk '/MemTotal/{print int($3)}')" -ge 1040000 ]; do sleep 10; done
echo "$(date +%T) CMM-H online"
# Warm configs (B7 B6 B5) run on the warm fix: results/eval_logs/FIX_READY holds the sglang commit to check out.
fix_ready() { [ -s $LOG/FIX_READY ]; }
use_fix() {
  local sha; sha=$(cat $LOG/FIX_READY)
  git -C third_party/sglang checkout -q "$sha" && echo "$(date +%T) sglang at $(git -C third_party/sglang rev-parse --short HEAD)"
}
# All CMM-H runs on the warm fix (a no-op for configs without --cmmh-warm-predictor).
until fix_ready; do sleep 30; done
use_fix
for c in B7 B4 B6 B2 B5 B0 B3; do
  case $c in B5|B6|B7) label="L1 N=$N1 (warm fix)";; *) label="L1 N=$N1";; esac
  run1 "$label" $c --slots "$N1"
done
L2=(--slots "$N2" --kv-size 450 --est-start 1100 --warmup 1500 --replay-args
    "--max-context 131072 --max-output 128 --max-gap 300 --ramp 1200 --fast-forward --min-rounds 20")
for c in B1 B4 B6 B7; do run1 "L2 N=$N2" $c "${L2[@]}"; done
for x in "C16 --cmmh-warm-budget 16" "C48 --cmmh-warm-budget 48" "R0.1 --cmmh-flush-rate 0.1" "R0.5 --cmmh-flush-rate 0.5"; do
  set -- $x; run1 "L1 N=$N1 sensitivity $1" B6 --slots "$N1" --suffix "$1" --extra "$2 $3"
done
wait
echo "eval_rest finished $(date)"
