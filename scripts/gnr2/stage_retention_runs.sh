#!/bin/bash
# docs/04 experiments: B4S (B only: B4 + stage before admit) and B4RS (A + B: B4S + upstream session-aware retention).
# Optional env: TAGS (default "B4S B4RS"), DEADLINE=HH:MM (no deadline if unset).
# N=70, k=10, warm-up 1200 + measure 1800, seed 0 (the 12-01 protocol). Baseline: the existing B4 runs (not re-run).
# Resumable: a tag with a finished dir (meta.json replay_rc == 0) is skipped; after a crash, online CMM-H
# (sudo -n /usr/local/sbin/online_cxl_mem) and start the same unit again.
# Per finished run: eval_reread -> <dir>/reread.txt, commit, push. At the end: combined reread + TTFT timeline plot.
#   systemd-run --user --unit=cmmh-sr --working-directory=$PWD bash scripts/gnr2/stage_retention_runs.sh
set -uo pipefail
shopt -s nullglob
cd /home/cs498/cmmh-kv-serving
source .venv/bin/activate
export CUDA_HOME=/usr/local/cuda
LOG=results/eval_logs/stage_retention.log
TRAILER="Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
say() { echo "$(date +%T) $*" | tee -a $LOG; }
push() {
  for i in 1 2 3 4; do
    if git push -q origin main >>$LOG 2>&1; then say "pushed"; return 0; fi
    git pull -q --rebase origin main >>$LOG 2>&1; sleep $((i * 15))
  done
  say "push FAILED (ssh agent?) - commits stay local"
}
dirs_for() { echo results/2026120[5-9]_eval_*_"$1"_N70 results/2026120[5-9]_eval_*_"$1"_N70_retry1; }
finished_dir() {
  local d
  for d in $(dirs_for "$1"); do
    python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]+"/meta.json")).get("replay_rc")==0 else 1)' "$d" \
      2>/dev/null && { echo "$d"; return; }
  done
}
record() {  # reread + commit every new dir of a tag (finished or failed, so failures stay visible)
  local d
  for d in $(dirs_for "$1"); do
    [ -f "$d/meta.json" ] && [ ! -f "$d/reread.txt" ] || continue
    say "reread $d"
    python analysis/eval_reread.py "$d" >"$d/reread.txt" 2>&1 || say "reread exit $? for $d"
    git add -- "$d" $LOG >>$LOG 2>&1
    git commit -q -m "Eval results: stage/retention $(basename "$d")" -m "$TRAILER" -- "$d" $LOG >>$LOG 2>&1
    push
  done
}

say "start"
for tag in ${TAGS:-B4S B4RS}; do
  if [ -n "$(finished_dir $tag)" ]; then say "$tag already finished"; continue; fi
  if [ "$(cat /sys/devices/system/node/has_memory)" != "0-1" ]; then say "CMM-H (node 1) offline - stop"; exit 1; fi
  say "run $tag"
  python scripts/gnr2/eval_run.py --configs $tag --slots 70 --measure 1800 ${DEADLINE:+--deadline $DEADLINE --est-start 600} 2>&1 | tee -a $LOG
  record $tag
done

final=()
for t in B4S B4RS; do d=$(finished_dir $t); [ -n "$d" ] && final+=("$d"); done
say "final reread on ${final[*]}"
mkdir -p results/eval_summary
python analysis/eval_reread.py "${final[@]}" results/20261201_eval_d5abdd6_B4_N70_retry1 results/20261130_eval_d5abdd6_B4_N70 --plot results/eval_summary/stage_retention_timeline.png \
  >results/eval_summary/stage_retention_reread.txt 2>&1 || say "final reread exit $?"
git add -- results/eval_summary/stage_retention_timeline.png results/eval_summary/stage_retention_reread.txt $LOG
git commit -q -m "Eval: stage before admit / session retention summary and TTFT timeline" -m "$TRAILER" -- \
  results/eval_summary/stage_retention_timeline.png results/eval_summary/stage_retention_reread.txt $LOG
push
say "done"
