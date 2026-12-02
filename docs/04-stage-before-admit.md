# 04 · Stage before admit

Written 2026-12-02 (morning) for the gnr2 agent. What is already known is in `docs/HANDOFF.md`. Numbers below come
from `analysis/eval_reread.py` on the 12-01 night runs (seed 0).

## Situation

- **No pilot runs, one seed (0).** Implement, pass CPU-only unit tests, then go straight to the real run in *Runs*.
  The first ~10 min of that run is its functional check (*Abort rules*).
- **Drop whatever is left of the 12-01 night queue:** stop the queue runner and any `eval_run.py` / server it
  started. None of it is needed for this work.
- One run takes about 70 min (server start ~17 min + replay 50 min). If the GPU booking has an end time, pass
  `--deadline HH:MM` (or write it to `results/eval_logs/DEADLINE`) so that no run starts that cannot finish.

## Why

- **The start-up backlog dominates.** CMM-H configs spent 27–37 of the 50 replay minutes clearing it. During the
  backlog the CMM-H load path was busy 54–67% of the time at near-cold speed (~2 GiB/s). A request's KV is loaded
  inside its prefill batch, layer by layer, and each layer's H2D copy waits for the touch-ahead threads to pull that
  layer's pages from NAND. The GPU, and the decode work queued behind that batch, waits on NAND.
- **Stage before admit** takes those NAND reads off the GPU's critical path. While a request waits in the queue,
  touch-ahead pulls its CMM-H pages into the device's own DRAM cache (~64 GiB); at admission the copy runs at
  in-cache speed (~25 GB/s instead of ~2). Staging costs no host DRAM; an NVMe tier would have to stage into DDR or
  HBM. This is the "why a CXL-SSD" mechanism (golden plan, insight 8) and our contribution.

## Prerequisites (before the first run)

1. **GPU-free wait.** `eval_run.py` starts the next server 10 s after `srv.stop()` (20 s after a failure), while the
   old scheduler still holds ~64 GiB of GPU memory; this is why B4, S64C, S64D and S16C_s1 hit CUDA OOM at start on
   12-01. Before starting any server, poll until `nvidia-smi` shows no compute process and < 2 GiB used (every 10 s,
   up to 10 min; log the wait; fail the attempt if the GPU never frees).
2. **Platform guard.** The baseline below ran after the 12-01 22:36 reboot: `efi=nosoftreserve` in `/proc/cmdline`,
   NUMA node 1 about 880 GiB. Check both before the first run. If either differs, the baseline is not comparable:
   run B4 seed 0 before B4S.
3. **Never edit the sglang checkout a running server imports.** Develop in a separate git worktree of
   `third_party/sglang` (branch off `d5abdd6d6f`); merge into the run checkout only between runs. Result dir names
   carry the sglang sha, so each run records which code it used.

## Design (behind default-off flags)

Where it goes:
- **Gate:** `Scheduler._get_new_batch_prefill_raw` (`managers/scheduler.py`, around line 3679), where the L3 path
  skips a request whose prefetch is still running (`check_prefetch_progress`). We do not use L3; add a separate check
  at that point.
- **Staging job:** reuse the warm path. `CmmhRuntime._collect(node_id)` (`mem_cache/cmmh/runtime.py`) returns the
  host pages of a radix path that are evicted from the GPU and not in the DDR write buffer (via
  `cmmh/tree_paths.collect_session_path`); `_start_warm(pages)` submits them to the touch pool. Add a priority
  between the two in `cmmh/touch_ahead.py`: resume load (critical path) > stage > warm.

Behavior:
1. **Plan ahead of admission.** Each scheduling round, before the admission loop, walk the head of the waiting queue
   in the order the scheduler will admit (after `calc_priority`; fcfs in our runs), at most the first ~32 requests.
   Match a request when it enters this window and again at the gate, not every round (prompts are up to 128K
   tokens). The match must start no load and take no lock besides the staging pin below. If the host-only part of
   the match is >= `--cmmh-stage-min-mib` (start 128 MiB, about 4K tokens), start a staging job for it. Keep at most
   `--cmmh-stage-max-inflight` jobs running (start 2) and staged-but-not-admitted bytes under
   `--cmmh-stage-budget-gib` (start 24; the device cache is ~64 GiB and write-through traffic keeps evicting it).
   Staging must run while requests sit in the queue; starting it only when a request reaches the gate just delays
   that request.
2. **Gate without head-of-line blocking.** Skip a request whose staging job is still running and admit the requests
   behind it (GPU hits, small loads, already staged ones). Admit it anyway once it has been skipped for
   `--cmmh-stage-timeout-s` in total (start 3 s); its load then runs on the existing path, and the pages staged so
   far are already hot. If its host-only part grew while it waited, stage the difference under the same timeout.
3. **Pin what is staged.** Protect the staged nodes from host-pool eviction (the host lock an in-flight load uses)
   from job start until admission, timeout, abort, or the request's match changing; release on every one of these
   paths.
4. **Flush gate.** Staging reads do not hold the write-buffer flush gate (it stays keyed to GPU loads): staging is
   off the critical path, flushes are not.
5. **Flags:** `--cmmh-stage-before-admit` (off by default) plus `--cmmh-stage-min-mib`, `--cmmh-stage-max-inflight`,
   `--cmmh-stage-budget-gib`, `--cmmh-stage-timeout-s`. Requires `--cmmh-touch-threads > 0`.
6. **Counters** in the CMMH_STATS line: `stage_jobs`, `stage_bytes`, `stage_busy_s`, `stage_skip_s` (total time
   requests were held at the gate), `stage_timeouts`, `stage_admitted_ready`. The existing `load_bytes_touched` /
   `touch_busy_s` count resume-load touches only; their ratio, which `eval_reread.py` prints as the load touch rate,
   should rise from ~2 GiB/s toward in-cache speed if staged pages are hot at admission.
7. **CPU-only unit tests** (no GPU, no server): gate (skip; admit when done; admit on timeout; no head-of-line
   blocking), planner order and the in-flight and byte limits, pin release on admit / timeout / abort / match
   change.

## Runs

B4 = KV on CMM-H (HiCache host pool on node 1, `--kv-size 300`), GDN state 16 GB on DDR (node 0), touch-ahead, DDR
write buffer. Protocol: identical to the 12-01 B4 run: `scripts/gnr2/eval_run.py --slots 70 --warmup 1200
--measure 1800 --seed 0` (time scale 10, default replay args).

New config in `eval_run.py`: `B4S = B4 + ["--cmmh-stage-before-admit"]`.

1. **B4S seed 0**, as soon as the unit tests pass. This is the result.
2. Optional, only while the GPU would otherwise sit idle (for example while the code is being written): **B4 seed 0
   again**, a same-day baseline that also shows run-to-run noise. Never delay B4S for it; never kill a run in
   progress.

Baseline: B4 seed 0, `results/20261201_eval_d5abdd6_B4_N70_retry1`. Backlog cleared at 1861 s; after that TTFT p50 /
p95 0.27 / 5.50 s; resume p50 1.19 s.

## Abort rules (functional only; ~10 min into the B4S replay)

- The server is alive and requests complete; `server.log` has no new kind of error compared with the B4 baseline's
  log (the baseline log already contains some error lines, so compare kinds, not counts).
- Once CMMH_STATS shows resume loads: `stage_jobs` > 0 and `stage_timeouts` < `stage_jobs` / 2; requests held at the
  gate do not keep piling up while the GPU has no prefill to run.

If a check fails, stop `eval_run.py` itself (not only the server: it would retry with the same code), fix, and
restart. At most 2 starts; then stop and report what failed. **Never abort because latency looks bad**: a negative
result is a result.

## Report

After the run, commit its result dir together with the output of `python analysis/eval_reread.py <B4S run> <B4 run>`
(plus the B4 re-run, if there is one), and append an entry to *Results* below: what changed, the numbers, and
whether it meets the bar. It tests golden-plan insight 8.

Numbers: backlog clear time, TTFT p50 per 150 s, after-clear TTFT p50 / p95, resume TTFT p50 by gap, load touch
rate, stage counters.

- **It works** if B4S clears the backlog clearly earlier than B4, after-clear latency is not worse, and the load
  touch rate rises (staged pages are hot at admission).
- If B4 was re-run, a difference smaller than the gap between the two B4 runs is not a result.

## Principles

- New behavior only behind default-off flags: B4 on the new code, without the new flags, must behave as before.
- Same protocol as the baseline. No tuning of unrelated parameters, no device characterization, no crash debugging
  (the unattended runner restarts after reboots, as on 12-01).

## Later (not now)

NVMe analog for insight 8: at the same host-DRAM budget, KV staged into DDR from an NVMe tier (SGLang's L3 storage
prefetch, e.g. the file backend with prefetch policy `wait_complete`) against staging into the CMM-H device cache.

## Results

(one entry per run, newest last)
