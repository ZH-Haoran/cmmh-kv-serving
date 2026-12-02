# 04 · Stage before admit (idea)

Updated 2026-12-02. Step 1 is the implementation; experiments are planned after it (they can run until Mon 12-07).
This doc gives the idea, the facts it rests on, the design questions, and where to start in the code. The
implementing agent explores the codebase and settles the design. Known results are in `docs/HANDOFF.md`;
session-aware retention, the other next step, is in `docs/05-session-retention.md`.

## The problem

From the 12-01 night runs (`analysis/eval_reread.py`, seed 0 unless noted):
- Every CMM-H config spent 27–37 of the 50 replay minutes clearing the start-up backlog; B4 at seed 1 cleared only
  at 2956 s of 3000.
- During the backlog the CMM-H load path was busy 54–67% of the time, at near-cold speed (~2 GiB/s).
- A resumed request's KV is loaded inside its prefill batch, layer by layer, and each layer's H2D copy waits for the
  touch-ahead threads to pull that layer's pages from NAND. The GPU, and the decode work queued behind that batch,
  waits on NAND.

Device facts it rests on (M-series): GPU reads of pages in the CMM-H DRAM cache run at ~25 GB/s, cold pages at
~2 GB/s with touch-ahead (0.2–0.6 GB/s GPU-direct). The device cache is ~64 GiB and roughly LRU. Writes are slow
(0.6–1.3 GB/s), and heavy writes slow later cold reads.

## The idea

A request that resumes a session usually waits in the queue before it is admitted (seconds to tens of seconds during
the backlog). Use that wait: pull the request's CMM-H pages into the device's DRAM cache while it queues, and admit it
once they are hot. The H2D copy at admission then runs at in-cache speed, and the GPU stops waiting on NAND. Other
requests are admitted in the meantime, and no request is held for long: past a bound it is admitted on the existing
path.

Why it needs a CXL-SSD (golden plan, insight 8): the staging area is the device's own DRAM, so staging costs no host
DRAM and no HBM; the host only spends CPU time on the touch threads. An NVMe tier can do the same only by staging
into DDR or HBM, the resource a host-memory-constrained deployment lacks. SGLang's L3 path is that NVMe-style
version: it prefetches from storage into host memory and can hold the request until the prefetch is done.

How it differs from what we already have:
- **Touch-ahead on the load path** (`--cmmh-touch-threads`) starts at admission, so the batch still waits for every
  cold page.
- **Session warming** (`--cmmh-warm-predictor`; with any predictor, a paused session whose request arrives unwarmed is
  warmed at once) pulls pages ahead of time but is not tied to admission: arrival warms ignore the warm budget and
  nothing holds the request. Warms can run further ahead of admission than the ~64 GiB device cache holds (pages are
  evicted again before use), and a request admitted before its warm finishes still waits on NAND. Stage before admit
  ties staging to admission: stage in admission order, within a budget, and hold only the request whose pages are
  not hot yet.

## Design questions for the implementer

Each lists what constrains it and a simple starting point (none of these numbers is measured).

1. **What to stage.** Only prefix pages whose home is the CMM-H host pool and that are neither on the GPU nor still
   in the DDR write buffer. Below some size, holding the request is not worth it. Start: stage if >= 128 MiB (about
   4K tokens at 32 KiB/token).
2. **When to start.** While the request is queued, ahead of admission; starting at the gate only delays the request.
   Matching every queued request every round is too slow (prompts reach 128K tokens): match once when a request
   enters a short look-ahead window at the head of the queue, and again at the gate.
3. **Order and amount.** In the order the scheduler will admit (fcfs in our runs), a few requests at a time, so the
   head of the queue becomes ready first. Keep staged-but-not-admitted bytes well under the device cache, which
   write-through traffic keeps evicting. Start: 2 in flight, 24 GiB.
4. **Holding without head-of-line blocking.** Skip a request whose pages are still staging and admit the ones behind
   it (GPU hits, small loads, already-staged requests). Bound the total hold (start: 3 s), then admit it on the
   existing path; pages staged so far stay hot.
5. **Keeping staged pages.** Staged pages must not leave the host pool before admission (pin them as an in-flight
   load does), and every exit must release them: admission, timeout, abort, a changed match.
6. **Sharing the device.** Resume-load touches are on the critical path and must win over staging; staging wins over
   predictive warming. Staging reads should not hold the write-buffer flush gate, which exists to keep flushes from
   slowing GPU loads.
7. **With session-aware retention on.** Retention turns recomputes into loads, mostly cold ones, so it should raise
   the value of staging. The design must work with `--enable-session-radix-cache` on and off.

## Where to start in the code (fork `third_party/sglang`, `d5abdd6d6f`)

- Admission: `Scheduler._get_new_batch_prefill_raw` (`managers/scheduler.py`, around line 3679), next to the L3 skip
  (`check_prefetch_progress`), the existing "hold until prefetched" pattern.
- Pages of a radix path that are evicted from the GPU and not in the write buffer: `CmmhRuntime._collect`
  (`mem_cache/cmmh/runtime.py`) via `cmmh/tree_paths.collect_session_path`.
- Touch jobs and priorities: `CmmhRuntime._start_warm` and `cmmh/touch_ahead.py` (`PRIORITY_WARM`,
  `PRIORITY_RESUME`); the load path's per-layer touch hook is `_LoadToucher.start`.
- Arrival hook: `on_session_request_arrival` -> `CmmhRuntime.on_request_arrival` (used by warming).
- Write-buffer flush gate: `KVWriteBuffer(is_reading=CmmhRuntime.resume_reads_in_flight)`.

## Requirements

- Behind default-off flags (`--cmmh-stage-before-admit` plus whatever limits the design needs). With them off, B4
  behaves exactly as before.
- Counters in the CMMH_STATS line, enough to answer the questions below: staging jobs and bytes, staging busy time,
  time requests were held, timeouts, requests admitted already staged. The existing `load_bytes_touched` /
  `touch_busy_s` count resume-load touches only; their ratio, the load touch rate `analysis/eval_reread.py` prints, is
  the direct check that staged pages are hot at admission. Extend `eval_reread.py` to print the new counters.
- CPU-only unit tests for what can break silently: holding and release (skip, admit when ready, admit on timeout, no
  head-of-line blocking), staging order and limits, pin release on every exit.
- A short design note at the end of this doc: the choice made for each design question, and where the code lives.

## Questions the experiments will answer (planned later)

Against B4 with session-aware retention on (the baseline a reviewer would expect; see 05) and against B4:
1. Are staged pages hot at admission? (load touch rate, share of requests admitted already staged)
2. Does that shorten the backlog and resume TTFT? (backlog clear time, TTFT p50 per 150 s, resume TTFT by gap)
3. What does it cost? (time held at the gate, device-cache budget, effect on write-buffer flushing)
4. Would an NVMe tier need host DRAM to match it? (NVMe analog at the same host-DRAM budget; insight 8)

## Before the next runs (harness, independent of this design)

- `eval_run.py` starts the next server 10 s after `srv.stop()` (20 s after a failure), while the old scheduler still
  holds ~64 GiB of GPU memory; that is why B4, S64C, S64D and S16C_s1 hit CUDA OOM at start on 12-01. Wait until
  `nvidia-smi` shows no compute process and < 2 GiB used before starting a server.
- The 12-01 night baselines are comparable only on the current boot setup (`efi=nosoftreserve` in `/proc/cmdline`,
  NUMA node 1 about 880 GiB).

## Design note

Implemented 2026-12-02 on top of `d5abdd6d6f` (uncommitted in `third_party/sglang`); CPU-tested only, not yet run on
gnr2. Flags (all default-off or inert without the first): `--cmmh-stage-before-admit`, `--cmmh-stage-min-size`
(GiB, 0.125), `--cmmh-stage-max-inflight` (2), `--cmmh-stage-budget` (GiB, 24), `--cmmh-stage-max-hold` (s, 3.0),
`--cmmh-stage-lookahead` (8). Needs `--cmmh-touch-threads > 0`. Eval configs: `B4S` = B4 + staging, `B4RS` = B4R +
staging (`scripts/gnr2/eval_run.py`).

Choices, per design question:
1. **What to stage.** The host pages on the matched node's radix path whose GPU copy is evicted, minus pages still in
   the DDR write buffer (`CmmhRuntime._collect`, the same query warming uses). A request is staged and held only if
   that is >= `--cmmh-stage-min-size`; below it, it is admitted as before.
2. **When to start.** Each round, before the admission loop, every request entering the look-ahead window (the first
   `--cmmh-stage-lookahead` queued requests) is matched once: `UnifiedRadixCache._cmmh_stage_match`, a
   `match_prefix` without Mamba copy-on-write. At the gate the scheduler's own match is reused: the cold pages of
   `req.best_match_node` are collected again (one path walk, no extra match). A request the look-ahead never saw is
   staged from the gate; pages evicted from the GPU after staging began are staged as a top-up if they reach the
   minimum.
3. **Order and amount.** Jobs start in queue (admission) order, strictly (a request blocked by a limit blocks the
   ones behind it), at most `--cmmh-stage-max-inflight` at a time, while staged-but-not-admitted bytes stay within
   `--cmmh-stage-budget` (one request larger than the budget may stage alone). A request whose hold has expired gets
   no slot. Each request is one touch job over its pages (`touch_ahead.warm_ranges`, merged ranges).
4. **Holding.** A request with pages waiting for a slot or still staging is skipped before its match
   (`hold_before_match`, so a held request costs no match), and the loop goes on to the requests behind it. A request
   staging is first decided for at the gate is skipped after its match; its Mamba copy-on-write slot is undone as for
   a rejected request (`Scheduler._undo_unadmitted_mamba`). Requests waiting for a slot are held too (not only those
   staging): admitting them cold would put their resume touches ahead of staging. The hold is bounded per request,
   from its first hold, by `--cmmh-stage-max-hold`; then it is admitted on the existing load path (pages staged so far
   stay hot, a still-running job is cancelled).
5. **Keeping staged pages.** A tracked request pins its matched node with `inc_host_lock_ref` (the lock `load_back`
   takes). Released on every exit: admission (`on_admitted`, after `add_one_req` has started the load, which holds
   its own lock), leaving the queue for any reason (a sweep against the waiting queue each round covers abort,
   waiting timeout, priority abort), a changed match (re-pinned on the new node), cache reset. At most 64 requests
   are pinned at once (`stage_admit.MAX_TRACKED`, arbitrary).
6. **Sharing the device.** Touch priorities are now warm 1 < stage 2 < resume load 3 (`touch_ahead.PRIORITY_*`).
   Staging jobs are not registered as loads in flight, so they do not hold the write-buffer flush gate.
7. **Session-aware retention.** Nothing specific: staging works off the radix match, which retention only changes in
   what stays on the host. Both on and off are covered by `B4S` / `B4RS`.

Counters (`CMMH_STATS` -> `"stage"`, printed by `analysis/eval_reread.py`): `jobs`, `topups`, `stage_bytes`,
`busy_s` (first to last touch per job), `held_reqs`, `hold_s`, `max_hold_s`, `timeouts`, `admitted_staged` /
`admitted_staging` / `admitted_unstarted` (all jobs done / a job still running / never started, at admission),
`gate_stages`, `changed_matches`, `exits`, `budget_blocked`, `tracked_full`, gauges `inflight`, `outstanding_bytes`,
`tracked`, `pinned`. Load touch rate (existing `load_bytes_touched` / `touch_busy_s`) is the check that staged pages
are hot at admission.

Where the code lives (fork):
- `mem_cache/cmmh/stage_admit.py`: `AdmissionStager`, the whole policy; no torch, hooks injected.
- `mem_cache/cmmh/runtime.py`: config, construction, hooks to the touch pool, stats.
- `mem_cache/unified_radix_cache.py`: `cmmh_stager`, `_cmmh_stage_match`, `_cmmh_pin_host` / `_cmmh_unpin_host`.
- `managers/scheduler.py`, `_get_new_batch_prefill_raw`: `begin_round` before the early returns, the two gate
  checks around `init_next_round_input`, `on_admitted` after the loop.
- `server_args.py`: the flags. Tests: `test/registered/unit/mem_cache/test_cmmh_stage_admit.py` (CPU-only; runs
  without torch: `python3 test/registered/unit/mem_cache/test_cmmh_stage_admit.py`).

Harness (independent of the design): `eval_run.py` now waits until `nvidia-smi` shows no compute process and < 2 GiB
used before starting a server (and after stopping one).

To check first on gnr2: a short `B4S` smoke run (server starts, `"stage"` counters move, no host-lock assertion in
`server.log`); `python -m pytest test/registered/unit/mem_cache/test_cmmh_stage_admit.py` and the existing
`test_cmmh_*` tests with torch; that a held request's Mamba slot is freed (no `mamba` pool leak over a run).
