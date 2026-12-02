# 05 · Session-aware retention (already in SGLang)

Updated 2026-12-02. Records what upstream SGLang already provides, how it maps onto what we wanted, what our harness
needs in order to use it, and what it does not do. Stage before admit, the other next step, is in
`docs/04-stage-before-admit.md`.

## The problem

From the 12-01 night runs (`analysis/eval_reread.py`, seed 0):
- In B4, 45% of window prefill tokens were full recomputes after gaps >= 150 s.
- Both host pools are LRU: GDN states (16 GB on DDR = 311 checkpoints of ~51.5 MB) and KV (300 GB on CMM-H; ~400 GiB
  of KV is written per run). A session paused for minutes loses its state or its KV, and either loss means
  recomputing its whole prefix: resuming needs the state at that point and the KV of every earlier token.
- S64D (64 GB state pool, over the DDR budget) shows what retention is worth: backlog cleared 215 s earlier (1646 vs
  1861 s), resume TTFT p50 1.19 -> 0.69 s, window prefill 12.55 M -> 8.50 M tokens (long-gap recompute share 45% ->
  28%). Goal: that result with 16 GB.

## What SGLang already has

`--enable-session-radix-cache`, from upstream PR #29173 ("Session-reference-aware Unified Radix Cache for agentic
multi-turn workloads"; in our fork since 056474cdb0). Its help text: eviction consumes unreferenced entries before
referenced ones, and closing a session only dereferences its KV.

How it works in the fork (`d5abdd6d6f`):
- A request with a top-level `session_id` becomes a radix-native session request (`Scheduler`, around line 2599).
- When it finishes, `UnifiedSessionRefTracker.register_session_ref` (`mem_cache/unified_cache/session_ref_tracker.py`)
  marks, per component, the deepest node on its path that holds that component's value:
  - KV (`components/full_component.py`): every node from that leaf up to the session's previous leaf gets a
    reference, so the session's whole KV path is referenced.
  - GDN state (`components/mamba_component.py`): the new state node gets a reference and the session's previous state
    node loses it, so superseded checkpoints become unreferenced at once.
- `/close_session` -> `Scheduler.close_session` -> `release_radix_session` removes all of the session's references.
- Eviction on the GPU and on the host tier takes unreferenced entries first. KV: a heap keyed by (referenced?,
  reference count, LRU). GDN states: LRU lists split into a referenced and an unreferenced part. Closed sessions and
  superseded checkpoints go first; shared prefixes (many references) go last; live sessions' paths go only when
  nothing else is left.

That is the policy we had planned: keep each paused session's latest state together with its KV; evict finished
sessions and superseded checkpoints first.

## What our harness needs to use it

1. `replay/agent_replay.py` already sends `session_id` with every request. Add `--close-sessions`: POST
   `/close_session` with `{"session_id": ...}` right after a session's last round (where `rd["gap_s"] is None`), not
   when the run's deadline cuts a session. Without close calls, finished sessions stay referenced and the policy
   drifts back toward LRU. Send it only when the server flag is on; without the flag, `/close_session` goes to the
   streaming-session controller instead.
2. `scripts/gnr2/eval_run.py`: a config with the flag (e.g. `B4R` = B4 + `--enable-session-radix-cache`) that passes
   `--close-sessions` to the replay whenever the server flags contain it.
3. A counter, so a run shows the policy acting: host evictions split into referenced / unreferenced, for KV tokens
   and GDN states, in the CMMH_STATS line.

Done 2026-12-02 (CPU-checked only): `agent_replay.py --close-sessions` closes a session that ends (last trace round,
or the next round would exceed `--max-context`; not when `--duration` or an error cuts it; counts in the replay meta:
`sessions_closed`, `close_errors`, `end_*`); `eval_run.py` configs `B4R` (B4 + `--enable-session-radix-cache`) and
`B4RS` (+ stage before admit), with `--close-sessions` added whenever the server flags contain the radix-session flag;
`CMMH_STATS` -> `"host_evictions"`: cumulative host-tier evictions per component split by session reference
(`{"full": {"unref", "ref"}` in tokens, `"mamba"` in states), counted in `UnifiedTreeCore._evict_component_and_detach_lru`
(so every host eviction path), printed by `analysis/eval_reread.py`.

Session ends come from the trace. A deployed agent framework knows when a task ends, so it is a realistic signal; say
so when reporting.

## What is not known

- It has never run in our stack: KV host pool on CMM-H, GDN-state host pool on DDR, CMM-H runtime,
  `--mamba-max-states-per-path 2`.
- Whether it reaches S64D's numbers at 16 GB.
- Whether live sessions' referenced KV fits the KV pool: 70 sessions at up to 128K tokens x 32 KiB is up to ~4 GiB
  each, ~280 GiB in the worst case against a 279 GiB pool. Past that, referenced paths are evicted too (fewest
  references first, then LRU).

## What it means for the story

- Session-aware retention is upstream's, not ours. For agentic serving on SGLang, B4 plus this flag is the baseline a
  reviewer would expect, also when evaluating stage before admit.
- It supports insight 5's point that the GDN state is small but losing it throws away the whole prefix.

## What upstream does not do (room for a retention algorithm of our own)

- **No cost model.** The order is references, then recency (the eviction strategies on offer are LRU, LFU, FIFO,
  MRU, FILO, priority and SLRU). A GDN checkpoint is ~51.5 MB whatever the context length, while losing it costs a
  recompute that grows with the context.
- **No cheaper place for a state.** In our setup a state evicted from the DDR pool is gone. Insight 5 keeps states off
  CMM-H because of their write traffic, but writing one long-paused session's state to CMM-H once may cost less than
  recomputing its prefix. (Upstream's L3 storage already stores GDN states next to KV: pool `mamba` in
  `mem_cache/hicache_storage.py`.)
- **No cross-tier view.** References are kept per component. Nothing uses the fact that a small state in DDR decides
  whether a large KV path on CMM-H is reusable.

Our version (idea): keep each paused session's latest state; evict finished sessions and stale checkpoints first
(upstream does this part); when a live session's state has to leave DDR, choose between dropping it (full recompute
on resume) and writing it once to CMM-H; and decide on the DDR state and its CMM-H KV path together. Closest related
work: Marconi (prefix caching for hybrid models, with reuse-aware admission and FLOP-aware eviction, in GPU memory
only).
