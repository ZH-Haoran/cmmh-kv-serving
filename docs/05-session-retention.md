# 05 · Session-aware retention (already in SGLang)

Updated 2026-12-06. Records what upstream SGLang already provides, how it maps onto what we wanted, what our harness
needs in order to use it, what it does not do, and how it behaved in our one run (it inverts eviction on our trace). Stage before admit, the other next step, is in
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

- How it behaves alone in our stack: it ran once, only together with stage before admit, and made things much worse
  (next section).
- Whether it reaches S64D's numbers at 16 GB.
- Whether live sessions' referenced KV fits the KV pool: 70 sessions at up to 128K tokens x 32 KiB is up to ~4 GiB
  each, ~280 GiB in the worst case against a 279 GiB pool. Past that, referenced paths are evicted too (fewest
  references first, then LRU).

## Result in our stack (12-06): upstream retention inverts eviction on our trace

One run, A + B (`B4RS` = B4 + `--enable-session-radix-cache` + stage before admit,
`results/20261206_eval_2bb9bf6_B4RS_N70`), against B only (`results/20261206_eval_2bb9bf6_B4S_N70`), same boot and
protocol (N = 70, k = 10, warm-up 1200 + measure 1800). No A-only run. Not fixed and not re-run (out of time); A is
not expected to be reported.

| | B only | A + B |
|---|---|---|
| backlog drained at | 1480 s | not by the end (3021 s) |
| TTFT p50 per 150 s in the window | 0.2-0.4 s after the drain | 17-50 s throughout |
| window prefill | 13.7 M tokens | 28.1 M tokens |
| prefill cache hit in the window (server log, cached / (new + cached) tokens) | 91% | 44% |
| resumes after a gap < 2 s: GPU / host / full recompute | 1334 / 223 / 13 | 22 / 202 / 149 |
| GPU KV usage / queue (server log samples) | 0.35-0.68 / 0 | 0.85-0.94 / 11-15 |

The long-gap recompute share fell (45% -> 13%) only because total prefill doubled. The loss is in short-gap
resumes, which staging does not touch, so A is the cause (an A x B interaction is not excluded, but not needed to
explain it).

Cause (code read, `mem_cache/unified_cache/components/`):
1. When a request finishes, `TreeComponent.register_session_leaf` looks for the session's previous leaf among the
   new leaf's ancestors (`_nearest_session_ancestor`). If found, only the new segment gets a reference and the old
   leaf is unmarked. If not, `FullComponent._advance_session_coverage` adds a reference to every node from the new
   leaf up to the root, and the old leaf stays marked as a second frontier of the session.
2. On our trace the second case is the common one: in 81% of consecutive turns (1171 of 1454 in the A + B run) the
   next prompt is not an extension of the previous prompt + output; it branches off a median 130 tokens before the
   end (the trace's next prefix is shorter than the running context: the output or the turn's tail is not resent
   verbatim). A one-token difference is enough, and real agent frameworks re-template turns too.
3. So per live session, a node's reference count is about the number of turns that passed through it: the shared
   prefix of a session has many, the newest segment has 1. The KV eviction key on GPU and host is (referenced?,
   reference count, LRU) (`FullComponent._session_ref_eviction_strategy`), so among live sessions the newest segment,
   the one the next turn needs, is evicted first.
4. The session's latest GDN state sits on that newest leaf and is evicted with it. Without the state the remaining
   KV cannot be used, so the resume recomputes its whole prefix, even after a gap of seconds.
5. Old frontiers also keep their GDN states referenced (`MambaComponent._advance_session_coverage` drops the
   previous state's reference only when it is an ancestor), so superseded checkpoints are not evicted first either
   (95 referenced GDN-state host evictions in the window).

What a fix would be (not implemented): keep one frontier per session (on registering a new leaf, release the
session's other leaves whether or not they are ancestors), or drop the reference count from the eviction key and
order by (referenced?, LRU) only.

For the story: upstream's session-aware retention is not usable as-is as the baseline for multi-turn agent traces
whose turns do not extend the previous turn exactly; on ours it is far worse than plain LRU.

## What it means for the story

- Session-aware retention is upstream's, not ours. For agentic serving on SGLang, B4 plus this flag is the baseline a
  reviewer would expect, also when evaluating stage before admit; but on our trace it inverts eviction (previous
  section), so stage before admit is reported against B4 only.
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
