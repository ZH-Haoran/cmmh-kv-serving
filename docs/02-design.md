# 02 Design (phase 2)

Agent-facing. Source of truth: the golden plan (Claude doc, section 4). Background in `00-background.md`;
phase-1 results in `report/01-results.md` and `results/20261129_*`.

## Goal
Serve Qwen3.5-9B agent sessions with paused-session state parked off-GPU:
GDN state in DDR, attention KV on CMM-H, and a scheduler that orders all CMM-H traffic by predicted resume time
so resumes find their KV in the CMM-H device cache. Host-side only; unmodified device.

## Facts the design relies on (gnr2, 2026-11-29)
- Device cache ~64 GiB, LRU-like (retention check). In-cache GPU read ~25-28 GB/s (copy engine / `direct`); cold ~2 GB/s (CPU touch-ahead, no recent writes),
  ~1 GB/s for up to ~55 min after a 32 GiB write. GPU reading cold CMM-H itself: 0.23-0.63 GB/s.
- `kernel` backend (page_first) reads in-cache CMM-H at only 8.4 GB/s -> use `direct` + page_first_direct.
- Break-even vs recompute: 0.5-1.0 GB/s (M1). Resume is load-bound, not compute-bound.
- Writes hurt reads and evict others' KV from the device cache (M2, janux).

## Placement
| Object | Where | Mechanism |
|---|---|---|
| GDN state (2 per session) | DDR node 0 | `--hicache-mamba-numa-node 0 --hicache-mamba-size 16` |
| Attention KV | CMM-H node 1 | `--hicache-numa-node 1`, `direct`, page_first_direct, `--page-size 64` |
| New KV (backup from GPU) | DDR write buffer (8 GiB), then CMM-H | flusher thread; buffer also serves reads of not-yet-flushed pages |

## Scheduler (one per server, in the HiCache controller)
| Traffic | Priority | Rule |
|---|---|---|
| Resume read | 1 | never delayed; CPU touch-ahead leads the GPU copy |
| Warm | 2 | EDF on predicted resume time; warmed-not-consumed bytes <= budget C; if a tool returns unwarmed, warm now |
| Flush | 3 | rate cap R; only when no resume read is in flight; latest-resuming session first; force-flush at R when the DDR buffer is full |

Session states: ACTIVE (on GPU) -> PAUSED (evicted; KV on CMM-H/DDR buffer, state in DDR) -> WARMING -> WARM -> RESUMING -> ACTIVE.

Predictors (selectable): `oracle` (true tool duration from the trace), `quantile` (per-tool-type p50 from TraceLab),
`reactive` (warm only when the next request arrives; ~HyMCache).

## Interfaces
- Client hint: `POST /session_hint {session_id, event: "pause"|"tool_done", tool_type, expected_resume_s?}`.
  `pause` when a turn ends with a tool call; `tool_done` optional; `expected_resume_s` only in oracle mode.
- Server: session (`--enable-session-radix-cache`) -> radix leaf -> KV host page indices on CMM-H.
- Controller hooks: `on_pause(session, t_resume)`, `on_resume_begin/end` (in-flight read counter), `on_backup(pages)` (enqueue to DDR buffer).
- Touch-ahead library (`feat/touch-ahead`): `warm(ptr, nbytes, threads)`, `wait`, `copy_with_lookahead`.

## Defaults (change if justified; record the reason in the results README)
- Warm budget C = 32 GiB (retention test: effective device cache ~64 GiB, take half; was 16 GiB); warm rate W = 2 GB/s (measured 2.21); lead = bytes / W + 2 s.
- Flush cap R = 0.25 GB/s (eval sweeps 0.1 / 0.25 / 0.5). DDR total <= 24 GB (state 16 + buffer 8).
- Touch-ahead: 32 threads pinned to node 0.
- All features behind default-off flags; upstream default behavior unchanged.

## Implementation order (sglang fork branches, PR into `cmmh/main`)
1. Done: `cmmh/main` = `f32f059f8c` has the per-pool NUMA and size flags, the touch-ahead library (`mem_cache/cmmh/`), and the debug layer-load trace (`SGLANG_HICACHE_LAYER_LOAD_TRACE`).
2. Done: `feat/touch-ahead-load` = `0109e66fab`. `--cmmh-touch-threads N --cmmh-touch-cpu-node 0`.
3. Done: `feat/write-buffer` = `d434a957cf` (on top of 2). `--cmmh-write-buffer-size 8 --cmmh-flush-rate 0.25 --cmmh-write-buffer-numa-node 0`.
4. Done: `feat/session-warm` = `64b7c06252` (on top of 3); `cmmh/main` = `0bd64b9079` adds the C = 32 GiB default. `POST /session_hint`; `--cmmh-warm-predictor {oracle,quantile,reactive}`,
   `--cmmh-warm-budget 32 --cmmh-warm-rate 2 --cmmh-warm-lead-extra 2 --cmmh-warm-expire 30 --cmmh-warm-quantile-table configs/tool_gap_p50.json`.
5. Done: this repo `replay/` (`agent_replay.py`, `trace_sessions.py`, `build_tool_table.py`; see `replay/README.md`).

All `--cmmh-*` flags default off; with none set no runtime is attached and upstream behavior is unchanged.

### As built (where it differs from or adds to the plan above)
- Code: `mem_cache/cmmh/` (`runtime.py` attaches to the HiCache controller; `write_buffer.py`, `session_warm.py`,
  `kv_ranges.py`, `tree_paths.py`). Hooks: `HiCacheController.start_loading/start_writing`, `L2TransferEngine`
  `before_layer`, `HostKVCache.free_listener` (free and clear), `UnifiedRadixCache` (init, tick in
  `check_hicache_events`, finish/arrival/hint). Stats: a `CMMH_STATS {json}` server log line every 10 s.
- Resume touch: one touch segment per attention layer; the H2D stream waits on each layer's segment with
  `cudaLaunchHostFunc` (blocks the CUDA callback thread while waiting). Touch jobs have priorities: resume (2)
  overtakes warm (1) in the same 32-thread pool.
- Write buffer: a staged copy is dropped when the tree frees the page; a slot is reused only after every load that
  may read it and its D2H copy finished. Flush uses non-temporal stores (no read-for-ownership on CMM-H). Force-flush
  threshold: 90% occupancy. Pages with no free slot are written to CMM-H directly (`bypass_bytes`).
- Warm: the session's radix leaf is recorded when a request with `session_id` finishes (works without
  `--enable-session-radix-cache`). Warm bytes = pages of the path that are evicted from GPU and not in the DDR
  buffer; lead uses the whole path's KV bytes. Added `--cmmh-warm-expire` (30 s, arbitrary): a warm session stops
  holding budget once its resume is that overdue. Warm sessions re-check every 0.5 s for pages evicted after warming.
  Urgent warms (arrival / `tool_done` while unwarmed) ignore the budget. Flush order: batch key = latest predicted
  resume among its nodes; unknown = flush first.
- Quantile table: p50 of the gap per tool type from the `fit` half of the trace; replay samples the `eval` half.
  Most tool gaps are sub-second (exec_command 0.36 s, Bash 0.48 s, Read 0.05 s); user turns (`_user`) 135 s.
- Experiment caveat: the host pools are anonymous `MAP_POPULATE` mappings, so every server start zero-fills the
  whole KV pool on CMM-H (`--hicache-size` GB of writes), which puts the device in its post-write slow state.

## Bring-up checks (before evaluation): done 2026-11-29
- Retention (`results/20261129_retention_64b7c06_gnr2-cmmh-node1`): warmed X GiB is fully kept while X + other
  traffic <= 48 GiB, 97% at 64 GiB, gone at >= 72 GiB (LRU-like; writes count like reads); idle 300 s loses nothing.
  -> C = 32 GiB; lead unchanged (time does not evict, only traffic does).
- Two-point M3 (`results/20261129_m3cmmh_64b7c06_qwen35-9b-pf64-n32k128k-m1k`), TTFT ms at m = 1k:
  32k: GPU 65, warm 118, cold 551 (no touch-ahead 5071), recompute 1563;
  128k: GPU 123, warm 220, cold 2201 (no touch-ahead 20110), recompute 8302. Cold load 2.0 GB/s with touch-ahead,
  0.21 without. Outputs identical to the GPU condition.
- Unit tests: `test/registered/unit/mem_cache/test_cmmh_{touch_ahead,kv_ranges,write_buffer,session_warm}.py`
  (CPU-only except one CUDA stream-wait case, skipped without CUDA).

Original plan of the checks:
- Retention: warm X in {8, 16, 24, 32} GiB, apply Y GiB of other traffic (reads / writes), measure the fraction still
  in cache by timing. Sets C and the lead time.
- Two-point M3 on CMM-H (`direct`): n in {32k, 128k}, m = 1k; warm = right after eviction, cold = after streaming
  >= 3x cache of unrelated reads (no drain wait). Outputs identical to the GPU condition.
- Unit tests per feature; CPU-only parts must run without CUDA/CMM-H.

## Evaluation (planned; golden plan section 7 to confirm)
Baselines: recompute; all host pools on CMM-H (naive); split placement; + on-demand touch-ahead; + warming
(reactive / quantile / oracle); warm-to-DDR (NVMe-equivalent, same DDR budget); all-DDR upper bound.
Metrics: resume TTFT p50/p95, job completion time, throughput at equal DDR budget, device bytes read/written.
One run per point; flag differences < 10%.
