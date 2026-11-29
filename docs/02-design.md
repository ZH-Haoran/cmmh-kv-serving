# 02 Design (phase 2)

Agent-facing. Source of truth: the golden plan (Claude doc, section 4). Background in `00-background.md`;
phase-1 results in `report/01-results.md` and `results/20261129_*`.

## Goal
Serve Qwen3.5-9B agent sessions with paused-session state parked off-GPU:
GDN state in DDR, attention KV on CMM-H, and a scheduler that orders all CMM-H traffic by predicted resume time
so resumes find their KV in the CMM-H device cache. Host-side only; unmodified device.

## Facts the design relies on (gnr2, 2026-11-29)
- In-cache GPU read ~25-28 GB/s (copy engine / `direct`); cold ~2 GB/s (CPU touch-ahead, no recent writes),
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
- Warm budget C = 16 GiB until the retention test sets it; warm rate W = 2 GB/s; lead = bytes / W + 2 s.
- Flush cap R = 0.25 GB/s (eval sweeps 0.1 / 0.25 / 0.5). DDR total <= 24 GB (state 16 + buffer 8).
- Touch-ahead: 32 threads pinned to node 0.
- All features behind default-off flags; upstream default behavior unchanged.

## Implementation order (sglang fork branches, PR into `cmmh/main`)
1. Done: `cmmh/main` = `f32f059f8c` (submodule pinned there) has the per-pool NUMA and size flags, the touch-ahead library (`mem_cache/cmmh/`), and the debug layer-load trace (`SGLANG_HICACHE_LAYER_LOAD_TRACE`).
2. `feat/touch-ahead-load`: use the touch-ahead library in the load path for CMM-H host pages (`direct` backend).
3. `feat/write-buffer`: DDR staging for backups, flusher with cap and pause-on-read, reads served from the buffer.
4. `feat/session-warm`: hint endpoint, scheduler, predictors, budget.
5. This repo `replay/`: TraceLab session replay with session ids and hints; Poisson session arrivals; closed loop within a session (next turn after the trace's tool duration).

## Bring-up checks (before evaluation)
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
