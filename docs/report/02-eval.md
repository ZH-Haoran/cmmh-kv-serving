# 02 Phase-3 evaluation results

Status (2026-11-30 08:50): **stopped**. Done at L1: B1, B7, B4, B6, B2. The machine crashed a third time during B5 (~05:30, 8 min into the replay) and the queue died with it. Not run: B5, B0, B3, L2, sensitivity. A B5 retry at 09:00 was stopped during server start by a clean system shutdown at 09:07 (`results/eval_calib/c6_B5_shutdown`). Plan: `docs/03-evaluation.md`.
Results land in `results/<date>_eval_<sha>_<config>_N<slots>/`; summaries in `results/eval_summary/`.

## Setup

| Item | Value |
|---|---|
| Host | gnr2: H100 PCIe 80 GB, DDR node 0, CMM-H 1 TiB as NUMA node 1 (`online_cxl_mem`) |
| SGLang | submodule `0bd64b9079` (cmmh/main) |
| Model | Qwen3.5-9B BF16; GPU KV pool 734k tokens (default memory fraction), GPU Mamba pool 418 states, max_running 83 |
| Common flags | `--page-size 64 --enable-metrics --enable-cache-report --mamba-max-states-per-path 2`; HiCache configs add `page_first_direct`, `direct`, `write_through` |
| Workload | TraceLab `eval` half, `replay/agent_replay.py --slots N`, sessions with >= 20 rounds, context <= 128k, output <= 128 tokens |

Configs (`scripts/gnr2/eval_run.py`, table `configs()`): as in `03-evaluation.md`, except the CMM-H KV pool is
`--hicache-size 300` at L1 and 450 at L2 (see deviations). B1: KV 16 GB + Mamba 8 GB on node 0. B2: KV 300 + Mamba 16 on
node 1. B3-B7: KV 300 on node 1, Mamba 16 on node 0, touch-ahead 32 threads; B4+: write buffer 8 GiB, R = 0.25 GB/s;
B5/B6/B7: warm predictor reactive / quantile / oracle, C = 32 GiB.

Protocol per run: fresh server -> replay starts; slot starts spread over `--ramp`; rows sent before `--warmup` are
excluded; measurement 900 s. One run per point.

## Deviations from 03-evaluation.md (and why)

All measured on gnr2 the same evening; the aborted attempts are kept in `results/eval_calib/`.

1. **Real-time replay overloads one H100.** With N = 96 slots and real gaps (smoke 1,
   `results/20261129_eval_0bd64b9_B6_smoke_N96`), the server held 60 queued requests and resume TTFT was 60-80 s.
   Uncached prefill runs at only 7-13k tok/s at these context lengths (cf. M1: 128k recompute 8.3 s), and the GPU KV
   pool (734k tokens) fits only 7-11 long-context requests at once. Real-time pacing with an unsaturated GPU allows
   ~15 slots, i.e. ~25 GiB of paused KV, far from the 150 GiB target.
   -> **Time dilation**: every gap is multiplied by `--time-scale` k (raw gaps capped at 300 s first), equivalent to a
   k-times faster GPU. The quantile table and `--cmmh-warm-expire` (session-time constants) are scaled by k; the warm
   lead (bandwidth-bound) is not. k = 10 at L1.
2. **Fast-forward start.** Under dilation contexts grow too slowly to reach the target in a 30-min run, so each slot's
   first session starts at a random round (one prefill of its prefix). Mean context per slot is then ~66k tokens
   (~2 GiB of KV), so ~70 slots hold ~150 GiB. Building it costs ~5M tokens of prefill (~10 min), hence
   `--ramp 720 --warmup 1200` instead of a 5-min warm-up.
3. **Host KV pool 300 GB (not 180).** With 180 GB, live KV (paused + queued) reached ~5.4M tokens = the whole pool
   (5.49M tokens), and 4.1M tokens of prefixes were recomputed (calibration c2).
4. **`--mamba-max-states-per-path 2` for every config.** By default every 8k-token chunk checkpoint of the GDN state
   stays in the radix tree; the 16 GB host Mamba pool holds only 311 states (51.5 MB each), so it churned and 32% of
   resume rounds missed their whole prefix (c2: 79 of 250). With the cap, 3 of 207 (c3).
5. **Load.** At k = 6, N = 80 (c3) the queue never drained: a resume with a cold 99k-token prefix blocks a prefill
   batch for ~2 s (cold CMM-H ~1.4-2 GB/s), so loading, not compute, limits throughput. L1 uses N = 70, k = 10.
6. Server start (zero-fill of the host pool on CMM-H) takes 5-12 min depending on the device's write state.
7. The machine crashed twice during CMM-H runs (`last -x`: crash; server logs stop at 21:55:24 and 23:50:29, 2-4 min into the replay ramp; cause unknown, no kernel log access). Three similar runs survived 15-20 min. Runs now go through systemd user units; a run cut by a crash is redone from scratch.

8. **Warm decision point fixed mid-evaluation (sglang `d5abdd6d6f`, branch `feat/warm-on-evict`).** The breakdown
   below showed a design bug: the warm was decided once at pause time, while the KV was still on the GPU. Now
   `UnifiedRadixCache._evict` reports GPU evictions; paused sessions are rescanned (at most every 0.5 s), and one with
   evicted pages that are not in the DDR buffer and not yet warmed becomes warm-eligible. EDF and the budget are
   unchanged; the lead is from the bytes still to warm. An overdue session (prediction + 2 s passed) releases its
   budget and is re-predicted from the next quantile of its tool's gap (p50 -> p75 -> p90 -> p99,
   `configs/tool_gap_q.json` from `replay/build_tool_table.py --max-gap 300`, scaled by k). It is given up only after
   p99 + `--cmmh-warm-expire`. Oracle gets the eviction trigger (one level), reactive is unchanged. Unit tests:
   `test_cmmh_session_warm.py` (pause -> evict later -> resume warms before the resume, and others).
   **B1 ran on `0bd64b9079`; every later run on `d5abdd6d6f`.** For configs without a warm predictor the new hook
   is a no-op.
9. B0's first two attempts (01:42) failed with CUDA OOM at server start: I ran GPU unit tests on the same GPU at the
   time. They are kept in `results/eval_calib/b0_oom/`; B0 is re-run later in the queue.

## Why pauses got no warm (calibration c3, B6 quantile)

Most pauses got no scheduled warm because the warm fell due while the KV was still on the GPU. The budget never
blocked a warm, and almost none expired. Source: `results/eval_calib/c3_B6_N80_ts6_kv300` (N = 80, k = 6,
`--hicache-size 300`, `--mamba-max-states-per-path 2`, stopped at replay t = 1080 s, still overloaded; see deviation 5).
Method: `analysis/warm_breakdown.py`. The server logs only counters, so each pause is replayed through the rules of
`mem_cache/cmmh/session_warm.py` from the client CSV. Due time = pause + p50(tool) × 6 − 2 s.
The reconstruction finds 510 pauses vs 505 counted. The last `CMMH_STATS` line is up to 10 s older than the kill.

Server counters: 505 pauses, 10 warms scheduled with bytes, 0 `budget_blocked`, 2.6 GiB expired, 118 resumed
unwarmed, 17 urgent warms. Top-ups moved 108 GiB, against 661 GiB loaded from CMM-H in the same run.

| Class | Pauses | Resumed from GPU / host | Main tools |
|---|---|---|---|
| KV on GPU when the warm was due, evicted later, resumed from host (only 0.5 s top-ups can warm it) | 296 (58%) | 0 / 296 | exec_command 140, Bash 37, Read 30 |
| KV on GPU when due and still on GPU at resume (no warm needed) | 36 (7%) | 36 / 0 | Read, Bash, exec_command |
| Resume arrived before the warm was due (gap < p50 × 6 − 2 s) | 92 (18%) | 34 / 58 | Bash 62, write_stdin 17, _user 10 |
| Expired (resume after t_resume + 180 s) | 3 (1%) | 0 / 3 | Bash |
| Budget full | 0 | – | – |
| Other: no completed resume before the run was stopped | 83 (16%) | – | – |

- **KV still on GPU at warm time** (the first two rows; 332 pauses, minus the 10 warms that had bytes): most tools'
  p50 is under 0.5 s (exec_command 0.34 s, Read 0.05 s, Bash 0.48 s), so even ×6 the warm falls due within
  0-1 s of the pause. The KV has just been written then, and the GPU evicts it later in the gap. The warm then
  records 0 bytes and the session sits in WARM, relying on 0.5 s top-ups.
- 58 resumes in the "before due" class still came from host. Under this load the GPU evicts a paused session's KV
  within ~1 s of the pause. The 10 running ~66k-token requests fill the 734k-token pool.
- Implication (not changed tonight): the decision point is wrong for short tool gaps. A warm should trigger on
  eviction from the GPU, or be scheduled from the predicted resume time after eviction, not once at pause time.

## Check after B7: warms happen on the fix

With the fix, B7 (oracle) scheduled 266 warms and 58 top-ups and warmed 598 GiB. In c3 (B6, old rule) it was 10
warms and 108 GiB. Warmed bytes rose from 16% to 32% of the bytes loaded from CMM-H (1883 GiB in B7).
172 warms finished before the resume, and 135 resumes arrived while their session was still warming.
Source: `results/20261130_eval_d5abdd6_B7_N70`, `analysis/warm_breakdown.py --predictor oracle`.
`resumed_unwarmed` (1221) now also counts sessions whose KV never left the GPU: they stay PAUSED instead of going to a
0-byte WARM state. Use the client CSV for the split.

Measured resume turns (t = 1200-2100 s) by gap and by where the prefix came from (TTFT p50):

| Gap before the resume | From GPU: n, TTFT | From host: n, TTFT |
|---|---|---|
| < 2 s | 245, 165 ms | 289, 19.1 s |
| 2-10 s | 39, 0.67 s | 94, 9.4 s |
| 10-60 s | 14, 6.4 s | 122, 3.6 s |
| >= 60 s | 36, 14.6 s | 21, 7.9 s |

- Most host resumes follow gaps under 2 s: the GPU evicts a paused session within ~1 s of its pause. Warming
  ~2 GiB at ~2 GB/s cannot finish in that time, so these resumes stay slow whatever the predictor. They are
  the main TTFT cost at this load.
- Host resumes after 10-60 s gaps (time to warm) are faster than the short-gap ones: 3.6 s vs 19.1 s.

## Where B4's resume TTFT goes

Queueing dominates. Across matched B4 resume turns it is 77% of summed TTFT; loading is at most 18% and compute at
least 5%. A typical resume (p40-p60, TTFT ~4.6 s, ~1.2 GiB from host) waits ~3.4 s in the queue, then ~1.0 s of
compute and ~0.2 s that loading adds. B6 is similar: queue 76%, load <= 20%, compute >= 5%.
Method: `analysis/ttft_breakdown.py`, no GPU.
- **Queue** is from arrival to the server scheduling the request's first prefill chunk. The chunk is found by matching
  `Prefill batch` log lines: a set of waiting requests whose cached and first-chunk tokens sum to the line's counts.
  The tolerance is 256 tokens per sequence, for page rounding and Mamba checkpoints.
- **Compute** is M1's isolated T_comp(new, cached). **Load** is the rest of the time after scheduling (overlapped
  layer-wise, so it is the time loading adds).
- 190 of 243 B4 resume turns matched (78%). Their TTFT p50 is 4.3 s vs 5.9 s for all; unmatched turns are slower,
  so the queue share is if anything understated.
- Log timestamps have 1 s resolution: each request's queue time is +-0.5 s, and GPU-hit resumes are too short to
  fit an interference factor. Compute is therefore a lower bound under batching, and load an upper bound.
- During the window the scheduler queue held ~20-25 requests and ~1.5M pending tokens. The GPU is still the
  bottleneck at this load: each long cold load stalls the prefill pipeline, and everyone behind it waits.

## Where resume reads came from (B4, B6, B7; t = 1200-2100 s)

About two thirds of resume bytes were cold CMM-H reads in every config. Warming did not move that share: B6
warmed 556 GiB, yet its cold share matches B4's.

| Config | Read from host | DDR write buffer | CMM-H device cache | CMM-H cold | Warmed in window |
|---|---|---|---|---|---|
| B4 | 1024 GiB (430 loads) | 1.7 GiB (0.2%) | 262-396 GiB (26-39%) | 626-760 GiB (61-74%) | – |
| B6 | 952 GiB (385 loads) | 4.6 GiB (0.5%) | 247-370 GiB (26-39%) | 577-701 GiB (61-74%) | 556 GiB |
| B7 | 1097 GiB (458 loads) | 5.9 GiB (0.5%) | 358-487 GiB (33-44%) | 604-734 GiB (55-67%) | 356 GiB |

- DDR buffer and CMM-H totals are counters: `write_buffer.load_from_buffer_bytes` and `load_from_cmmh_bytes`.
- The device-cache / cold split is inferred from touch-ahead busy time, assuming it is in-cache bytes / 50 GiB/s +
  cold bytes / r_c. r_c spans 1.7 GiB/s (the p10 of 10 s interval rates, i.e. nearly all-cold intervals) to
  2.05 GiB/s (the M3 cold touch rate); hence the ranges. Touch spans barely overlap (<= 1.1 busy-seconds per wall
  second), so summed spans are close to wall time.
- In B6/B7, warm touches share the 32 touch threads and the device with load touches. That slows load touches and
  inflates the apparent cold share, so warming's effect may be understated. There is no per-page hit counter.
- The DDR buffer serves almost nothing. With R = 0.25 GB/s and a backup rate near 0.8 GB/s it is full almost all the
  time: forced flushes and bypass writes. Pages are on CMM-H before anyone resumes them.

## Results

Interim (L1, N = 70): `results/eval_summary/L1.md`.

| Config | Turns/min | Resume turns | Resume TTFT p50 | p95 | Paused KV (GiB) | Live KV (GiB) |
|---|---|---|---|---|---|---|
| B1 (DDR only, 16+8 GB) | 10.9 | 71 | 155.6 s | 175.3 s | 56 | 151 |
| B2 (naive: KV + Mamba on CMM-H) | 3.1 | 22 | 401.3 s | 426.6 s | 31 | 142 |
| B4 (placement + touch-ahead + write buffer) | 57.7 | 243 | 5.9 s | 37.4 s | 112 | 151 |
| B6 (quantile, warm fix) | 56.8 | 249 | 6.7 s | 41.1 s | 112 | 151 |
| B7 (oracle, warm fix) | 58.0 | 244 | 6.8 s | 38.3 s | 111 | 151 |

B1 cannot keep up: with 16 GB of host KV, most prefixes are recomputed, and the queue never drains. B2 is worse
still. B4, B6 and B7 are within 10% of each other (noise by the plan's rule): at this load warming gives no
measurable gain over B4, because most slow resumes follow sub-2 s gaps that no warm can cover (see the B7 check).
