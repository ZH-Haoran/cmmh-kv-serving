# 02 Phase-3 evaluation results

Status (2026-11-30): **running** (overnight queue on gnr2, started 2026-11-29 23:32). Plan: `docs/03-evaluation.md`.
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
7. The machine rebooted at ~22:01 (cause unknown; no kernel log access); the queue now runs as a systemd user unit.

## Results

(pending)
