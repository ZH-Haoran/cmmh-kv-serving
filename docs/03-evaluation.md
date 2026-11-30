# 03 Evaluation (phase 3)

Agent-facing. Source of truth: golden plan (Claude doc) sections 5-6. Design and flags: `02-design.md`.

## Question
Same GPU, same DDR budget (24 GB): does CMM-H + the scheduler bring agent resume latency close to DDR, and beat
DDR-only and naive CMM-H?

## Workload
- TraceLab `eval` half, `replay/agent_replay.py`. Fixed N session slots; each slot replays sessions back to back
  (add a `--slots N` mode if only Poisson arrivals exist). Closed loop within a session: next turn after the trace's
  tool gap. Cap any single gap at 300 s; report the fraction capped. Send `/session_hint` in every config (ignored
  when warming is off).
- One load point only: choose N so paused KV is ~150 GiB (~2.3x the device cache, far above GPU + DDR);
  `--hicache-size 180` for CMM-H configs (faster zero-fill at start).

## Configs (all: Qwen3.5-9B, page_first_direct, `direct`, `--page-size 64`, `--hicache-write-policy write_through`)
| # | Flags (beyond the common ones) | Role |
|---|---|---|
| B0 | no HiCache | recompute lower bound |
| B1 | KV 16 GB + Mamba 8 GB, both node 0 | DDR-only at the same budget |
| B2 | KV + Mamba on node 1 (`--hicache-mamba-size 16`), no `--cmmh-*` | naive CMM-H |
| B3 | KV node 1, Mamba node 0 (16 GB), `--cmmh-touch-threads 32 --cmmh-touch-cpu-node 0` | placement + read path |
| B4 | B3 + `--cmmh-write-buffer-size 8 --cmmh-flush-rate 0.25 --cmmh-write-buffer-numa-node 0` | write management |
| B5 / B6 / B7 | B4 + `--cmmh-warm-predictor reactive / quantile / oracle` (budget 32 GiB) | main algorithm |
| B8 (optional) | warm into DDR instead of the device cache, same 24 GB | why not NVMe |
| UB | KV + Mamba all in DDR, unlimited (N = 32 only, if it fits) | upper bound |

## Metrics
- Primary: TTFT p50 / p95 of resume turns (prefix loaded from host); throughput (turns completed per minute).
- Explanatory (from `CMMH_STATS` and replay logs): share of resume bytes served from device cache / DDR buffer /
  cold CMM-H; device bytes read and written; DDR peak; warm timeliness (warm finished before resume); bypass and
  force-flush bytes.

## Protocol
- Fresh server per run. Server start zero-fills the KV pool on CMM-H (device enters the post-write slow state).
  Same sequence for every config: start -> 5 min warm-up replay (excluded) -> 15 min measurement. Do not wait for
  device recovery. ~30 min per run including start.
- 1 run per point; flag differences < 10% as noise. Record git describe of both repos, all flags, N, seed.

## What to run (GPU window until 07:00; unattended; slides due 12-02)
Load points: L1 = paused KV ~150 GiB; L2 = ~250 GiB.

In priority order:
1. Smoke B6 at L1; it must pass before anything else.
2. L1: B1, B4, B6, B7, B2, B5 (the main figure).
3. L1: B0, B3 (completes the ladder B0 -> B1 -> B2 -> B3 -> B4 -> B6/B7).
4. L2: B1, B4, B6, B7 (trend with load).
5. Sensitivity on B6 at L1: warm budget C = 16, 48 GiB; flush cap R = 0.1, 0.5 GB/s.
Not run: UB (use M3's DDR column), B8.

Principles:
- Higher priority first; get complete, usable results early rather than many partial ones.
- Same protocol for every config, so differences come only from the config.
- Write results as each run finishes, and an interim summary once item 2 is done.
- A failed run: retry once, then skip and note it. Do not burn the window on one problem.
- Do not start a run that cannot finish in the window. Release the machine by 07:00 (servers stopped, CMM-H memory freed).

## Output
`results/<YYYYMMDD>_eval_<sglang short sha>_<config>_N<N>/` per run, plus `analysis/eval_summary.py` producing one
table (rows = configs) and a resume-TTFT CDF plot. Report in `docs/report/02-eval.md`.
