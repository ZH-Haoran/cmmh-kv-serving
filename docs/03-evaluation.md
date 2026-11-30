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
| B9 | NVMe baseline: HiCache L2 in DDR (KV 16 + Mamba 8 GB, node 0) + L3 storage backend `file` on an NVMe path; everything else as B4 minus `--cmmh-*` | why CXL-SSD rather than NVMe |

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

## Output
`results/<YYYYMMDD>_eval_<sglang short sha>_<config>_N<N>/` per run, plus `analysis/eval_summary.py` producing one
table (rows = configs) and a resume-TTFT CDF plot. Report in `docs/report/02-eval.md`.
