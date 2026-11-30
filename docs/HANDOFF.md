# Team handoff (2026-11-30)

Start here. The other files in `docs/` are written for coding agents (terse, with exact flags).

## What we are doing
KV-cache serving for **agentic tool-calling workloads** on **Qwen3.5-9B** (hybrid: 24 Gated DeltaNet + 8 attention
layers) with the **CMM-H** as a capacity tier, single node gnr2 (H100 + DDR node 0 + CMM-H node 1).

Insight: a hybrid session caches two objects with opposite lifecycles.
- Attention KV: append-only, written once, read every turn -> fits CMM-H (read-friendly, write-hostile).
- GDN recurrent state (~49 MiB per checkpoint): rewritten every turn, read at most once -> keep in DDR.

## Design (all in the SGLang fork `ZH-Haoran/sglang`, branch `cmmh/main`, behind default-off `--cmmh-*` flags)
1. Split placement: state pool in DDR, KV pool on CMM-H (`--hicache-mamba-numa-node`, `--hicache-mamba-size`).
2. Touch-ahead on the load path: CPU threads touch CMM-H pages one layer ahead of the GPU copy.
3. DDR write buffer + flush gate: new KV staged in DDR, flushed to CMM-H rate-capped when no resume read is running.
4. Session warming: during a tool call, pre-load the paused session's KV into the CMM-H device cache (`/session_hint`; oracle / quantile / reactive predictors).

Touch-ahead (2) makes cold reads faster; warming (4) tries to avoid cold reads. Same primitive, different timing.

## Findings
| Question | Result | Where |
|---|---|---|
| Is loading KV from CMM-H better than recompute? | Yes. Break-even 0.5-1.0 GB/s; CMM-H cold read ~2 GB/s | M1, `report/01-results.md` |
| Does writing state to CMM-H hurt? | Yes. Median resume read BW 10.3 -> 4.9 GB/s with state writes | M2 (janux, single run) |
| Resume latency by location (n=128k, m=1k) | GPU 123 ms, DDR 174, CMM-H warm 220, cold 2201, cold w/o touch-ahead 20110, recompute 8302 | M3 |
| CMM-H device cache | ~64 GiB, LRU-like; idle time does not evict | retention |
| End to end, same 24 GB DDR (N=70, time x10) | Throughput: DDR-only 10.9, naive CMM-H 3.1, ours w/o warming 57.7 turns/min (5x / 19x) | eval (on gnr2, see below) |
| Does warming help? | Not at this load: no-warm 5.9 s, quantile 6.7 s, oracle 6.8 s resume TTFT p50 | eval |
| Does the write buffer help? | Barely: writes ~0.8 GB/s vs flush cap 0.25, buffer always full | eval |

Why this differs from the midterm ("beyond-cache reads stay below the ~16 GB/s recompute bound"): that bound was
too high. It implied recomputing a 3 GiB Qwen3-14B prefix (~20k tokens) in 0.2 s, which needs ~3.7 PFLOP/s; the H100
PCIe peaks at ~756 TFLOPS (BF16 dense). The midterm "recompute" baseline most likely benefited from GPU radix-cache
hits (LooGLE has many questions per document), so it was not pure recompute. Measured pure prefill (M1) gives a
break-even of 0.5-1.0 GB/s for Qwen3.5-9B; even for Qwen3-14B the estimate is ~1.7 GB/s. Qwen3.5 lowers it further
because its KV is 32 KiB/token vs 160 KiB, while compute per token drops much less.

Why warming did not help (current understanding): GPU and CMM-H are both saturated. KV is evicted from GPU ~1 s
after a pause and many sessions resume within 2 s, so there is no time to warm; warming also competes with loads for
the same touch threads and device bandwidth. 77% of resume TTFT is queueing.

Device notes: cold read ~2 GB/s, ~1 GB/s for up to ~55 min after large writes; the midterm's 8 GB/s touch-ahead number
is not reproduced. gnr2 crashed 4 times during CMM-H-heavy eval runs (cause unknown, kernel log not inspected).

## Status of results
- Phase 1 (M1-M3, device, retention): in `results/`, summarized in `docs/report/01-results.md`.
- End-to-end eval (B1, B2, B4, B6, B7) and the TTFT / byte-source breakdowns: **committed on gnr2 but not pushed yet**
  (`docs/report/02-eval.md`, `results/*eval*`, sglang branch `feat/warm-on-evict`). Push once gnr2 is back.

## Todo
- [ ] Push the eval results and `feat/warm-on-evict` from gnr2.
- [ ] Slides (due 12-02): main story = placement + touch-ahead make CMM-H a 5x win; warming = negative result with analysis.
- [ ] Ask the admin to check the kernel log for the gnr2 crashes (`journalctl -k -b -1`).
- [ ] If more GPU time: B0 (recompute), B3 (isolate the write buffer), B5 (reactive warming), and warming at lower load.
- [ ] Final report (due 12-18): related work, figures, limitations (single runs, time x10, one load point, crashes).

## Map
| Path | Content |
|---|---|
| `docs/00-background.md` | numbers and facts (agent-facing) |
| `docs/02-design.md`, `docs/03-evaluation.md` | design as built; eval plan (agent-facing) |
| `docs/report/` | results write-ups |
| `third_party/sglang` | the fork (submodule) |
| `microbench/`, `replay/`, `analysis/`, `results/` | benchmarks, trace replay, scripts, raw results |
