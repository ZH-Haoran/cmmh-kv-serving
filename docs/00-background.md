# 00 Background

Context for phase 1 (`01-motivation-experiments.md`, closed) and phase 2 (`02-design.md`).

## Thesis
In agentic serving, a hybrid model (Qwen3.5) caches two objects with opposite lifecycles:
append-only attention KV (written once, read every turn) and GDN recurrent state (rewritten every turn, read at most once).
CMM-H suits the first and fights the second. Place by object type, and use tool-call gaps to pre-stage KV into the
CMM-H device cache, so paused sessions cost NAND capacity yet resume near DRAM speed. Host-side only, unmodified device.

## Glossary
- `n`: cached context length of a session (prefix tokens). `m`: new tokens computed at resume (tool output + new input).
- warm: data resident in CMM-H device DRAM. cold: data only in NAND.
- touch-ahead: CPU threads load 1 byte per 4 KiB ahead of a copy (or alone, to warm) to keep many misses in flight.
- flush gate: write buffered KV from DDR to CMM-H, rate-capped, only while no resume read is in flight.

## Qwen3.5-9B (verified from config)
32 layers = 8 x (3 Gated DeltaNet + 1 gated attention).

| Object | Config | Size |
|---|---|---|
| Attention KV (8 layers) | 4 KV heads x 256, BF16 | 32 KiB/token (Qwen3-14B: 160 KiB) |
| GDN state (24 layers) | 32 V heads x 128 x 128, FP32 | ~48 MiB + ~1 MiB conv per checkpoint (= KV of ~1.5k tokens) |
| GDN inputs (ReplaySSM-style) | k, u, gates, BF16 | ~290 KiB/token; storing state is cheaper beyond ~170 tokens |

State reuse is exact-match only (checkpoint at the reuse position), unlike KV.

## Workload facts
- Source: TraceLab SyFI coding trace (github.com/uw-syfi/TraceLab): ~4.3k sessions; per round cached/new/output tokens, tool type and duration.
- Typical round: 32k-256k-token prefix, appends a few hundred to a few thousand tokens; prefix hit ~95%.
- Tool time: mean ~18 s; 61% of calls < 1 s (1% of tool time); 4% > 1 min (85% of tool time).
- Codex SWE-bench Pro traces (HF `Inferact/codex_swebenchpro_traces`): inter-call delay P50 5.2 s, mean 10.5 s, P90 23 s.

## CMM-H facts (gnr2 re-check 2026-11-29; current device state)
| Regime | Numbers |
|---|---|
| In-cache read | CPU 16-25 GB/s; GPU copy engine 28 GB/s, `direct` (page_first_direct) 25.5 GB/s, `kernel` (page_first) 8.4 GB/s. Effective cache ~64 GiB (gnr2 retention probe 2026-11-29; midterm said 24-32), LRU-like, writes occupy it too; idle data is not dropped (300 s); 4 KiB blocks, 8-way, write-back |
| Cold read (NAND) | CPU touch-ahead 32 threads ~2.1 GB/s with no recent writes, ~1 GB/s after writes; GPU reading cold data itself 0.23-0.63 GB/s, with CPU touch-ahead ahead of it 2.19 GB/s |
| Write | after a 32 GiB write, reads stay ~1 GB/s for ~55 min; M2 (janux): 0.085 GB/s of writes halves the median resume read bandwidth |

Midterm touch-ahead 8-8.5 GB/s is not reproduced on the current device; do not use it. Results:
`results/20261129_devspeed_*` (gnr2), `results/20261129_m2diag_*`, `results/20261129_m2min_*` (janux).

## Insight
| | Attention KV | GDN state |
|---|---|---|
| Lifecycle | append-only, immutable | new one each turn, old one obsolete |
| Read:write | T:1 | <= 1:1 |
| Placement | CMM-H | DDR (latest state of paused sessions; 100 sessions ~5 GiB); cold sessions/old checkpoints to CMM-H in quiet periods |

Naive placement = all host pools on CMM-H (upstream `--hicache-numa-node` binds KV and mamba pools to one node).
Estimate: 100 sessions, a turn per 10 s, +2.5k tokens/turn -> per session per turn 80 MiB KV + 49-98 MiB state ->
1.3-1.8 GB/s writes, state 40-55% of it; >= 1 GB/s already cuts reads ~90%.

## Measured (M1 + follow-up B, Qwen3.5-9B, H100, ~358 TFLOPS)
| Length | Full recompute | Break-even read BW (KV + state) |
|---|---|---|
| 8k | 0.33 s | 0.97 GB/s |
| 32k | 1.46 s | 0.77 GB/s |
| 64k | 3.33 s | 0.66 GB/s |
| 128k | 8.19 s | 0.53 GB/s |

Resume at n=128k: compute 52-367 ms (m=256-4k); DDR reload adds 16-90 ms over a GPU hit; recompute 8.2-8.5 s.
On CMM-H the same 4.4 GB prefix is ~0.18 s in-cache vs ~2.1 s cold (~12x). Mean gap between evictions in the trace ~160 s.
Each reload currently moves two Mamba states (~103 MB). The midterm "recompute ~16 GB/s" claim is wrong.

## Scope
- In: single node (gnr2: H100 + DDR + CMM-H; gnr3: NVMe comparison), Qwen3.5-9B, coding-agent traces, unmodified CMM-H.
- Out: sparse attention (discussion only), multi-node/PD disaggregation, device firmware changes, approximate state reconstruction (Tail-Replay: related work / optional baseline).
