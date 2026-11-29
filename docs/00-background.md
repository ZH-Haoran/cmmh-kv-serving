# 00 Background

Context needed by the phase-1 experiments in `01-motivation-experiments.md`.

## Thesis
In agentic serving, a hybrid model (Qwen3.5) caches two objects with opposite lifecycles:
append-only attention KV (written once, read every turn) and GDN recurrent state (rewritten every turn, read at most once).
CMM-H suits the first and fights the second. Place by object type, and use tool-call gaps to pre-stage KV into the
CMM-H device cache, so paused sessions cost NAND capacity yet resume near DRAM speed. Host-side only, unmodified device.

## Glossary
- `n`: cached context length of a session (prefix tokens). `m`: new tokens computed at resume (tool output + new input).
- warm: data resident in CMM-H device DRAM. cold: data only in NAND.
- touch-ahead: CPU threads load 1 byte per 4 KiB ahead of a copy (or alone, to warm) to keep many misses in flight.
- quiet-period flush: write buffered KV to CMM-H, rate-capped, when no session is predicted to resume soon.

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

## CMM-H facts (midterm, gnr2/gnr3)
| Regime | Numbers |
|---|---|
| In-cache read | CPU 17-30 GB/s; GPU copy ~22 GB/s; ~0.5 us. Effective cache 24-32 GiB clean, 12-16 GiB with dirty data; 4 KiB blocks, 8-way, write-back |
| Miss read (NAND) | 4 KiB per miss, no readahead; 2.2-2.4 GB/s raw; 8-8.5 GB/s with touch-ahead (16-86 threads, C bench); ~3 GB/s in the old SGLang backend; collapses at >= 20 GB in flight |
| Write | shares the miss path (~2 GB/s total); 0.25/0.5/1 GB/s writes cut reads 35/68/90%; effect lasts minutes |
| Residency | same 1.09 GiB KV restores in 45 ms right after use vs 3.70 s after 64 GiB unrelated reads (~80x) |

No hit counters: infer residency from timing.

## Insight
| | Attention KV | GDN state |
|---|---|---|
| Lifecycle | append-only, immutable | new one each turn, old one obsolete |
| Read:write | T:1 | <= 1:1 |
| Placement | CMM-H | DDR (latest state of paused sessions; 100 sessions ~5 GiB); cold sessions/old checkpoints to CMM-H in quiet periods |

Naive placement = all host pools on CMM-H (upstream `--hicache-numa-node` binds KV and mamba pools to one node).
Estimate: 100 sessions, a turn per 10 s, +2.5k tokens/turn -> per session per turn 80 MiB KV + 49-98 MiB state ->
1.3-1.8 GB/s writes, state 40-55% of it; >= 1 GB/s already cuts reads ~90%.

## Estimates to replace with M1/M3 (M1 measured ~358 TFLOPS on H100 PCIe; estimates assumed ~400)
| Model | Recompute 20k tokens | Break-even read BW | 50k-token session | Sessions per device cache |
|---|---|---|---|---|
| Qwen3-14B dense | ~1.9 s | ~1.7 GB/s | ~7.6 GiB | 3-4 |
| Qwen3.5-9B hybrid | 0.85 s (M1) | 0.5-1.0 GB/s (M1; 0.77 at 32k, 0.53 at 128k) | ~1.5 GiB + 49 MiB | 15-20 |

Resume, n=50k, m=1k (Qwen3.5-9B): compute ~80 ms (M1); load from DDR ~35 ms, CMM-H warm ~75 ms, cold+touch-ahead
0.2-0.55 s, cold raw ~0.75 s; full recompute ~2.45 s (M1). Load numbers are still estimates (M3).
Qwen3-14B row: not yet measured. M1 details: `docs/report/01-results.md`.

Midterm claim "H100 recomputes at ~16 GB/s (3 GiB prefix in 0.2 s)" is physically impossible (needs ~3.7 PFLOP/s;
H100 PCIe BF16 dense peak ~756 TFLOPS); likely inflated by GPU radix-cache hits. Do not reuse it.

## Scope
- In: single node (gnr2: H100 + DDR + CMM-H; gnr3: NVMe comparison), Qwen3.5-9B, coding-agent traces, unmodified CMM-H.
- Out: sparse attention (discussion only), multi-node/PD disaggregation, device firmware changes, approximate state reconstruction (Tail-Replay: related work / optional baseline).
