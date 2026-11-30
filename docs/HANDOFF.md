# Team handoff (2026-11-30, revised)

Start here. Where it disagrees with `docs/report/02-eval.md`, this file wins. End-to-end numbers are reproducible with `python analysis/eval_reread.py`;
the rest are in the files listed under "Where the numbers come from". The other files in `docs/` are written for
coding agents.

## What we are doing
KV-cache serving for agentic tool-calling workloads on Qwen3.5-9B (hybrid: 24 Gated DeltaNet + 8 attention layers),
with the Samsung CMM-H (CXL memory-semantic SSD: ~1 TiB NAND behind a ~64 GiB device DRAM cache) as a capacity tier.
Single node gnr2: H100 PCIe + DDR (NUMA node 0) + CMM-H (node 1).

Thesis, not yet shown end to end: a hybrid session caches two objects with opposite lifecycles. Attention KV is
append-only and read every turn, which suits CMM-H's fast reads. The GDN recurrent state (~51 MB per checkpoint) is
rewritten every turn and read at most once, which runs into CMM-H's slow writes that also slow reads; so the state
should stay in DDR.

## What is built
In the SGLang fork `ZH-Haoran/sglang`, behind default-off `--cmmh-*` flags. The eval ran on `d5abdd6d6f` (branch
`feat/warm-on-evict`); `cmmh/main` is `0bd64b9079`, one commit behind. Flags and configs: `docs/02-design.md`,
`docs/03-evaluation.md`.
1. Separate placement of the state pool and the KV pool (`--hicache-mamba-numa-node`, `--hicache-mamba-size`).
2. Touch-ahead on the load path: CPU threads touch the CMM-H pages of a load ahead of the GPU copy.
3. DDR write buffer + flush gate in front of CMM-H writes.
4. Session warming during tool calls (`/session_hint`; oracle / quantile / reactive predictors).
5. Trace replay (`replay/agent_replay.py`): TraceLab coding sessions in N closed-loop slots; tool gaps stretched by
   a time scale k.

## What we know
1. **Reading KV back from CMM-H beats recomputing it, but only with touch-ahead.** This is the main established
   result. Qwen3.5-9B on the H100, 128k cached tokens + 1k new tokens, TTFT (3 repeats, ranges within ~3%):

   | GPU hit | DDR | CMM-H, in device cache | CMM-H, cold | CMM-H, cold, no touch-ahead | Recompute |
   |---|---|---|---|---|---|
   | 123 ms | 174 ms | 220 ms | 2201 ms | 20110 ms | 8302 ms |

   Loading beats recompute whenever reads exceed 0.5–1.0 GB/s (M1, depends on length). Cold CMM-H is 3.8x faster than
   recompute with touch-ahead and 2.4x slower without it. This compares CMM-H with recompute, not with an NVMe SSD.
2. **End to end, with the same 24 GB of DDR, CMM-H + touch-ahead sustains a load that DDR alone cannot.**
   N = 70 sessions (~150 GiB of live KV), time scale k = 10, one run per config. DDR only (B1): every resume
   recomputes its prefix, TTFT ~155 s throughout, ~11 turns/min. Everything on CMM-H without touch-ahead (B2):
   TTFT ~400 s throughout. KV on CMM-H with touch-ahead, state in DDR (B4): once its start-up backlog drained,
   ~80 turns/min, TTFT p50 0.38 s, resume-turn p50 1.3 s; this steady state was observed for only ~4 min.
3. **CMM-H read speed depends on where the data is.** The device cache holds ~64 GiB, behaves like LRU and is not
   emptied by idle time. In-cache reads ~25 GB/s from the GPU; cold reads ~2 GB/s with CPU touch-ahead and
   0.2–0.6 GB/s when the GPU reads cold data itself. The midterm's 8 GB/s touch-ahead number is not reproduced on
   this device.
4. **CMM-H writes are slow and slow down reads** (device level). Writes run at ~0.6–1.3 GB/s. After a 32 GiB write,
   cold reads fall from ~2 to ~1 GB/s for ~55 min. Written data takes device-cache space like read data, pushing out
   other sessions' KV. In M2 (janux, one run), doing the same writes only while no resume read was running cut mean
   resume read time 58% (2958 → 1230 ms).

## What we do not know
| Claim (golden plan) | Why it is not known yet |
|---|---|
| Keep the GDN state off CMM-H | The device side is known (item 4). Not shown: that the state's writes, at the rate agent serving produces them, hurt serving enough to make DDR the better place. The only test that added state writes alone (M2, c2 vs b) added 0.013 GB/s and gave +13% mean resume read time, one run, at the noise line; at our end-to-end load the state would add an estimated 0.05–0.1 GB/s, about as much as all KV writes, which is untested. No end-to-end run changes only the state's location (B2 also lacked touch-ahead, which dominates its result). The opposite cost is also unmeasured: DDR holds few states (16 GB = 311), and in our runs long-paused sessions lost their state and recomputed their whole prefix. |
| Why a CXL-SSD rather than an NVMe SSD | No NVMe data. On cold bandwidth alone NVMe likely wins: the 990 EVO Plus on gnr3 is rated 7.25 GB/s sequential read ([spec](https://news.samsung.com/us/samsung-launches-990-evo-plus-ssd-with-improved-performance-speeds-supported-by-pcie-4-0)) vs ~2 GB/s cold on CMM-H. CMM-H's possible edge, staging KV in its own DRAM without using host DRAM, is untested. |
| Write buffer + flush gate help end to end | The device-level motivation is item 4. At our load only ~0.1 GiB/s is written and the buffer is nearly empty, so no effect can show; B3 (B4 without the buffer) was not run. |
| Warming scheduler helps | No measurable gain at the one load tested, even with oracle predictions. |
| Better than tool-aware serving systems such as Continuum, InferCept, HyMCache | Not compared. |

## Earlier conclusions withdrawn
- "N = 70, k = 10 is overloaded; 77% of resume TTFT is queueing; the GPU is the bottleneck" (`report/02-eval.md`):
  the measurement window mostly captured the drain of a start-up backlog, not a steady state.
- The B4/B6/B7 TTFT table in `report/02-eval.md`: backlog-dominated; after the drain the three are not
  distinguishable.
- "The write buffer is always full": true only during the ramp; in the window ~0.1 GiB/s is written and the buffer
  is nearly empty.
- "Warming hurts host-loaded turns": a backlog effect; no measurable difference after the drain.
- M2 "state writes halve the median resume read bandwidth (10.3 → 4.9 GB/s)": the median jumps between the in-cache
  and the cold mode; the mean effect is +13%, one run.
- "19x over naive CMM-H" as a design result: B2 → B4 changes placement, touch-ahead and the write buffer at once;
  touch-ahead alone makes cold loads 9x faster.
- `00-background.md` "naive placement writes 1.3–1.8 GB/s": measured KV writes are ~0.1 GiB/s at our load.
- `03-evaluation.md` "Remaining runs": superseded by this file.

## Pitfalls in the existing end-to-end data
- The fast-forward start creates a backlog that took 1000+ s to drain; measure after it.
- Runs are short relative to stretched gaps (k = 10 turns a 1-min tool call into 10 min), so long pauses are
  under-sampled.
- k = 10 speeds the GPU and the CMM-H up together, which is optimistic for CMM-H.
- Each server start zero-fills the 300 GB pool on CMM-H, leaving the device in its slow post-write state during the
  ramp.
- One run per config. gnr2 crashed 4 times under CMM-H load; cause unknown.

## Priorities
Set by Nolan, 2026-11-30: the state-placement insight first; equally important, why a CXL-SSD rather than an NVMe
SSD. The write buffer and warming are optional. Avoid further device characterization and crash debugging.

## Where the numbers come from
| What | Where |
|---|---|
| Recompute cost, break-even | `results/20261128_m1_*`, `docs/report/01-results.md` |
| Resume TTFT by location | `results/20261129_m3cmmh_*` (CMM-H), `results/20261128_m3-noncmmh-wt_*` (GPU, DDR, recompute) |
| Device cache, read and write speeds | `results/20261129_retention_*`, `results/20261129_devspeed_*` |
| M2 (janux) | `results/20261129_m2min_*`; means and cold fractions: `python analysis/eval_reread.py --m2 results/20261129_m2min_39b1bef_janux-cmmh-node2` |
| End to end | `results/20261130_eval_*_N70`; re-read: `python analysis/eval_reread.py` |

## Map
| Path | Content |
|---|---|
| `docs/00-background.md` | numbers and facts (agent-facing) |
| `docs/02-design.md`, `docs/03-evaluation.md` | design as built; eval configs and flags (agent-facing) |
| `docs/report/` | earlier write-ups (`02-eval.md` partly superseded, see above) |
| `third_party/sglang` | the fork (submodule) |
| `microbench/`, `replay/`, `analysis/`, `results/` | benchmarks, trace replay, scripts, raw results |