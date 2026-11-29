# 01 Phase-1 results

Status (2026-11-28): **M1 done** (Qwen3.5-9B). **M2 and M3 not run**:
the machine used (hostname gnr2, see Environment) currently exposes no CMM-H.

## Environment

| Item | Value |
|---|---|
| Host | gnr2: Xeon 6761P, 1 socket, 128 CPUs, 254 GB DDR (node 0), H100 PCIe 80 GB, kernel 6.8.0-060800 |
| NUMA | `numactl -H` shows node 0 only: no CXL-DRAM, no CMM-H (`cxl list` empty) |
| Software | Python 3.12.3 (uv venv), torch 2.13.0+cu130, flashinfer 0.6.18, NVIDIA driver 580.167.08 |
| SGLang | submodule `39b1befd0a` (cmmh/main incl. the fix below), `sglang 0.0.0.dev1+g095fcbea5` |
| Model | `Qwen/Qwen3.5-9B` BF16, local copy `/storage/cao48/models/Qwen3.5-9B` |

Setup deviations from `01`: installed with `uv pip install -e` instead of `pip`; added `nixl` (needed by the
HiCache NIXL unit tests) and `pytest`.

### Fix needed before any Qwen3.5 + HiCache run
On the original cmmh/main (`095fcbea5`), Qwen3.5-9B with `--enable-hierarchical-cache` failed at startup:
`AttributeError: 'MambaPoolHost' object has no attribute 'buffer_device'` (the NUMA commit's `HostPoolGroup` reads it
from every host pool; `MambaPoolHost` never set it). The same bug caused 261 `test_unified_radix_cache_unittest`
failures (some directly, the rest via leaked `cudaHostRegister` mappings, rc=712). Fixed in `21c39b530b`; with it a
32k-token prefix evicted from GPU is reloaded from the host pool (`cached_tokens` = 32768 from host, output identical
to the GPU-hit reference, TTFT 132 ms vs 89 ms GPU hit). `feat/per-pool-numa` and `feat/touch-ahead` are rebased on it.

## M1 Prefill cost `T_comp(m, n)`

Results: `results/20261128_m1_39b1bef_qwen35-9b-bs1/` (CSV, `meta_*.json`, `summary.md`, plot).
Code: `microbench/prefill_cost.py`, `microbench/prefill_nsys.sh`, `analysis/m1_prefill_cost.py`.

Method: 1 H100, batch 1, HiCache off, default server args (chunked prefill 8192, `max_total_num_tokens` 734k),
random token ids (seed 0), `max_new_tokens=1`. Each shape is run once unmeasured (JIT warm-up), then 5 repeats; every
repeat uses fresh ids and a `/flush_cache` first. Resume: turn 1 = n tokens, turn 2 = same n + m new tokens;
`cached_tokens == n` held for all 80 measured turn-2 requests. Full prefill: separate server with
`--disable-radix-cache`.

TTFT = server-side `e2e_latency` (request arrival to the single output token). Client wall time is also in the CSV
(`ttft_ms`); it is 8-34 ms higher, growing with n, because the JSON-encoded `input_ids` travel over HTTP.

![M1 prefill cost](../../results/20261128_m1_39b1bef_qwen35-9b-bs1/m1_prefill_cost.png)

### Resume compute `T_comp(m, n)`, ms: median [min-max] (client median)

| n \ m | 256 | 1024 | 4096 | 8192 |
|---|---|---|---|---|
| 8192 | 29 [29-30] (38) | 54 [53-54] (63) | 181 [180-183] (191) | 352 [348-359] (363) |
| 32768 | 32 [32-32] (47) | 67 [67-68] (83) | 218 [218-220] (235) | 424 [419-426] (443) |
| 65536 | 38 [38-39] (60) | 85 [84-86] (107) | 267 [265-269] (290) | 518 [513-521] (542) |
| 131072 | 52 [51-53] (84) | 124 [124-125] (156) | 367 [366-368] (400) | 701 [697-702] (735) |

### Full prefill (recompute) and break-even read bandwidth

TFLOPS counts 2 x 6.92 B non-embedding text parameters per token plus causal attention (8 layers, 16 q-heads x 256);
GDN recurrence FLOPs are not counted. Break-even BW = bytes to load / T_full, with KV = 32 KiB/token and
state = 49.1 MiB (24 GDN layers: 48 MiB FP32 recurrent + 1.1 MiB conv).

| length | T_full ms median [min-max] | client ms | TFLOPS | KV bytes | BW_be KV only GB/s | BW_be KV + state GB/s |
|---|---|---|---|---|---|---|
| 8192 | 330 [314-347] | 338 | 357 | 0.27 GB | 0.81 | 0.97 |
| 16384 | 681 [676-686] | 692 | 359 | 0.54 GB | 0.79 | 0.86 |
| 32768 | 1458 [1441-1467] | 1474 | 359 | 1.07 GB | 0.74 | 0.77 |
| 65536 | 3330 [3311-3347] | 3352 | 357 | 2.15 GB | 0.64 | 0.66 |
| 131072 | 8187 [8147-8209] | 8220 | 359 | 4.29 GB | 0.52 | 0.53 |

Resume-aware break-even, (KV(n) + state) / (T_full(n+m) - T_comp(m, n)) with T_full from a quadratic fit
(residuals <= 1.4%): 0.97-1.04 GB/s at n=8k, 0.76-0.78 at 32k, 0.66-0.67 at 64k, 0.53 at 128k, almost independent of m.

### Kernel time split, 32k full prefill (nsys, 1408 ms GPU time)

| GEMM | attention (FA3) | GDN-specific | other (norm, activation, copy) |
|---|---|---|---|
| 70.9% | 13.0% | 8.3% | 7.8% |

GDN-specific = delta-rule prefill kernels, causal conv1d, qkvzba split, gating, l2norm.

### Findings
- Recompute is GEMM-bound at a flat ~358 TFLOPS for 8k-128k; attention's quadratic share is still modest at 32k.
  The `00` estimate (~1.0 s for 20k) was close: measured 0.85 s.
- Break-even read bandwidth is 0.5-1.0 GB/s and falls with n. Every CMM-H read regime listed in `00`, even raw
  misses at 2.2-2.4 GB/s, is above it, so loading from CMM-H beats recompute by ~2-4x cold and more with
  touch-ahead or when warm. The open question is how close to DDR it gets (M3), not whether it beats recompute.
- Resume compute is small next to loading: at n=128k, m=1k, T_comp = 124 ms while the prefix is 4.3 GB
  (~1.9 s at 2.3 GB/s, ~0.54 s at 8 GB/s, ~0.2 s at 22 GB/s; bandwidths from `00`, not measured here).
  Load time will dominate resume TTFT from any CMM-H regime, which is what tool-gap warming targets.
- The GDN state adds 49 MiB per checkpoint, which matters only for short prefixes (+20% bytes at 8k, +1% at 128k).

### Deviations from the M1 plan
- Qwen3-14B 20k sanity point dropped (decision 2026-11-28): its purpose was to check the midterm 16 GB/s recompute
  claim, which we do not need to refute. The Qwen3.5-9B data is self-consistent (flat ~358 TFLOPS from 8k to 128k,
  fit residuals <= 1.4%, every resume hit verified via `cached_tokens`).
- "Per 4-layer block timing" replaced by a per-kernel-class split from one nsys trace (32k full prefill), which
  answers the GDN vs attention vs GEMM question more directly.
- Two meta files (`meta_resume_*.json`, `meta_full_*.json`) instead of one `meta.json`; the nsys run has no meta file
  (same commits, `microbench/prefill_nsys.sh` defaults).
- This report lives at `docs/report/01-results.md` (user request), not `docs/02-phase1-results.md`.

## M2 Read/write interference on CMM-H
Not run: needs a CMM-H node.

## M3 Resume latency by data location
CMM-H conditions not run (need a CMM-H node). The GPU, DDR and recompute conditions are in Follow-up B below.
Sizing note for when it runs: `--hicache-size` is split across the KV and Mamba host pools in proportion to their
device-pool bytes. With `--max-total-tokens 49152` (used to make the filler evict turn 1), `--hicache-size 64` gave
the KV host pool only 128,704 tokens (4.2 GB; Mamba 59.8 GB), too small for n=128k + m=4k.

## Follow-ups A-D (2026-11-28, gnr2, GPU only)

Every point is 3 repeats (each takes < 1 min) after 1 unmeasured warm-up, except the layer trace and the
write-policy check (1 each). Each results directory has `meta*.json` (git describe of both repos, host, args).

### A. Per-pool host sizing: `--hicache-mamba-size`

Findings:
- **Split**: `hybrid_pool_assembler._split_hicache_size`, called from `build_hybrid_mamba_stack` (and the
  SWA + Mamba stack), splits `--hicache-size` across host pools in proportion to device-pool bytes
  (`get_kv_size_bytes()`). `HostPoolGroup` only groups the pools; it does not size them.
- **Mamba host slot**: 51.51 MB = 24 GDN layers x (32 x 128 x 128 FP32 recurrent state + 3 x 8192 BF16 conv).
- **Device Mamba pool size** (`kv_cache_configurator._handle_max_mamba_cache`): `--max-mamba-cache-size` if given;
  else with `--disable-radix-cache` and `--max-running-requests`, one slot per running request; else
  `budget = free memory after weights x r / (1 + r)` with `r = --mamba-full-memory-ratio` (default 0.9), i.e. ~47%,
  which gives 418-443 slots (~20 GB) on this H100. The int8 checkpoint pool (`--enable-int8-mamba-checkpoint`,
  default 2x the active slots) is off by default and was not used.
- **Why it is so large**: the radix cache keeps one exact-match state checkpoint per cached prefix, and the
  auto-sizing gives states almost as much memory as KV. `--max-total-tokens` caps only the KV pool, so with
  `--max-total-tokens 49152` the device KV pool is 1.6 GB against 21.3 GB of Mamba pool, and the host split
  follows those device bytes (93% to Mamba).

Change: branch `feat/per-pool-size` (`b4f8419549`), based on `feat/per-pool-numa` because it touches the same
files (`server_args.py`, `hicache_hook.py`, `pool_host/mamba.py`). With `--hicache-mamba-size <GB>`,
`--hicache-size` (or `--hicache-ratio`) sizes only the KV pool(s) and the Mamba pool gets the given size; unset
keeps the old split. Non-positive values are rejected at startup. The Mamba startup log now gives slots and slot
size; the KV log already gives tokens and bytes. Unit test `test_hicache_mamba_size.py` (mock pools, 6 cases);
`test_unified_radix_cache_unittest.py`, the NUMA tests and `test_hybrid_pool_assembler.py` still pass.

Acceptance (`results/20261128_a-acceptance_b4f8419_qwen35-9b-hs64-ms8/`; `--hicache-size 64 --hicache-mamba-size 8
--hicache-mem-layout page_first --page-size 64`, write_back, `--max-total-tokens 140000`):

| Check | Result |
|---|---|
| KV host pool | 1,953,152 tokens, 64.00 GB (>= 140k required) |
| Mamba host pool | 156 slots x 51.51 MB = 8.04 GB |
| 128k + 4k session evicted from GPU, reloaded | `cached_tokens` = 131072, all from host |
| Output vs GPU-hit reference | identical (16 greedy tokens) |
| TTFT | GPU hit 354 ms, DDR reload 493 ms (H2D 170 ms) |

8 GB holds 156 Mamba host slots, but every reload in B moved two states (103 MB on top of the KV bytes, also for
single-chunk 8k prompts), so 8 GB supports 78-156 paused sessions depending on whether a session pins one or two
host states. Not yet resolved.

### B. M3 without CMM-H: GPU / DDR / recompute

Setup: Qwen3.5-9B, `--enable-hierarchical-cache --hicache-mem-layout page_first --page-size 64` (io backend
`kernel`), `--hicache-size 64 --hicache-mamba-size 8`, both host pools on node 0, `--max-total-tokens 140000`,
filler 139,000 tokens. Recompute: same server without HiCache. Turn 2: 16 greedy tokens (`ignore_eos`).
All 36 points x 3 conditions: GPU `cached_tokens` = n, DDR `cached_host` = n, recompute `cached_tokens` = 0, and the
16 output tokens identical across the three conditions.

Main table, write policy `write_through`
(`results/20261128_m3-noncmmh-wt_b4f8419_qwen35-9b-pf64-hs64-ms8/`; recompute rows copied from the write_back run):

| n | m | GPU ms | DDR ms | recompute ms | DDR - GPU ms | H2D load ms | GB loaded | H2D GB/s |
|---|---|---|---|---|---|---|---|---|
| 8k | 256 | 30 | 30 | 349 | ~0 | 12 | 0.37 | 32 |
| 8k | 1k | 53 | 56 | 382 | 2 | 13 | 0.37 | 28 |
| 8k | 4k | 182 | 184 | 519 | 2 | 25 | 0.37 | 15 |
| 32k | 256 | 33 | 47 | 1546 | 14 | 35 | 1.18 | 33 |
| 32k | 1k | 68 | 73 | 1563 | 5 | 37 | 1.18 | 32 |
| 32k | 4k | 218 | 223 | 1726 | 6 | 45 | 1.18 | 26 |
| 64k | 256 | 39 | 80 | 3414 | 41 | 64 | 2.25 | 35 |
| 64k | 1k | 86 | 97 | 3476 | 11 | 77 | 2.25 | 29 |
| 64k | 4k | 266 | 276 | 3658 | 10 | 101 | 2.25 | 22 |
| 128k | 256 | 54 | 144 | 8222 | 90 | 118 | 4.40 | 37 |
| 128k | 1k | 126 | 174 | 8302 | 49 | 142 | 4.40 | 31 |
| 128k | 4k | 361 | 377 | 8546 | 16 | 163 | 4.40 | 27 |

Medians; every min-max range is within 3.1% of its median (`summary.md`). "H2D load ms" is the
`sglang:load_back_duration_seconds` delta (CUDA events around the load on the H2D stream); "GB loaded" includes
two Mamba states (0.10 GB). The requested "effective H2D GB/s = bytes / (DDR - GPU)" is not meaningful here: the load
overlaps compute, so it comes out at 49-274 GB/s (above PCIe), or negative at 8k/256 where DDR is within noise of GPU; the H2D GB/s column (bytes / load ms) is the real rate.

With `write_back` (`results/20261128_m3-noncmmh_b4f8419_qwen35-9b-pf64-hs64-ms8/`), DDR TTFT is
37/70/196, 73/108/258, 136/158/337, 255/284/497 ms (n = 8k..128k, m = 256/1k/4k), 7-14 ms worse than
write_through at 8k and 110-120 ms worse at 128k: turn 2
first has to write the evicted filler (not yet backed up) to host before it can load. Confirmed by rerunning
n=128k under write_through (`results/20261128_m3-writepolicy_b4f8419_qwen35-9b-pf64-n128k/`). This is a cost of
evicting non-backed-up KV, not of the resume itself.

Per-layer loading (n=128k, m=1k, branch `feat/layer-load-trace` `9a8aabf354`,
`SGLANG_HICACHE_LAYER_LOAD_TRACE=1`; `results/20261128_m3-layertrace_9a8aabf_qwen35-9b-pf64-n128k-m1k/`; TTFT with
the trace on, 285 ms, equals the untraced write_back run, 284 ms):
- **Loading is layer-wise and overlaps compute**: compute of layer i runs while later layers are still loading;
  compute starts 13.4 ms after the load starts, and 30 of the 31 layers after layer 0 start before the whole load
  (139.7 ms) has finished.
- **The pipeline is load-bound**: the KV of one attention layer (512 MiB, K + V) takes 15 ms to load before compute
  starts and 18.2 ms after, while compute between two attention layers (3 GDN + MLPs, m=1k) takes ~13 ms. From layer
  11 on, compute waits ~5 ms at every attention layer (6 waits, 30.8 ms in total).
- **Load and compute contend for SMs**: page_first loads use a gather kernel (2 thread blocks), not a copy engine.
  Once compute runs, the per-block load time grows from 15 to 18 ms and each GDN-state load after an attention layer
  completes ~4 ms late.

### C. Per-layer H2D copy efficiency

`microbench/h2d_layer_copy.py`, `results/20261128_c-h2d-layer-copy_b4f8419_qwen35-9b-kv/`. One layer's K + V for
n tokens from pinned DDR into the layer-first GPU pool; 20 iterations; every copy verified bit-exact.

Layout note: the task described page_first as 128 KiB per page per layer. That layout is `page_first_direct`
((2, page, layer, page_size, head, dim)). `page_first`, the layout used in B, is (2, token, layer, head, dim): one layer
is 2 KiB segments at a 16 KiB stride. Both were measured.

| layout | method | n=32k GB/s | n=128k GB/s | vs contiguous (128k) |
|---|---|---|---|---|
| contiguous (same bytes) | 1 x cudaMemcpyAsync each for K and V | 54.9 | 54.5 | 1.00 |
| page_first (2 KiB segments) | SGLang JIT per-layer kernel (`kernel` backend), block_quota 2 (default) | 51.8 | 52.2 | 0.96 |
| page_first | same kernel, block_quota 8 / 32 / 132 | 51.0-51.1 | 51.4 | 0.94 |
| page_first | cudaMemcpy2DAsync (strided, 1 call each for K and V) | 55.4 | 55.9 | 1.03 |
| page_first | cudaMemcpyAsync per 2 KiB segment | 0.8 | 0.7 | 0.01 |
| page_first_direct (128 KiB segments) | sgl_kernel `transfer_kv_per_layer_direct_pf_lf` (`direct` backend, cudaMemcpyBatchAsync) | 44.3 | 44.7 | 0.82 |
| page_first_direct | cudaMemcpyAsync per 128 KiB segment | 27.1 | 27.1 | 0.50 |

- The stride is not the problem: the JIT kernel reaches 96% of a contiguous copy, and cudaMemcpy2DAsync matches it.
  More blocks do not help. Per-segment cudaMemcpyAsync is call-overhead bound (0.7 GB/s at 2 KiB, 27 GB/s at
  128 KiB), and the batched direct path reaches 82%.
- In isolation, page_first loads one 128k-token layer in 10.3 ms (52 GB/s). In the server the same layer took 15 ms
  before compute started and 18 ms during compute (B), i.e. 30-36 GB/s. That gap (scattered indices, the Mamba
  transfers in the same stream, cudaHostRegister'd vs cudaHostAlloc'd memory, SM contention) is not yet explained.

### D. Decode speed (TPOT)

`microbench/decode_tpot.py`, `results/20261128_d-decode-tpot_b4f8419_qwen35-9b-bs1-64/`. HiCache off, radix cache
on, `--max-running-requests 64`, KV capacity 734,117 tokens. Each context is pre-warmed into the radix cache, then
the batch is sent as context + 1 token with 256 output tokens (`ignore_eos`), so all requests enter decode together.
TPOT = median inter-token interval while every request of the batch is decoding. Server-log decode step times agree
(e.g. 24.2 ms/step at batch 64, 8k).

Median TPOT in ms [min-max of 3 repeats]:

| context \ batch | 1 | 4 | 16 | 64 |
|---|---|---|---|---|
| 8k | 9.8 [9.7-9.8] | 10.6 [10.5-10.6] | 13.7 [13.7-13.8] | 24.4 [24.0-25.0] |
| 32k | 10.2 [10.2-10.3] | 12.4 [12.4-12.4] | 23.8 [23.0-24.5] | does not fit (2.11 M tokens) |
| 128k | 12.1 [12.1-12.2] | 22.7 [22.6-23.0] | does not fit (2.10 M tokens) | does not fit (8.41 M tokens) |

The M2 replay assumption TPOT = 20 ms is reached only at about 16 x 32k, 4 x 128k or 64 x 8k concurrent decoding
tokens (~0.5 M); a single session decodes at 10-12 ms per token.

### Deviations (follow-ups)
- B uses `write_through` for the main table. `01` specifies `write_back`; under write_back, evicting a non-backed-up
  filler adds up to 120 ms to the measured resume (kept as a second table). Recompute rows are shared by both tables.
- Server-side TTFT = `response_sent_to_client_ts - request_received_ts` of a streamed request (needs
  `--enable-metrics`). `e2e_latency` of a non-streamed request is not a TTFT once more than one token is generated:
  the tokenizer sees the first token only at finish. M1 (1 output token) is unaffected.
- Host-load time comes from the `load_back_*` Prometheus metrics, which the unified radix cache records; the
  per-layer trace is a separate, debug-only switch on a branch not meant for merging.
- C measures both page_first and page_first_direct (see the layout note); indices are contiguous and host memory is
  `torch` pinned (cudaHostAlloc), not cudaHostRegister'd as in the server.
- D keeps the radix cache on (needed for the pre-warm) and skips three points that exceed GPU KV capacity.
- Open: the 13 ms between load start and compute start, the in-server vs isolated H2D gap, and whether a paused
  session needs one or two Mamba host states.
