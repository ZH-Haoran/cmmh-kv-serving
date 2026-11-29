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
Not run. The GPU, DDR and recompute conditions can run on this host; the CMM-H conditions need a CMM-H node.
Sizing note for when it runs: `--hicache-size` is split across the KV and Mamba host pools in proportion to their
device-pool bytes. With `--max-total-tokens 49152` (used to make the filler evict turn 1), `--hicache-size 64` gave
the KV host pool only 128,704 tokens (4.2 GB; Mamba 59.8 GB), too small for n=128k + m=4k.
