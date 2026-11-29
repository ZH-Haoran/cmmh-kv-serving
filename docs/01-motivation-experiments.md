# 01 Motivation experiments (phase 1)

**Status (2026-11-29): closed.** M1 done; M2 minimal version done on janux; M3 GPU/DDR/recompute done, CMM-H points moved to the bring-up checks in `02-design.md`. Do not extend phase-1 device characterization.

Goal: replace the estimates in `00-background.md` with measurements. Do M1-M3, write results, then stop and
confirm the design with the user.

## Setup
- gnr2: Xeon 6761P, H100 PCIe 80 GB, DDR on node 0, CXL-DRAM node 1, CMM-H node 2. gnr3: Xeon 6787P, no GPU,
  CMM-H node 1, Samsung 990 EVO Plus NVMe. Confirm nodes with `numactl -H` before any run.
- Engine: SGLang in `third_party/sglang`, model `Qwen/Qwen3.5-9B` (BF16). Python 3.12 venv; install with
  `SGLANG_BUILD_RUST_EXTS=none pip install -e third_party/sglang/python`. Record torch / CUDA / sglang versions.
- HiCache flags for Qwen3.5: `--enable-hierarchical-cache --hicache-mem-layout page_first_direct
  --hicache-io-backend direct --page-size 64`.
  - `MambaPoolHost` accepts only `page_first` / `page_first_direct`.
  - `page_first` KV shape is (2, token, layer, head, dim): 2 KiB per token-layer, interleaved.
    `page_first_direct` is (2, page, layer, page_size, head, dim): 128 KiB contiguous K (and V) per page-layer.
  - Per-layer host->GPU load for `page_first_direct` exists only with io_backend `direct`.
- Upstream `--hicache-numa-node` binds KV and mamba host pools to the same node.

## Common rules
- Device reset before every CMM-H run: wait for dirty write-back to drain (default 120 s until measured), then
  stream-read 96 GiB of an unrelated CMM-H region.
- Residency has no counter: infer from timing (in-cache ~20 GB/s vs miss ~2 GB/s).
- >= 3 repeats per point; report median and min-max. Pin threads and memory with numactl.
- Output: CSV in `results/<YYYYMMDD>_<exp>_<sglang short sha>_<config>/` plus `meta.json`
  (`git describe --dirty` of this repo and the submodule, host, repeats, all parameters).

## M1 Prefill cost `T_comp(m, n)` -> `microbench/prefill_cost.py`
Question: how expensive is computing at resume, and what read bandwidth breaks even with recompute?
- gnr2, 1 H100, batch 1, HiCache off, no other GPU jobs.
- Resume points: n in {8k, 32k, 64k, 128k}, m in {256, 1k, 4k, 8k}. First request of n tokens leaves the prefix on GPU;
  then send the same n tokens + m new tokens; record TTFT and `cached_tokens` (must equal n).
- Full prefill: `--disable-radix-cache`, length in {8k, 16k, 32k, 64k, 128k}; TTFT = recompute time.
- If feasible, per 4-layer block timing (CUDA events or nsys).
- Sanity point: Qwen3-14B full prefill at 20k tokens (checks the midterm 16 GB/s claim).
- Use random token ids, fixed seed; `max_tokens=1`.
- CSV: `model, n, m, cached_tokens, ttft_ms, repeat`.
- Derived: break-even BW(n) = n x 32 KiB / T_full(n); update the estimate table in `00-background.md`.

## M2 Read/write interference on CMM-H -> `microbench/rw_interference` (C, no GPU, no model)
Question: does writing GDN state to CMM-H hurt resume reads beyond the unavoidable KV writes, and does buffering +
quiet-period flushing recover it?
- Replays only the bytes an agent workload puts on CMM-H. N concurrent synthetic sessions, each:
  - KV extent on CMM-H of n x 32 KiB (n from the trace; fallback fixed 50k = 1.5 GiB).
  - loop: tool gap -> resume read of its whole KV -> append KV delta 80 MiB (2.5k tokens) -> [state write] -> next gap.
  - Tool gaps: sample TraceLab tool durations if available; fallback lognormal, median 5 s, mean 18 s.
- Read path, identical in all configs: touch-ahead copy into a DDR buffer.
  - Touch-ahead: worker threads (CPUs on node 0) load 1 byte per 4 KiB a window ahead (start 8 MiB/thread) of a
    chunked memcpy; accumulate loads into a volatile sink so they are not optimized away.
  - Fixed thread count (start 32). Extra reference point: config (b) without touch-ahead.
- Configs:
  - (a) reads only.
  - (b) KV delta written to CMM-H at turn end.
  - (c) (b) + 1 and 2 state checkpoints of 49 MiB per turn written to CMM-H, read back at resume (naive).
  - (d) state in DDR; KV delta buffered in DDR, flushed to CMM-H rate-capped (0.25, 0.5 GB/s) only when no resume is
    due within delta seconds (schedule known, i.e. oracle).
  - KV delta writes cannot be avoided, only rescheduled (d); state writes can be avoided entirely.
    (b) vs (c) isolates the state cost; (b) vs (d) isolates the rescheduling gain.
- Sweep N in {8, 16, 32, 64, 128}; total footprint >= 64 GiB (2x effective cache). Allocate CMM-H memory with
  `numa_alloc_onnode` / `mbind` on the CMM-H node, 2 MiB pages if available. Run >= 10 min after a warm-up of one
  full round of all sessions.
- CSV per resume: `config, N, session, t_start, bytes, read_ms`; per run: aggregate read GB/s, write GB/s, DDR bytes.
- Report: resume read time p50/p99 and aggregate read GB/s vs write rate, per config.
- Decision: if (c) is not clearly worse than (b), the state-placement insight is weak -> revisit with the user.

## M3 Resume latency by data location -> `microbench/resume_latency.py`
Question: how far apart are GPU, DDR, warm CMM-H, cold CMM-H and recompute end to end with the real model?
- gnr2, SGLang with the HiCache flags above, single session, write policy `write_back`.
  n in {32k, 64k, 128k}, m in {1k, 4k}. Host pool large enough for all n (e.g. `--hicache-size 64`).
- Turn 1: n tokens. Then a filler request of unrelated tokens large enough to evict turn 1 from GPU (size it from
  the GPU token capacity in the server log). Turn 2: turn-1 tokens + m new tokens.
- Conditions:
  - GPU: no filler (reference).
  - DDR: `--hicache-numa-node 0`.
  - CMM-H warm: `--hicache-numa-node <CMM-H>`; turn 2 right after the filler, no other traffic.
  - CMM-H cold: same; device reset between filler and turn 2.
  - Recompute: HiCache off; turn 2 recomputes everything.
- Both host pools follow `--hicache-numa-node`, so CMM-H conditions put GDN state on CMM-H too. Label this.
  State is ~49 MiB vs n x 32 KiB of KV, so its effect is small here; KV-on-CMM-H / state-on-DDR is a later feature.
- Check: turn-2 `cached_tokens` ~= n in all HiCache conditions; output tokens equal the GPU condition
  (greedy, `max_tokens=16`).
- Record TTFT, `cached_tokens`, host-load time from server logs (`--enable-cache-report`).
- CSV: `condition, n, m, ttft_ms, cached_tokens, load_ms, repeat`.
- Decision: warm vs cold gap justifies tool-gap warming; cold vs recompute justifies CMM-H capacity.

## Deliverable
`results/` CSVs + `docs/02-phase1-results.md` (numbers, plots from `analysis/`, deviations from this plan).
