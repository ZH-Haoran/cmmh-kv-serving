"""C: per-layer host->GPU copy efficiency of the HiCache KV host-pool layouts.

Qwen3.5-9B KV geometry: 8 attention layers, 4 KV heads x 256 dims, BF16, so
one token-layer of K (or V) is 2 KiB. A per-layer load copies, for every token
of the session, K and V of one layer:
  page_first         host (2, token, layer, head, dim): 2 KiB segments at a
                     16 KiB stride (all 8 layers of a token are adjacent).
  page_first_direct  host (2, page, layer, page_size, head, dim): one
                     contiguous 128 KiB segment per page per layer (page 64).
The device side is the GPU KV pool, layer-first (token, head, dim) per layer.

Methods (each copies one layer's K and V for P pages = n tokens):
  contiguous      one cudaMemcpyAsync each for K and V of the same bytes
                  (baseline: what a perfectly laid-out source would give).
  sglang_jit      page_first: SGLang's per-layer JIT gather kernel
                  (io_backend=kernel), swept over block_quota (default 2).
  sglang_direct   page_first_direct: sgl_kernel transfer_kv_per_layer_direct_pf_lf
                  (io_backend=direct; cudaMemcpyBatchAsync on CUDA >= 12.8).
  memcpy_loop     one cudaMemcpyAsync per segment, issued from C++.
  memcpy2d        page_first only: one cudaMemcpy2DAsync per K/V (strided).
Host and device indices are contiguous ranges (a session reloaded in one piece).

Usage: python microbench/h2d_layer_copy.py --out results/<dir>
"""

import argparse
import csv
import json
import os
import statistics

import torch
from torch.utils.cpp_extension import load_inline

from serverlib import REPO, git_branch, git_describe, gpu_info

LAYERS, HEADS, DIM, PAGE = 8, 4, 256, 64
ELEM = HEADS * DIM  # BF16 elements per token-layer
SEG = ELEM * 2  # bytes per token-layer of K or V

CPP = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>

void memcpy_segments(torch::Tensor dst, torch::Tensor src, torch::Tensor nbytes,
                     int64_t stream) {
  auto d = dst.data_ptr<int64_t>();
  auto s = src.data_ptr<int64_t>();
  auto b = nbytes.data_ptr<int64_t>();
  auto st = reinterpret_cast<cudaStream_t>(stream);
  for (int64_t i = 0; i < dst.numel(); ++i) {
    auto err = cudaMemcpyAsync(reinterpret_cast<void*>(d[i]),
                               reinterpret_cast<const void*>(s[i]), b[i],
                               cudaMemcpyHostToDevice, st);
    TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
  }
}

void memcpy_2d(int64_t dst, int64_t dpitch, int64_t src, int64_t spitch,
               int64_t width, int64_t height, int64_t stream) {
  auto err = cudaMemcpy2DAsync(reinterpret_cast<void*>(dst), dpitch,
                               reinterpret_cast<const void*>(src), spitch, width,
                               height, cudaMemcpyHostToDevice,
                               reinterpret_cast<cudaStream_t>(stream));
  TORCH_CHECK(err == cudaSuccess, cudaGetErrorString(err));
}
"""


def ext():
    return load_inline(
        name="h2d_layer_copy_ext",
        cpp_sources=CPP,
        functions=["memcpy_segments", "memcpy_2d"],
        with_cuda=True,
        extra_cflags=["-O2"],
    )


def time_ms(fn, stream, iters, warmup=3):
    for _ in range(warmup):
        fn()
    stream.synchronize()
    out = []
    for _ in range(iters):
        a = torch.cuda.Event(enable_timing=True)
        b = torch.cuda.Event(enable_timing=True)
        a.record(stream)
        fn()
        b.record(stream)
        b.synchronize()
        out.append(a.elapsed_time(b))
    return out


def run_size(n, args, E, writer, layer=3):
    P = n // PAGE
    nbytes = 2 * n * SEG  # K + V of one layer
    stream = torch.cuda.Stream()
    sh = stream.cuda_stream
    dev_k = torch.empty((n, HEADS, DIM), dtype=torch.bfloat16, device="cuda")
    dev_v = torch.empty_like(dev_k)
    idx = torch.arange(n, dtype=torch.int64, device="cuda")
    idx_cpu = idx.cpu()
    rows = []

    def record(layout, method, param, times, check=None):
        med = statistics.median(times)
        row = dict(
            layout=layout,
            method=method,
            param=param,
            n=n,
            pages=P,
            bytes=nbytes,
            median_ms=round(med, 4),
            min_ms=round(min(times), 4),
            max_ms=round(max(times), 4),
            gbps=round(nbytes / med / 1e6, 2),
            iters=len(times),
            correct=check,
        )
        writer.writerow(row)
        rows.append(row)
        print(row, flush=True)

    def check(src_k, src_v):
        torch.cuda.synchronize()
        # Compare bit patterns: the random fill contains BF16 NaNs.
        return bool(
            torch.equal(dev_k.cpu().view(torch.int16), src_k.view(torch.int16))
            and torch.equal(dev_v.cpu().view(torch.int16), src_v.view(torch.int16))
        )

    # page_first host pool: (2, token, layer, head, dim)
    host = torch.empty(
        (2, n, LAYERS, HEADS, DIM), dtype=torch.bfloat16, pin_memory=True
    )
    host.view(torch.int16).random_(-1000, 1000)
    hk, hv = host[0], host[1]
    k_ref = hk[:, layer].contiguous()
    v_ref = hv[:, layer].contiguous()
    # Contiguous baseline: the same bytes, already laid out like the destination.
    flat_k = k_ref.pin_memory()
    flat_v = v_ref.pin_memory()

    def contiguous():
        with torch.cuda.stream(stream):
            dev_k.copy_(flat_k, non_blocking=True)
            dev_v.copy_(flat_v, non_blocking=True)

    dev_k.zero_()
    dev_v.zero_()
    record(
        "contiguous",
        "contiguous",
        "",
        time_ms(contiguous, stream, args.iters),
        check(k_ref, v_ref),
    )

    from sglang.kernels.ops.kvcache.hicache import transfer_hicache_one_layer

    k_view = hk.transpose(0, 1)[layer]  # what MHATokenToKVPoolHost.k_data_refs holds
    v_view = hv.transpose(0, 1)[layer]
    for quota in args.block_quotas:

        def jit():
            with torch.cuda.stream(stream):
                transfer_hicache_one_layer(
                    k_cache_dst=dev_k,
                    v_cache_dst=dev_v,
                    indices_dst=idx,
                    k_cache_src=k_view,
                    v_cache_src=v_view,
                    indices_src=idx,
                    element_dim=ELEM,
                    block_quota=quota,
                )

        dev_k.zero_()
        dev_v.zero_()
        record(
            "page_first",
            "sglang_jit",
            f"block_quota={quota}",
            time_ms(jit, stream, args.iters),
            check(k_ref, v_ref),
        )

    def seg_ptrs(src, dst, seg_bytes, count, src_stride, dst_stride):
        s = src.data_ptr() + torch.arange(count, dtype=torch.int64) * src_stride
        d = dst.data_ptr() + torch.arange(count, dtype=torch.int64) * dst_stride
        return d, s, torch.full((count,), seg_bytes, dtype=torch.int64)

    # page_first, one cudaMemcpyAsync per 2 KiB token segment.
    kd, ks, kb = seg_ptrs(k_view, dev_k, SEG, n, LAYERS * SEG, SEG)
    vd, vs, vb = seg_ptrs(v_view, dev_v, SEG, n, LAYERS * SEG, SEG)
    if n <= args.max_loop_segments:

        def loop_pf():
            E.memcpy_segments(kd, ks, kb, sh)
            E.memcpy_segments(vd, vs, vb, sh)

        dev_k.zero_()
        dev_v.zero_()
        record(
            "page_first",
            "memcpy_loop",
            f"seg={SEG}B",
            time_ms(loop_pf, stream, max(3, args.iters // 4), warmup=1),
            check(k_ref, v_ref),
        )

    def m2d():
        E.memcpy_2d(dev_k.data_ptr(), SEG, k_view.data_ptr(), LAYERS * SEG, SEG, n, sh)
        E.memcpy_2d(dev_v.data_ptr(), SEG, v_view.data_ptr(), LAYERS * SEG, SEG, n, sh)

    dev_k.zero_()
    dev_v.zero_()
    record(
        "page_first",
        "memcpy2d",
        f"seg={SEG}B",
        time_ms(m2d, stream, args.iters),
        check(k_ref, v_ref),
    )
    del host, hk, hv, k_view, v_view, flat_k, flat_v

    # page_first_direct host pool: (2, page, layer, page_size, head, dim)
    hostd = torch.empty(
        (2, P, LAYERS, PAGE, HEADS, DIM), dtype=torch.bfloat16, pin_memory=True
    )
    hostd.view(torch.int16).random_(-1000, 1000)
    dk, dv = hostd[0], hostd[1]
    k_ref = dk[:, layer].reshape(n, HEADS, DIM).contiguous()
    v_ref = dv[:, layer].reshape(n, HEADS, DIM).contiguous()
    from sgl_kernel.kvcacheio import transfer_kv_per_layer_direct_pf_lf

    def direct():
        with torch.cuda.stream(stream):
            transfer_kv_per_layer_direct_pf_lf(
                src_ptrs=[dk, dv],
                dst_ptrs=[dev_k, dev_v],
                src_indices=idx,
                dst_indices=idx,
                layer_id=layer,
                page_size=PAGE,
            )

    dev_k.zero_()
    dev_v.zero_()
    record(
        "page_first_direct",
        "sglang_direct",
        "",
        time_ms(direct, stream, args.iters),
        check(k_ref, v_ref),
    )

    page_seg = PAGE * SEG  # 128 KiB
    src_k0 = dk[:, layer]
    src_v0 = dv[:, layer]
    kd, ks, kb = seg_ptrs(src_k0, dev_k, page_seg, P, LAYERS * page_seg, page_seg)
    vd, vs, vb = seg_ptrs(src_v0, dev_v, page_seg, P, LAYERS * page_seg, page_seg)

    def loop_pfd():
        E.memcpy_segments(kd, ks, kb, sh)
        E.memcpy_segments(vd, vs, vb, sh)

    dev_k.zero_()
    dev_v.zero_()
    record(
        "page_first_direct",
        "memcpy_loop",
        f"seg={page_seg}B",
        time_ms(loop_pfd, stream, args.iters),
        check(k_ref, v_ref),
    )
    del hostd, dk, dv
    torch.cuda.empty_cache()
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, nargs="+", default=[32768, 131072])
    p.add_argument("--block-quotas", type=int, nargs="+", default=[2, 8, 32, 132])
    p.add_argument("--iters", type=int, default=20)
    p.add_argument(
        "--max-loop-segments",
        type=int,
        default=1 << 20,
        help="skip the per-2KiB-segment cudaMemcpyAsync loop above this n",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    E = ext()
    sub = os.path.join(REPO, "third_party/sglang")
    meta = dict(
        experiment="C h2d_layer_copy",
        args=vars(args),
        repo=git_describe(REPO),
        sglang_submodule=git_describe(sub),
        sglang_branch=git_branch(sub),
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        cuda_home=os.environ.get("CUDA_HOME"),
        gpu=gpu_info(),
        host=os.uname().nodename,
        geometry=dict(
            layers=LAYERS, kv_heads=HEADS, head_dim=DIM, page_size=PAGE, seg_bytes=SEG
        ),
    )
    with open(os.path.join(args.out, "h2d_layer_copy.csv"), "w", newline="") as fh:
        fields = [
            "layout",
            "method",
            "param",
            "n",
            "pages",
            "bytes",
            "median_ms",
            "min_ms",
            "max_ms",
            "gbps",
            "iters",
            "correct",
        ]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for n in args.n:
            run_size(n, args, E, writer)
    with open(os.path.join(args.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)


if __name__ == "__main__":
    main()
