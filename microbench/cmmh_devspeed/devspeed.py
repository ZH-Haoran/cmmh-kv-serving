"""Phase-1 re-validation, Step 1: CMM-H device speed re-check (CPU and GPU readers, one process).

Regions on the CMM-H node (all filled once with NT stores, in this order):
  test   96 GiB  12 x 8 GiB chunks, each read cold exactly once (one chunk per cold point)
  pool  100 GiB  never-read 1 GiB probes for drain / write recovery (spare test chunks as overflow)
  flush  64 GiB  eviction reads (read-once test) and the 32 GiB write of the recovery test

Sequence: fill -> drain (no-trend) -> CPU cold reads (plain 1/32 T; touch-ahead 16/32/64 T, each followed
by in-cache re-reads) -> read-once vs never-read -> GPU reads (copy engine, sglang kernel page_first,
sglang direct page_first_direct; cold then in-cache; copy engine behind CPU touch-ahead) -> write recovery.

CPU read method (devlib.c): 32 MiB segments per thread, 1 MiB memcpy into DDR; touch-ahead loads one byte per
4 KiB of the next 8 MiB. Probes: 1 GiB, 32 threads, touch-ahead (as in the janux M2 runs).

Usage: python microbench/cmmh_devspeed/devspeed.py --out results/<dir> [--cmmh-node 1]
"""

import argparse
import csv
import ctypes
import json
import os
import platform
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../.."))
GiB = 1 << 30
MiB = 1 << 20

# Qwen3.5-9B KV geometry (follow-up C): 8 attention layers, 4 KV heads x 256, BF16, page 64.
LAYERS, HEADS, DIM, PAGE = 8, 4, 256, 64


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Lib:
    def __init__(self, cpu_node):
        so = os.path.join(HERE, "devlib.so")
        src = os.path.join(HERE, "devlib.c")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            subprocess.check_call(
                ["gcc", "-O2", "-g", "-Wall", "-mavx512f", "-pthread", "-shared", "-fPIC", "-o", so, src, "-lnuma"]
            )
        L = ctypes.CDLL(so)
        L.dl_alloc.restype = ctypes.c_void_p
        L.dl_alloc.argtypes = [ctypes.c_size_t, ctypes.c_int]
        L.dl_page_node.argtypes = [ctypes.c_void_p]
        for f in ("dl_read",):
            getattr(L, f).restype = ctypes.c_double
            getattr(L, f).argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
        L.dl_write.restype = ctypes.c_double
        L.dl_write.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        L.dl_ta_start.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_size_t]
        L.dl_ta_ready.restype = ctypes.c_size_t
        L.dl_ta_consumed.argtypes = [ctypes.c_size_t]
        self.L = L
        self.ncpu = L.dl_init(cpu_node)

    def alloc(self, size, node):
        p = self.L.dl_alloc(size, node)
        if not p:
            raise RuntimeError("alloc failed")
        return p

    def read(self, p, n, threads, touch):
        return n / self.L.dl_read(p, n, threads, touch) / 1e9

    def write(self, p, n, threads):
        return n / self.L.dl_write(p, n, threads) / 1e9


class Bench:
    def __init__(self, a):
        self.a = a
        self.out = a.out
        os.makedirs(self.out, exist_ok=True)
        self.lib = Lib(a.cpu_node)
        self.f_probe = open(os.path.join(self.out, "probes.csv"), "a")
        if self.f_probe.tell() == 0:
            self.f_probe.write("phase,t_s,gbs,source\n")
        self.f_res = open(os.path.join(self.out, "results.csv"), "a", newline="")
        self.w_res = csv.writer(self.f_res)
        if self.f_res.tell() == 0:
            self.w_res.writerow(["item", "method", "threads", "data", "chunk", "gib", "seconds", "gbs", "note"])
        self.meta = dict(
            experiment="phase-1 re-validation Step 1: CMM-H device speed re-check",
            start=time.strftime("%Y-%m-%dT%H:%M:%S"),
            host=platform.node(),
            kernel=platform.release(),
            cpu=sh("lscpu | sed -n 's/^Model name: *//p'"),
            gpu=sh("nvidia-smi --query-gpu=name,driver_version,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader"),
            repo_describe=sh(f"git -C {REPO} describe --always --dirty"),
            sglang_describe=sh(f"git -C {REPO}/third_party/sglang describe --always --dirty"),
            torch=torch.__version__,
            argv=sys.argv,
            args=vars(a),
            cpu_node_cpus=self.lib.ncpu,
            events=[],
        )
        self.save_meta()

    def save_meta(self):
        with open(os.path.join(self.out, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=2)

    def event(self, **kw):
        kw["time"] = time.strftime("%H:%M:%S")
        self.meta["events"].append(kw)
        self.save_meta()
        log(json.dumps(kw))

    def result(self, item, method, threads, data, chunk, gib, seconds, note=""):
        g = gib * GiB / seconds / 1e9
        self.w_res.writerow([item, method, threads, data, chunk, gib, round(seconds, 3), round(g, 3), note])
        self.f_res.flush()
        log(f"  {item} {method} T={threads} {data} chunk={chunk}: {g:.2f} GB/s ({seconds:.2f} s) {note}")
        return g

    # ------------------------------------------------------------------ setup
    def setup(self):
        a, L = self.a, self.lib
        self.test = L.alloc(a.test_gib * GiB, a.cmmh_node)
        self.pool = L.alloc(a.pool_gib * GiB, a.cmmh_node)
        self.flush = L.alloc(a.flush_gib * GiB, a.cmmh_node)
        fills = {}
        for name, p, g in (("test", self.test, a.test_gib), ("pool", self.pool, a.pool_gib), ("flush", self.flush, a.flush_gib)):
            t = time.time()
            gbs = L.write(p, g * GiB, a.fill_threads)
            fills[name] = dict(gib=g, gbs=round(gbs, 3), seconds=round(time.time() - t, 1))
            log(f"filled {name} {g} GiB at {gbs:.2f} GB/s")
        nodes = {n: L.L.dl_page_node(ctypes.c_void_p(p)) for n, p in (("test", self.test), ("pool", self.pool), ("flush", self.flush))}
        self.fill_end = time.time()
        self.event(step="fill", fills=fills, page_nodes=nodes, fill_threads=a.fill_threads)
        if any(v != a.cmmh_node for v in nodes.values()):
            raise SystemExit(f"pages not on node {a.cmmh_node}: {nodes}")
        self.n_chunks = a.test_gib // 8
        self.next_chunk = 0
        self.spare_chunks = []  # test chunks handed to the probe pool as overflow
        self.pool_cur = 0
        self.overflow = []  # list of (base, GiB) slices of never-read memory

    def chunk(self):
        c = self.next_chunk
        if c >= self.n_chunks - len(self.spare_chunks):
            raise RuntimeError("out of never-read test chunks")
        self.next_chunk += 1
        return c, self.test + c * 8 * GiB

    # ------------------------------------------------------------------ probes
    def probe_src(self):
        if self.pool_cur + GiB <= self.a.pool_gib * GiB:
            p = self.pool + self.pool_cur
            src = f"pool+{self.pool_cur // GiB}"
            self.pool_cur += GiB
            return p, src
        if not self.overflow:  # take the last unused test chunk
            last = self.n_chunks - len(self.spare_chunks) - 1
            if last < self.next_chunk:
                return None, None
            self.spare_chunks.append(last)
            self.overflow = [(self.test + last * 8 * GiB + i * GiB, f"test{last}+{i}") for i in range(8)]
            log(f"  NOTE: probe pool exhausted; using never-read test chunk {last} as overflow")
        return self.overflow.pop(0)

    def probe(self, phase, t0):
        p, src = self.probe_src()
        if p is None:
            return None, None
        t = time.time() - t0
        g = self.lib.read(p, GiB, 32, 1)
        self.f_probe.write(f"{phase},{t:.1f},{g:.3f},{src}\n")
        self.f_probe.flush()
        log(f"  {phase} t={t:.0f}s {g:.2f} GB/s ({src})")
        return t, g

    def settle(self, phase, t0, min_s, max_s, ref=0.0, tol=0.10, consec=3, look=300):
        """No-trend criterion (as in rw_interference.c). Interval 30 s for the first 10 min, then 60 s."""
        T, G = [], []
        while True:
            tp = time.time()
            t, g = self.probe(phase, t0)
            if t is None:
                return dict(status="out_of_probes", probes=len(T))
            T.append(t)
            G.append(g)
            k = len(T) - 1
            if len(T) >= consec and t >= min_s:
                last = G[-consec:]
                now_m = sum(last) / consec
                j = max([i for i in range(len(T)) if T[i] <= t - look], default=-1)
                if max(last) <= min(last) * (1 + tol) and j >= consec - 1:
                    prev_m = sum(G[j - consec + 1 : j + 1]) / consec
                    ok = abs(now_m - prev_m) <= tol * prev_m
                    if ref > 0:
                        ok = ok and abs(now_m - ref) <= tol * ref
                    log(f"  {phase} check: last {consec} mean {now_m:.2f}, {look}s earlier {prev_m:.2f}, ref {ref:.2f} -> {'settled' if ok else 'not yet'}")
                    if ok:
                        m = ref if ref > 0 else now_m
                        i = k
                        while i > 0 and abs(G[i - 1] - m) <= tol * m:
                            i -= 1
                        return dict(status="settled", mean_gbs=round(now_m, 3), criterion_met_s=round(t), band_start_s=round(T[i]), probes=len(T))
            if t > max_s:
                return dict(status="not_settled", probes=len(T), last_gbs=G[-1])
            iv = 30 if t < 600 else 60
            time.sleep(max(0, tp + iv - time.time()))

    def drain(self):
        r = self.settle("drain", self.fill_end, min_s=900, max_s=7200)
        self.event(step="drain", **r)
        if r["status"] != "settled":
            raise SystemExit("drain did not settle")
        self.settled = r["mean_gbs"]

    # ------------------------------------------------------------------ CPU reads
    def cpu_reads(self):
        L = self.lib
        for T in (1, 32):
            c, p = self.chunk()
            self.result("1_cold_plain", "memcpy", T, "never-read", c, 8, 8 * GiB / (L.read(p, 8 * GiB, T, 0) * 1e9))
            time.sleep(10)
        self.cold_touch = {}
        for T in (16, 32, 64):
            c, p = self.chunk()
            self.cold_touch[T] = self.result("2_cold_touch", "memcpy+touch", T, "never-read", c, 8, 8 * GiB / (L.read(p, 8 * GiB, T, 1) * 1e9))
            for r in range(3):  # 4: in-cache (immediately re-read)
                self.result("4_in_cache", "memcpy+touch", T, f"re-read#{r + 1}", c, 8, 8 * GiB / (L.read(p, 8 * GiB, T, 1) * 1e9))
            time.sleep(10)

    def read_once(self):
        L = self.lib
        c, p = self.chunk()
        g0 = self.result("3_read_once", "memcpy+touch", 32, "never-read (1st read)", c, 8, 8 * GiB / (L.read(p, 8 * GiB, 32, 1) * 1e9))
        t = time.time()
        gf = L.read(self.flush, self.a.flush_gib * GiB, 32, 1)
        self.result("3_read_once", "memcpy+touch", 32, "flush region read (evict)", "flush", self.a.flush_gib, time.time() - t)
        g1 = self.result("3_read_once", "memcpy+touch", 32, "read-once (2nd read after evict)", c, 8, 8 * GiB / (L.read(p, 8 * GiB, 32, 1) * 1e9))
        self.event(step="read_once", chunk=c, first=round(g0, 3), flush_gbs=round(gf, 3), second=round(g1, 3))

    # ------------------------------------------------------------------ GPU reads
    def gpu_setup(self):
        from sglang.kernels.ops.kvcache.hicache import transfer_hicache_one_layer
        from sgl_kernel.kvcacheio import transfer_kv_per_layer_direct_pf_lf

        self.jit, self.direct = transfer_hicache_one_layer, transfer_kv_per_layer_direct_pf_lf
        self.n_tok = 8 * GiB // (2 * LAYERS * HEADS * DIM * 2)  # 262144 tokens per 8 GiB chunk
        self.dev = torch.empty(8 * GiB, dtype=torch.uint8, device="cuda")
        self.dev_k = self.dev[: self.n_tok * HEADS * DIM * 2].view(torch.bfloat16).view(self.n_tok, HEADS, DIM)
        self.dev_v = self.dev[self.n_tok * HEADS * DIM * 2 : 2 * self.n_tok * HEADS * DIM * 2].view(torch.bfloat16).view(self.n_tok, HEADS, DIM)
        self.idx = torch.arange(self.n_tok, dtype=torch.int64, device="cuda")
        self.stream = torch.cuda.Stream()
        # warm up (JIT compile, lazy init) on a small DDR pinned buffer
        n = 4096
        h = torch.zeros(2 * n * LAYERS * HEADS * DIM, dtype=torch.bfloat16, pin_memory=True)
        self._kernel(h.view(torch.uint8), n)
        self._direct(h.view(torch.uint8), n)
        torch.cuda.synchronize()

    def host_tensor(self, p, nbytes):
        return torch.frombuffer((ctypes.c_char * nbytes).from_address(p), dtype=torch.uint8)

    def _copy_engine(self, src, step=256 * MiB):
        with torch.cuda.stream(self.stream):
            for off in range(0, src.numel(), step):
                self.dev[off : off + step].copy_(src[off : off + step], non_blocking=True)

    def _kernel(self, src, n):
        host = src.view(torch.bfloat16).view(2, n, LAYERS, HEADS, DIM)
        with torch.cuda.stream(self.stream):
            for layer in range(LAYERS):
                self.jit(
                    k_cache_dst=self.dev_k[:n], v_cache_dst=self.dev_v[:n], indices_dst=self.idx[:n],
                    k_cache_src=host[0].transpose(0, 1)[layer], v_cache_src=host[1].transpose(0, 1)[layer],
                    indices_src=self.idx[:n], element_dim=HEADS * DIM,
                )

    def _direct(self, src, n):
        P = n // PAGE
        host = src.view(torch.bfloat16).view(2, P, LAYERS, PAGE, HEADS, DIM)
        with torch.cuda.stream(self.stream):
            for layer in range(LAYERS):
                self.direct(
                    src_ptrs=[host[0], host[1]], dst_ptrs=[self.dev_k[:n], self.dev_v[:n]],
                    src_indices=self.idx[:n], dst_indices=self.idx[:n], layer_id=layer, page_size=PAGE,
                )

    def timed(self, fn):
        torch.cuda.synchronize()
        t = time.time()
        fn()
        self.stream.synchronize()
        return time.time() - t

    def register(self, cudart, p):
        err = cudart.cudaHostRegister(p, 8 * GiB, 0)
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister failed: {err}")

    def gpu_reads(self):
        cudart = torch.cuda.cudart()
        methods = [
            ("5i_copy_engine", "cudaMemcpyAsync 256 MiB", lambda s: self._copy_engine(s)),
            ("5ii_kernel_pf", "sglang kernel page_first p64", lambda s: self._kernel(s, self.n_tok)),
            ("5iii_direct_pfd", "sglang direct page_first_direct p64", lambda s: self._direct(s, self.n_tok)),
        ]
        for item, meth, fn in methods:
            c, p = self.chunk()
            self.register(cudart, p)
            src = self.host_tensor(p, 8 * GiB)
            self.result(item, meth, "GPU", "never-read", c, 8, self.timed(lambda: fn(src)))
            for r in range(3):
                self.result(item, meth, "GPU", f"in-cache re-read#{r + 1}", c, 8, self.timed(lambda: fn(src)))
            cudart.cudaHostUnregister(p)
            time.sleep(10)
        # (iv) copy engine behind 32-thread CPU touch-ahead (cold)
        c, p = self.chunk()
        self.register(cudart, p)
        src = self.host_tensor(p, 8 * GiB)
        L = self.lib.L
        step, lead = 256 * MiB, self.a.ta_lead_gib * GiB

        def ta_copy():
            L.dl_ta_start(ctypes.c_void_p(p), 8 * GiB, 32, lead)
            with torch.cuda.stream(self.stream):
                for off in range(0, 8 * GiB, step):
                    while L.dl_ta_ready() < off + step:
                        time.sleep(0.0001)
                    self.dev[off : off + step].copy_(src[off : off + step], non_blocking=True)
                    L.dl_ta_consumed(off + step)
            self.stream.synchronize()
            L.dl_ta_join()

        self.result("5iv_copy_engine_touch", "cudaMemcpyAsync 256 MiB + CPU touch-ahead 32T", "GPU+32T", "never-read", c, 8,
                    self.timed(ta_copy), note=f"lead {self.a.ta_lead_gib} GiB")
        cudart.cudaHostUnregister(p)

    # ------------------------------------------------------------------ write recovery
    def write_recovery(self):
        g = self.lib.write(self.flush, self.a.write_gib * GiB, self.a.write_threads)
        t0 = time.time()
        log(f"wrote {self.a.write_gib} GiB at {g:.2f} GB/s ({self.a.write_threads} threads)")
        r = self.settle("writetest", t0, min_s=300, max_s=3600, ref=self.settled)
        self.event(step="write_recovery", write_gib=self.a.write_gib, write_gbs=round(g, 3), write_threads=self.a.write_threads,
                   settled_ref_gbs=self.settled, **r)

    def run(self):
        self.setup()
        self.drain()
        self.cpu_reads()
        self.read_once()
        self.gpu_setup()
        self.gpu_reads()
        self.event(step="probe_budget_before_write", pool_used_gib=self.pool_cur // GiB, test_chunks_used=self.next_chunk)
        self.write_recovery()
        self.event(step="done", pool_used_gib=self.pool_cur // GiB, spare_chunks_used=self.spare_chunks)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--cmmh-node", type=int, default=1)
    p.add_argument("--cpu-node", type=int, default=0)
    p.add_argument("--test-gib", type=int, default=96)
    p.add_argument("--pool-gib", type=int, default=100)
    p.add_argument("--flush-gib", type=int, default=64)
    p.add_argument("--fill-threads", type=int, default=64)
    p.add_argument("--write-gib", type=int, default=32)
    p.add_argument("--write-threads", type=int, default=4, help="as the janux writetest (4 writer threads)")
    p.add_argument("--ta-lead-gib", type=int, default=2)
    p.add_argument("--smoke", action="store_true", help="skip drain/write recovery minimums (testing only)")
    a = p.parse_args()
    b = Bench(a)
    if a.smoke:
        b.setup()
        b.settled = b.probe("smoke", b.fill_end)[1]
        b.cpu_reads()
        b.read_once()
        b.gpu_setup()
        b.gpu_reads()
        return
    b.run()


if __name__ == "__main__":
    main()
