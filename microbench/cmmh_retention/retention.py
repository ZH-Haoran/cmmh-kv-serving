"""Bring-up check: how much warmed KV stays in the CMM-H device cache.

Per point (X, traffic kind, Y): cold reset (stream --reset-gib of unrelated
reads), warm X GiB (touch every 4 KiB block, 32 threads), apply Y of other
traffic, then sample the warmed range: one timed load per sampled 4 KiB block,
at an offset the warm did not load (so the CPU cache cannot answer). A sample
slower than the threshold is a device-cache miss. Traffic kinds:
  read   Y GiB touched from a region that was cold after the reset
  write  Y GiB of NT stores (4 threads, as the M2 writer)
  idle   Y seconds of nothing
The threshold is the geometric mean of the median hit latency (sampling a
range right after touching it) and the median miss latency (a range not read
since the reset), measured at start.

Regions on --cmmh-node, filled once with NT stores: warm (max X), read
traffic (max read Y), write traffic (max write Y), reset.

  python microbench/cmmh_retention/retention.py --out results/<dir>
"""

import argparse
import csv
import ctypes
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "../.."))
GiB = 1 << 30
SAMPLE_OFF = 2048  # within each 4 KiB block; the warm touch loads offset 0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


class Lib:
    def __init__(self, cpu_node):
        so, src = os.path.join(HERE, "retlib.so"), os.path.join(HERE, "retlib.c")
        dep = os.path.join(REPO, "microbench/cmmh_devspeed/devlib.c")
        if not os.path.exists(so) or os.path.getmtime(so) < max(os.path.getmtime(src), os.path.getmtime(dep)):
            subprocess.check_call(
                ["gcc", "-O2", "-g", "-Wall", "-mavx512f", "-pthread", "-shared", "-fPIC", "-o", so, src, "-lnuma"]
            )
        L = ctypes.CDLL(so)
        L.dl_alloc.restype = ctypes.c_void_p
        L.dl_alloc.argtypes = [ctypes.c_size_t, ctypes.c_int]
        L.dl_page_node.argtypes = [ctypes.c_void_p]
        L.dl_write.restype = ctypes.c_double
        L.dl_write.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        L.rl_touch.restype = ctypes.c_double
        L.rl_touch.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        L.rl_sample.restype = ctypes.c_size_t
        L.rl_sample.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
                                ctypes.c_int, ctypes.POINTER(ctypes.c_uint32)]
        self.L = L
        self.ncpu = L.dl_init(cpu_node)

    def alloc(self, size, node):
        p = self.L.dl_alloc(size, node)
        if not p:
            raise RuntimeError("alloc failed")
        return p

    def touch(self, p, n, threads):
        return self.L.rl_touch(p, n, threads)

    def write(self, p, n, threads):
        return self.L.dl_write(p, n, threads)

    def sample(self, p, n, stride, threads):
        cnt = n // 4096 // stride
        buf = (ctypes.c_uint32 * cnt)()
        got = self.L.rl_sample(p, n, stride, SAMPLE_OFF, threads, buf)
        return list(buf[:got])


def q(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


class Run:
    def __init__(self, a):
        self.a = a
        os.makedirs(a.out, exist_ok=True)
        self.lib = Lib(a.cpu_node)
        self.meta = dict(
            argv=sys.argv, args=vars(a), host=platform.node(), kernel=platform.release(),
            repo=sh(f"git -C {REPO} describe --always --dirty"), start=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            numactl=sh("numactl -H"), events=[],
        )
        self.csv = open(os.path.join(a.out, "results.csv"), "w", newline="")
        self.w = csv.DictWriter(self.csv, fieldnames=[
            "t", "x_gib", "kind", "y", "retained", "retained_first_q", "retained_last_q", "samples",
            "lat_p10_us", "lat_p50_us", "lat_p90_us", "lat_p99_us", "warm_gbps", "traffic_gbps",
            "reset_gbps", "threshold_us",
        ])
        self.w.writeheader()
        self.t0 = time.time()

    def event(self, **kw):
        kw["t"] = round(time.time() - self.t0, 1)
        self.meta["events"].append(kw)
        log(json.dumps(kw))
        with open(os.path.join(self.a.out, "meta.json"), "w") as f:
            json.dump(self.meta, f, indent=1)

    def setup(self):
        a = self.a
        sizes = dict(warm=max(a.x_gib), read=max([y for y in a.read_gib] + [1]),
                     write=max([y for y in a.write_gib] + [1]), reset=a.reset_gib, calib=2)
        self.reg = {}
        for name, gib in sizes.items():
            p = self.lib.alloc(gib * GiB, a.cmmh_node)
            t = self.lib.write(p, gib * GiB, a.fill_threads)
            self.reg[name] = p
            self.event(step="fill", region=name, gib=gib, gbps=round(gib * GiB / t / 1e9, 3),
                       node=self.lib.L.dl_page_node(p))

    def reset(self):
        n = self.a.reset_gib * GiB
        return n / self.lib.touch(self.reg["reset"], n, self.a.threads) / 1e9

    def calibrate(self):
        self.reset()
        c = self.reg["calib"]
        miss = self.lib.sample(c, GiB, 1, self.a.sample_threads)
        self.lib.touch(c, GiB, self.a.threads)
        hit = self.lib.sample(c, GiB, 1, self.a.sample_threads)
        h50, m50 = statistics.median(hit), statistics.median(miss)
        self.threshold_ns = math.sqrt(h50 * m50)
        self.event(step="calibrate", hit_p50_us=h50 / 1e3, hit_p99_us=q(hit, 0.99) / 1e3,
                   miss_p50_us=m50 / 1e3, miss_p10_us=q(miss, 0.1) / 1e3, threshold_us=self.threshold_ns / 1e3,
                   miss_frac_of_cold=sum(x > self.threshold_ns for x in miss) / len(miss),
                   hit_frac_of_warm=sum(x <= self.threshold_ns for x in hit) / len(hit))

    def point(self, x, kind, y):
        a = self.a
        reset_gbps = self.reset()
        xb = x * GiB
        warm_gbps = xb / self.lib.touch(self.reg["warm"], xb, a.threads) / 1e9
        traffic_gbps = ""
        if kind == "read" and y > 0:
            traffic_gbps = y * GiB / self.lib.touch(self.reg["read"], y * GiB, a.threads) / 1e9
        elif kind == "write" and y > 0:
            traffic_gbps = y * GiB / self.lib.write(self.reg["write"], y * GiB, a.write_threads) / 1e9
        elif kind == "idle":
            time.sleep(y)
        lat = self.lib.sample(self.reg["warm"], xb, a.stride, a.sample_threads)
        hit = [v <= self.threshold_ns for v in lat]
        n = len(hit)
        quart = max(1, n // 4)
        # Samples are in address order = warm order (the warm touches in address order, roughly).
        row = dict(
            t=round(time.time() - self.t0, 1), x_gib=x, kind=kind, y=y,
            retained=round(sum(hit) / n, 4),
            retained_first_q=round(sum(hit[:quart]) / quart, 4),
            retained_last_q=round(sum(hit[-quart:]) / quart, 4), samples=n,
            lat_p10_us=round(q(lat, 0.1) / 1e3, 2), lat_p50_us=round(q(lat, 0.5) / 1e3, 2),
            lat_p90_us=round(q(lat, 0.9) / 1e3, 2), lat_p99_us=round(q(lat, 0.99) / 1e3, 2),
            warm_gbps=round(warm_gbps, 3), traffic_gbps=round(traffic_gbps, 3) if traffic_gbps != "" else "",
            reset_gbps=round(reset_gbps, 3), threshold_us=round(self.threshold_ns / 1e3, 2),
        )
        self.w.writerow(row)
        self.csv.flush()
        log(f"X={x} {kind} Y={y}: retained {row['retained']:.3f} (first q {row['retained_first_q']:.3f}, "
            f"last q {row['retained_last_q']:.3f}) warm {warm_gbps:.2f} GB/s")

    def run(self):
        self.setup()
        self.calibrate()
        a = self.a
        for x in a.x_gib:
            for y in a.read_gib:
                self.point(x, "read", y)
            for y in a.write_gib:
                self.point(x, "write", y)
            for y in a.idle_s:
                self.point(x, "idle", y)
        self.calibrate()  # drift check at the end
        self.meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.event(step="done")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--cmmh-node", type=int, default=1)
    p.add_argument("--cpu-node", type=int, default=0)
    p.add_argument("--x-gib", type=int, nargs="+", default=[8, 16, 24, 32])
    p.add_argument("--read-gib", type=int, nargs="+", default=[0, 8, 16, 32, 64])
    p.add_argument("--write-gib", type=int, nargs="*", default=[8, 16, 32])
    p.add_argument("--idle-s", type=int, nargs="*", default=[])
    p.add_argument("--reset-gib", type=int, default=96)
    p.add_argument("--threads", type=int, default=32)
    p.add_argument("--write-threads", type=int, default=4)
    p.add_argument("--fill-threads", type=int, default=64)
    p.add_argument("--sample-threads", type=int, default=16)
    p.add_argument("--stride", type=int, default=16, help="sample every N-th 4 KiB block")
    Run(p.parse_args()).run()


if __name__ == "__main__":
    main()
