"""M3: resume latency by data location (GPU / DDR host pool / recompute).

Per point (n, m, repeat): flush, turn 1 = n tokens; then
  gpu:       turn 2 right away (prefix still on GPU);
  ddr:       a filler request evicts turn 1 from GPU, turn 2 reloads it from
             the HiCache host pool (on CMM-H: "warm", right after eviction);
  cold:      as ddr, but before turn 2 the client streams --cold-stream-gib of
             unrelated reads on --cold-node (CMM-H), evicting the host copy
             from the device cache;
  recompute: same filler on a server without HiCache, turn 2 recomputes.
Turn 2 = the same n tokens + m new ones, greedy, exactly --max-new-tokens outputs
(ignore_eos: random prompts hit EOS within a few tokens).
Prompts depend only on (n, m, repeat), so conditions on different servers see
identical inputs and their outputs can be compared.

The server is launched by this script; pass HiCache/sizing flags through
--server-arg. --enable-metrics and --enable-cache-report are always added
(server-side TTFT and the load_back_* counters come from them).

Usage:
  python microbench/resume_latency.py --conditions gpu ddr --filler 139000 \
      --out results/<dir> --tag hicache --server-arg=--enable-hierarchical-cache ...
  python microbench/resume_latency.py --conditions recompute --filler 139000 \
      --out results/<dir> --tag recompute --server-arg=--max-total-tokens=140000
"""

import argparse
import csv
import json
import os
import random
import sys
import time

from serverlib import DEFAULT_MODEL, Server, base_meta, point_rng, tokens

LOAD_METRICS = [
    "sglang:load_back_duration_seconds_sum",
    "sglang:load_back_duration_seconds_count",
    "sglang:load_back_bytes_total",
]
FIELDS = [
    "condition",
    "n",
    "m",
    "repeat",
    "cached_tokens",
    "cached_device",
    "cached_host",
    "ttft_ms",
    "e2e_ms",
    "client_ttft_ms",
    "client_ms",
    "load_ms",
    "load_bytes",
    "load_ops",
    "turn1_ms",
    "filler_ms",
    "stream_gbps",
    "output_ids",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--conditions", nargs="+", choices=["gpu", "ddr", "cold", "recompute"], required=True
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--n", type=int, nargs="+", default=[8192, 32768, 65536, 131072])
    p.add_argument("--m", type=int, nargs="+", default=[256, 1024, 4096])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--filler", type=int, required=True, help="filler tokens")
    p.add_argument("--max-new-tokens", type=int, default=16)
    p.add_argument("--port", type=int, default=30111)
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True, help="CSV/log name, e.g. hicache")
    p.add_argument("--server-arg", action="append", default=[])
    p.add_argument("--cold-stream-gib", type=int, default=96)
    p.add_argument("--cold-node", type=int, default=1)
    p.add_argument("--cold-threads", type=int, default=32)
    p.add_argument(
        "--server-env", action="append", default=[], help="KEY=VALUE for the server"
    )
    return p.parse_args()


class ColdStreamer:
    """A filled region on the CMM-H node; touching it evicts others from the device cache."""

    def __init__(self, args):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "cmmh_retention"))
        from retention import GiB, Lib

        self.lib = Lib(cpu_node=0)
        self.n = args.cold_stream_gib * GiB
        self.threads = args.cold_threads
        self.p = self.lib.alloc(self.n, args.cold_node)
        t = self.lib.write(self.p, self.n, 64)
        print(f"cold region: {args.cold_stream_gib} GiB on node {args.cold_node}, "
              f"filled at {self.n / t / 1e9:.2f} GB/s", flush=True)

    def stream(self):
        t = self.lib.touch(self.p, self.n, self.threads)
        return round(self.n / t / 1e9, 3)


_cold = None


def run_point(srv, cond, n, m, rep, args):
    global _cold
    rng = point_rng(n, m, rep)
    prefix = tokens(rng, n)
    suffix = tokens(rng, m)
    filler = tokens(random.Random(rng.random()), args.filler)
    srv.flush()
    t1 = srv.generate(prefix)
    filler_ms = ""
    stream_gbps = ""
    if cond != "gpu":
        filler_ms = srv.generate(filler)["e2e_ms"]
    if cond == "cold":
        if _cold is None:
            _cold = ColdStreamer(args)
        stream_gbps = _cold.stream()
    before = srv.metrics(LOAD_METRICS)
    t2 = srv.generate(
        prefix + suffix, max_new_tokens=args.max_new_tokens, ignore_eos=True
    )
    after = srv.metrics(LOAD_METRICS)
    delta = {k: after[k] - before[k] for k in LOAD_METRICS}
    return dict(
        condition=cond,
        n=n,
        m=m,
        repeat=rep,
        cached_tokens=t2["cached_tokens"],
        cached_device=t2["cached_device"],
        cached_host=t2["cached_host"],
        ttft_ms=t2["ttft_ms"],
        e2e_ms=t2["e2e_ms"],
        client_ttft_ms=t2["client_ttft_ms"],
        client_ms=t2["client_ms"],
        load_ms=round(delta["sglang:load_back_duration_seconds_sum"] * 1e3, 3),
        load_bytes=int(delta["sglang:load_back_bytes_total"]),
        load_ops=int(delta["sglang:load_back_duration_seconds_count"]),
        turn1_ms=t1["e2e_ms"],
        filler_ms=filler_ms,
        stream_gbps=stream_gbps,
        output_ids=" ".join(map(str, t2["output_ids"])),
    )


def main():
    args = parse_args()
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    extra = list(args.server_arg) + ["--enable-metrics", "--enable-cache-report"]
    env = dict(kv.split("=", 1) for kv in args.server_env)
    srv = Server(
        args.model,
        args.port,
        extra,
        os.path.join(args.out, "logs", f"{args.tag}.log"),
        env=env,
    )
    try:
        srv.wait_ready()
        info = srv.server_info()
        meta = base_meta(
            args,
            srv.cmd,
            dict(
                experiment="M3 resume_latency",
                server_env=env,
                max_total_num_tokens=info.get("max_total_num_tokens"),
                page_size=info.get("page_size"),
            ),
        )
        with open(os.path.join(args.out, f"{args.tag}.csv"), "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=FIELDS)
            writer.writeheader()
            for n in args.n:
                for m in args.m:
                    for rep in range(-1, args.repeats):  # -1: warm-up
                        for cond in args.conditions:
                            row = run_point(srv, cond, n, m, rep, args)
                            print(
                                f"{cond} n={n} m={m} rep={rep} "
                                f"ttft={row['ttft_ms']:.1f}ms "
                                f"cached={row['cached_tokens']} "
                                f"host={row['cached_host']} load={row['load_ms']}ms",
                                flush=True,
                            )
                            if rep >= 0:
                                writer.writerow(row)
                                fh.flush()
        meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(os.path.join(args.out, f"meta_{args.tag}.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
