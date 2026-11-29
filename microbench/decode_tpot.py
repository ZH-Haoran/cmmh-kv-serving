"""D: decode speed (TPOT) of Qwen3.5-9B vs batch size and context length.

HiCache off. For each (batch, context): every request's context is first sent
once with max_new_tokens=1 so its prefix and GDN state sit in the radix cache;
then all `batch` requests are sent concurrently as context + 1 new token with
--output-len tokens (ignore_eos, streamed). Each request then prefills a single
token and all of them enter decode together. TPOT is the median inter-token
interval over the window in which every request of the batch is decoding
(after the last first token, before the first finish).

A point is skipped when batch x (context + output) exceeds the server's KV
capacity (max_total_num_tokens), since the batch could not decode together.

Usage: python microbench/decode_tpot.py --out results/<dir>
"""

import argparse
import csv
import json
import os
import statistics
import threading
import time

import requests

from serverlib import DEFAULT_MODEL, Server, base_meta, point_rng, tokens


def stream_request(url, ids, out_len, result):
    t0 = time.perf_counter()
    stamps = []
    with requests.post(
        url + "/generate",
        json={
            "input_ids": ids,
            "sampling_params": {
                "temperature": 0,
                "max_new_tokens": out_len,
                "ignore_eos": True,
            },
            "stream": True,
        },
        stream=True,
        timeout=3600,
    ) as r:
        r.raise_for_status()
        last = None
        for line in r.iter_lines():
            if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                continue
            stamps.append(time.perf_counter() - t0)
            last = json.loads(line[5:])["meta_info"]
    result.update(stamps=stamps, meta=last, t0=t0)


def run_point(srv, bs, ctx, rep, args):
    prompts = []
    for i in range(bs):
        rng = point_rng(bs, ctx, rep, i)
        prompts.append(tokens(rng, ctx + 1))
    srv.flush()
    for p in prompts:  # warm: prefix + GDN state at ctx into the radix cache
        srv.generate(p[:ctx])
    results = [dict() for _ in range(bs)]
    threads = [
        threading.Thread(target=stream_request, args=(srv.url, p, args.output_len, res))
        for p, res in zip(prompts, results)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # Absolute time of every streamed token, per request.
    abs_stamps = [[r["t0"] + s for s in r["stamps"]] for r in results]
    window_lo = max(s[0] for s in abs_stamps)
    window_hi = min(s[-1] for s in abs_stamps)
    itls = []
    for s in abs_stamps:
        for a, b in zip(s, s[1:]):
            if a >= window_lo and b <= window_hi:
                itls.append((b - a) * 1e3)
    cached = [r["meta"]["cached_tokens"] for r in results]
    outs = [r["meta"]["completion_tokens"] for r in results]
    return dict(
        batch=bs,
        context=ctx,
        repeat=rep,
        tpot_ms=round(statistics.median(itls), 3) if itls else "",
        tpot_p90_ms=(
            round(statistics.quantiles(itls, n=10)[-1], 3) if len(itls) >= 10 else ""
        ),
        itl_samples=len(itls),
        window_ms=round((window_hi - window_lo) * 1e3, 1),
        first_token_spread_ms=round(
            (window_lo - min(s[0] for s in abs_stamps)) * 1e3, 1
        ),
        min_cached_tokens=min(cached),
        min_completion_tokens=min(outs),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--batch", type=int, nargs="+", default=[1, 4, 16, 64])
    p.add_argument("--context", type=int, nargs="+", default=[8192, 32768, 131072])
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--port", type=int, default=30111)
    p.add_argument("--out", required=True)
    p.add_argument("--server-arg", action="append", default=[])
    args = p.parse_args()
    os.makedirs(os.path.join(args.out, "logs"), exist_ok=True)
    extra = list(args.server_arg) + ["--enable-metrics"]
    if not any(a.startswith("--max-running-requests") for a in extra):
        extra.append(f"--max-running-requests={max(args.batch)}")
    srv = Server(
        args.model, args.port, extra, os.path.join(args.out, "logs", "server.log")
    )
    try:
        srv.wait_ready()
        info = srv.server_info()
        capacity = info["max_total_num_tokens"]
        meta = base_meta(
            args,
            srv.cmd,
            dict(experiment="D decode_tpot", max_total_num_tokens=capacity),
        )
        skipped = []
        fields = [
            "batch",
            "context",
            "repeat",
            "tpot_ms",
            "tpot_p90_ms",
            "itl_samples",
            "window_ms",
            "first_token_spread_ms",
            "min_cached_tokens",
            "min_completion_tokens",
        ]
        with open(os.path.join(args.out, "decode_tpot.csv"), "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields)
            writer.writeheader()
            for ctx in args.context:
                for bs in args.batch:
                    need = bs * (ctx + 1 + args.output_len)
                    if need > capacity:
                        skipped.append(
                            dict(batch=bs, context=ctx, kv_tokens_needed=need)
                        )
                        print(f"skip bs={bs} ctx={ctx}: needs {need} > {capacity}")
                        continue
                    for rep in range(-1, args.repeats):  # -1: warm-up
                        row = run_point(srv, bs, ctx, rep, args)
                        print(row, flush=True)
                        if rep >= 0:
                            writer.writerow(row)
                            fh.flush()
        meta["skipped"] = skipped
        meta["end"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        with open(os.path.join(args.out, "meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)
    finally:
        srv.stop()


if __name__ == "__main__":
    main()
