"""Split resume-turn TTFT into queueing, compute and loading, from the replay CSV and the server log (no GPU).

  python analysis/ttft_breakdown.py results/20261130_eval_d5abdd6_B4_N70

Resume turns: as in eval_summary.py (round > 0, gap before >= 5 s, sent inside the measurement window).
- queue: from arrival to the scheduling of the request's first prefill chunk. The chunk is found in the server log by
  its "Prefill batch" line: a set of waiting requests whose cached tokens and first chunks add up to the line's
  #cached-token and #new-token within --tol tokens per sequence (page rounding, Mamba checkpoint boundaries). Log timestamps have 1 s resolution, so the chunk is placed at the middle of its second (+-0.5 s).
- compute: M1's isolated T_comp(new tokens, cached context) (results/20261128_m1_*/summary_resume.csv). Batch-mates
  make the real compute longer, so this is a lower bound and the load share below is an upper bound.
- load: the rest of the time after scheduling. Loading overlaps compute layer by layer, so this is the time loading
  adds, not the transfer time itself.
"""

import argparse
import bisect
import itertools
import csv
import datetime as dt
import json
import math
import os
import re
import statistics as st

import numpy as np

M1 = "results/20261128_m1_39b1bef_qwen35-9b-bs1/summary_resume.csv"


def load_m1(path):
    pts = {}
    for r in csv.DictReader(open(path)):
        keys = {k.lower(): v for k, v in r.items()}
        n = int(keys["n"])
        m = int(keys["m"])
        ms = float(keys["median"])
        pts[(m, n)] = ms
    ms_ = sorted({m for m, _ in pts})
    ns_ = sorted({n for _, n in pts})
    grid = np.array([[pts[(m, n)] for n in ns_] for m in ms_])
    return np.array(ms_, float), np.array(ns_, float), grid


def t_comp_ms(m, n, m1):
    """Bilinear in log2(m), log2(n) inside the grid; linear in m beyond the largest chunk (chunked prefill)."""
    ms_, ns_, grid = m1
    scale = 1.0
    if m > ms_[-1]:
        scale, m = m / ms_[-1], ms_[-1]
    lm, ln = np.log2(max(m, 1)), np.log2(max(n, 1))
    lms, lns = np.log2(ms_), np.log2(ns_)
    lm = min(max(lm, lms[0]), lms[-1])
    ln = min(max(ln, lns[0]), lns[-1])
    row = np.array([np.interp(ln, lns, grid[i]) for i in range(len(ms_))])
    return float(np.interp(lm, lms, row)) * scale


def prefill_lines(log_path):
    out = []
    pat = re.compile(r"^\[(\S+ \S+)\] Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
    for line in open(log_path, errors="replace"):
        m = pat.match(line)
        if m:
            ts = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
            out.append((ts, int(m.group(2)), int(m.group(3)), int(m.group(4))))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--resume-gap", type=float, default=5.0)
    p.add_argument("--chunk", type=int, default=8192)
    p.add_argument("--tol", type=int, default=256,
                   help="tokens; the log's counts differ from the client's by page rounding and Mamba checkpoints")
    args = p.parse_args()
    meta = json.load(open(os.path.join(args.run, "meta.json")))
    rmeta = json.load(open(os.path.join(args.run, "meta_replay_replay.json")))
    t0 = meta["replay_start_epoch"]
    warm, dur = rmeta["args"]["warmup"], rmeta["args"]["duration"]
    m1 = load_m1(M1)
    lines = prefill_lines(os.path.join(args.run, "server.log"))
    times = [x[0] for x in lines]
    # Every completed request is a candidate (batch-mates of a resume turn are often other requests).
    reqs = []
    for r in csv.DictReader(open(os.path.join(args.run, "replay.csv"))):
        if r["error"] or not r["ttft_ms"]:
            continue
        ttft = float(r["ttft_ms"]) / 1e3
        cached = int(r["cached_tokens"] or 0)
        new = int(r["prompt_tokens"]) - cached
        resume = (r["ff"] == "0" and int(r["round"]) > 0 and warm <= float(r["t_send"]) < dur
                  and float(r["gap_before_s"]) >= args.resume_gap)
        on_gpu = r["cached_device"] != "" and int(r["cached_device"]) >= int(r["reused_tokens"]) - 64
        reqs.append(dict(ttft=ttft, arrival=t0 + float(r["t_send"]), new=new, cached=cached, chunk=min(new, args.chunk),
                         on_gpu=on_gpu, host_gib=int(r["cached_host"] or 0) * 32768 / 2**30, resume=resume,
                         comp=t_comp_ms(new, cached, m1) / 1e3, sched=None))
    reqs.sort(key=lambda x: x["arrival"])
    arrivals = [x["arrival"] for x in reqs]
    for ts, nseq, ntok, ctok in lines:
        if nseq > 4:
            continue
        # Waiting requests at this line: arrived by its second, first token not before it.
        hi = bisect.bisect_right(arrivals, ts + 1)
        cands = [x for x in reqs[:hi] if x["sched"] is None and x["arrival"] + x["ttft"] >= ts - 1]
        if len(cands) > 40:
            cands = cands[-40:]
        hit = None
        for combo in itertools.combinations(cands, nseq):
            tol = args.tol * nseq
            if abs(sum(x["cached"] for x in combo) - ctok) <= tol and abs(sum(x["chunk"] for x in combo) - ntok) <= tol:
                hit = combo
                break
        for x in hit or ():
            x["sched"] = ts + 0.5
    rows = [x for x in reqs if x["resume"]]
    matched = [x for x in rows if x["sched"] is not None]
    for x in matched:
        x["queue"] = min(max(0.0, x["sched"] - x["arrival"]), x["ttft"])
        x["post"] = x["ttft"] - x["queue"]
    gpu = [x for x in matched if x["on_gpu"]]
    # The log's 1 s resolution swamps post-schedule times of GPU-hit requests (tens to hundreds of ms), so an
    # interference factor cannot be fitted; compute is M1's isolated time (a lower bound under batching).
    factor = 1.0
    for x in matched:
        x["compute"] = min(x["post"], factor * x["comp"])
        x["load"] = x["post"] - x["compute"]
    print(f"{args.run}: resume turns {len(rows)}, matched to their first chunk {len(matched)} "
          f"({len(matched) / max(1, len(rows)):.0%}); prefix on GPU {len(gpu)}, from host {len(matched) - len(gpu)}")
    print(f"TTFT p50 all resume turns {st.median([x['ttft'] for x in rows]):.2f} s, matched "
          f"{st.median([x['ttft'] for x in matched]):.2f} s")
    for name, sel in (("all matched", matched), ("prefix from host", [x for x in matched if not x["on_gpu"]]),
                      ("prefix on GPU", gpu)):
        if not sel:
            continue
        tot = sum(x["ttft"] for x in sel)
        parts = {k: sum(x[k] for x in sel) for k in ("queue", "load", "compute")}
        mid = sorted(sel, key=lambda x: x["ttft"])
        mid = mid[int(len(mid) * 0.4): max(int(len(mid) * 0.6), int(len(mid) * 0.4) + 1)]
        print(f"  {name} (n={len(sel)}): share of summed TTFT: " + ", ".join(
            f"{k} {v / tot:.0%}" for k, v in parts.items())
            + f"; median request (p40-p60, n={len(mid)}): " + ", ".join(
            f"{k} {st.mean(x[k] for x in mid):.2f} s" for k in ("queue", "load", "compute"))
            + f", TTFT {st.mean(x['ttft'] for x in mid):.2f} s, host {st.mean(x['host_gib'] for x in mid):.2f} GiB")


if __name__ == "__main__":
    main()
