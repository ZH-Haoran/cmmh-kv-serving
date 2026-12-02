"""Re-read of the phase-3 eval runs (N = 70, k = 10): the numbers behind docs/HANDOFF.md.

  python analysis/eval_reread.py                     # every results/20261130_eval_*_N70
  python analysis/eval_reread.py results/<run> ...   # selected runs
  python analysis/eval_reread.py --m2 results/20261129_m2min_39b1bef_janux-cmmh-node2
  python analysis/eval_reread.py results/<run A> results/<run B> --plot timeline.png

Per run: TTFT p50 per 150 s of send time (the start-up backlog and its drain), the drain time, steady-state numbers
after the drain, where resume prefixes came from by the gap before the resume (GPU / host / full recompute), the
share of prefill spent on full recomputes after long gaps, and CMMH_STATS deltas (write buffer, load touch, warming,
stage before admit, host evictions by session reference) for the measurement window, the backlog part of it and the
post-drain part.
--m2: mean service time and cold-resume fraction (95% interval) per M2 config, instead of medians (resume read time
is bimodal: in device cache ~25 GB/s vs cold ~2 GB/s, so the median jumps between the two modes).

Definitions: "drain" = first time after t = 900 s at which at most 12 requests are in flight for 60 s (about the
running batch, i.e. no queue). "miss" = a resume with reusable tokens but neither a GPU nor a host hit (full
recompute). Server log times are gnr2 local time (America/Chicago).
"""

import argparse
import csv
import datetime as dt
import glob
import json
import math
import os
import re
from zoneinfo import ZoneInfo

import numpy as np

TZ = ZoneInfo("America/Chicago")
GIB = 2**30
GAP_BINS = [0, 2, 10, 30, 60, 150, 300, 1e9]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def source(r):
    reused = f(r["reused_tokens"])
    dev = f(r["cached_device"]) if r["cached_device"] != "" else 0.0
    host = f(r["cached_host"]) if r["cached_host"] != "" else 0.0
    if int(r["round"]) == 0 or reused <= 0:
        return "first"
    if r["ff"] == "1":
        return "ff"
    if host > 0:
        return "host"
    if dev >= 0.5 * reused:
        return "gpu"
    return "miss"


def ttft_s(rows):
    return np.array([f(r["ttft_ms"]) for r in rows if not math.isnan(f(r["ttft_ms"]))]) / 1e3


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else math.nan


def drain_time(run):
    pts = [(f(x["t"]), f(x["n_active"])) for x in csv.DictReader(open(os.path.join(run, "paused_replay.csv")))]
    for t, _ in pts:
        if t < 900:
            continue
        nxt = [a for tt, a in pts if t <= tt < t + 60]
        if nxt and max(nxt) <= 12:
            return t
    return None


def stats_points(run, t0):
    path = os.path.join(run, "stats.jsonl")
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return []
    pts = []
    for line in open(path):
        r = json.loads(line)
        m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", r["log_prefix"])
        t = dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=TZ).timestamp() - t0
        pts.append((t, r["stats"]))
    return pts


def at(pts, t):
    before = [s for tt, s in pts if tt <= t]
    return before[-1] if before else pts[0][1]


def g(s, *keys):
    for k in keys:
        s = s.get(k, {}) if isinstance(s, dict) else {}
    return s if isinstance(s, (int, float)) else 0


def stats_line(pts, lo, hi, label):
    a, b = at(pts, lo), at(pts, hi)
    span = hi - lo
    load = (g(b, "load_bytes_touched") - g(a, "load_bytes_touched")) / GIB
    busy = g(b, "touch_busy_s") - g(a, "touch_busy_s")
    occ = [s.get("write_buffer", {}).get("occupancy", 0) for t, s in pts if lo <= t <= hi]
    out = (f"   {label:12s} [{lo:4.0f},{hi:4.0f}) s: loads {load:6.0f} GiB, load touch busy {busy / span:4.0%} of wall time"
           f" at {load / busy if busy else math.nan:4.1f} GiB/s")
    if "write_buffer" in b:
        wb = lambda k: (g(b, "write_buffer", k) - g(a, "write_buffer", k)) / GIB  # noqa: E731
        served = wb("load_from_buffer_bytes")
        out += (f"; write buffer: staged {wb('staged_bytes') / span:.2f} GiB/s, bypass {wb('bypass_bytes'):.1f} GiB,"
                f" forced {wb('forced_flush_bytes'):.1f} GiB, occupancy median {np.median(occ) if occ else math.nan:.2f},"
                f" served {served:.1f} GiB of reads")
    if "warm" in b:
        wm = lambda k: (g(b, "warm", k) - g(a, "warm", k)) / GIB  # noqa: E731
        out += f"; warmed {wm('warm_bytes'):.0f} GiB (expired {wm('expired_bytes'):.0f})"
    print(out)
    if "stage" in b:
        print("   " + " " * 12 + "  " + stage_line(a, b, span))
    if "host_evictions" in b:
        print("   " + " " * 12 + "  " + host_evictions_line(a, b))


def stage_line(a, b, span):
    """Stage before admit (docs/04): is staging keeping up, and are requests admitted already staged?"""
    sd = lambda k: g(b, "stage", k) - g(a, "stage", k)  # noqa: E731
    staged, busy, held = sd("stage_bytes") / GIB, sd("busy_s"), sd("held_reqs")
    adm = [sd("admitted_staged"), sd("admitted_staging"), sd("admitted_unstarted")]
    share = adm[0] / sum(adm) if sum(adm) else math.nan
    return (f"stage: {staged:.0f} GiB in {sd('jobs'):.0f} jobs + {sd('topups'):.0f} top-ups, busy {busy / span:4.0%} of wall"
            f" time at {staged / busy if busy else math.nan:4.1f} GiB/s; held {held:.0f} reqs, mean hold"
            f" {sd('hold_s') / held if held else math.nan:.2f} s (max so far {g(b, 'stage', 'max_hold_s'):.2f} s),"
            f" {sd('timeouts'):.0f} timeouts; admitted staged/staging/unstarted {adm[0]:.0f}/{adm[1]:.0f}/{adm[2]:.0f}"
            f" ({share:.0%} staged); {sd('gate_stages'):.0f} first staged at the gate, {sd('exits'):.0f} exits,"
            f" {sd('budget_blocked'):.0f} budget-blocked rounds")


def host_evictions_line(a, b):
    """Host-tier evictions split by session reference (docs/05: is the retention policy acting?)."""
    he = lambda c, k: g(b, "host_evictions", c, k) - g(a, "host_evictions", c, k)  # noqa: E731
    return (f"host evictions: KV {he('full', 'unref') / 1e6:.2f} M unreferenced / {he('full', 'ref') / 1e6:.2f} M"
            f" referenced tokens; GDN states {he('mamba', 'unref'):.0f} unreferenced / {he('mamba', 'ref'):.0f} referenced")


def run_report(run):
    meta = json.load(open(os.path.join(run, "meta.json")))
    rmeta = json.load(open(os.path.join(run, "meta_replay_replay.json")))
    w0, w1 = rmeta["args"]["warmup"], rmeta["args"]["duration"]
    rows = [r for r in csv.DictReader(open(os.path.join(run, "replay.csv"))) if not r["error"]]
    print(f"== {meta['config']}  {os.path.basename(run)}  (window [{w0:.0f}, {w1:.0f}) s, ramp {rmeta['args']['ramp']:.0f} s)")

    line = []
    for lo in range(0, int(w1), 150):
        b = [r for r in rows if lo <= f(r["t_send"]) < lo + 150]
        line.append(f"{np.median(ttft_s(b)):.2f}" if b else "-")
    print("   TTFT p50 (s) per 150 s of send time:", " ".join(line))

    td = drain_time(run)
    print(f"   backlog drained at t = {td:.0f} s" if td else "   backlog never drained")
    if td and td < w1:
        b = [r for r in rows if td <= f(r["t_send"]) < w1]
        res = [r for r in b if int(r["round"]) > 0 and f(r["gap_before_s"]) >= 5]
        host = [r for r in b if source(r) == "host"]
        print(f"   after drain: {len(b) / ((w1 - td) / 60):.0f} turns/min, TTFT p50 {pct(ttft_s(b), 50):.2f} s"
              f" p95 {pct(ttft_s(b), 95):.2f} s; resume (gap >= 5 s) n = {len(res)} p50 {pct(ttft_s(res), 50):.2f} s"
              f" p95 {pct(ttft_s(res), 95):.2f} s; host-loaded p50 {pct(ttft_s(host), 50):.2f} s (n = {len(host)})")

    win = [r for r in rows if w0 <= f(r["t_send"]) < w1]
    res = [r for r in win if r["gap_before_s"] != "" and r["ff"] == "0" and int(r["round"]) > 0]
    cells = []
    for lo, hi in zip(GAP_BINS, GAP_BINS[1:]):
        x = [r for r in res if lo <= f(r["gap_before_s"]) < hi]
        if x:
            k = [sum(source(r) == s for r in x) for s in ("gpu", "host", "miss")]
            cells.append(f"[{lo:g},{hi:g}): {k[0]}/{k[1]}/{k[2]}".replace("1e+09", "inf"))
    print("   window resumes by gap (dilated s) -> GPU/host/recompute:", "; ".join(cells))
    if td and td < w1:
        post = [r for r in res if f(r["t_send"]) >= td]
        cells = []
        for lo, hi in zip(GAP_BINS, GAP_BINS[1:]):
            x = [r for r in post if lo <= f(r["gap_before_s"]) < hi]
            if x:
                cells.append(f"[{lo:g},{hi:g}): {np.median(ttft_s(x)):.2f} s (n={len(x)})".replace("1e+09", "inf"))
        print("   after drain, resume TTFT p50 by gap (dilated s):", "; ".join(cells))
    comp = lambda rs: sum(f(r["prompt_tokens"]) - f(r["cached_tokens"]) for r in rs)  # noqa: E731
    long_miss = [r for r in res if f(r["gap_before_s"]) >= 150 and source(r) == "miss"]
    total = comp(win)
    if total:
        print(f"   window prefill {total / 1e6:.2f} M tokens; full recomputes after gaps >= 150 s:"
              f" {len(long_miss)} turns, {comp(long_miss) / total:.0%} of it")

    pts = stats_points(run, meta["replay_start_epoch"])
    if pts:
        stats_line(pts, 300, 900, "ramp part")
        stats_line(pts, w0, w1, "window")
        if td and td < w1:
            stats_line(pts, w0, min(td, w1), "backlog part")
            stats_line(pts, td, w1, "after drain")


def m2_report(d):
    rows = list(csv.DictReader(open(os.path.join(d, "resumes.csv"))))
    print(f"== M2 {os.path.basename(d)}: per config, service time and cold fraction (resume read < 5 GB/s)")
    for cfg in sorted({r["run_id"] for r in rows}):
        rs = [r for r in rows if r["run_id"] == cfg]
        svc = np.array([f(r["service_ms"]) for r in rs])
        nbytes = np.array([f(r["bytes"]) for r in rs])
        cold = float(np.mean(nbytes / (svc / 1e3) / 1e9 < 5))
        ci = 1.96 * math.sqrt(cold * (1 - cold) / len(rs))
        print(f"   {cfg:18s} n = {len(rs):3d}  mean {svc.mean():5.0f} ms  median {np.median(svc):5.0f} ms"
              f"  aggregate {nbytes.sum() / svc.sum() * 1e3 / 1e9:5.2f} GB/s  cold fraction {cold:.2f} +- {ci:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--m2", help="an M2 results directory with resumes.csv")
    p.add_argument("--plot", help="also write a PNG of TTFT p50 per 150 s of send time, one line per run")
    args = p.parse_args()
    if args.m2:
        m2_report(args.m2)
        return
    runs = args.runs or sorted(glob.glob("results/20261130_eval_*_N70"), key=lambda d: d.rsplit("_", 2)[-2])
    for run in runs:
        run_report(run)
    if args.plot:
        plot_timeline(runs, args.plot)


def plot_timeline(runs, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4))
    for run in runs:
        rmeta = json.load(open(os.path.join(run, "meta_replay_replay.json")))
        rows = [r for r in csv.DictReader(open(os.path.join(run, "replay.csv"))) if not r["error"]]
        xs, ys = [], []
        for lo in range(0, int(rmeta["args"]["duration"]), 150):
            b = ttft_s([r for r in rows if lo <= f(r["t_send"]) < lo + 150])
            if len(b):
                xs.append(lo + 75)
                ys.append(np.median(b))
        label = os.path.basename(run.rstrip("/")).split("_eval_")[-1]
        ax.plot(xs, ys, marker="o", ms=3, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("replay time (s), by send time")
    ax.set_ylabel("TTFT p50 per 150 s (s)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("wrote", path)


if __name__ == "__main__":
    main()
