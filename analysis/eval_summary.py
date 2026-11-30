"""Phase-3 evaluation summary: one row per run, resume-TTFT CDF.

  python analysis/eval_summary.py results/20261129_eval_*_N96 --out results/eval_summary_L1

Window: rows sent in [warmup, warmup + measure) of each replay. A resume turn is a round > 0 whose preceding gap was
at least --resume-gap seconds (config-independent; the long gaps are where KV leaves the GPU). Host-hit rounds
(cached_host > 0) are reported separately. CMMH_STATS counters are cumulative: the window value is the last line
minus the last line logged before the window started.
"""

import argparse
import csv
import datetime as dt
import json
import math
import os
import re

import numpy as np

KV_BYTES_PER_TOKEN = 32768  # Qwen3.5-9B: 8 attention layers x 2 x 4 kv heads x 256 x bf16


def pct(a, q):
    return float(np.percentile(a, q)) if len(a) else math.nan


def load_rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


def flatten(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flatten(v, prefix + k + "."))
        elif isinstance(v, (int, float)):
            out[prefix + k] = v
    return out


def stats_window(run_dir, t_lo, t_hi):
    """Counter deltas between epoch t_lo and t_hi from stats.jsonl (log lines carry local wall time)."""
    path = os.path.join(run_dir, "stats.jsonl")
    if not os.path.exists(path):
        return {}
    pts = []
    for line in open(path):
        r = json.loads(line)
        m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", r["log_prefix"])
        if m:
            pts.append((dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp(), flatten(r["stats"])))
    if not pts:
        return {}
    before = [s for t, s in pts if t <= t_lo]
    inside = [s for t, s in pts if t <= t_hi]
    a = before[-1] if before else {}
    b = inside[-1] if inside else pts[-1][1]
    out = {k: b[k] - a.get(k, 0) for k in b if not k.endswith("peak_slots_used")}
    for k in b:
        if k.endswith("peak_slots_used"):
            out[k] = b[k]
    return out


def replay_start_epoch(run_dir, meta):
    if "replay_start_epoch" in meta:
        return meta["replay_start_epoch"]
    # Older runs: first /generate in the server log.
    for line in open(os.path.join(run_dir, "server.log"), errors="replace"):
        if "Prefill batch" in line:
            m = re.match(r"\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", line)
            if m:
                return dt.datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").timestamp()
    return math.nan


def summarize(run_dir, resume_gap):
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    rmeta = json.load(open(os.path.join(run_dir, "meta_replay_replay.json")))
    warm, dur = rmeta["args"]["warmup"], rmeta["args"]["duration"]
    rows = [r for r in load_rows(os.path.join(run_dir, "replay.csv")) if fnum(r["t_send"]) >= warm and fnum(r["t_send"]) < dur]
    ok = [r for r in rows if not r["error"]]
    done = [r for r in ok if fnum(r["t_done"]) <= dur]
    resume = [r for r in ok if int(r["round"]) > 0 and fnum(r["gap_before_s"]) >= resume_gap]
    host = [r for r in ok if fnum(r["cached_host"]) > 0]
    ttft = lambda rs: np.array([fnum(r["ttft_ms"]) for r in rs if not math.isnan(fnum(r["ttft_ms"]))])
    tr, ta, th = ttft(resume), ttft(ok), ttft(host)
    reused = sum(fnum(r["reused_tokens"]) for r in resume)
    cached_dev = sum(fnum(r["cached_device"]) or 0 for r in resume if r["cached_device"] != "")
    cached_host = sum(fnum(r["cached_host"]) or 0 for r in resume if r["cached_host"] != "")
    paused = [r for r in load_rows(os.path.join(run_dir, "paused_replay.csv")) if warm <= fnum(r["t"]) < dur]
    t0 = replay_start_epoch(run_dir, meta)
    st = stats_window(run_dir, t0 + warm, t0 + dur)
    minutes = (dur - warm) / 60
    row = dict(
        run=os.path.basename(run_dir), config=meta["config"], slots=meta["slots"],
        turns=len(ok), errors=len(rows) - len(ok), turns_per_min=round(len(done) / minutes, 1),
        resume_turns=len(resume),
        resume_ttft_p50_ms=round(pct(tr, 50), 1), resume_ttft_p95_ms=round(pct(tr, 95), 1),
        resume_ttft_mean_ms=round(float(tr.mean()), 1) if len(tr) else math.nan,
        all_ttft_p50_ms=round(pct(ta, 50), 1), all_ttft_p95_ms=round(pct(ta, 95), 1),
        host_hit_turns=len(host), host_ttft_p50_ms=round(pct(th, 50), 1), host_ttft_p95_ms=round(pct(th, 95), 1),
        resume_reuse_gpu=round(cached_dev / reused, 3) if reused else math.nan,
        resume_reuse_host=round(cached_host / reused, 3) if reused else math.nan,
        paused_kv_gib=round(np.mean([fnum(r["paused_tokens"]) for r in paused]) * KV_BYTES_PER_TOKEN / 2**30, 1)
        if paused else math.nan,
        paused5_kv_gib=round(np.mean([fnum(r["paused5_tokens"]) for r in paused]) * KV_BYTES_PER_TOKEN / 2**30, 1)
        if paused else math.nan,
        live_kv_gib=round(np.mean([fnum(r["paused_tokens"]) + fnum(r["active_tokens"]) for r in paused])
                          * KV_BYTES_PER_TOKEN / 2**30, 1) if paused else math.nan,
        gaps_capped=round(rmeta["gaps_capped"] / max(1, rmeta["gaps"]), 3),
        server_start_s=meta.get("server_start_s"),
    )
    gib = lambda k: round(st.get(k, 0) / 2**30, 2) if k in st else ""
    row.update(
        load_touched_gib=gib("load_bytes_touched"), touch_busy_s=round(st["touch_busy_s"], 1) if "touch_busy_s" in st else "",
        wb_load_buffer_gib=gib("write_buffer.load_from_buffer_bytes"),
        wb_load_cmmh_gib=gib("write_buffer.load_from_cmmh_bytes"),
        wb_staged_gib=gib("write_buffer.staged_bytes"), wb_flushed_gib=gib("write_buffer.flushed_bytes"),
        wb_forced_gib=gib("write_buffer.forced_flush_bytes"), wb_bypass_gib=gib("write_buffer.bypass_bytes"),
        warm_gib=gib("warm.warm_bytes"), warm_expired_gib=gib("warm.expired_bytes"),
        warm_on_time=st.get("warm.warm_done_before_resume", ""), warm_late=st.get("warm.resumed_while_warming", ""),
        warm_unwarmed=st.get("warm.resumed_unwarmed", ""), warm_urgent=st.get("warm.warms_urgent", ""),
    )
    return row, tr


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True, help="output prefix (writes .csv, .md, _cdf.png)")
    p.add_argument("--resume-gap", type=float, default=5.0)
    args = p.parse_args()
    rows, cdfs = [], {}
    for d in args.runs:
        if not os.path.exists(os.path.join(d, "meta_replay_replay.json")):
            print("skip (incomplete)", d)
            continue
        r, tr = summarize(d, args.resume_gap)
        rows.append(r)
        cdfs[r["config"] + ("" if r["config"] not in cdfs else "'")] = tr
    rows.sort(key=lambda r: r["config"])
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    keys = list(rows[0].keys())
    with open(args.out + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    main_cols = ["config", "turns_per_min", "resume_turns", "resume_ttft_p50_ms", "resume_ttft_p95_ms",
                 "host_ttft_p50_ms", "resume_reuse_gpu", "resume_reuse_host", "paused_kv_gib", "live_kv_gib", "errors"]
    with open(args.out + ".md", "w") as f:
        f.write("| " + " | ".join(main_cols) + " |\n|" + "---|" * len(main_cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in main_cols) + " |\n")
    print(open(args.out + ".md").read())
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for name, tr in sorted(cdfs.items()):
        if len(tr):
            x = np.sort(tr) / 1e3
            ax.plot(x, np.arange(1, len(x) + 1) / len(x), label=f"{name} (n={len(x)})")
    ax.set_xscale("log")
    ax.set_xlabel(f"resume-turn TTFT (s), gap >= {args.resume_gap:g} s")
    ax.set_ylabel("CDF")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out + "_cdf.png", dpi=150)


if __name__ == "__main__":
    main()
