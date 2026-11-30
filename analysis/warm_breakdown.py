"""Why paused sessions got no warm: replay the warm scheduler's rules per pause from the client CSV.

  python analysis/warm_breakdown.py results/eval_calib/c3_B6_N80_ts6_kv300 --time-scale 6
  python analysis/warm_breakdown.py results/<B7 run> --time-scale 10 --predictor oracle

For runs on the warm fix (sglang d5abdd6d6f: warm on GPU eviction, quantile re-prediction) the per-pause classes
below describe the old decision rule only; use the printed server counters (warms_scheduled, warm_topups,
resumed_unwarmed, warm coverage) to check that warms happen.

The server logs only aggregate counters, so each pause is classified from what the client saw, using the rules of
mem_cache/cmmh/session_warm.py: the pause sets t_resume = t_pause + p50(tool) * k; the warm is due at
t_resume - lead (lead = bytes / 2 GB/s + 2 s; bytes ~ 0 at pause because the KV has just been computed on the GPU);
if the pages are still on the GPU then, the session goes WARM with 0 bytes and only top-ups (every 0.5 s) can warm
pages evicted later; a WARM session expires at t_resume + expire and is then never scheduled again.

Classes (first match):
  no_resume      : the session did not resume before the run ended (or the trace session ended)
  before_due     : the resume arrived before the warm was due (gap < pred - lead)
  expired        : due, but the resume came after t_resume + expire
  on_gpu_resume  : due while the KV was on the GPU, and the KV was still on the GPU at resume (no warm needed)
  on_gpu_evicted : due while the KV was on the GPU (0-byte warm), evicted later, resumed from host (top-up path)
The counters (warms_scheduled, budget_blocked, ...) are printed for comparison.
"""

import argparse
import collections
import csv
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "replay"))
import trace_sessions  # noqa: E402

LEAD_EXTRA_S = 2.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run")
    p.add_argument("--time-scale", type=float, required=True)
    p.add_argument("--expire", type=float, default=30.0, help="unscaled --cmmh-warm-expire (s)")
    p.add_argument("--table", default="configs/tool_gap_p50.json")
    p.add_argument("--predictor", default="quantile", choices=["quantile", "oracle"])
    p.add_argument("--trace", default="data/tracelab/syfi_coding_trace.jsonl.gz")
    args = p.parse_args()
    table = json.load(open(args.table))["p50_s"]
    rows = list(csv.DictReader(open(os.path.join(args.run, "replay.csv"))))
    n_rounds = {x["sid"]: len(x["rounds"]) for x in trace_sessions.load(args.trace)}
    expire = args.expire * args.time_scale
    by_sess = collections.defaultdict(list)
    for r in rows:
        if r["t_done"]:
            by_sess[r["session"]].append(r)
    cls = collections.Counter()
    src = collections.defaultdict(collections.Counter)
    by_tool = collections.defaultdict(collections.Counter)
    for sess in by_sess.values():
        sess.sort(key=lambda r: int(r["round"]))
        for cur, nxt in zip(sess, sess[1:] + [None]):
            if nxt is None:
                # A pause hint follows every round but the trace session's last one.
                if int(cur["round"]) < n_rounds[cur["trace_sid"]] - 1:
                    cls["no_resume"] += 1
                continue
            tool = nxt["tool_before"]
            gap = float(nxt["gap_before_s"])
            pred = gap if args.predictor == "oracle" else table.get(tool, table["_default"]) * args.time_scale
            due = pred - LEAD_EXTRA_S
            reuse = int(nxt["reused_tokens"])
            on_gpu = nxt["cached_device"] != "" and int(nxt["cached_device"]) >= reuse - 64
            if gap < due:
                c = "before_due"
            elif gap > pred + expire:
                c = "expired"
            elif on_gpu:
                c = "on_gpu_resume"
            else:
                c = "on_gpu_evicted"
            cls[c] += 1
            src[c]["gpu" if on_gpu else "host"] += 1
            by_tool[c][tool] += 1
    total = sum(cls.values())
    print(f"pauses reconstructed: {total}")
    for k in ["before_due", "expired", "on_gpu_resume", "on_gpu_evicted", "no_resume"]:
        top = ", ".join(f"{t} {n}" for t, n in by_tool[k].most_common(3))
        where = f"resumed from GPU {src[k]['gpu']}, from host {src[k]['host']}" if k != "no_resume" else ""
        print(f"  {k:15s} {cls[k]:4d}  ({cls[k] / total:.0%})  {where:38s} top tools: {top}")
    log = os.path.join(args.run, "server.log")
    last = None
    for line in open(log, errors="replace"):
        m = re.search(r"CMMH_STATS (\{.*\})", line)
        if m:
            last = json.loads(m.group(1))
    if last and "warm" in last:
        w = last["warm"]
        print("server counters:", json.dumps({k: v for k, v in w.items() if k != "states"}))
        print("server states at end:", w.get("states"))
        resumes = w.get("warm_done_before_resume", 0)
        arrivals_unwarmed = w.get("resumed_unwarmed", 0)
        wb = last.get("write_buffer", {})
        from_cmmh = wb.get("load_from_cmmh_bytes", last.get("load_bytes_touched", 0))
        print(f"warm coverage: warmed {w.get('warm_bytes', 0) / 2**30:.1f} GiB vs {from_cmmh / 2**30:.1f} GiB loaded "
              f"from CMM-H; scheduled {w.get('warms_scheduled', 0)} + top-ups {w.get('warm_topups', 0)} + urgent "
              f"{w.get('warms_urgent', 0)}; finished before resume {resumes}; resumed unwarmed {arrivals_unwarmed} "
              f"of {w.get('pauses', 0)} pauses")


if __name__ == "__main__":
    main()
