"""B: per-layer load / compute overlap from SGLANG_HICACHE_LAYER_LOAD_TRACE logs.

Usage: python analysis/layer_trace.py results/<trace dir> [--log logs/trace.log]
Uses the last traced load in the log (earlier ones are warm-up). Writes
layer_trace.csv and prints a summary. All times are ms from the load start.
"""

import argparse
import csv
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--log", default="logs/trace.log")
    args = p.parse_args()
    lines = [
        l
        for l in open(os.path.join(args.dir, args.log))
        if "HICACHE_LAYER_LOAD_TRACE" in l
    ]
    rec = json.loads(lines[-1].split("HICACHE_LAYER_LOAD_TRACE ", 1)[1])
    load = rec["load_done_ms"]
    comp = {int(k): v for k, v in rec["compute"].items()}
    rows = []
    for i, done in enumerate(load):
        reach, passed = comp.get(i, (None, None))
        rows.append(
            dict(
                layer=i,
                type="attention" if i % 4 == 3 else "gdn",
                load_done_ms=done,
                compute_reach_ms=reach,
                compute_start_ms=passed,
                stall_ms=round(passed - reach, 3) if reach is not None else None,
            )
        )
    with open(os.path.join(args.dir, "layer_trace.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    attn = [r for r in rows if r["type"] == "attention"]
    # Below 0.1 ms is event-timing noise, not a wait on the load.
    stalled = [r for r in rows if r["stall_ms"] is not None and r["stall_ms"] > 0.1]
    stalls = [r["stall_ms"] for r in stalled]
    overlapped = sum(
        1
        for r in rows[1:]
        if r["compute_start_ms"] is not None and r["compute_start_ms"] < load[-1]
    )
    print(f"traced loads in log: {len(lines)} (using the last)")
    print(
        f"load total: {load[-1]:.1f} ms; compute reaches layer 0 at {rows[0]['compute_reach_ms']:.1f} ms"
    )
    print(
        f"layers whose compute starts before the whole load finishes: {overlapped} of {len(rows) - 1}"
    )
    print(
        f"compute stalls: {len(stalls)} layers, {sum(stalls):.1f} ms total "
        f"(layers {[r['layer'] for r in stalled]})"
    )
    gaps = [b["load_done_ms"] - a["load_done_ms"] for a, b in zip(attn, attn[1:])]
    print("attention-layer load-done spacing (ms):", [round(g, 1) for g in gaps])


if __name__ == "__main__":
    main()
