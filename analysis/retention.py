"""Retention check summary: fraction of a warmed X GiB still in the CMM-H device cache.

Usage: python analysis/retention.py results/<retention dir>
Reads results.csv and meta.json; writes summary.md (one row per X, one column per traffic point).
"""

import argparse
import json
import os

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    args = p.parse_args()
    df = pd.read_csv(os.path.join(args.dir, "results.csv"))
    meta = json.load(open(os.path.join(args.dir, "meta.json")))
    unit = {"read": "GiB", "write": "GiB", "idle": "s"}
    df["col"] = df.apply(lambda r: f"{r['kind']} {r['y']} {unit[r['kind']]}", axis=1)
    cols = list(dict.fromkeys(df["col"]))
    lines = ["Fraction of sampled 4 KiB blocks of the warmed range that hit the device cache", ""]
    lines.append("| X GiB | " + " | ".join(cols) + " | warm GB/s |")
    lines.append("|---" * (len(cols) + 2) + "|")
    for x, g in df.groupby("x_gib"):
        by = g.set_index("col")
        cells = [f"{by.loc[c, 'retained']:.3f}" if c in by.index else "" for c in cols]
        lines.append(f"| {x} | " + " | ".join(cells) + f" | {g['warm_gbps'].median():.2f} |")
    lines.append("")
    lines.append("Total bytes read after the warm (X + read Y) at which retention drops below 0.5:")
    for x, g in df[df["kind"] == "read"].groupby("x_gib"):
        lost = g[g["retained"] < 0.5]["y"]
        kept = g[g["retained"] >= 0.5]["y"]
        lines.append(
            f"- X = {x}: kept through Y = {kept.max() if len(kept) else '-'} GiB "
            f"(X + Y = {x + kept.max() if len(kept) else '-'}), lost by Y = {lost.min() if len(lost) else '-'} GiB"
        )
    cal = [e for e in meta["events"] if e.get("step") == "calibrate"]
    lines.append("")
    for i, c in enumerate(cal):
        lines.append(
            f"calibration {i}: hit p50 {c['hit_p50_us']:.2f} us, miss p50 {c['miss_p50_us']:.1f} us, "
            f"threshold {c['threshold_us']:.2f} us, cold-region miss fraction {c['miss_frac_of_cold']:.3f}, "
            f"warm-region hit fraction {c['hit_frac_of_warm']:.4f}"
        )
    text = "\n".join(lines) + "\n"
    open(os.path.join(args.dir, "summary.md"), "w").write(text)
    print(text)


if __name__ == "__main__":
    main()
