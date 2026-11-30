"""Two-point M3 on CMM-H (phase-2 bring-up): TTFT warm vs cold, touch-ahead on/off.

Usage: python analysis/m3_cmmh.py results/<m3cmmh dir> [--ref results/<m3-noncmmh-wt dir>]
Reads touch32.csv / notouch.csv (and the reference run's hicache.csv / recompute.csv for DDR and
recompute at the same prompts), checks that every condition produced the same outputs as the GPU
condition, writes summary.csv and summary.md.
"""

import argparse
import os

import pandas as pd

KV_BYTES_PER_TOKEN = 32 * 1024


def cell(s):
    return f"{s.median():.0f} [{s.min():.0f}-{s.max():.0f}]"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--ref", default=None)
    args = p.parse_args()

    frames = []
    for tag in ("touch32", "notouch"):
        f = os.path.join(args.dir, f"{tag}.csv")
        if os.path.exists(f):
            d = pd.read_csv(f)
            d["cond"] = d["condition"].map({"gpu": "gpu", "ddr": "warm", "cold": "cold"}) + (
                "" if tag == "touch32" else "_notouch"
            )
            d.loc[d["condition"] == "gpu", "cond"] = "gpu"
            frames.append(d)
    if args.ref:
        for f, name in (("hicache.csv", None), ("recompute.csv", None)):
            path = os.path.join(args.ref, f)
            if os.path.exists(path):
                d = pd.read_csv(path)
                d = d[d["condition"].isin(["ddr", "recompute"])].copy()
                d["cond"] = d["condition"].map({"ddr": "ddr_ref", "recompute": "recompute_ref"})
                frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    ns = sorted(pd.concat([f["n"] for f in frames[:2]]).unique())
    df = df[df["n"].isin(ns) & df["m"].isin(sorted(frames[0]["m"].unique()))]

    lines = []
    gpu_out = df[df["cond"] == "gpu"].set_index(["n", "m", "repeat"])["output_ids"]
    mismatch = []
    for _, r in df[df["cond"] != "gpu"].iterrows():
        key = (r["n"], r["m"], r["repeat"])
        if key in gpu_out.index and r["output_ids"] != gpu_out[key]:
            mismatch.append((r["cond"],) + key)
    lines.append(f"outputs identical to the GPU condition: {not mismatch} {mismatch if mismatch else ''}")
    hits = df[df["cond"].str.startswith(("warm", "cold"))]
    lines.append(f"all CMM-H turns fully host hits: {bool((hits['cached_host'] == hits['n']).all())}")
    lines.append("")

    order = ["gpu", "ddr_ref", "warm", "warm_notouch", "cold", "cold_notouch", "recompute_ref"]
    cols = [c for c in order if c in set(df["cond"])]
    lines.append("TTFT ms, median [min-max] over repeats (server-side, streamed first token)")
    lines.append("")
    lines.append("| n | m | " + " | ".join(cols) + " | KV GiB | cold load GB/s (touch / no touch) |")
    lines.append("|---" * (len(cols) + 4) + "|")
    rows = []
    for (n, m), g in df.groupby(["n", "m"]):
        out = [str(n), str(m)]
        for c in cols:
            s = g[g["cond"] == c]["ttft_ms"]
            out.append(cell(s) if len(s) else "")
        kv = n * KV_BYTES_PER_TOKEN
        out.append(f"{kv / 2**30:.2f}")
        bw = []
        for c in ("cold", "cold_notouch"):
            s = g[g["cond"] == c]
            # KV bytes over the load metric (the Mamba state rides from DDR in the same load).
            bw.append(f"{(kv / (s['load_ms'] / 1e3)).median() / 1e9:.2f}" if len(s) else "-")
        out.append(" / ".join(bw))
        lines.append("| " + " | ".join(out) + " |")
        for c in cols:
            s = g[g["cond"] == c]
            rows.append(dict(n=n, m=m, cond=c, ttft_ms_median=s["ttft_ms"].median(),
                             ttft_ms_min=s["ttft_ms"].min(), ttft_ms_max=s["ttft_ms"].max(),
                             load_ms_median=s["load_ms"].median(), repeats=len(s)))
    pd.DataFrame(rows).to_csv(os.path.join(args.dir, "summary.csv"), index=False)
    text = "\n".join(lines) + "\n"
    with open(os.path.join(args.dir, "summary.md"), "w") as f:
        f.write(text)
    print(text)


if __name__ == "__main__":
    main()
