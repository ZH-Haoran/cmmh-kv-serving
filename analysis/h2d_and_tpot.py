"""C and D summaries: per-layer H2D copy GB/s and decode TPOT tables.

Usage:
  python analysis/h2d_and_tpot.py h2d results/<c dir>
  python analysis/h2d_and_tpot.py tpot results/<d dir>
"""

import json
import os
import sys

import pandas as pd


def h2d(d):
    df = pd.read_csv(os.path.join(d, "h2d_layer_copy.csv"))
    assert df.correct.all(), "a copy produced wrong data"
    df["label"] = df.method + df.param.fillna("").map(lambda p: f" ({p})" if p else "")
    for n, g in df.groupby("n"):
        base = g[g.method == "contiguous"].gbps.iloc[0]
        print(
            f"\n#### n = {n} tokens ({g.bytes.iloc[0] / 2**20:.0f} MiB per layer, K+V)\n"
        )
        print("| layout | method | ms median [min-max] | GB/s | vs contiguous |")
        print("|---|---|---|---|---|")
        for _, x in g.iterrows():
            print(
                f"| {x.layout} | {x.label} | {x.median_ms:.2f} [{x.min_ms:.2f}-{x.max_ms:.2f}] "
                f"| {x.gbps:.1f} | {x.gbps / base:.2f} |"
            )


def tpot(d):
    df = pd.read_csv(os.path.join(d, "decode_tpot.csv"))
    meta = json.load(open(os.path.join(d, "meta.json")))
    g = df.groupby(["context", "batch"]).tpot_ms.agg(["median", "min", "max"])
    batches = sorted(df.batch.unique())
    skipped = {(s["batch"], s["context"]) for s in meta["skipped"]}
    print(f"\nKV capacity {meta['max_total_num_tokens']} tokens\n")
    print("| context \\ batch | " + " | ".join(str(b) for b in batches) + " |")
    print("|---" * (len(batches) + 1) + "|")
    for ctx in sorted(
        set(df.context.unique()) | {s["context"] for s in meta["skipped"]}
    ):
        cells = []
        for b in batches:
            if (b, ctx) in skipped:
                cells.append("does not fit")
            elif (ctx, b) in g.index:
                x = g.loc[(ctx, b)]
                cells.append(f"{x['median']:.1f} [{x['min']:.1f}-{x['max']:.1f}]")
            else:
                cells.append("-")
        print(f"| {ctx} | " + " | ".join(cells) + " |")
    print(
        "\nchecks: min_cached_tokens/context =",
        (df.min_cached_tokens / df.context).min(),
    )
    print(
        "min completion tokens:",
        df.min_completion_tokens.min(),
        "; ITL samples min:",
        df.itl_samples.min(),
    )


if __name__ == "__main__":
    {"h2d": h2d, "tpot": tpot}[sys.argv[1]](sys.argv[2])
