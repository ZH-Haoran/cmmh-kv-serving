"""B (M3 without CMM-H) analysis: TTFT by condition, DDR load overhead, H2D GB/s.

Usage: python analysis/m3_noncmmh.py results/<b dir>
Reads hicache.csv (gpu, ddr) and recompute.csv; writes summary.csv and prints
markdown tables.
"""

import argparse
import os

import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    args = p.parse_args()
    frames = [
        pd.read_csv(os.path.join(args.dir, f))
        for f in ("hicache.csv", "recompute.csv")
        if os.path.exists(os.path.join(args.dir, f))
    ]
    df = pd.concat(frames, ignore_index=True)

    # Correctness: hits as expected, outputs identical across conditions.
    checks = []
    for (n, m, rep), g in df.groupby(["n", "m", "repeat"]):
        by = g.set_index("condition")
        outs = set(by["output_ids"])
        checks.append(
            dict(
                n=n,
                m=m,
                repeat=rep,
                outputs_identical=len(outs) == 1,
                gpu_hit=(
                    by.loc["gpu", "cached_tokens"] == n if "gpu" in by.index else None
                ),
                ddr_host_hit=(
                    by.loc["ddr", "cached_host"] == n if "ddr" in by.index else None
                ),
                recompute_miss=(
                    by.loc["recompute", "cached_tokens"] == 0
                    if "recompute" in by.index
                    else None
                ),
            )
        )
    checks = pd.DataFrame(checks)
    print("all outputs identical:", bool(checks.outputs_identical.all()))
    for col in ("gpu_hit", "ddr_host_hit", "recompute_miss"):
        print(f"{col}: {bool(checks[col].dropna().all())}")

    g = df.groupby(["n", "m", "condition"])
    s = g.ttft_ms.agg(["median", "min", "max"]).unstack("condition")
    load = df[df.condition == "ddr"].groupby(["n", "m"])
    summary = pd.DataFrame(
        {
            "gpu_ms": s[("median", "gpu")],
            "ddr_ms": s[("median", "ddr")],
            "recompute_ms": s[("median", "recompute")],
            "load_ms": load.load_ms.median(),
            "load_bytes": load.load_bytes.median(),
        }
    )
    summary["ddr_overhead_ms"] = summary.ddr_ms - summary.gpu_ms
    summary["eff_gbps"] = summary.load_bytes / summary.ddr_overhead_ms / 1e6
    summary["load_gbps"] = summary.load_bytes / summary.load_ms / 1e6
    summary["recompute_over_ddr"] = summary.recompute_ms / summary.ddr_ms
    summary.round(3).to_csv(os.path.join(args.dir, "summary.csv"))

    print(
        "\n| n | m | GPU ms | DDR ms | recompute ms | DDR - GPU ms | load ms (metric) "
        "| GB loaded | eff. GB/s (bytes / (DDR - GPU)) | load GB/s (bytes / load ms) |"
    )
    print("|---|---|---|---|---|---|---|---|---|---|")
    for (n, m), x in summary.iterrows():

        def rng(cond):
            return (
                f"{s.loc[(n, m), ('median', cond)]:.0f} "
                f"[{s.loc[(n, m), ('min', cond)]:.0f}-{s.loc[(n, m), ('max', cond)]:.0f}]"
            )

        print(
            f"| {n} | {m} | {rng('gpu')} | {rng('ddr')} | {rng('recompute')} | "
            f"{x.ddr_overhead_ms:.0f} | {x.load_ms:.0f} | {x.load_bytes / 1e9:.2f} | "
            f"{x.eff_gbps:.1f} | {x.load_gbps:.1f} |"
        )


if __name__ == "__main__":
    main()
