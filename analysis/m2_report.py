#!/usr/bin/env python3
"""Summarize an M2 v2 result directory.

    python3 analysis/m2_report.py results/<dir>
Writes <dir>/summary_calibration.md, <dir>/summary_matrix.md, <dir>/summary.csv and <dir>/m2_p99_vs_write.png.
Single run per point: differences < 10% are flagged as within noise.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ORDER = ["a", "b", "c1", "c2", "d0.25", "d0.5", "b_notouch"]
COMPARE = [("b", "a"), ("c1", "b"), ("c2", "b"), ("d0.25", "b"), ("d0.5", "b"), ("b_notouch", "b")]


def q(x, p):
    return x.quantile(p) if len(x) else float("nan")


def per_run(d):
    res = pd.read_csv(d / "resumes.csv")
    runs = pd.read_csv(d / "runs.csv")
    res["total_ms"] = res.queue_ms + res.service_ms
    g = res.groupby("run_id")
    s = pd.DataFrame({
        "svc_p50": g.service_ms.median(), "svc_p99": g.service_ms.apply(lambda x: q(x, .99)),
        "tot_p50": g.total_ms.median(), "tot_p99": g.total_ms.apply(lambda x: q(x, .99)),
        "queue_p50": g.queue_ms.median(), "queue_mean": g.queue_ms.mean(),
        "wgbs_in_svc": g.write_GBps_during_service.mean(),
    }).reset_index()
    return runs.merge(s, on="run_id", how="left")


def main(d):
    d = Path(d)
    r = per_run(d)
    r.to_csv(d / "summary.csv", index=False)
    out = []

    cal = r[r.L.astype(str) == "cal"].sort_values(["speed", "N"])
    if len(cal):
        out += ["## Calibration (config a)", "",
                "| N | speed | offered GB/s | read GB/s | queue p50 ms | service p50 / p99 s | live KV GiB | footprint GiB | warm-up s |",
                "|---|---|---|---|---|---|---|---|---|"]
        for _, x in cal.iterrows():
            out.append(f"| {x.N} | {x.speed:g} | {x.offered_read_gbs:.2f} | {x.read_gbs:.2f} | {x.queue_p50:.0f} | "
                       f"{x.svc_p50/1e3:.2f} / {x.svc_p99/1e3:.2f} | {x.live_kv_mean_gib:.0f} | {x.footprint_gib:.0f} | "
                       f"{x.warmup_s:.0f}{' (capped)' if x.warmup_capped else ''} |")
        out.append("")
        (d / "summary_calibration.md").write_text("\n".join(out) + "\n")

    m = r[r.L.astype(str) != "cal"].copy()
    lines = []
    for L in sorted(m.L.astype(str).unique()):
        x = m[m.L.astype(str) == L].set_index("config")
        cfgs = [c for c in ORDER if c in x.index]
        lines += [f"## L = {L} (N = {int(x.N.iloc[0])})", "",
                  "| config | service p50 ms | service p99 ms | queue+service p50 ms | queue+service p99 ms | read GB/s | write GB/s | forced GiB | unflushed-read GiB | DDR peak GiB |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for c in cfgs:
            y = x.loc[c]
            lines.append(f"| {c} | {y.svc_p50:.0f} | {y.svc_p99:.0f} | {y.tot_p50:.0f} | {y.tot_p99:.0f} | {y.read_gbs:.2f} | "
                         f"{y.write_gbs:.3f} | {y.forced_flush_gib:.1f} | {y.unflushed_read_gib:.1f} | {y.ddr_peak_gib:.1f} |")
        lines.append("")
        flags = []
        for a, b in COMPARE:
            if a in x.index and b in x.index:
                for col, name in [("svc_p50", "service p50"), ("svc_p99", "service p99"), ("tot_p99", "queue+service p99")]:
                    va, vb = x.loc[a, col], x.loc[b, col]
                    rel = (va - vb) / vb if vb else float("nan")
                    tag = " **< 10%: within noise**" if abs(rel) < 0.10 else ""
                    flags.append(f"- {a} vs {b}, {name}: {rel:+.0%}{tag}")
        lines += flags + [""]
    if lines:
        (d / "summary_matrix.md").write_text("\n".join(lines) + "\n")

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for c in [c for c in ORDER if c in set(m.config)]:
            y = m[m.config == c].sort_values("write_gbs")
            ax.plot(y.write_gbs, y.svc_p99 / 1e3, "o-", label=c)
            for _, z in y.iterrows():
                ax.annotate(f"L{z.L}", (z.write_gbs, z.svc_p99 / 1e3), fontsize=6, xytext=(3, 3), textcoords="offset points")
        ax.set_xlabel("device write GB/s (KV + state + flush)"); ax.set_ylabel("resume service p99 (s)")
        ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(d / "m2_p99_vs_write.png", dpi=150)
    print("\n".join(out + lines))


if __name__ == "__main__":
    main(sys.argv[1])
