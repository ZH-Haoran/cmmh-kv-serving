"""Per-tool-type quantiles of the gap after a round, for the quantile warm predictor.

Uses only the 'fit' half of the sessions (trace_sessions.split_of), so the
'eval' half that replay samples from is not predicted from itself.

  python replay/build_tool_table.py data/tracelab/syfi_coding_trace.jsonl.gz \
      --out configs/tool_gap_p50.json
"""

import argparse
import json
import statistics
from collections import defaultdict

import trace_sessions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("trace")
    p.add_argument("--out", required=True)
    p.add_argument("--quantile", type=float, default=0.5)
    p.add_argument("--min-samples", type=int, default=20)
    args = p.parse_args()

    sessions = trace_sessions.load(args.trace)
    gaps = defaultdict(list)
    for s in sessions:
        if trace_sessions.split_of(s["sid"]) != "fit":
            continue
        for r in s["rounds"]:
            if r["gap_s"] is not None:
                gaps[r["tool"]].append(r["gap_s"])
    all_gaps = [g for v in gaps.values() for g in v]

    def q(v):
        return statistics.quantiles(v, n=1000, method="inclusive")[int(args.quantile * 1000) - 1]

    table = {t: round(q(v), 3) for t, v in gaps.items() if len(v) >= args.min_samples}
    table["_default"] = round(q(all_gaps), 3)
    out = dict(
        source=args.trace,
        sha256=trace_sessions.sha256_file(args.trace),
        split="fit",
        quantile=args.quantile,
        samples={t: len(v) for t, v in gaps.items() if t in table},
        p50_s=table,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"{len(table)} tool types, {len(all_gaps)} gaps -> {args.out}")


if __name__ == "__main__":
    main()
