"""Per-tool-type quantiles of the gap after a round, for the quantile warm predictor.

Uses only the 'fit' half of the sessions (trace_sessions.split_of), so the
'eval' half that replay samples from is not predicted from itself.

  python replay/build_tool_table.py data/tracelab/syfi_coding_trace.jsonl.gz \
      --out configs/tool_gap_q.json --max-gap 300

``q_s`` maps a tool to its gap quantiles (default p50, p75, p90, p99): the warm predictor's successive guesses
for an overdue session. ``p50_s`` keeps the single-quantile form of older tables. --max-gap caps gaps as the
replay does, so the table describes the distribution the replay produces.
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
    p.add_argument("--quantiles", default="0.5,0.75,0.9,0.99")
    p.add_argument("--max-gap", type=float, default=None, help="cap each gap (s), as agent_replay --max-gap")
    p.add_argument("--min-samples", type=int, default=20)
    args = p.parse_args()

    sessions = trace_sessions.load(args.trace)
    gaps = defaultdict(list)
    for s in sessions:
        if trace_sessions.split_of(s["sid"]) != "fit":
            continue
        for r in s["rounds"]:
            if r["gap_s"] is not None:
                g = r["gap_s"] if args.max_gap is None else min(r["gap_s"], args.max_gap)
                gaps[r["tool"]].append(g)
    all_gaps = [g for v in gaps.values() for g in v]

    qs = [float(x) for x in args.quantiles.split(",")]

    def q(v):
        cuts = statistics.quantiles(v, n=1000, method="inclusive")
        return [round(cuts[int(round(x * 1000)) - 1], 3) for x in qs]

    table = {t: q(v) for t, v in gaps.items() if len(v) >= args.min_samples}
    table["_default"] = q(all_gaps)
    p50 = {t: v[qs.index(0.5)] for t, v in table.items()} if 0.5 in qs else {t: v[0] for t, v in table.items()}
    out = dict(
        source=args.trace,
        sha256=trace_sessions.sha256_file(args.trace),
        split="fit",
        quantiles=qs,
        max_gap_s=args.max_gap,
        samples={t: len(v) for t, v in gaps.items() if t in table},
        q_s=table,
        p50_s=p50,
    )
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    print(f"{len(table)} tool types, {len(all_gaps)} gaps -> {args.out}")


if __name__ == "__main__":
    main()
