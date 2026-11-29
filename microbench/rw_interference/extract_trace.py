#!/usr/bin/env python3
"""Extract M2 inputs from the TraceLab SyFI trace.

Writes next to the trace:
  sessions.txt        one block per session: "S <n_rounds>" then per round "<tool_s> <output_tokens> <new_tokens>"
                      tool_s = max(result_at) - min(emitted_at) over the round's tools, 0 if the round has none;
                      new_tokens = newly_append_tokens (new input of the round). Rounds sorted by round_index.
  prefix_tokens.txt   prefix_tokens of every round with a non-zero prefix (session context length samples)
"""
import gzip
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path


def ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def main(path):
    path = Path(path)
    sess, prefix = defaultdict(list), []
    for line in gzip.open(path, "rt"):
        r = json.loads(line)
        if r.get("prefix_tokens"):
            prefix.append(r["prefix_tokens"])
        t = [x for x in (r.get("tools") or []) if x.get("emitted_at") and x.get("result_at")]
        tool = max(0.0, max(ts(x["result_at"]) for x in t) - min(ts(x["emitted_at"]) for x in t)) if t else 0.0
        sess[r["session_id"]].append((r["round_index"], tool, r.get("output_tokens") or 0,
                                      r.get("newly_append_tokens") or 0))
    with open(path.parent / "sessions.txt", "w") as f:
        for rs in sess.values():
            rs.sort()
            f.write(f"S {len(rs)}\n")
            f.writelines(f"{tool:.3f} {out} {new}\n" for _, tool, out, new in rs)
    (path.parent / "prefix_tokens.txt").write_text("".join(f"{p}\n" for p in prefix))
    print(f"{len(sess)} sessions, {sum(map(len, sess.values()))} rounds, {len(prefix)} prefixes -> {path.parent}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/tracelab/syfi_coding_trace.jsonl.gz")
