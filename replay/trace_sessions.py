"""TraceLab SyFI coding trace -> per-session rounds for replay.

A round is one model call: ``prefix`` tokens reused from the previous call,
``new`` tokens appended, ``output`` tokens generated, then a gap until the next
call. For a round that ended with tool calls the gap is the tool span
(max result_at - min emitted_at, as in M2); otherwise it is the time from the
round's last event to the next round's first event (user think time).
``tool`` is the slowest tool of the round, or "_user" when it had none.

The parsed trace is cached next to the input as sessions.json.gz.
"""

import ast
import gzip
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime

USER_TOOL = "_user"


def _ts(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _events(r):
    ev = r.get("timing_events")
    if isinstance(ev, str):
        try:
            ev = ast.literal_eval(ev)
        except (ValueError, SyntaxError):
            ev = None
    return [e for e in ev or [] if e.get("timestamp")]


def _round(r):
    tools = [t for t in (r.get("tools") or []) if t.get("emitted_at") and t.get("result_at")]
    ev = _events(r)
    out = dict(
        idx=r["round_index"],
        prefix=r.get("prefix_tokens") or 0,
        new=r.get("newly_append_tokens") or 0,
        input=r.get("input_tokens_total") or 0,
        output=r.get("output_tokens") or 0,
        first_ts=min((_ts(e["timestamp"]) for e in ev), default=None),
        last_ts=max((_ts(e["timestamp"]) for e in ev), default=None),
    )
    if tools:
        span = max(_ts(t["result_at"]) for t in tools) - min(_ts(t["emitted_at"]) for t in tools)
        slow = max(tools, key=lambda t: _ts(t["result_at"]) - _ts(t["emitted_at"]))
        out.update(tool=slow["tool_name"], tool_s=max(0.0, span))
    else:
        out.update(tool=USER_TOOL, tool_s=None)
    return out


def parse(trace_path):
    sess = defaultdict(list)
    with gzip.open(trace_path, "rt") as f:
        for line in f:
            r = json.loads(line)
            sess[r["session_id"]].append(_round(r))
    sessions = []
    for sid, rounds in sess.items():
        rounds.sort(key=lambda x: x["idx"])
        for cur, nxt in zip(rounds, rounds[1:]):
            if cur["tool_s"] is not None:
                cur["gap_s"] = cur["tool_s"]
            elif cur["last_ts"] is not None and nxt["first_ts"] is not None:
                cur["gap_s"] = max(0.0, nxt["first_ts"] - cur["last_ts"])
            else:
                cur["gap_s"] = 0.0
        rounds[-1]["gap_s"] = None  # session ends
        for x in rounds:
            for k in ("first_ts", "last_ts", "tool_s"):
                x.pop(k)
        sessions.append(dict(sid=sid, rounds=rounds))
    sessions.sort(key=lambda s: s["sid"])
    return sessions


def load(trace_path):
    cache = os.path.join(os.path.dirname(trace_path), "sessions.json.gz")
    if os.path.exists(cache) and os.path.getmtime(cache) >= os.path.getmtime(trace_path):
        with gzip.open(cache, "rt") as f:
            return json.load(f)
    sessions = parse(trace_path)
    with gzip.open(cache, "wt") as f:
        json.dump(sessions, f)
    return sessions


def split_of(sid):
    """Deterministic 50/50 split: 'fit' sessions build predictors, 'eval' ones replay."""
    return "fit" if hashlib.sha256(sid.encode()).digest()[0] % 2 == 0 else "eval"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
