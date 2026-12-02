"""Replay TraceLab coding-agent sessions against an SGLang server.

Sessions arrive as a Poisson process; within a session the loop is closed:
round k+1 is sent ``gap_s`` (the trace's tool span or user think time) after
round k's response ends. Each request carries the session id, so the server's
warm scheduler can map it to its radix path; after a round, the client posts a
``pause`` hint (tool type, and the true gap for the oracle predictor) and,
with --tool-done-lead, a ``tool_done`` hint that long before the next request.
With --close-sessions, a session that ends (its last trace round, or the next
round would exceed --max-context) is closed with POST /close_session, so a
server with --enable-session-radix-cache dereferences its KV and GDN states; a
session cut by --duration or by an error is left open. Use it only against a
server with that flag: without it /close_session goes to the streaming-session
controller.

Token content is random (ids from serverlib's range); only lengths come from
the trace. Round k's input is the first ``prefix`` tokens of the session's
running context (previous inputs + actual outputs; trace prefix < context
models compaction) plus ``new`` fresh tokens. Lengths are scaled by
--token-scale and the context capped at --max-context; a session stops at the
first round that would exceed it. Outputs are exactly ``output`` tokens
(ignore_eos, capped by --max-output).

  python replay/agent_replay.py --url http://127.0.0.1:30111 \
      --trace data/tracelab/syfi_coding_trace.jsonl.gz --rate 0.05 \
      --num-sessions 50 --out results/<dir> --tag <condition>
"""

import argparse
import asyncio
import csv
import json
import os
import random
import sys
import time

import aiohttp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "microbench"))
import trace_sessions  # noqa: E402
from serverlib import VOCAB_HI, VOCAB_LO  # noqa: E402

FIELDS = [
    "slot",
    "session",
    "trace_sid",
    "round",
    "t_send",
    "t_first",
    "t_done",
    "ttft_ms",
    "client_ttft_ms",
    "e2e_ms",
    "prompt_tokens",
    "reused_tokens",
    "new_tokens",
    "output_tokens",
    "cached_tokens",
    "cached_device",
    "cached_host",
    "gap_before_s",
    "tool_before",
    "error",
    "ff",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:30111")
    p.add_argument("--trace", default="data/tracelab/syfi_coding_trace.jsonl.gz")
    p.add_argument("--split", default="eval", choices=["eval", "fit", "all"])
    p.add_argument("--rate", type=float, default=None, help="session arrivals per second (Poisson mode)")
    p.add_argument("--num-sessions", type=int, default=None)
    p.add_argument("--slots", type=int, default=None,
                   help="slot mode: N slots, each replays eval sessions back to back until --duration")
    p.add_argument("--ramp", type=float, default=60.0, help="slot mode: slot starts spread over this many seconds")
    p.add_argument("--warmup", type=float, default=0.0, help="recorded in meta; analysis drops rows sent earlier")
    p.add_argument("--grace", type=float, default=120.0,
                   help="slot mode: cancel requests still running this long after --duration")
    p.add_argument("--fast-forward", action="store_true",
                   help="slot mode: each slot's first session starts at a random round (one prefill of its prefix)")
    p.add_argument("--sample-interval", type=float, default=5.0, help="slot mode: paused-KV sampling period (s)")
    p.add_argument("--duration", type=float, default=None, help="stop sending new rounds after this many seconds")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--token-scale", type=float, default=1.0)
    p.add_argument("--max-context", type=int, default=131072)
    p.add_argument("--min-rounds", type=int, default=2)
    p.add_argument("--max-rounds", type=int, default=None)
    p.add_argument("--max-output", type=int, default=None)
    p.add_argument("--max-gap", type=float, default=None, help="cap each inter-round gap (s)")
    p.add_argument("--time-scale", type=float, default=1.0, help="multiply every gap")
    p.add_argument("--tool-done-lead", type=float, default=None,
                   help="post tool_done this many seconds before each next request")
    p.add_argument("--no-hints", action="store_true")
    p.add_argument("--close-sessions", action="store_true",
                   help="POST /close_session when a session ends (server needs --enable-session-radix-cache)")
    p.add_argument("--out", required=True)
    p.add_argument("--tag", required=True)
    return p.parse_args()


def pick_sessions(args, limit=None):
    sessions = trace_sessions.load(args.trace)
    if args.split != "all":
        sessions = [s for s in sessions if trace_sessions.split_of(s["sid"]) == args.split]
    sessions = [s for s in sessions if len(s["rounds"]) >= args.min_rounds]
    rng = random.Random(args.seed)
    rng.shuffle(sessions)
    return sessions[:limit] if limit else sessions


def scaled(n, args):
    return max(1, int(round(n * args.token_scale))) if n > 0 else 0


class Writer:
    def __init__(self, path):
        self.fh = open(path, "w", newline="")
        self.w = csv.DictWriter(self.fh, fieldnames=FIELDS)
        self.w.writeheader()

    def row(self, r):
        self.w.writerow(r)
        self.fh.flush()


async def generate(http, url, ids, session_id, max_new):
    t0 = time.time()
    first, meta, out = None, None, []
    payload = {
        "input_ids": ids,
        "session_id": session_id,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_new, "ignore_eos": True},
        "stream": True,
    }
    async with http.post(url + "/generate", json=payload) as r:
        r.raise_for_status()
        async for line in r.content:
            line = line.strip()
            if not line.startswith(b"data:") or line == b"data: [DONE]":
                continue
            if first is None:
                first = time.time()
            chunk = json.loads(line[5:])
            meta = chunk["meta_info"]
            out = chunk.get("output_ids", out)
    return t0, first, time.time(), meta, out


async def hint(http, url, session_id, event, tool=None, expected=None):
    body = {"session_id": session_id, "event": event, "tool_type": tool}
    if expected is not None:
        body["expected_resume_s"] = expected
    async with http.post(url + "/session_hint", json=body) as r:
        if r.status != 200:
            raise RuntimeError(f"session_hint {r.status}: {await r.text()}")


async def close_session(http, url, session_id):
    async with http.post(url + "/close_session", json={"session_id": session_id}) as r:
        if r.status != 200:
            raise RuntimeError(f"close_session {r.status}: {await r.text()}")


# Why run_session stopped; the session is over (closed with --close-sessions) only for these.
SESSION_ENDS = ("last_round", "truncated", "rounds_exhausted")


async def _sleep_until_deadline(seconds, args, t_start):
    """Sleep; False if --duration passes first (the round would start after it)."""
    if args.duration is not None and time.time() + seconds > t_start + args.duration:
        await asyncio.sleep(max(0.0, t_start + args.duration - time.time()))
        return False
    await asyncio.sleep(seconds)
    return True


async def run_session(i, sess, args, http, writer, t_start, stats, slot="", live=None, start_round=0):
    rng = random.Random(f"{args.seed}:{sess['sid']}:{i}")
    session_id = f"s{i}"
    st = dict(state="active", tokens=0, since=time.time())
    if live is not None:
        live[session_id] = st
    context = []
    gap_before, tool_before = None, None
    rounds = sess["rounds"][: args.max_rounds] if args.max_rounds else sess["rounds"]
    sent = False  # the server has seen this session
    end = "rounds_exhausted"
    for k, rd in enumerate(rounds):
        if k < start_round:
            continue
        ff = k == start_round and k > 0
        if ff:  # the skipped rounds' context, as random tokens
            context = [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(scaled(rd["prefix"], args))]
        if args.duration is not None and time.time() - t_start > args.duration:
            end = "deadline"
            break
        reuse = min(len(context), scaled(rd["prefix"], args)) if k > 0 else 0
        new = scaled(rd["new"] if k > 0 else rd["input"], args)
        if reuse + new == 0:
            new = 1  # the trace has a few empty rounds; the server rejects empty input
        ids = context[:reuse] + [rng.randrange(VOCAB_LO, VOCAB_HI) for _ in range(new)]
        out_n = max(1, rd["output"])
        if args.max_output:
            out_n = min(out_n, args.max_output)
        if len(ids) + out_n > args.max_context:
            stats["truncated"] += 1
            end = "truncated"
            break
        st.update(state="active", tokens=len(ids), since=time.time())
        row = dict(slot=slot, session=session_id, trace_sid=sess["sid"], round=k, prompt_tokens=len(ids),
                   reused_tokens=reuse, new_tokens=new, output_tokens=out_n,
                   gap_before_s=gap_before, tool_before=tool_before, error="", ff=int(ff))
        try:
            t0, t1, t2, meta, out = await generate(http, args.url, ids, session_id, out_n)
        except Exception as e:  # keep the run going; the row records it
            row.update(error=repr(e)[:200], t_send=time.time() - t_start)
            writer.row(row)
            stats["errors"] += 1
            end = "error"
            break
        details = meta.get("cached_tokens_details") or {}
        ttft = (meta["response_sent_to_client_ts"] - meta["request_received_ts"]) * 1e3 \
            if "response_sent_to_client_ts" in meta else float("nan")
        row.update(
            t_send=round(t0 - t_start, 4), t_first=round(t1 - t_start, 4), t_done=round(t2 - t_start, 4),
            ttft_ms=round(ttft, 3), client_ttft_ms=round((t1 - t0) * 1e3, 3),
            e2e_ms=round(meta["e2e_latency"] * 1e3, 3), cached_tokens=meta["cached_tokens"],
            cached_device=details.get("device", ""), cached_host=details.get("host", ""),
        )
        writer.row(row)
        stats["requests"] += 1
        sent = True
        context = ids + list(out)
        if rd["gap_s"] is None:
            end = "last_round"
            break
        gap = rd["gap_s"] if args.max_gap is None else min(rd["gap_s"], args.max_gap)
        stats["gaps"] += 1
        stats["gaps_capped"] += int(args.max_gap is not None and rd["gap_s"] > args.max_gap)
        gap *= args.time_scale
        st.update(state="paused", tokens=len(context), since=time.time())
        if not args.no_hints:
            await hint(http, args.url, session_id, "pause", rd["tool"], gap)
        lead = args.tool_done_lead
        if lead is not None and not args.no_hints and gap > lead:
            if not await _sleep_until_deadline(gap - lead, args, t_start):
                end = "deadline"
                break
            await hint(http, args.url, session_id, "tool_done", rd["tool"])
            if not await _sleep_until_deadline(lead, args, t_start):
                end = "deadline"
                break
        elif not await _sleep_until_deadline(gap, args, t_start):
            end = "deadline"
            break
        gap_before, tool_before = round(gap, 4), rd["tool"]
    if args.close_sessions and sent and end in SESSION_ENDS:
        try:
            await close_session(http, args.url, session_id)
            stats["sessions_closed"] += 1
        except Exception as e:  # keep the run going
            stats["close_errors"] += 1
            print(f"close_session {session_id}: {e!r}", file=sys.stderr, flush=True)
    stats[f"end_{end}"] = stats.get(f"end_{end}", 0) + 1
    if live is not None:
        live.pop(session_id, None)
    stats["sessions_done"] += 1


async def run_slot(j, sessions, args, http, writer, t_start, stats, live, used):
    await asyncio.sleep(j * args.ramp / args.slots)
    k = j
    rng = random.Random(f"{args.seed}:slot{j}")
    while time.time() - t_start < args.duration:
        sess = sessions[k % len(sessions)]
        used.append(sess["sid"])
        start = 0
        if args.fast_forward and k == j:
            n = min(len(sess["rounds"]), args.max_rounds or len(sess["rounds"]))
            fits = [r for r in range(n) if scaled(sess["rounds"][r]["prefix"], args) + scaled(sess["rounds"][r]["new"], args)
                    + min(max(1, sess["rounds"][r]["output"]), args.max_output or 1 << 30) <= args.max_context]
            start = rng.choice(fits) if fits else 0
        await run_session(f"{j}_{k // args.slots}", sess, args, http, writer, t_start, stats, slot=j, live=live,
                          start_round=start)
        k += args.slots


async def sample_paused(path, args, t_start, live):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "n_paused", "paused_tokens", "paused5_tokens", "n_active", "active_tokens"])
        while True:
            now = time.time()
            p = [v for v in live.values() if v["state"] == "paused"]
            a = [v for v in live.values() if v["state"] == "active"]
            w.writerow([round(now - t_start, 1), len(p), sum(v["tokens"] for v in p),
                        sum(v["tokens"] for v in p if now - v["since"] >= 5.0), len(a), sum(v["tokens"] for v in a)])
            fh.flush()
            await asyncio.sleep(args.sample_interval)


async def main_slots(args):
    sessions = pick_sessions(args)
    os.makedirs(args.out, exist_ok=True)
    writer = Writer(os.path.join(args.out, f"{args.tag}.csv"))
    stats = dict(requests=0, errors=0, truncated=0, sessions_done=0, gaps=0, gaps_capped=0, sessions_closed=0,
                 close_errors=0)
    live, used = {}, []
    timeout = aiohttp.ClientTimeout(total=None, sock_read=3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as http:
        t_start = time.time()
        sampler = asyncio.create_task(sample_paused(os.path.join(args.out, f"paused_{args.tag}.csv"), args, t_start, live))
        tasks = [asyncio.create_task(run_slot(j, sessions, args, http, writer, t_start, stats, live, used))
                 for j in range(args.slots)]
        done, pending = await asyncio.wait(tasks, timeout=args.duration + args.grace)
        for t in pending:
            t.cancel()
        stats["cancelled_slots"] = len(pending)
        await asyncio.gather(*pending, return_exceptions=True)
        sampler.cancel()
        wall = time.time() - t_start
    meta = dict(argv=sys.argv, args=vars(args), trace_sha256=trace_sessions.sha256_file(args.trace),
                sessions=used, wall_s=round(wall, 3), **stats)
    with open(os.path.join(args.out, f"meta_replay_{args.tag}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("sessions", "argv", "args")}))


async def main_async(args):
    if args.slots is not None:
        if args.duration is None:
            raise SystemExit("--slots needs --duration")
        return await main_slots(args)
    if args.rate is None or args.num_sessions is None:
        raise SystemExit("Poisson mode needs --rate and --num-sessions")
    sessions = pick_sessions(args, args.num_sessions)
    os.makedirs(args.out, exist_ok=True)
    writer = Writer(os.path.join(args.out, f"{args.tag}.csv"))
    stats = dict(requests=0, errors=0, truncated=0, sessions_done=0, gaps=0, gaps_capped=0, sessions_closed=0,
                 close_errors=0)
    rng = random.Random(args.seed)
    timeout = aiohttp.ClientTimeout(total=None, sock_read=3600)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as http:
        t_start = time.time()
        tasks, t = [], 0.0
        for i, s in enumerate(sessions):
            if i > 0:
                t += rng.expovariate(args.rate)
            delay = t - (time.time() - t_start)
            if delay > 0:
                await asyncio.sleep(delay)
            if args.duration is not None and time.time() - t_start > args.duration:
                break
            tasks.append(asyncio.create_task(run_session(i, s, args, http, writer, t_start, stats)))
        await asyncio.gather(*tasks)
        wall = time.time() - t_start
    meta = dict(
        argv=sys.argv, args=vars(args), trace_sha256=trace_sessions.sha256_file(args.trace),
        sessions=[s["sid"] for s in sessions[: len(tasks)]], wall_s=round(wall, 3), **stats,
    )
    with open(os.path.join(args.out, f"meta_replay_{args.tag}.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(json.dumps({k: v for k, v in meta.items() if k not in ("sessions", "argv", "args")}))


def main():
    asyncio.run(main_async(parse_args()))


if __name__ == "__main__":
    main()
