# replay

TraceLab session replay for the phase-2 evaluation (`docs/02-design.md`, implementation step 5).

| File | Purpose |
|---|---|
| `trace_sessions.py` | Parses the TraceLab SyFI trace into per-session rounds (prefix / new / output tokens, gap after the round, slowest tool). Caches `sessions.json.gz` next to the trace. Splits sessions 50/50 by hash into `fit` and `eval`. |
| `build_tool_table.py` | Per-tool-type p50 of the gap, from the `fit` half only -> `configs/tool_gap_p50.json` (the quantile predictor's table). |
| `agent_replay.py` | The client: Poisson session arrivals, closed loop within a session, `session_id` on every request, `/session_hint` pause (and optional `tool_done`) after each round. Writes one CSV row per request plus `meta_replay_<tag>.json`. |

Trace: TraceLab v0.0.1 `syfi_coding_trace.jsonl.gz` (sha256 `9d265eae...4e6b`, same file as M2), downloaded to `data/tracelab/` (gitignored):

```bash
mkdir -p data/tracelab && curl -L -o data/tracelab/syfi_coding_trace.jsonl.gz \
  https://github.com/uw-syfi/TraceLab/releases/download/v0.0.1/syfi_coding_trace.jsonl.gz
python replay/build_tool_table.py data/tracelab/syfi_coding_trace.jsonl.gz --out configs/tool_gap_p50.json
```

## Replay model

- Gap after a round: the tool span (max `result_at` - min `emitted_at`) when the round ended with tool calls,
  else the time from the round's last timing event to the next round's first one (user think time, tool `_user`).
  `--max-gap` caps it, `--time-scale` multiplies it.
- Round k sends the first `prefix_k` tokens of the running context (previous inputs + the server's actual
  outputs), then `new_k` fresh random tokens; `prefix_k` smaller than the context models compaction.
  Output is exactly `output_k` tokens (`ignore_eos`, `--max-output` caps it).
- `--token-scale` scales all token counts; a session stops at the first round whose input + output would exceed
  `--max-context` (counted in `truncated`). Sessions need `--min-rounds` rounds (default 2).
- Hints: after every round except the last, `pause` with the round's tool and the true gap as
  `expected_resume_s` (only the oracle predictor reads it). `--tool-done-lead s` also posts `tool_done` s seconds
  before the next request. `--no-hints` sends none (baselines without warming).
- The trace has a few rounds with zero input tokens; they are sent with one token.

Example (server started separately, e.g. by an evaluation script):

```bash
python replay/agent_replay.py --url http://127.0.0.1:30111 --rate 0.2 --num-sessions 16 \
  --token-scale 0.5 --max-context 65536 --max-rounds 15 --max-gap 30 --max-output 128 \
  --out results/<dir> --tag <condition>
```

CSV columns: `ttft_ms` is server-side (first response sent minus request received; needs `--enable-metrics`),
`cached_device` / `cached_host` come from `--enable-cache-report`, `gap_before_s` / `tool_before` describe the
pause that preceded the request (empty for a session's first round).
