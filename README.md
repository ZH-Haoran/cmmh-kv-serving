# cmmh-kv-serving

Experiments for KV-cache tiering on a CXL-attached SSD (Samsung CMM-H) serving
Qwen3.5 (hybrid GDN + attention) in SGLang, for agentic tool-calling workloads.

All serving-engine code lives in the SGLang fork (`third_party/sglang`,
branch `cmmh/main` of [ZH-Haoran/sglang](https://github.com/ZH-Haoran/sglang)).
This repo holds only experiment code, configs, traces and results.

## Clone

```bash
git clone --recursive git@github.com:ZH-Haoran/cmmh-kv-serving.git
# or, if already cloned:
git submodule update --init --recursive
```

The submodule is pinned to an exact commit and fetched shallow.

## Layout

| Path | Contents |
|---|---|
| `third_party/sglang` | SGLang fork (submodule) |
| `microbench/` | Device microbenchmarks (CMM-H touch-ahead, retention, write drain, ...) and prefill cost |
| `traces/` | Agentic trace download + conversion to a common jsonl |
| `replay/` | Trace replay clients |
| `analysis/` | Plotting / analysis of `results/` |
| `configs/` | Experiment configs |
| `results/` | `<YYYYMMDD>_<exp>_<sglang short sha>_<config>/` CSV outputs |
| `scripts/gnr2/` | Environment setup and smoke tests for the gnr2 machine |
| `docs/` | Design notes, handoff, provenance |

See `docs/00-background.md` for context and `docs/01-motivation-experiments.md` for the phase-1 plan.
