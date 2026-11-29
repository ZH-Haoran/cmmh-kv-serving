"""M1 analysis: summary tables, break-even read bandwidth, kernel split, plot.

Usage: python analysis/m1_prefill_cost.py results/<m1 dir> [--model-dir <hf dir>]
Writes summary_*.csv and m1_prefill_cost.png into the results directory and
prints the markdown tables used in docs/report/01-results.md.
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KIB, MIB, GB = 1024, 1024**2, 1e9
# Non-embedding text-decoder parameters of Qwen3.5-9B, summed from the
# safetensors headers (excludes embed, lm_head, MTP, vision tower).
TEXT_PARAMS = 6.92e9

# Ordinal blue ramp (steps 250/400/550/700) for n; gray for the full-prefill line.
N_COLORS = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
FULL_COLOR = "#666666"


def model_sizes(model_dir):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    tc = cfg.get("text_config", cfg)
    n_attn = tc["layer_types"].count("full_attention")
    n_gdn = tc["layer_types"].count("linear_attention")
    kv_per_token = 2 * n_attn * tc["num_key_value_heads"] * tc["head_dim"] * 2
    ssm = n_gdn * tc["linear_num_value_heads"] * tc["linear_value_head_dim"]
    ssm *= tc["linear_key_head_dim"] * 4  # FP32 recurrent state
    conv_dim = (
        2 * tc["linear_num_key_heads"] * tc["linear_key_head_dim"]
        + tc["linear_num_value_heads"] * tc["linear_value_head_dim"]
    )
    conv = n_gdn * conv_dim * (tc["linear_conv_kernel_dim"] - 1) * 2  # BF16
    attn_flops_coef = 2 * n_attn * tc["num_attention_heads"] * tc["head_dim"]
    return kv_per_token, ssm + conv, attn_flops_coef


def agg(df, keys, col):
    g = df.groupby(keys)[col]
    return pd.DataFrame({"median": g.median(), "min": g.min(), "max": g.max()})


def fit_full(full_med):
    # T_full(L) = a + b L + c L^2: linear GEMM/GDN work plus causal attention.
    L = full_med.index.values.astype(float)
    coef = np.polyfit(L, full_med.values, 2)
    return np.poly1d(coef)


def kernel_split(path):
    k = pd.read_csv(path)
    name = k["Name"].str.lower()
    cls = np.select(
        [
            name.str.contains("flashattn|flash::|fmha"),
            name.str.contains("delta_rule|gdn|causal_conv1d|qkvzba|l2norm|gating"),
            name.str.contains("nvjet|gemm|cublas|sm90_xmma"),
        ],
        ["attention (FA3)", "GDN-specific", "GEMM"],
        default="other (norm, act, copy)",
    )
    t = k.groupby(cls)["Total Time (ns)"].sum() / 1e6
    return (t / t.sum() * 100).round(1), t.sum()


def plot(resume, full_med, out):
    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=150)
    for color, (n, g) in zip(N_COLORS, resume.groupby("n")):
        g = g.sort_values("m")
        ax.plot(
            g["m"],
            g["median"] / 1e3,
            color=color,
            lw=2,
            marker="o",
            ms=5,
            label=f"resume, n={n // 1024}k cached",
        )
    ax.plot(
        full_med.index,
        full_med.values / 1e3,
        color=FULL_COLOR,
        lw=2,
        ls="--",
        marker="s",
        ms=5,
        label="full prefill (n=0)",
    )
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("new tokens computed (m; full prefill: length)")
    ax.set_ylabel("TTFT, server e2e (s)")
    ax.set_title("Qwen3.5-9B prefill cost on H100 PCIe, batch 1", fontsize=10)
    ax.grid(True, which="major", color="#e5e5e5", lw=0.8)
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    ticks = [2**k for k in range(8, 18)]
    ax.set_xticks(ticks, [f"{t // 1024}k" if t >= 1024 else str(t) for t in ticks])
    ax.set_xlim(2**5.6, 2**17.6)
    fig.tight_layout()
    fig.savefig(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--model-dir", default="/storage/cao48/models/Qwen3.5-9B")
    args = p.parse_args()
    d = args.dir
    resume = pd.read_csv(os.path.join(d, "resume_Qwen3.5-9B.csv"))
    full = pd.read_csv(os.path.join(d, "full_Qwen3.5-9B.csv"))
    assert (resume.cached_tokens == resume.n).all(), "turn 2 missed the prefix"
    kv_tok, state_bytes, attn_coef = model_sizes(args.model_dir)

    r = agg(resume, ["n", "m"], "server_ms").join(
        agg(resume, ["n", "m"], "ttft_ms").add_suffix("_client")
    )
    r.to_csv(os.path.join(d, "summary_resume.csv"))
    f = agg(full, "m", "server_ms").join(
        agg(full, "m", "ttft_ms").add_suffix("_client")
    )
    f.index.name = "length"
    f.to_csv(os.path.join(d, "summary_full.csv"))
    full_med = f["median"]
    t_full = fit_full(full_med)

    print(f"KV {kv_tok / KIB:.0f} KiB/token; state {state_bytes / MIB:.1f} MiB")
    print("\n### T_comp(m, n): server e2e ms, median [min-max] (client median)\n")
    ms = sorted(resume.m.unique())
    print("| n \\ m | " + " | ".join(str(m) for m in ms) + " |")
    print("|---" * (len(ms) + 1) + "|")
    for n in sorted(resume.n.unique()):
        cells = []
        for m in ms:
            x = r.loc[(n, m)]
            cells.append(
                f"{x['median']:.0f} [{x['min']:.0f}-{x['max']:.0f}] ({x['median_client']:.0f})"
            )
        print(f"| {n} | " + " | ".join(cells) + " |")

    print("\n### Full prefill and break-even read bandwidth\n")
    print(
        "| length | T_full ms median [min-max] | client ms | TFLOPS (GEMM+attn) "
        "| KV bytes | BW_be KV only GB/s | BW_be KV+state GB/s |"
    )
    print("|---|---|---|---|---|---|---|")
    rows = []
    for L, x in f.iterrows():
        flops = 2 * TEXT_PARAMS * L + attn_coef * L * L
        kv = L * kv_tok
        be = kv / (x["median"] / 1e3) / GB
        be_s = (kv + state_bytes) / (x["median"] / 1e3) / GB
        rows.append(dict(length=L, kv_bytes=kv, bw_be_kv=be, bw_be_kv_state=be_s))
        print(
            f"| {L} | {x['median']:.0f} [{x['min']:.0f}-{x['max']:.0f}] | "
            f"{x['median_client']:.0f} | {flops / (x['median'] / 1e3) / 1e12:.0f} | "
            f"{kv / GB:.2f} GB | {be:.2f} | {be_s:.2f} |"
        )
    pd.DataFrame(rows).to_csv(os.path.join(d, "summary_breakeven.csv"), index=False)

    print(
        "\n### Resume break-even: (KV(n)+state) / (T_full(n+m) - T_comp(m, n)), GB/s\n"
    )
    print("| n \\ m | " + " | ".join(str(m) for m in ms) + " |")
    print("|---" * (len(ms) + 1) + "|")
    for n in sorted(resume.n.unique()):
        cells = []
        for m in ms:
            saved = t_full(n + m) - r.loc[(n, m), "median"]
            cells.append(f"{(n * kv_tok + state_bytes) / (saved / 1e3) / GB:.2f}")
        print(f"| {n} | " + " | ".join(cells) + " |")
    resid = (t_full(full_med.index.values) / full_med.values - 1) * 100
    print(f"\nT_full fit residuals (%): {np.round(resid, 1).tolist()}")
    print(
        f"T_full(20k) = {t_full(20 * 1000):.0f} ms, T_full(50k) = {t_full(50000):.0f} ms"
    )

    ks = os.path.join(d, "nsys_full32768_kern_sum.csv")
    if os.path.exists(ks):
        split, total = kernel_split(ks)
        print(f"\n### Kernel time split, 32k full prefill ({total:.0f} ms GPU)\n")
        for k, v in split.sort_values(ascending=False).items():
            print(f"- {k}: {v}%")

    plot(
        r["median"].reset_index(),
        full_med,
        os.path.join(d, "m1_prefill_cost.png"),
    )


if __name__ == "__main__":
    main()
