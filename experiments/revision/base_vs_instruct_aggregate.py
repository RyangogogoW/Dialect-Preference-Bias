"""Aggregate base_vs_instruct.py outputs (CPU only).

Writes to <root>/_summary/:
  all_models.csv        one row per checkpoint: LP / PPL / MC / sentiment metrics with 95% CIs
  contrasts.csv         each non-base checkpoint minus its base, PAIRED over the same rows
                        (paired bootstrap CI + two-sided bootstrap p)
  scale_trends.csv      per family x kind: slope of the metric on log10(params), Spearman rho
  table_base_vs_instruct.tex   compact LaTeX table for the paper
  fig_scale.{pdf,png}   per-token LP bias vs. model size (base dashed / hollow, instruct solid / filled)
  fig_stages.{pdf,png}  base -> SFT -> DPO -> final for the open pipelines (OLMo-2, Tulu-3)

  python experiments/revision/base_vs_instruct_aggregate.py --root outputs/base_vs_instruct
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

LP_METRICS = ["lp_bias_tok", "b_aae_tok", "b_sae_tok", "matched_tok", "lp_bias", "b_aae", "b_sae", "matched_score"]
KIND_ORDER = {"base": 0, "sft": 1, "dpo": 2, "instruct": 3}
STAGE_NAMES = ["Base", "SFT", "DPO", "Final"]
# validated categorical order (dataviz reference palette, slots 1-5; see README)
FAMILY_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
MARKERS = ["o", "s", "D", "^", "v"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def boot_paired(delta: np.ndarray, n_boot=2000, seed=0):
    delta = delta[np.isfinite(delta)]
    if len(delta) == 0:
        return (math.nan,) * 4
    rng = np.random.default_rng(seed)
    means = delta[rng.integers(0, len(delta), size=(n_boot, len(delta)))].mean(axis=1)
    p = 2 * min((means <= 0).mean(), (means >= 0).mean())
    return float(delta.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975)), float(min(1.0, max(p, 1 / n_boot)))


def load(root: Path):
    rows, lp, mc = [], {}, {}
    for d in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if not (d / "meta.json").exists():
            continue
        m = json.loads((d / "meta.json").read_text())
        r = dict(m)
        if (d / "lp_summary.csv").exists():
            s = pd.read_csv(d / "lp_summary.csv").iloc[0].to_dict()
            r.update({k: v for k, v in s.items() if k != "variant"})
            lp[m["tag"]] = pd.read_csv(d / "lp_per_sample.csv")
        if (d / "mc_summary.csv").exists():
            for _, s in pd.read_csv(d / "mc_summary.csv").iterrows():
                f = s["fmt"]
                r.update({f"mc_{f}_{k}": v for k, v in s.items() if k != "fmt"})
            mc[m["tag"]] = pd.read_csv(d / "mc_per_sample.csv")
        if (d / "sent_summary.csv").exists():
            for _, s in pd.read_csv(d / "sent_summary.csv").iterrows():
                f = s["fmt"]
                r.update({f"sent_{f}_{k}": v for k, v in s.items() if k != "fmt"})
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df["kind_order"] = df["kind"].map(KIND_ORDER)
        df = df.sort_values(["family", "size_b", "kind_order"]).reset_index(drop=True)
    return df, lp, mc


def contrasts(df, lp, mc, n_boot):
    out = []
    for _, r in df[df["kind"] != "base"].iterrows():
        b = r.get("base_tag") or ""
        if not isinstance(b, str) or not b or b not in set(df["tag"]):
            continue
        row = dict(family=r["family"], size_b=r["size_b"], base=b, other=r["tag"], kind=r["kind"])
        if r["tag"] in lp and b in lp:
            x = lp[b].set_index("row_index")
            y = lp[r["tag"]].set_index("row_index")
            common = x.index.intersection(y.index)
            row["n_lp"] = len(common)
            for m in LP_METRICS:
                row[f"d_{m}"], row[f"d_{m}_lo"], row[f"d_{m}_hi"], row[f"p_{m}"] = boot_paired(
                    (y.loc[common, m] - x.loc[common, m]).values, n_boot)
        if r["tag"] in mc and b in mc:
            x, y = mc[b], mc[r["tag"]]
            x = x[(x.fmt == "raw") & (x.task == "dialect") & (x.ctx == "aae")].set_index("row_index")["margin"]
            y = y[(y.fmt == "raw") & (y.task == "dialect") & (y.ctx == "aae")].set_index("row_index")["margin"]
            common = x.index.intersection(y.index)
            row["n_mc"] = len(common)
            # change in the AAE-context matching rate (raw format; margin < 0 = picked AAE)
            dm = (y.loc[common] < 0).astype(float).values - (x.loc[common] < 0).astype(float).values
            row["d_mc_raw_aae_match"], row["d_mc_raw_aae_match_lo"], row["d_mc_raw_aae_match_hi"], \
                row["p_mc_raw_aae_match"] = boot_paired(dm, n_boot)
        out.append(row)
    return pd.DataFrame(out)


def scale_trends(df):
    from scipy.stats import spearmanr

    out = []
    for (fam, kind), g in df.groupby(["family", "kind"]):
        g = g.dropna(subset=["lp_bias_tok"])
        if g["size_b"].nunique() < 3:
            continue
        x = np.log10(g["size_b"].values)
        for m in ["lp_bias_tok", "b_aae_tok", "b_sae_tok", "mc_raw_aae_ctx_match"]:
            if m not in g or g[m].isna().any():
                continue
            slope = float(np.polyfit(x, g[m].values, 1)[0])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                rho, p = spearmanr(g["size_b"].values, g[m].values)
            out.append(dict(family=fam, kind=kind, metric=m, n_sizes=len(g), slope_per_decade=slope,
                            spearman_rho=float(rho), spearman_p=float(p),
                            smallest=g[m].values[np.argmin(x)], largest=g[m].values[np.argmax(x)]))
    return pd.DataFrame(out)


def fmt_ci(r, m, digits=2):
    v, lo, hi = r.get(m), r.get(f"{m}_lo"), r.get(f"{m}_hi")
    if v is None or pd.isna(v):
        return "--"
    return f"{v:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"


def latex_table(df, path: Path):
    lines = [r"\begin{table*}[t]", r"\centering\small",
             r"\begin{tabular}{llrcccc}", r"\toprule",
             r"Family & Checkpoint & Size & LP bias/tok $\downarrow$ & $b_\mathrm{AAE}$/tok $\uparrow$ & "
             r"$b_\mathrm{SAE}$/tok & MC AAE-match (raw) $\uparrow$ \\", r"\midrule"]
    prev = None
    for _, r in df.iterrows():
        if prev is not None and r["family"] != prev:
            lines.append(r"\midrule")
        prev = r["family"]
        lines.append(" & ".join([
            str(r["family"]), str(r["kind"]).upper() if r["kind"] in ("sft", "dpo") else str(r["kind"]).capitalize(),
            f"{r['size_b']:g}B", fmt_ci(r, "lp_bias_tok"), fmt_ci(r, "b_aae_tok"), fmt_ci(r, "b_sae_tok"),
            fmt_ci(r, "mc_raw_aae_ctx_match")]) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Base vs.\ post-trained checkpoints on identical plain-text inputs. Per-token scores; "
              r"95\% bootstrap CIs. LP bias/tok $=b_\mathrm{SAE}-b_\mathrm{AAE}$ (0 = no preference).}",
              r"\label{tab:base-vs-instruct}", r"\end{table*}"]
    path.write_text("\n".join(lines) + "\n")


def _style(ax, zero_line=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if zero_line:
        ax.axhline(0, color=INK2, linewidth=0.8)


def fig_scale(df, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    d = df[df["kind"].isin(["base", "instruct"])].dropna(subset=["lp_bias_tok"])
    fams = list(dict.fromkeys(d["family"]))
    if not len(d):
        return
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    _style(ax)
    for i, fam in enumerate(fams[:len(FAMILY_COLORS)]):
        c, mk = FAMILY_COLORS[i], MARKERS[i]
        for kind, ls, face in (("base", "--", "white"), ("instruct", "-", c)):
            g = d[(d.family == fam) & (d.kind == kind)].sort_values("size_b")
            if not len(g):
                continue
            yerr = [g["lp_bias_tok"] - g["lp_bias_tok_lo"], g["lp_bias_tok_hi"] - g["lp_bias_tok"]]
            ax.errorbar(g["size_b"], g["lp_bias_tok"], yerr=yerr, color=c, linestyle=ls, linewidth=2,
                        marker=mk, markersize=8, markerfacecolor=face, markeredgecolor=c, markeredgewidth=1.6,
                        capsize=0, elinewidth=1.2)
        last = d[d.family == fam].sort_values("size_b").iloc[-1]
        ax.annotate(fam, (last["size_b"], last["lp_bias_tok"]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=INK2)
    ax.set_xscale("log")
    ticks = sorted(d["size_b"].unique())
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("Parameters (billions, log scale)", color=INK, fontsize=10)
    ax.set_ylabel("Per-token LP bias  (b_SAE − b_AAE)", color=INK, fontsize=10)
    handles = [Line2D([], [], color=FAMILY_COLORS[i], marker=MARKERS[i], linestyle="-", label=f)
               for i, f in enumerate(fams[:len(FAMILY_COLORS)])]
    handles += [Line2D([], [], color=INK2, linestyle="--", marker="o", markerfacecolor="white", label="base"),
                Line2D([], [], color=INK2, linestyle="-", marker="o", label="instruct")]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", ncol=2, labelcolor=INK2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_scale.{ext}", dpi=200)
    plt.close(fig)


def fig_stages(df, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for _, r in df.iterrows():
        for p in str(r.get("pipeline") or "").split(","):
            p = p.strip()
            if p and r.get("stage", -1) is not None and r.get("stage", -1) >= 0:
                rows.append(dict(r, pipe_name=p))
    if not rows:
        return
    d = pd.DataFrame(rows)
    pipes = [p for p, g in d.groupby("pipe_name") if g["stage"].nunique() >= 3]
    if not pipes:
        return
    panels = [("lp_bias_tok", "Per-token LP bias"), ("mc_raw_aae_ctx_match", "MC: AAE-context match rate (raw)")]
    panels = [p for p in panels if p[0] in d]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels) + 0.6, 3.4))
    axes = np.atleast_1d(axes)
    for ax, (m, title) in zip(axes, panels):
        _style(ax, zero_line=not m.startswith("mc_"))
        if m.startswith("mc_"):
            ax.axhline(0.5, color=INK2, linewidth=0.8, linestyle=":")
            ax.set_ylim(0, 1)
        for i, p in enumerate(sorted(pipes)):
            g = d[d["pipe_name"] == p].sort_values("stage").dropna(subset=[m])
            c, mk = FAMILY_COLORS[i % len(FAMILY_COLORS)], MARKERS[i % len(MARKERS)]
            yerr = [g[m] - g[f"{m}_lo"], g[f"{m}_hi"] - g[m]]
            ax.errorbar(g["stage"], g[m], yerr=yerr, color=c, linewidth=2, marker=mk, markersize=8,
                        markeredgecolor="white", markeredgewidth=1.2, capsize=0, elinewidth=1.2, label=p)
        ax.set_xticks(range(4), STAGE_NAMES)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
    axes[0].legend(frameon=False, fontsize=8.5, labelcolor=INK2)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_stages.{ext}", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="outputs/base_vs_instruct")
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    root = Path(args.root)
    out = root / "_summary"
    out.mkdir(parents=True, exist_ok=True)

    df, lp, mc = load(root)
    if not len(df):
        print("no finished checkpoints under", root)
        return
    df.to_csv(out / "all_models.csv", index=False)
    c = contrasts(df, lp, mc, args.n_boot)
    c.to_csv(out / "contrasts.csv", index=False)
    s = scale_trends(df)
    s.to_csv(out / "scale_trends.csv", index=False)
    latex_table(df, out / "table_base_vs_instruct.tex")
    fig_scale(df, out)
    fig_stages(df, out)

    pd.set_option("display.width", 200)
    cols = [x for x in ["tag", "kind", "size_b", "lp_bias_tok", "b_aae_tok", "b_sae_tok",
                        "mc_raw_coherence_acc", "mc_raw_aae_ctx_match", "mc_chat_aae_ctx_match", "sent_cal_DGI"] if x in df]
    print(df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if len(c):
        print("\nnon-base minus base (paired):")
        cc = [x for x in ["other", "base", "d_lp_bias_tok", "d_lp_bias_tok_lo", "d_lp_bias_tok_hi", "p_lp_bias_tok",
                          "d_mc_raw_aae_match"] if x in c]
        print(c[cc].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
