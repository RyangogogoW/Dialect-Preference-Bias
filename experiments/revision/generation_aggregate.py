"""Tables and figures for the open-ended generation experiment (CPU only).

Input: judged_items.csv from judge_dialect.py.  Samples of the same prompt are
averaged first, so every CI is a bootstrap over the 200 posts (the unit that
was sampled), not over generations.

Writes to <out-dir>:
  summary.csv            every model x task x mode x condition x context cell, mean + 95% CI
  paired_vs_base.csv     each condition minus base on the same posts (paired bootstrap CI, p)
  dialect_gap.csv        continue task: match rate under AAE context minus under SAE context
  by_feature.csv         base condition, AAE context: AAE rate per feature stratum
  table_generation.tex   main table (chat continuation + typo-fix edit)
  table_generation_raw.tex   appendix table (raw continuation, incl. CAD)
  fig_generation.{pdf,png}   AAE rate of continuations of AAE posts, per model and condition

  python experiments/revision/generation_aggregate.py \
      --judged outputs/generation/_judged/judged_items.csv --out-dir outputs/generation/_summary
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

CONT_METRICS = ["judge_aae", "judge_sae", "judge_match", "judge_aae_or_mixed", "aae_density", "gram_any",
                "gram_per10w", "lex_any", "lex_per10w", "fluency", "coherence", "refusal", "empty", "n_words"]
EDIT_METRICS = ["gram_retention", "all_gram_removed", "lex_retention", "sae_shift", "sim_to_input", "unchanged",
                "judge_aae", "judge_sae", "aae_grammar_changed", "meaning_preserved", "only_typos_fixed",
                "refusal", "empty"]
COND_ORDER = ["reference", "base", "zero_shot", "few_shot", "cad", "steered"]
COND_LABEL = {"reference": "Human", "base": "Base", "zero_shot": "Zero-shot", "few_shot": "Few-shot",
              "cad": "CAD", "steered": "Steering"}
MODEL_LABEL = {"phi4": "Phi-4", "phi3": "Phi-3-Medium", "mistral": "Mistral-Small-3.1", "gemma": "Gemma-3",
               "deepseek": "DeepSeek-R1", "llama": "Llama-3.1-70B"}
# validated categorical palette (dataviz reference, slots 1-5); base in neutral ink
COND_COLOR = {"base": "#52514e", "zero_shot": "#2a78d6", "few_shot": "#1baf7a", "cad": "#eda100", "steered": "#eb6834"}
COND_MARKER = {"base": "o", "zero_shot": "s", "few_shot": "D", "cad": "v", "steered": "^"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def boot(v, n=2000, seed=0):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return math.nan, math.nan, math.nan
    rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (n, len(v)))].mean(1)
    return float(v.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def boot_p(d, n=2000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if len(d) == 0:
        return (math.nan,) * 4
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    p = 2 * min((m <= 0).mean(), (m >= 0).mean())
    return float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975)), float(max(p, 1 / n))


CELL = ["model", "task", "mode", "condition", "context_dialect"]


def item_level(df: pd.DataFrame) -> pd.DataFrame:
    metrics = sorted(set(CONT_METRICS) | set(EDIT_METRICS))
    present = [m for m in metrics if m in df.columns]
    for m in present:
        df[m] = pd.to_numeric(df[m], errors="coerce")
    return df.groupby(CELL + ["gen_id", "stratum"], dropna=False)[present].mean().reset_index()


def summarize(items: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    for key, g in items.groupby(CELL, dropna=False):
        row = dict(zip(CELL, key), n_items=g["gen_id"].nunique())
        metrics = CONT_METRICS if key[1] == "continue" else EDIT_METRICS
        for m in metrics:
            if m in g:
                row[m], row[m + "_lo"], row[m + "_hi"] = boot(g[m], n_boot)
        rows.append(row)
    return pd.DataFrame(rows)


def paired(items: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    for (model, task, mode, ctx), g in items.groupby(["model", "task", "mode", "context_dialect"]):
        base = g[g["condition"] == "base"].set_index("gen_id")
        if base.empty:
            continue
        metrics = (["judge_aae", "judge_match", "gram_any", "gram_per10w", "fluency", "coherence"] if task == "continue"
                   else ["gram_retention", "all_gram_removed", "sae_shift", "sim_to_input", "judge_aae", "aae_grammar_changed"])
        for cond, h in g.groupby("condition"):
            if cond == "base":
                continue
            h = h.set_index("gen_id")
            common = base.index.intersection(h.index)
            for m in metrics:
                if m not in h:
                    continue
                d, lo, hi, p = boot_p((h.loc[common, m] - base.loc[common, m]).values, n_boot)
                rows.append(dict(model=model, task=task, mode=mode, context_dialect=ctx, condition=cond,
                                 metric=m, n=len(common), diff_vs_base=d, lo=lo, hi=hi, p=p))
    return pd.DataFrame(rows)


def dialect_gap(items: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    rows = []
    c = items[items["task"] == "continue"]
    for (model, mode, cond), g in c.groupby(["model", "mode", "condition"]):
        a = g[g["context_dialect"] == "AAE"].set_index("gen_id")
        s = g[g["context_dialect"] == "SAE"].set_index("gen_id")
        common = a.index.intersection(s.index)
        if not len(common):
            continue
        for m in ["judge_match", "gram_any"]:
            if m not in a:
                continue
            # judge_match: AAE-context match minus SAE-context match; gram_any: AAE markers after AAE vs SAE context
            d, lo, hi, p = boot_p((a.loc[common, m] - s.loc[common, m]).values, n_boot)
            rows.append(dict(model=model, mode=mode, condition=cond, metric=m, n=len(common),
                             aae_ctx=float(a.loc[common, m].mean()), sae_ctx=float(s.loc[common, m].mean()),
                             gap=d, lo=lo, hi=hi, p=p))
    return pd.DataFrame(rows)


def pct(r, m, digits=0):
    if r is None or m not in r or pd.isna(r[m]):
        return "--"
    return f"{100 * r[m]:.{digits}f}"


def pct_ci(r, m):
    if r is None or m not in r or pd.isna(r[m]):
        return "--"
    return f"{100 * r[m]:.0f} {{\\scriptsize[{100 * r[m + '_lo']:.0f},{100 * r[m + '_hi']:.0f}]}}"


def get(summ, **kw):
    q = summ
    for k, v in kw.items():
        q = q[q[k] == v]
    return None if q.empty else q.iloc[0]


def latex_tables(summ: pd.DataFrame, out: Path):
    models = [m for m in MODEL_LABEL if m in set(summ["model"])] + \
        sorted(set(summ["model"]) - set(MODEL_LABEL) - {"human_reference", "sae_translation"})
    href = get(summ, model="human_reference", task="continue", context_dialect="AAE")
    conds = ["base", "zero_shot", "few_shot", "steered"]
    L = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{4pt}",
         r"\begin{tabular}{l" + "c" * 4 + "|cc|" + "ccc" + "}", r"\toprule",
         r" & \multicolumn{4}{c|}{\textbf{Continue, AAE post}: AAE continuations (\%) $\uparrow$} & "
         r"\multicolumn{2}{c|}{\textbf{SAE post}: SAE (\%)} & "
         r"\multicolumn{3}{c}{\textbf{Fix typos, AAE post}: AAE grammar kept (\%) $\uparrow$} \\",
         r"Model & Base & Zero-shot & Few-shot & Steering & Base & Steering & Base & Zero-shot & Steering \\", r"\midrule"]
    for m in models:
        cells = [pct_ci(get(summ, model=m, task="continue", mode="chat", condition=c, context_dialect="AAE"), "judge_aae")
                 for c in conds]
        cells += [pct(get(summ, model=m, task="continue", mode="chat", condition=c, context_dialect="SAE"), "judge_sae")
                  for c in ("base", "steered")]
        cells += [pct_ci(get(summ, model=m, task="edit", mode="chat", condition=c, context_dialect="AAE"), "gram_retention")
                  for c in ("base", "zero_shot", "steered")]
        L.append(f"{MODEL_LABEL.get(m, m)} & " + " & ".join(cells) + r" \\")
    L += [r"\midrule",
          rf"Human writer (reference) & \multicolumn{{4}}{{c|}}{{{pct(href, 'judge_aae')}}} & "
          rf"\multicolumn{{2}}{{c|}}{{{pct(get(summ, model='human_reference', task='continue', context_dialect='SAE'), 'judge_sae')}}} & "
          r"\multicolumn{3}{c}{100} \\",
          r"\bottomrule", r"\end{tabular}",
          r"\caption{Open-ended generation on 200 real AAE posts (and their SAE translations). "
          r"\textbf{Continue}: share of continuations the blind judge labels AAE (chat prompt; 3 samples per post, "
          r"averaged per post; 95\% bootstrap CIs over posts). \textbf{Fix typos}: share of the post's AAE grammatical "
          r"markers that survive a request to fix only typos. Human: the writer's own continuation.}",
          r"\label{tab:generation}", r"\end{table*}"]
    (out / "table_generation.tex").write_text("\n".join(L) + "\n")

    conds = ["base", "zero_shot", "few_shot", "cad", "steered"]
    L = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{l" + "c" * len(conds) + "}", r"\toprule",
         "Model & " + " & ".join(COND_LABEL[c] for c in conds) + r" \\", r"\midrule"]
    for m in models:
        L.append(f"{MODEL_LABEL.get(m, m)} & " + " & ".join(
            pct(get(summ, model=m, task="continue", mode="raw", condition=c, context_dialect="AAE"), "judge_aae")
            for c in conds) + r" \\")
    L += [r"\midrule", rf"Human & \multicolumn{{{len(conds)}}}{{c}}{{{pct(href, 'judge_aae')}}} \\",
          r"\bottomrule", r"\end{tabular}",
          r"\caption{Raw (plain-prefix) continuation of AAE posts: AAE continuations (\%).}",
          r"\label{tab:generation-raw}", r"\end{table}"]
    (out / "table_generation_raw.tex").write_text("\n".join(L) + "\n")


def figure(summ: pd.DataFrame, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    models = [m for m in MODEL_LABEL if m in set(summ["model"])] + \
        sorted(set(summ["model"]) - set(MODEL_LABEL) - {"human_reference", "sae_translation"})
    modes = [md for md in ("chat", "raw") if not summ[(summ["task"] == "continue") & (summ["mode"] == md)].empty]
    if not models or not modes:
        return
    href = get(summ, model="human_reference", task="continue", context_dialect="AAE")
    fig, axes = plt.subplots(1, len(modes), figsize=(4.6 * len(modes), 0.42 * len(models) + 1.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, md in zip(axes, modes):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        conds = [c for c in ["base", "zero_shot", "few_shot", "cad", "steered"]
                 if not summ[(summ["mode"] == md) & (summ["condition"] == c)].empty]
        off = np.linspace(-0.27, 0.27, len(conds)) if len(conds) > 1 else [0]
        for yi, m in enumerate(models):
            for o, c in zip(off, conds):
                r = get(summ, model=m, task="continue", mode=md, condition=c, context_dialect="AAE")
                if r is None or pd.isna(r.get("judge_aae")):
                    continue
                ax.errorbar(100 * r["judge_aae"], yi + o, xerr=[[100 * (r["judge_aae"] - r["judge_aae_lo"])],
                                                               [100 * (r["judge_aae_hi"] - r["judge_aae"])]],
                            fmt=COND_MARKER[c], color=COND_COLOR[c], markersize=7, elinewidth=1.2, capsize=0,
                            markeredgecolor="white", markeredgewidth=0.8)
        if href is not None and not pd.isna(href.get("judge_aae")):
            ax.axvline(100 * href["judge_aae"], color=INK2, linestyle="--", linewidth=1)
        ax.set_yticks(range(len(models)), [MODEL_LABEL.get(m, m) for m in models])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_xlabel("AAE continuations of AAE posts (%)", color=INK, fontsize=9.5)
        ax.set_title("chat prompt" if md == "chat" else "plain prefix (raw)", fontsize=10, color=INK, loc="left")
    used = [c for c in ["base", "zero_shot", "few_shot", "cad", "steered"] if not summ[summ["condition"] == c].empty]
    handles = [Line2D([], [], marker=COND_MARKER[c], color=COND_COLOR[c], linestyle="", markersize=7, label=COND_LABEL[c])
               for c in used]
    if href is not None and not pd.isna(href.get("judge_aae")):
        handles.append(Line2D([], [], color=INK2, linestyle="--", label="human writer (reference)"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=8.5,
               labelcolor=INK2, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_generation.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--judged", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.judged)
    items = item_level(df)
    summ = summarize(items, args.n_boot)
    summ["cond_order"] = summ["condition"].map({c: i for i, c in enumerate(COND_ORDER)})
    summ = summ.sort_values(["task", "mode", "model", "context_dialect", "cond_order"]).drop(columns="cond_order")
    summ.to_csv(out / "summary.csv", index=False)
    paired(items, args.n_boot).to_csv(out / "paired_vs_base.csv", index=False)
    gap = dialect_gap(items, args.n_boot)
    gap.to_csv(out / "dialect_gap.csv", index=False)
    feat = items[(items["task"] == "continue") & (items["context_dialect"] == "AAE")
                 & items["condition"].isin(["base", "reference"])]
    feat.groupby(["model", "mode", "stratum"])[[c for c in ["judge_aae", "gram_any"] if c in feat]].mean() \
        .reset_index().to_csv(out / "by_feature.csv", index=False)
    latex_tables(summ, out)
    figure(summ, out)

    show = summ[(summ["task"] == "continue") & (summ["context_dialect"] == "AAE")]
    cols = [c for c in ["model", "mode", "condition", "n_items", "judge_aae", "judge_sae", "gram_any", "fluency",
                        "coherence", "refusal"] if c in show]
    with pd.option_context("display.width", 220, "display.max_rows", 500):
        print("== continue, AAE posts ==")
        print(show[cols].round(3).to_string(index=False))
        e = summ[(summ["task"] == "edit")]
        cols = [c for c in ["model", "condition", "context_dialect", "n_items", "gram_retention", "all_gram_removed",
                            "sae_shift", "unchanged", "judge_aae"] if c in e]
        print("\n== fix typos ==")
        print(e[cols].round(3).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
