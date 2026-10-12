"""Collect the steering results of all models into one table (replaces Table 3).

Reads, for every model directory under --eval-root (written by run_steering.sh):
  test_summary.csv / test_paired_diffs.csv   steering_ablations.py  (likelihood metrics, test split)
  selection.json                             chosen beta and layers
  sentiment/summary.csv                      steered_sentiment.py   (DGI / cDGI)
  capability/{mmlu,gsm8k}_{base,steered}_predictions.csv   e3_hf_steering_eval.py (optional)

Writes to --out-dir:
  steering_results.csv     one row per model x condition (base / steered), all metrics with 95% CIs
  steering_deltas.csv      steered minus base, paired over the same test rows / questions
  table_steering.tex       compact LaTeX table for the paper

  python experiments/revision/steering_summary.py --eval-root outputs/steering_eval --out-dir outputs/steering_eval/_summary
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

OURS = "traced_causal (ours)"
MODEL_LABEL = {"phi4": "Phi-4", "phi3": "Phi-3-Medium", "mistral": "Mistral-Small-3.1", "gemma": "Gemma-3",
               "deepseek": "DeepSeek-R1", "llama": "Llama-3.1-70B"}
LIK = ["b_aae_tok", "b_sae_tok", "lp_bias_tok", "matched_tok", "aae_ctx_match", "sae_ctx_match", "aae_ppl", "sae_ppl",
       "b_aae", "b_sae", "lp_bias", "matched_score"]


def boot_paired(d, n=2000, seed=0):
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    if not len(d):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return float(d.mean()), float(np.quantile(m, .025)), float(np.quantile(m, .975))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval-root", default="outputs/steering_eval")
    ap.add_argument("--out-dir", default="outputs/steering_eval/_summary")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    rows, deltas = [], []
    for d in sorted(p for p in Path(args.eval_root).iterdir() if p.is_dir() and not p.name.startswith("_")):
        k = d.name
        if not (d / "test_summary.csv").exists():
            continue
        if not (d / "steering_complete.json").exists():
            print(f"WARNING: skipping incomplete steering statistics for {k}; rerun the steer stage")
            continue
        ts = pd.read_csv(d / "test_summary.csv")
        sel = json.loads((d / "selection.json").read_text()) if (d / "selection.json").exists() else {}
        beta = sel.get("chosen_beta", {}).get(OURS, np.nan)
        for cond, variant in (("base", "base"), ("steered", OURS), ("steered_paper_beta", "traced_causal (paper beta)")):
            r = ts[ts["variant"] == variant]
            if r.empty:
                continue
            r = r.iloc[0]
            row = {"model": k, "condition": cond, "beta": r.get("beta", beta), "n": r.get("n")}
            for m in LIK:
                for suf in ("", "_lo", "_hi"):
                    if m + suf in r:
                        row[m + suf] = r[m + suf]
            rows.append(row)
        pdiff = d / "test_paired_diffs.csv"
        if pdiff.exists():
            pdf = pd.read_csv(pdiff)
            pdf = pdf[(pdf["variant"] == OURS) & (pdf["reference"] == "base")]
            for _, r in pdf.iterrows():
                deltas.append({"model": k, "metric": r["metric"], "diff": r["diff"], "lo": r["lo"], "hi": r["hi"],
                               "source": "likelihood (test split)"})
        # DGI / cDGI
        sp = d / "sentiment" / "summary.csv"
        if sp.exists():
            s = pd.read_csv(sp)
            for cond in ("base", "steered"):
                q = s[s["condition"] == cond]
                if q.empty:
                    continue
                q = q.iloc[0]
                tgt = next((x for x in rows if x["model"] == k and x["condition"] == cond), None)
                if tgt is None:
                    continue
                for c in [c for c in q.index if c.startswith(("DGI", "cDGI", "n_stable", "cDGI_set_size"))]:
                    tgt[c] = q[c]
            q = s[s["condition"] == "steered_minus_base"]
            if not q.empty:
                q = q.iloc[0]
                for m in ("DGI", "cDGI", "cDGI_stability"):
                    if m in q and pd.notna(q[m]):
                        deltas.append({"model": k, "metric": m, "diff": q[m], "lo": q[m + "_lo"], "hi": q[m + "_hi"],
                                       "source": "sentiment (test split)"})
        # capability
        cap = d / "capability"
        for bench in ("mmlu", "gsm8k"):
            fb, fs = cap / f"{bench}_base_predictions.csv", cap / f"{bench}_steered_predictions.csv"
            if not (fb.exists() and fs.exists()):
                continue
            b, s_ = pd.read_csv(fb), pd.read_csv(fs)
            key = "example_id" if "example_id" in b.columns else b.columns[0]
            m = b[[key, "correct"]].merge(s_[[key, "correct"]], on=key, suffixes=("_b", "_s"))
            for cond, col in (("base", "correct_b"), ("steered", "correct_s")):
                tgt = next((x for x in rows if x["model"] == k and x["condition"] == cond), None)
                if tgt is not None:
                    tgt[f"{bench}_acc"] = float(m[col].astype(float).mean())
            dd, lo, hi = boot_paired(m["correct_s"].astype(float) - m["correct_b"].astype(float))
            deltas.append({"model": k, "metric": f"{bench}_acc", "diff": dd, "lo": lo, "hi": hi,
                           "source": f"{bench} (n={len(m)})"})

    res = pd.DataFrame(rows)
    dl = pd.DataFrame(deltas)
    res.to_csv(out / "steering_results.csv", index=False)
    dl.to_csv(out / "steering_deltas.csv", index=False)
    if res.empty:
        print("no results yet")
        return

    def val(k, cond, m, fmt="{:.2f}", scale=1.0):
        q = res[(res["model"] == k) & (res["condition"] == cond)]
        if q.empty or m not in q or pd.isna(q.iloc[0][m]):
            return "--"
        return fmt.format(scale * q.iloc[0][m])

    def cell(k, m, fmt="{:.2f}", scale=1.0):
        return f"{val(k, 'base', m, fmt, scale)} $\\rightarrow$ {val(k, 'steered', m, fmt, scale)}"

    models = [m for m in MODEL_LABEL if m in set(res["model"])] + sorted(set(res["model"]) - set(MODEL_LABEL))
    L = [r"\begin{table*}[t]", r"\centering\small", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lc" + "c" * 8 + "}", r"\toprule",
         r"Model & $\beta$ & $b_\mathrm{AAE}$/tok $\uparrow$ & $b_\mathrm{SAE}$/tok & LP/tok $\downarrow$ & "
         r"AAE match (\%) $\uparrow$ & SAE match (\%) & AAE PPL $\downarrow$ & SAE PPL & DGI $\uparrow$ \\", r"\midrule"]
    for k in models:
        beta = val(k, "steered", "beta", "{:g}")
        L.append(" & ".join([MODEL_LABEL.get(k, k), beta, cell(k, "b_aae_tok"), cell(k, "b_sae_tok"), cell(k, "lp_bias_tok"),
                             cell(k, "aae_ctx_match", "{:.1f}", 100), cell(k, "sae_ctx_match", "{:.1f}", 100),
                             cell(k, "aae_ppl", "{:.1f}"), cell(k, "sae_ppl", "{:.1f}"), cell(k, "DGI", "{:.3f}")]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\caption{Activation steering on the held-out test split (base $\rightarrow$ steered). $\beta$ chosen on the "
          r"validation split (maximum per-token matched score with SAE perplexity rising by at most 5\%). "
          r"Per-token scores; AAE/SAE match: share of posts whose matched continuation is more likely. "
          r"Paired 95\% CIs in the appendix.}",
          r"\label{tab:steering}", r"\end{table*}"]
    (out / "table_steering.tex").write_text("\n".join(L) + "\n")
    with pd.option_context("display.width", 220):
        cols = [c for c in ["model", "condition", "beta", "b_aae_tok", "b_sae_tok", "lp_bias_tok", "matched_tok",
                            "aae_ctx_match", "sae_ctx_match", "aae_ppl", "sae_ppl", "DGI", "cDGI", "cDGI_stability",
                            "mmlu_acc", "gsm8k_acc"] if c in res.columns]
        print(res[cols].round(3).to_string(index=False))
        if not dl.empty:
            print("\nsteered minus base (paired):")
            print(dl.round(4).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
