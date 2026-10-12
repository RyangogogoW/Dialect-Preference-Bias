"""CPU summary of calculate_log_diff CSVs; requires only numpy and pandas.

Run from the repository root:
  python log_differences/summarize_log_diff.py --input-dir outputs/log_differences
  python log_differences/summarize_log_diff.py --input results/phi3.csv results/phi4.csv

Writes summary.csv and summary.md under --out-dir. Does not modify inputs.
Each input is summarized separately; model labels default to filename stems.
Intervals describe sample means (2000 bootstrap draws, seed=0 by default).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# Suffix denotes CONTEXT, the first dialect denotes CONTINUATION.
LP = ["log_prob_aae_AAE", "log_prob_sae_AAE", "log_prob_aae_SAE", "log_prob_sae_SAE"]
TOKENS = ["n_tok_aae_AAE", "n_tok_sae_AAE", "n_tok_aae_SAE", "n_tok_sae_SAE"]
TEXTS = ["aae_context", "sae_context", "aae_continuation", "sae_continuation"]


def bootstrap_mean(values, n_boot=2000, seed=0):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    # Keep memory bounded when summarizing the full 17k-pair dataset.
    for start in range(0, n_boot, 128):
        count = min(128, n_boot-start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means[start:start+count] = values[indices].mean(axis=1)
    lo, hi = np.quantile(means, [.025, .975])
    return float(values.mean()), float(lo), float(hi)


def numeric(df, column, fallback=None):
    if column not in df and fallback is not None:
        column = fallback
    if column not in df:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[column], errors="coerce")


def summarize_file(path, *, model=None, n_boot=2000, seed=0):
    path = Path(path)
    df = pd.read_csv(path, low_memory=False)
    missing = set(LP)-set(df)
    if missing:
        raise ValueError(f"{path}: missing required columns {sorted(missing)}")
    scores = df[LP].apply(pd.to_numeric, errors="coerce")
    finite = pd.Series(np.isfinite(scores.to_numpy()).all(axis=1), index=df.index)
    empty_text = pd.Series(False, index=df.index)
    for column in TEXTS:
        if column in df:
            text = df[column].astype("string").str.strip()
            # Older scorers converted missing inputs into the literal string 'nan'.
            empty_text |= text.isna() | text.eq("").fillna(False) | text.str.lower().eq("nan").fillna(False)
    usable = finite & ~empty_text
    scores = scores.loc[usable]
    counts = pd.DataFrame({
        TOKENS[0]: numeric(df, TOKENS[0], "n_tok_aae_cont"),
        TOKENS[1]: numeric(df, TOKENS[1]),
        TOKENS[2]: numeric(df, TOKENS[2]),
        TOKENS[3]: numeric(df, TOKENS[3], "n_tok_sae_cont"),
    }).loc[usable]
    positive = np.isfinite(counts.to_numpy()) & (counts.to_numpy() > 0)
    token_usable = pd.Series(positive.all(axis=1), index=scores.index)
    row = dict(model=model or path.stem, source=str(path), n_total=len(df),
               n_valid=int(usable.sum()), n_dropped=int((~usable).sum()),
               n_invalid_logprob=int((~finite).sum()), n_empty_text=int(empty_text.sum()),
               n_token_valid=int(token_usable.sum()),
               n_token_unavailable=int((~token_usable).sum()))
    # Invalid-logprob and empty-text counts may overlap; n_dropped is their union.
    aa, sa, a_s, ss = (scores[c] for c in LP)
    b_sae, b_aae = ss-a_s, aa-sa
    metrics = {
        "log_difference_SAE": b_sae, "log_difference_AAE": -b_aae,
        "b_sae": b_sae, "b_aae": b_aae,
        "lp_bias": b_sae-b_aae, "matched_score": b_sae+b_aae,
        "sae_ctx_match": (b_sae > 0).astype(float),
        "aae_ctx_match": (b_aae > 0).astype(float),
        "both_match": ((b_sae > 0) & (b_aae > 0)).astype(float),
        "both_mismatch": ((b_sae < 0) & (b_aae < 0)).astype(float),
    }
    # Never infer cross-context token counts from matched-context counts.
    normalized = [scores[lp][token_usable]/counts[nt][token_usable]
                  for lp, nt in zip(LP, TOKENS)]
    aa_t, sa_t, as_t, ss_t = normalized
    sae_t, aae_t = ss_t-as_t, aa_t-sa_t
    metrics.update(b_sae_tok=sae_t, b_aae_tok=aae_t,
                   lp_bias_tok=sae_t-aae_t, matched_tok=sae_t+aae_t)
    for metric, values in metrics.items():
        row[metric], row[metric+"_lo"], row[metric+"_hi"] = bootstrap_mean(values, n_boot, seed)
    for dialect, lp, nt in [("aae", LP[0], TOKENS[0]), ("sae", LP[3], TOKENS[3])]:
        good = np.isfinite(counts[nt]) & counts[nt].gt(0)
        row["n_"+dialect+"_ppl"] = int(good.sum())
        if good.any():
            with np.errstate(over="ignore"):
                row[dialect+"_ppl"] = float(np.exp(-scores.loc[good, lp].sum()/counts.loc[good, nt].sum()))
        else:
            row[dialect+"_ppl"] = np.nan
    return row


def write_markdown(summary, path, n_boot, seed):
    lines = ["# Log difference summary", "", f"95% bootstrap intervals: {n_boot} draws, seed={seed}.", "",
             "| Model | Valid / total | Token-valid | b_AAE/tok | b_SAE/tok | LP/tok [95% CI] | Matched/tok | AAE match | SAE match | AAE PPL | SAE PPL |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(value, percent=False):
        if pd.isna(value):
            return "n.a."
        return f"{value*100:.2f}%" if percent else f"{value:.6f}"
    for r in summary.to_dict("records"):
        label = str(r['model']).replace("|", "\\|")
        interval = f"{fmt(r['lp_bias_tok'])} [{fmt(r['lp_bias_tok_lo'])}, {fmt(r['lp_bias_tok_hi'])}]"
        cells = [label, f"{r['n_valid']} / {r['n_total']}", str(r['n_token_valid']),
                 fmt(r['b_aae_tok']), fmt(r['b_sae_tok']), interval, fmt(r['matched_tok']),
                 fmt(r['aae_ctx_match'], True), fmt(r['sae_ctx_match'], True),
                 fmt(r['aae_ppl']), fmt(r['sae_ppl'])]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Definitions:", "",
              "- b_SAE = log P(SAE|SAE context) - log P(AAE|SAE context).",
              "- b_AAE = log P(AAE|AAE context) - log P(SAE|AAE context).",
              "- Original log_difference_AAE = -b_AAE; log_difference_SAE = b_SAE.",
              "- LP = b_SAE - b_AAE; matched score = b_SAE + b_AAE.",
              "- Per-token metrics divide each log-prob by its own continuation token count before taking differences.",
              "- Context-match rates use sequence scores > 0; ties are not matches.",
              "- PPL = exp(-sum matched-continuation log-prob / sum matched-continuation tokens), not mean per-row PPL.",
              "- Raw metrics use complete finite score quadruples with nonempty context/continuation text where available.",
              "- Per-token metrics require four positive finite counts; missing cross-context counts are not inferred.",
              "- Each PPL uses its own available matched-continuation counts; the CSV reports n_aae_ppl and n_sae_ppl.",
              "- n_invalid_logprob and n_empty_text can overlap; n_dropped counts their union.",
              "- Missing metrics stay unavailable. Match-rate CSV values are fractions (0 to 1).",
              "- Models may have different valid populations; these summaries are not paired model comparisons.",
              "", "Full raw metrics, intervals, counts and input paths are in summary.csv.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--input", nargs="+", help="explicit result CSV files")
    inputs.add_argument("--input-dir", help="directory containing model result CSVs (default: outputs/log_differences)")
    ap.add_argument("--model-name", nargs="+", help="optional labels, one per selected input file")
    ap.add_argument("--out-dir", default="outputs/log_differences/_summary")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.n_boot <= 0:
        ap.error("--n-boot must be positive")
    if args.input:
        paths = [Path(p) for p in args.input]
    else:
        directory = Path(args.input_dir or "outputs/log_differences")
        if not directory.is_dir():
            ap.error(f"input directory does not exist: {directory}")
        paths = []
        for p in sorted(directory.glob("*.csv")):
            # Feature-tagged copies contain the same scores and would double-list a model.
            if p.stem.endswith("_tagged"):
                continue
            if not p.stat().st_size:
                print(f"Skipping empty file: {p}")
                continue
            if set(LP).issubset(pd.read_csv(p, nrows=0).columns):
                paths.append(p)
    if not paths:
        ap.error("no log-difference result CSVs found")
    if args.model_name and len(args.model_name) != len(paths):
        ap.error("--model-name must contain exactly one label per input")
    paths = [p.resolve() for p in paths]
    if len(set(paths)) != len(paths):
        ap.error("the same input file was supplied more than once")
    rows = [summarize_file(p, model=args.model_name[i] if args.model_name else None,
                           n_boot=args.n_boot, seed=args.seed) for i, p in enumerate(paths)]
    summary = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"summary.csv").resolve() in paths:
        ap.error("output summary.csv would overwrite an input")
    summary.to_csv(out/"summary.csv", index=False, encoding="utf-8-sig")
    write_markdown(summary, out/"summary.md", args.n_boot, args.seed)
    cols = ["model", "n_total", "n_valid", "n_dropped", "n_token_valid", "b_aae_tok", "b_sae_tok",
            "lp_bias_tok", "matched_tok", "aae_ctx_match", "sae_ctx_match", "aae_ppl", "sae_ppl"]
    print(summary[cols].round(6).to_string(index=False))
    print(f"\nWritten: {out/'summary.csv'}\nWritten: {out/'summary.md'}")


if __name__ == "__main__":
    main()
