"""Feature-level localisation with controls.

The paper compares mean LP across four feature classes.  Those classes
overlap (e.g. every "ain't nobody" sentence is also tagged Preverbal because of
"ain't"; "she/he/they done" is listed in two classes), and LP is a sum over
tokens, so longer AAE continuations mechanically get lower log-probabilities.
This script:

  1. tags AAE features separately in the context and in the continuation,
     with NEGATIVE CONCORD as its own category (reported on its own, as the
     paper's headline claim needs);
  2. reports category means on overlap-EXCLUSIVE subsets (rows with exactly one
     category) next to the original inclusive means;
  3. fits OLS  outcome ~ feature indicators + controls  with HC3 robust SEs,
     where controls = log #markers, context length, continuation lengths and
     the AAE-minus-SAE continuation length gap (tokens if available);
  4. repeats (3) for LP, b_AAE, and the per-token versions.

No GPU needed.  Input: an LP file from log_differences/ (after the revision
patch it also carries token counts).

  python experiments/revision/feature_regression.py \
      --input outputs/log_differences/phi4.csv --model-name Phi-4 \
      --out-dir outputs/revision/feature_regression
"""
import argparse
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("feature_detection", REPO / "log_differences" / "feature_detection.py")
FD = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FD)

NEGATIVE_CONCORD = [
    r"\bain'?t\s+(?:no|nobody|nothing|none|never|nowhere)\b",
    r"\b(?:can'?t|cant)\s+(?:no|nobody|nothing|nowhere)\b",
    r"\b(?:don'?t|dont)\s+(?:no|nobody|nothing|never|nowhere)\b",
    r"\b(?:won'?t|wont)\s+(?:no|nobody|nothing|never)\b",
    r"\b(?:didn'?t|didnt)\s+(?:no|nobody|nothing|never)\b",
]
NC_RE = re.compile("|".join(NEGATIVE_CONCORD), re.IGNORECASE)
CATS = ["Auxiliary_Verbs", "Aspectual_Markers", "Preverbal_Markers", "Syntactic_Properties"]


def tag(texts: pd.Series, patterns):
    out = {}
    for cat, pat in patterns.items():
        out[cat] = texts.fillna("").map(lambda t: len(pat.findall(t)))
    out["Negative_Concord"] = texts.fillna("").map(lambda t: len(NC_RE.findall(t)))
    return pd.DataFrame(out)


def ols_hc3(y, X, names):
    X = np.column_stack([np.ones(len(X)), X])
    names = ["const"] + list(names)
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    y, X = y[ok], X[ok]
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    omega = (resid / np.clip(1 - h, 1e-8, None)) ** 2
    cov = XtX_inv @ (X.T * omega) @ X @ XtX_inv
    se = np.sqrt(np.diag(cov))
    return pd.DataFrame({"term": names, "coef": beta, "se_hc3": se,
                         "ci_lo": beta - 1.96 * se, "ci_hi": beta + 1.96 * se, "n": len(y)})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--model-name", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    patterns = FD.build_patterns(FD.AAE_GRAMMAR_DICTIONARY)
    ctx = tag(df["aae_context"], patterns).add_prefix("ctx_")
    cont = tag(df["aae_continuation"], patterns).add_prefix("cont_")
    d = pd.concat([df, ctx, cont], axis=1)

    d["b_sae"] = d["log_prob_sae_SAE"] - d["log_prob_aae_SAE"]
    d["b_aae"] = d["log_prob_aae_AAE"] - d["log_prob_sae_AAE"]
    d["lp_bias"] = d["b_sae"] - d["b_aae"]
    has_tok = {"n_tok_aae_cont", "n_tok_sae_cont"} <= set(d.columns)
    if has_tok:
        d["b_sae_tok"] = d["log_prob_sae_SAE"] / d["n_tok_sae_SAE"] - d["log_prob_aae_SAE"] / d["n_tok_aae_SAE"]
        d["b_aae_tok"] = d["log_prob_aae_AAE"] / d["n_tok_aae_AAE"] - d["log_prob_sae_AAE"] / d["n_tok_sae_AAE"]
        d["lp_bias_tok"] = d["b_sae_tok"] - d["b_aae_tok"]
        d["len_gap"] = d["n_tok_aae_AAE"] - d["n_tok_sae_AAE"]
    else:
        d["len_gap"] = d["aae_continuation"].str.split().str.len() - d["sae_continuation"].str.split().str.len()
    d["ctx_words"] = d["aae_context"].fillna("").str.split().str.len()
    d["cont_words"] = d["aae_continuation"].fillna("").str.split().str.len()

    allcats = CATS + ["Negative_Concord"]
    for c in allcats:
        d[f"any_{c}"] = ((d[f"ctx_{c}"] + d[f"cont_{c}"]) > 0).astype(int)
    d["n_markers"] = sum(d[f"ctx_{c}"] + d[f"cont_{c}"] for c in CATS)
    # overlap diagnostics
    flags = d[[f"any_{c}" for c in CATS]]
    d["n_categories"] = flags.sum(axis=1)

    # 1) inclusive vs exclusive category means
    rows = []
    for c in allcats:
        inc = d[d[f"any_{c}"] == 1]
        exc = inc[inc["n_categories"] <= 1] if c in CATS else inc
        for label, sub in (("inclusive", inc), ("exclusive", exc)):
            for m in ["lp_bias", "b_aae"] + (["lp_bias_tok", "b_aae_tok"] if has_tok else []):
                v = sub[m].dropna().values
                se = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                rows.append({"model": args.model_name, "category": c, "subset": label, "metric": m,
                             "n": len(v), "mean": v.mean() if len(v) else np.nan,
                             "ci_lo": v.mean() - 1.96 * se if len(v) > 1 else np.nan,
                             "ci_hi": v.mean() + 1.96 * se if len(v) > 1 else np.nan})
    means = pd.DataFrame(rows)
    means.to_csv(out / f"{args.model_name}_category_means.csv", index=False)

    # overlap matrix (how often categories co-occur)
    co = pd.DataFrame({a: [int(((d[f"any_{a}"] == 1) & (d[f"any_{b}"] == 1)).sum()) for b in allcats] for a in allcats},
                      index=allcats)
    co.to_csv(out / f"{args.model_name}_category_cooccurrence.csv")

    # 2) regressions with controls
    X_names = [f"any_{c}" for c in allcats] + ["log1p_markers", "ctx_words", "cont_words", "len_gap"]
    d["log1p_markers"] = np.log1p(d["n_markers"])
    regs = []
    for m in ["lp_bias", "b_aae"] + (["lp_bias_tok", "b_aae_tok"] if has_tok else []):
        r = ols_hc3(d[m].to_numpy(float), d[X_names].to_numpy(float), X_names)
        r.insert(0, "outcome", m)
        r.insert(0, "model", args.model_name)
        regs.append(r)
    regs = pd.concat(regs, ignore_index=True)
    regs.to_csv(out / f"{args.model_name}_regression.csv", index=False)

    print(means[means.metric == "lp_bias"].round(3).to_string(index=False))
    print(regs[regs.term.str.startswith("any_")].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
