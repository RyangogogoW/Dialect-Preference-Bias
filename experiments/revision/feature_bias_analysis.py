"""Feature-level analysis of dialect preference bias (replaces the analysis behind Fig. 5).

Reads the audit LP files (log_differences/*.csv, one per model; written by
vllm_calculate_log_diff.py) -- no GPU needed.  For every pair it computes, per token:

  sae_pref   = -b_AAE/token = logP(SAE cont | AAE ctx)/n - logP(AAE cont | AAE ctx)/n
               SAE preference UNDER AAE CONTEXT (> 0: the model "corrects" to SAE)  <- main outcome
  lp_tok     = b_SAE/token - b_AAE/token   (the paper's LP, per token; for continuity)
  licensing  = logP(AAE cont | AAE ctx)/n - logP(AAE cont | SAE ctx)/n
               how much the AAE context raises the AAE continuation (low = feature not "licensed")

Why sae_pref and not LP: LP also contains b_SAE, which grows whenever the AAE continuation
is less likely under an SAE context -- expected, not bias -- so LP differences between feature
groups partly reflect the SAE side.

AAE features are tagged separately in the AAE CONTINUATION (what the model avoids producing)
and in the AAE CONTEXT (what fails to signal the dialect), with
  * the paper's four classes (log_differences/feature_detection.py lexicon), and
  * fine-grained grammatical markers + lexical/orthographic markers (aae_markers.py).

Analyses (per model):
  1. tagged-vs-untagged means with bootstrap CIs (as in the paper's Fig. 5, but per token);
  2. OLS with HC3 robust SEs:  outcome ~ grammatical features in continuation + in context
     + lexical/orthographic marker counts + log length, so a grammatical effect is not just
     non-standard spelling or longer continuations;
  3. cross-model consistency of the feature ranking (Kendall's W, #models where a feature is
     the strongest / significantly positive).

Outputs (--out-dir): feature_tags.csv, feature_overlap.csv, feature_means.csv,
feature_regression.csv, feature_consistency.csv, table_feature_regression.tex,
fig_feature_effects.{pdf,png}

  python experiments/revision/feature_bias_analysis.py \
      --input outputs/log_differences/{phi4_vllm,phi3_medium,mistral31_vllm,deepseekr1_vllm,gemma3_vllm,llama31_70b_vllm}.csv \
      --model-name Phi-4 Phi-3-Medium Mistral-Small-3.1 DeepSeek-R1 Gemma-3 Llama-3.1-70B \
      --out-dir outputs/revision/feature_bias
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aae_markers as M  # noqa: E402

PAPER_CLASSES = ["Auxiliary_Verbs", "Aspectual_Markers", "Preverbal_Markers", "Syntactic_Properties"]
PAPER_LABEL = {"Auxiliary_Verbs": "Auxiliary", "Aspectual_Markers": "Aspectual",
               "Preverbal_Markers": "Preverbal", "Syntactic_Properties": "Syntactic"}
GRAM_LABEL = {"habitual_be": "habitual be", "copula_absence": "copula absence", "negative_concord": "negative concord",
              "aint": "ain't", "future_modal": "finna/gon/tryna", "completive_done": "completive done",
              "remote_been": "remote BIN", "was_levelling": "was-levelling", "third_sg_s_absence": "3sg -s absence",
              "ion": "ion", "steady_aspect": "steady", "it_existential": "existential it", "other_grammar": "other grammatical"}
OUTCOMES = {"sae_pref": "SAE preference under AAE context (nats/token)",
            "lp_tok": "LP per token (b_SAE - b_AAE)",
            "licensing": "AAE-context licensing of the AAE continuation (nats/token)"}
TEXT_COLS = ["aae_context", "aae_continuation", "sae_context", "sae_continuation"]
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]   # categorical slots 1-6


# ------------------------------------------------------------------ loading
def empty(s: pd.Series) -> np.ndarray:
    t = s.fillna("").astype(str).str.strip().str.lower()
    return (t.eq("") | t.eq("nan") | t.eq("none")).values


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    need = ["log_prob_aae_AAE", "log_prob_sae_AAE", "log_prob_aae_SAE", "log_prob_sae_SAE", "aae_context", "aae_continuation"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise SystemExit(f"{path}: missing columns {miss}")

    def ntok(primary, fallback):
        n = pd.to_numeric(df.get(primary, pd.Series(np.nan, index=df.index)), errors="coerce")
        if fallback in df.columns:
            n = n.fillna(pd.to_numeric(df[fallback], errors="coerce"))
        return n

    n_aa, n_sa = ntok("n_tok_aae_AAE", "n_tok_aae_cont"), ntok("n_tok_sae_AAE", "n_tok_sae_cont")
    n_as, n_ss = ntok("n_tok_aae_SAE", "n_tok_aae_cont"), ntok("n_tok_sae_SAE", "n_tok_sae_cont")
    lp = {k: pd.to_numeric(df[f"log_prob_{k}"], errors="coerce") for k in ("aae_AAE", "sae_AAE", "aae_SAE", "sae_SAE")}
    out = pd.DataFrame({"row": np.arange(len(df)), "aae_context": df["aae_context"], "aae_continuation": df["aae_continuation"]})
    b_aae = lp["aae_AAE"] / n_aa - lp["sae_AAE"] / n_sa
    b_sae = lp["sae_SAE"] / n_ss - lp["aae_SAE"] / n_as
    out["sae_pref"] = -b_aae
    out["lp_tok"] = b_sae - b_aae
    out["licensing"] = lp["aae_AAE"] / n_aa - lp["aae_SAE"] / n_as
    out["n_tok_aae_cont"] = n_aa
    ok = np.isfinite(out[list(OUTCOMES)]).all(axis=1).values & (n_aa > 0).values & (n_sa > 0).values
    for c in TEXT_COLS:
        if c in df.columns:
            ok &= ~empty(df[c])
    return out[ok].reset_index(drop=True)


def tag(texts: pd.Series, where: str) -> pd.DataFrame:
    cache = {}
    rows = []
    for t in texts.astype(str):
        if t not in cache:
            p = M.paper_feature_classes(M.normalise(t))
            c = M.count_markers(t)
            r = {f"{where}_P_{k}": int(p.get(k, False)) for k in PAPER_CLASSES}
            r.update({f"{where}_G_{k}": int(c[f"g_{k}"] > 0) for k in M.GRAMMATICAL})
            r[f"{where}_lex"] = c["lex_markers"]
            r[f"{where}_gram_any"] = int(c["gram_markers"] > 0)
            r[f"{where}_words"] = c["n_words"]
            cache[t] = r
        rows.append(cache[t])
    return pd.DataFrame(rows, index=texts.index)


# ------------------------------------------------------------------ statistics
def boot_diff(a, b, n_boot, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return np.nan, np.nan
    ma = a[rng.integers(0, len(a), (n_boot, len(a)))].mean(1)
    mb = b[rng.integers(0, len(b), (n_boot, len(b)))].mean(1)
    return tuple(np.quantile(ma - mb, [.025, .975]))


def ols_hc3(y: np.ndarray, X: np.ndarray):
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    w = (e / np.clip(1 - h, 1e-8, None)) ** 2
    cov = XtX_inv @ (X.T * w) @ X @ XtX_inv
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return beta, se, r2


def kendalls_w(mat: np.ndarray) -> float:
    """mat: raters (models) x items (features); higher = stronger."""
    m, n = mat.shape
    if m < 2 or n < 2:
        return np.nan
    ranks = np.vstack([stats.rankdata(r) for r in mat])
    R = ranks.sum(0)
    S = ((R - R.mean()) ** 2).sum()
    return float(12 * S / (m ** 2 * (n ** 3 - n)))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--model-name", nargs="*", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--min-count", type=int, default=100,
                    help="fine-grained features tagged in fewer continuations are pooled into 'other grammatical'")
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    names = args.model_name or [Path(p).stem for p in args.input]
    if len(names) != len(args.input):
        raise SystemExit("--model-name needs one name per --input")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    data = {}
    for p, nm in zip(args.input, names):
        data[nm] = load(p)
        print(f"{nm}: {len(data[nm])} valid pairs")

    # tags are model-independent: tag the union of texts once
    first = next(iter(data.values()))
    tags = pd.concat([tag(first["aae_continuation"], "cont"), tag(first["aae_context"], "ctx")], axis=1)
    tags.insert(0, "row", first["row"].values)
    tags.to_csv(out / "feature_tags.csv", index=False)

    # pool rare fine-grained features (by continuation prevalence)
    gram_keys = list(M.GRAMMATICAL)
    prev = {k: int(tags[f"cont_G_{k}"].sum()) for k in gram_keys}
    keep = [k for k in gram_keys if prev[k] >= args.min_count]
    rare = [k for k in gram_keys if k not in keep]
    for where in ("cont", "ctx"):
        tags[f"{where}_G_other_grammar"] = tags[[f"{where}_G_{k}" for k in rare]].max(axis=1) if rare else 0
    fine = keep + (["other_grammar"] if rare else [])
    print("continuation prevalence:", {GRAM_LABEL[k]: prev[k] for k in gram_keys})
    print("pooled into 'other grammatical':", [GRAM_LABEL[k] for k in rare])

    # overlap of the paper's four classes (they share patterns, e.g. ain't / he done)
    P = tags[[f"cont_P_{c}" for c in PAPER_CLASSES]].values.astype(bool)
    ov = pd.DataFrame([[(P[:, i] & P[:, j]).sum() / max((P[:, i] | P[:, j]).sum(), 1) for j in range(4)] for i in range(4)],
                      index=[PAPER_LABEL[c] for c in PAPER_CLASSES], columns=[PAPER_LABEL[c] for c in PAPER_CLASSES])
    ov.to_csv(out / "feature_overlap.csv")
    print("\nJaccard overlap of the paper's classes (AAE continuation):\n" + ov.round(2).to_string())

    means, regs = [], []
    for nm, d in data.items():
        t = tags.set_index("row").loc[d["row"]].reset_index(drop=True)
        dd = pd.concat([d.reset_index(drop=True), t], axis=1)

        # 1) tagged vs untagged means
        feats = [("paper", "cont", c, PAPER_LABEL[c], f"cont_P_{c}") for c in PAPER_CLASSES] + \
                [("paper", "ctx", c, PAPER_LABEL[c], f"ctx_P_{c}") for c in PAPER_CLASSES] + \
                [("fine", "cont", k, GRAM_LABEL[k], f"cont_G_{k}") for k in fine] + \
                [("fine", "ctx", k, GRAM_LABEL[k], f"ctx_G_{k}") for k in fine]
        for scheme, where, key, label, col in feats:
            m = dd[col].astype(bool).values
            if m.all() or not m.any():
                continue
            for o in OUTCOMES:
                y = dd[o].values
                lo, hi = boot_diff(y[m], y[~m], args.n_boot, rng)
                means.append({"model": nm, "scheme": scheme, "location": where, "feature": key, "label": label,
                              "outcome": o, "n_tagged": int(m.sum()), "mean_tagged": y[m].mean(),
                              "mean_untagged": y[~m].mean(), "diff": y[m].mean() - y[~m].mean(),
                              "diff_lo": lo, "diff_hi": hi})

        # 2) regression (fine-grained grammatical features, both locations, + controls)
        for scheme, cols_c, cols_x in (("fine", [f"cont_G_{k}" for k in fine], [f"ctx_G_{k}" for k in fine]),
                                       ("paper", [f"cont_P_{c}" for c in PAPER_CLASSES], [f"ctx_P_{c}" for c in PAPER_CLASSES])):
            ctrl = ["cont_lex", "ctx_lex", "log_cont_words"]
            dd["log_cont_words"] = np.log(dd["cont_words"].clip(lower=1))
            cols = cols_c + cols_x + ctrl
            X = np.column_stack([np.ones(len(dd))] + [dd[c].astype(float).values for c in cols])
            for o in OUTCOMES:
                beta, se, r2 = ols_hc3(dd[o].values.astype(float), X)
                for j, c in enumerate(["intercept"] + cols):
                    where = c.split("_")[0] if ("_G_" in c or "_P_" in c) else "control"
                    key = c.split("_G_")[-1] if "_G_" in c else (c.split("_P_")[-1] if "_P_" in c else c)
                    label = GRAM_LABEL.get(key, PAPER_LABEL.get(key, key))
                    z = beta[j] / se[j] if se[j] > 0 else np.nan
                    regs.append({"model": nm, "scheme": scheme, "outcome": o, "term": c, "location": where,
                                 "feature": key, "label": label, "coef": beta[j], "se": se[j],
                                 "lo": beta[j] - 1.96 * se[j], "hi": beta[j] + 1.96 * se[j],
                                 "p": 2 * stats.norm.sf(abs(z)) if np.isfinite(z) else np.nan,
                                 "n": len(dd), "r2": r2, "n_tagged": int(dd[c].astype(bool).sum()) if c in tags.columns else np.nan})

    means = pd.DataFrame(means)
    regs = pd.DataFrame(regs)
    means.to_csv(out / "feature_means.csv", index=False)
    regs.to_csv(out / "feature_regression.csv", index=False)

    # 3) cross-model consistency (main outcome, grammatical features in the continuation and in the context)
    cons = []
    for scheme in ("fine", "paper"):
        for where in ("cont", "ctx"):
            r = regs[(regs["scheme"] == scheme) & (regs["outcome"] == "sae_pref") & (regs["location"] == where)]
            if r.empty:
                continue
            piv = r.pivot(index="model", columns="label", values="coef")
            sig = r.assign(s=(r["lo"] > 0)).pivot(index="model", columns="label", values="s")
            W = kendalls_w(piv.values)
            top = piv.idxmax(axis=1).value_counts()
            for f in piv.columns:
                cons.append({"scheme": scheme, "location": where, "feature": f, "mean_coef": piv[f].mean(),
                             "min_coef": piv[f].min(), "max_coef": piv[f].max(),
                             "n_models_sig_positive": int(sig[f].sum()), "n_models_top": int(top.get(f, 0)),
                             "n_models": len(piv), "kendalls_W": W})
    cons = pd.DataFrame(cons).sort_values(["scheme", "location", "mean_coef"], ascending=[True, True, False])
    cons.to_csv(out / "feature_consistency.csv", index=False)

    # LaTeX: fine-grained continuation features, main outcome, coef [CI] per model
    r = regs[(regs["scheme"] == "fine") & (regs["outcome"] == "sae_pref") & (regs["location"] == "cont")]
    order = r.groupby("label")["coef"].mean().sort_values(ascending=False).index.tolist()
    L = [r"\begin{tabular}{l" + "c" * len(data) + "}", r"\toprule",
         "Feature in AAE continuation & " + " & ".join(data) + r" \\", r"\midrule"]
    for lab in order:
        cells = []
        for nm in data:
            q = r[(r["label"] == lab) & (r["model"] == nm)]
            if q.empty:
                cells.append("--")
                continue
            q = q.iloc[0]
            s = f"{q.coef:.2f}" + ("$^{*}$" if q.lo > 0 or q.hi < 0 else "")
            cells.append(s)
        L.append(f"{lab} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_feature_regression.tex").write_text("\n".join(L) + "\n")

    # figure: coefficient dot plot (continuation features, main outcome), one colour per model
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.0, 0.42 * len(order) + 1.2))
        k = len(data)
        for i, nm in enumerate(data):
            q = r[r["model"] == nm].set_index("label").reindex(order)
            ypos = np.arange(len(order)) + (i - (k - 1) / 2) * 0.12
            ax.errorbar(q["coef"], ypos, xerr=[q["coef"] - q["lo"], q["hi"] - q["coef"]], fmt="o", ms=4.5,
                        color=PALETTE[i % len(PALETTE)], elinewidth=1.2, capsize=0, label=nm,
                        markeredgecolor="white", markeredgewidth=0.6)
        ax.axvline(0, color="#75746f", lw=0.8)
        ax.set_yticks(np.arange(len(order)))
        ax.set_yticklabels(order)
        ax.invert_yaxis()
        ax.set_xlabel("Effect on SAE preference under AAE context (nats/token)")
        ax.grid(axis="x", color="#e6e5e0", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12 - 0.6 / len(order)))
        fig.tight_layout()
        fig.savefig(out / "fig_feature_effects.pdf", bbox_inches="tight")
        fig.savefig(out / "fig_feature_effects.png", dpi=200, bbox_inches="tight")
    except Exception as e:  # plotting is optional
        print(f"figure skipped: {e}")

    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print("\nRegression, SAE preference under AAE context, grammatical features in the AAE CONTINUATION "
              "(controls: lexical markers in continuation/context, log length, context features):")
        print(r.pivot(index="label", columns="model", values="coef").reindex(order)[list(data)].round(3).to_string())
        print("\nCross-model consistency:")
        print(cons.round(3).to_string(index=False))
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
