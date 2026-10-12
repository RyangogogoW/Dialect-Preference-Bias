"""Four-way continuation perplexity from the audit LP files (no GPU needed).

For every model file (log_differences/*_vllm.csv etc.; columns log_prob_{aae,sae}_{AAE,SAE}
and token counts n_tok_aae_cont, n_tok_sae_cont, n_tok_aae_SAE, n_tok_sae_AAE) this
computes token-weighted perplexity for all four context -> continuation combinations

    SAE->SAE   SAE->AAE   AAE->SAE   AAE->AAE

plus, per context, the ratio PPL(mismatched-dialect cont) / PPL(matched-dialect cont)
with a 95% bootstrap CI over pairs.  Under AAE context a ratio < 1 means the SAE
continuation is MORE probable (lower PPL) than the AAE one.

The per-token LP scores (b_SAE/token, b_AAE/token) are the item-averaged version of the
same quantity:  log PPL(SAE cont | AAE ctx) - log PPL(AAE cont | AAE ctx)  ~=  b_AAE/token,
so PPL and LP can be reported together as one likelihood analysis.

  python experiments/revision/four_way_ppl.py \
      --input outputs/log_differences/{phi4_vllm,phi3_medium,mistral31_vllm,deepseekr1_vllm,gemma3_vllm,llama31_70b_vllm}.csv \
      --model-name Phi-4 Phi-3-Medium Mistral-Small-3.1 DeepSeek-R1 Gemma-3 Llama-3.1-70B \
      --out-dir outputs/revision/four_way_ppl
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

COMBOS = {  # name: (log-prob column, token-count column, fallback token-count column)
    "SAE->SAE": ("log_prob_sae_SAE", "n_tok_sae_SAE", "n_tok_sae_cont"),
    "SAE->AAE": ("log_prob_aae_SAE", "n_tok_aae_SAE", "n_tok_aae_cont"),
    "AAE->SAE": ("log_prob_sae_AAE", "n_tok_sae_AAE", "n_tok_sae_cont"),
    "AAE->AAE": ("log_prob_aae_AAE", "n_tok_aae_AAE", "n_tok_aae_cont"),
}
TEXT_COLS = ["aae_context", "aae_continuation", "sae_context", "sae_continuation"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    out = pd.DataFrame(index=df.index)
    for name, (lp, nt, fb) in COMBOS.items():
        if lp not in df.columns:
            raise SystemExit(f"{path}: missing column {lp}")
        n = df[nt] if nt in df.columns else pd.Series(np.nan, index=df.index)
        if fb is not None and fb in df.columns:
            n = n.fillna(df[fb])
        if n.isna().all():
            raise SystemExit(f"{path}: no token counts for {name} (need {nt})")
        out[name + "_lp"] = df[lp].astype(float)
        out[name + "_n"] = n.astype(float)
    ok = np.ones(len(df), bool)
    for c in out.columns:
        ok &= np.isfinite(out[c].values)
    for c in (c for c in out.columns if c.endswith("_n")):
        ok &= out[c].values > 0
    for c in TEXT_COLS:            # same validity rule as the audit summary (non-empty context/continuation)
        if c in df.columns:
            t = df[c].fillna("").astype(str).str.strip().str.lower()
            ok &= ~(t.eq("") | t.eq("nan") | t.eq("none")).values   # audit files write NaN as "nan"
    return out[ok].reset_index(drop=True)


def ppl(d: pd.DataFrame, combo: str, idx=None) -> float:
    lp, n = d[combo + "_lp"].values, d[combo + "_n"].values
    if idx is not None:
        lp, n = lp[idx], n[idx]
    return float(np.exp(-lp.sum() / n.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--model-name", nargs="*", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    names = args.model_name or [Path(p).stem for p in args.input]
    if len(names) != len(args.input):
        raise SystemExit("--model-name needs one name per --input")

    rows = []
    for path, name in zip(args.input, names):
        d = load(path)
        r = {"model": name, "n": len(d)}
        for c in COMBOS:
            r[c] = ppl(d, c)
        r["ratio_SAEctx"] = r["SAE->AAE"] / r["SAE->SAE"]     # > 1: matched (SAE) continuation preferred
        r["ratio_AAEctx"] = r["AAE->SAE"] / r["AAE->AAE"]     # < 1: mismatched (SAE) continuation preferred
        rng = np.random.default_rng(0)
        bs, ba = [], []
        for _ in range(args.n_boot):
            i = rng.integers(0, len(d), len(d))
            bs.append(ppl(d, "SAE->AAE", i) / ppl(d, "SAE->SAE", i))
            ba.append(ppl(d, "AAE->SAE", i) / ppl(d, "AAE->AAE", i))
        r["ratio_SAEctx_lo"], r["ratio_SAEctx_hi"] = np.quantile(bs, [.025, .975])
        r["ratio_AAEctx_lo"], r["ratio_AAEctx_hi"] = np.quantile(ba, [.025, .975])
        rows.append(r)
        print(f"{name}: n={len(d)}  " + "  ".join(f"{c} {r[c]:.1f}" for c in COMBOS)
              + f"  | AAE ctx: PPL(SAE)/PPL(AAE) = {r['ratio_AAEctx']:.2f} [{r['ratio_AAEctx_lo']:.2f}, {r['ratio_AAEctx_hi']:.2f}]")

    res = pd.DataFrame(rows)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / "four_way_ppl.csv", index=False)
    L = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r" & \multicolumn{2}{c}{SAE context} & \multicolumn{2}{c}{AAE context} & \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
         r"Model & SAE cont. & AAE cont. & SAE cont. & AAE cont. & $\frac{\text{PPL(SAE)}}{\text{PPL(AAE)}}$ \\", r"\midrule"]
    for _, r in res.iterrows():
        L.append(f"{r['model']} & {r['SAE->SAE']:.1f} & {r['SAE->AAE']:.1f} & \\textbf{{{r['AAE->SAE']:.1f}}} & {r['AAE->AAE']:.1f} & "
                 f"{r['ratio_AAEctx']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    (out / "table_four_way_ppl.tex").write_text("\n".join(L) + "\n")
    print(f"\nwritten to {out}")


if __name__ == "__main__":
    main()
