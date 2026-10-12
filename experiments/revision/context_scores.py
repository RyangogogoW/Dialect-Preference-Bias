"""Report b_SAE and b_AAE separately from files that
ALREADY exist -- no GPU needed.

Accepted inputs (format is auto-detected):
  * bias_layer/bias_steering.py  -> per_sample_steering_results.csv
      (one row per example x scope x beta; beta=0 is the unsteered model)
  * log_differences/*calculate_log_diff.py -> audit LP file
      (log_prob_{aae,sae}_{SAE,AAE} columns)
  * experiments/revision/*       -> test_per_sample.csv

For every (variant, beta) it prints mean b_SAE, b_AAE, LP = b_SAE - b_AAE, the
matched score b_SAE + b_AAE, per-token versions when token counts are present,
and the share of examples with dialect-matched preference in each context,
all with 95% bootstrap CIs.  If b_SAE drops while b_AAE rises, the LP
improvement is partly SAE-side degradation; the table makes this visible.

  python experiments/revision/context_scores.py \
      --input outputs/steering/phi4/per_sample_steering_results.csv \
      --output outputs/revision/context_scores_phi4.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from revision_common import summarize  # noqa: E402  (imports bias_layer helpers lazily-safe)


def to_common(df: pd.DataFrame) -> pd.DataFrame:
    if "logprob_aae_given_aae_context" in df.columns:          # bias_steering.py
        out = pd.DataFrame({
            "row_index": df["row_index"],
            "variant": df.get("scope", "steering"),
            "beta": df["beta"],
            "lp_aae_given_aae": df["logprob_aae_given_aae_context"],
            "lp_sae_given_aae": df["logprob_sae_given_aae_context"],
            "lp_aae_given_sae": df["logprob_aae_given_sae_context"],
            "lp_sae_given_sae": df["logprob_sae_given_sae_context"],
            "n_tok_aae_cont": df.get("token_count_aae_cont", np.nan),
            "n_tok_sae_cont": df.get("token_count_sae_cont", np.nan),
        })
        # the unsteered model is beta == 0 regardless of scope
        out.loc[out["beta"] == 0, "variant"] = "base"
        out = out.drop_duplicates(subset=["row_index", "variant", "beta"])
        return out
    if "log_prob_aae_AAE" in df.columns:                       # audit LP files
        return pd.DataFrame({
            "row_index": df.get("row_index", pd.Series(range(len(df)))),
            "variant": "audit", "beta": 0.0,
            "lp_aae_given_aae": df["log_prob_aae_AAE"],
            "lp_sae_given_aae": df["log_prob_sae_AAE"],
            "lp_aae_given_sae": df["log_prob_aae_SAE"],
            "lp_sae_given_sae": df["log_prob_sae_SAE"],
            "n_tok_aae_cont": df.get("n_tok_aae_cont", np.nan),
            "n_tok_sae_cont": df.get("n_tok_sae_cont", np.nan),
            "n_tok_aae_given_sae": df.get("n_tok_aae_SAE", np.nan),
            "n_tok_sae_given_aae": df.get("n_tok_sae_AAE", np.nan),
        })
    if "lp_aae_given_aae" in df.columns:                       # revision outputs
        return df
    raise SystemExit("Unrecognised input format")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", nargs="+", required=True)
    ap.add_argument("--model-name", nargs="*", default=None, help="one label per input file")
    ap.add_argument("--output", required=True)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()

    frames = []
    for i, path in enumerate(args.input):
        d = to_common(pd.read_csv(path))
        d["model"] = args.model_name[i] if args.model_name else Path(path).parent.name
        d["source"] = Path(path).name
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    summ = summarize(df, group_cols=("model", "source", "variant", "beta"), n_boot=args.n_boot)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    summ.to_csv(args.output, index=False)
    cols = ["model", "source", "variant", "beta", "n", "b_sae", "b_aae", "lp_bias", "matched_score",
            "lp_bias_tok", "matched_tok", "sae_ctx_match", "aae_ctx_match", "both_mismatch"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summ[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
