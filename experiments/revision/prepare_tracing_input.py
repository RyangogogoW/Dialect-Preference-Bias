"""Build the input file for causal tracing (bias_layer/find_biased_layer.py) from the
tracing split only.

find_biased_layer.py needs, per row:
  * aae_context / aae_continuation / sae_continuation
  * has_AAE_* flags (the paper's four feature classes, tagged on the AAE CONTEXT,
    because tracing corrupts the feature tokens of the context: --feature-source aae_context)
  * log_prob_sae_AAE / log_prob_aae_AAE: log P(SAE cont | AAE ctx), log P(AAE cont | AAE ctx)
    for THIS model (tracing keeps rows where the model prefers SAE under the AAE context).

The log-probs are taken from the fixed audit run (outputs/audit_full/log_differences/<prefix>.csv,
same row order as pairs_full_clean.csv) when it exists; otherwise they are computed here with
the same BOS-aware Hugging Face scorer used by the steering code (--model-path).

Only rows of the tracing split are written, so layer selection never sees the direction,
validation or test rows.

  python experiments/revision/prepare_tracing_input.py \
      --tracing-csv outputs/splits/tracing.csv --pairs outputs/audit_full/data/pairs_full_clean.csv \
      --audit-lp outputs/audit_full/log_differences/phi4_vllm.csv --model-path microsoft/phi-4 \
      --out outputs/causal_tracing/phi4/tracing_input.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aae_markers as M  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tracing-csv", required=True)
    ap.add_argument("--pairs", default="outputs/audit_full/data/pairs_full_clean.csv",
                    help="the file the audit LP run was scored on (gives row_index for each LP row)")
    ap.add_argument("--audit-lp", default=None, help="audit LP output for this model (optional)")
    ap.add_argument("--model-path", default=None, help="needed only when --audit-lp is missing")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tr = pd.read_csv(args.tracing_csv)
    if "row_index" not in tr.columns:
        raise SystemExit("tracing csv has no row_index (make it with make_splits.py)")
    n0 = len(tr)

    # has_AAE_* flags on the AAE context (paper lexicon)
    flags = pd.DataFrame([M.paper_feature_classes(t) for t in tr["aae_context"].astype(str)], index=tr.index)
    for c in flags.columns:
        tr[f"has_AAE_{c}"] = flags[c].values
    tr = tr[flags.any(axis=1).values].copy()
    print(f"tracing rows: {n0}; with an AAE feature in the context: {len(tr)}")

    lp = None
    if args.audit_lp and Path(args.audit_lp).exists() and Path(args.pairs).exists():
        a = pd.read_csv(args.audit_lp)
        p = pd.read_csv(args.pairs)
        if len(a) == len(p) and "row_index" in p.columns:
            a["row_index"] = p["row_index"].values
            same = (a["aae_context"].astype(str).values == p["aae_context"].astype(str).values).mean()
            if same > 0.99:
                lp = a[["row_index", "log_prob_sae_AAE", "log_prob_aae_AAE"]]
                print(f"log-probs from the audit run: {args.audit_lp}")
        if lp is None:
            print(f"WARNING: {args.audit_lp} does not line up with {args.pairs}; recomputing log-probs")
    if lp is None:
        if not args.model_path:
            raise SystemExit("no usable --audit-lp and no --model-path to compute log-probs")
        import revision_common as rc
        model, tok, spec, device = rc.load_model_and_tokenizer(
            args.model_path, device_map=args.device_map, load_in_4bit=args.load_in_4bit)
        ex = rc.build_examples(tr.reset_index(drop=True), tok, device)
        res = rc.score_examples(model, tok, spec, device, ex, rc.Intervention("base"))
        lp = pd.DataFrame({"row_index": res["row_index"], "log_prob_sae_AAE": res["lp_sae_given_aae"],
                           "log_prob_aae_AAE": res["lp_aae_given_aae"]})
        print("log-probs computed with the Hugging Face scorer")
    tr = tr.drop(columns=[c for c in ("log_prob_sae_AAE", "log_prob_aae_AAE") if c in tr.columns])
    tr = tr.merge(lp, on="row_index", how="inner")
    tr["delta_bias_aae_context"] = tr["log_prob_sae_AAE"] - tr["log_prob_aae_AAE"]
    print(f"rows where the model prefers SAE under the AAE context: {(tr['delta_bias_aae_context'] >= 0).sum()} "
          f"of {len(tr)} (these are traced)")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tr.set_index("row_index").to_csv(args.out)     # index = row_index (find_biased_layer keeps the index)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
