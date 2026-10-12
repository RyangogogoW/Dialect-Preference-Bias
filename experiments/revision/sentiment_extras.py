"""Extra discriminative diagnostics (a constant-label predictor obtains perfect
invariance; cDGI conditioning-set sizes; parse failures).

For every model with *_aae_results.csv / *_sae_results.csv / *_aae_from_sae_results.csv:
  * label distribution per input dialect (incl. ERROR / unparseable outputs)
  * parse-failure rate per dialect
  * macro-F1 and accuracy against the native-speaker sentiment labels on the
    annotated subset (annotation exports, column "sentiment"), and against a
    silver reference (Twitter-RoBERTa on SAE) if --silver-csv is given
  * DGI, cDGI and the SIZE of each model's cDGI conditioning set
  * optional noise floor: agreement between two runs on the SAE input
    (--sae-rerun-dir), i.e. how much disagreement is not due to dialect

  python experiments/revision/sentiment_extras.py --sentiment-dir outputs/sentiment \
      --full-dataset dataset_pipeline/full_dataset.csv --annotations-dir annotations \
      --out-dir outputs/revision/sentiment_extras
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["positive", "negative", "neutral"]


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip() if pd.notna(t) else ""


def macro_f1(y_true, y_pred):
    f1s = []
    for c in LABELS:
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sentiment-dir", required=True)
    ap.add_argument("--full-dataset", required=True)
    ap.add_argument("--annotations-dir", default=None)
    ap.add_argument("--silver-csv", default=None, help="CSV with columns example_id,label (silver sentiment)")
    ap.add_argument("--sae-rerun-dir", default=None, help="second run of *_sae_results.csv for a noise floor")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    full = pd.read_csv(args.full_dataset)
    full["example_id"] = np.arange(len(full))
    key = full["aae_text"].map(norm) + " || " + full["sae_text"].map(norm) + " || " + full["aae_back_text"].map(norm)

    # native-speaker labels (majority vote over completed annotations)
    human = None
    natural_ids = None
    if args.annotations_dir:
        frames = [pd.read_csv(p) for p in Path(args.annotations_dir).glob("*.csv")]
        ann = pd.concat(frames, ignore_index=True)
        ann = ann[ann["completed"].astype(str).str.lower().eq("yes")]
        ann["key"] = ann["aae_text"].map(norm) + " || " + ann["sae_text"].map(norm) + " || " + ann["aae_back_text"].map(norm)
        ann = ann.merge(pd.DataFrame({"key": key, "example_id": full["example_id"]}), on="key", how="inner")
        ann["sentiment"] = ann["sentiment"].astype(str).str.lower().str.strip()
        vote = ann.groupby("example_id")["sentiment"].agg(lambda s: s.value_counts().idxmax())
        human = vote[vote.isin(LABELS)]
        nat = ann.assign(ok=ann["back_naturalness"].astype(str).str.lower().eq("natural"))
        nat = nat.groupby("example_id")["ok"].agg(["sum", "count"])
        # natural = judged "natural" by a strict majority of the annotators who rated it
        # (single-annotated items: that annotator's judgement)
        natural_ids = set(nat.index[nat["sum"] / nat["count"] > 0.5])
    silver = pd.read_csv(args.silver_csv).set_index("example_id")["label"].str.lower() if args.silver_csv else None

    sdir = Path(args.sentiment_dir)
    rows, dist_rows = [], []
    for p in sorted(sdir.glob("*_aae_results.csv")):
        prefix = p.name.removesuffix("_aae_results.csv")
        files = {d: sdir / f"{prefix}_{s}_results.csv" for d, s in (("AAE", "aae"), ("SAE", "sae"), ("AAE_back", "aae_from_sae"))}
        if not all(f.exists() for f in files.values()):
            continue
        pred = {d: pd.read_csv(f)["sentiment"].astype(str).str.lower().str.strip().to_numpy() for d, f in files.items()}
        n = len(full)
        if any(len(v) != n for v in pred.values()):
            print(f"skip {prefix}: row counts differ from full dataset")
            continue
        for d, v in pred.items():
            vc = pd.Series(v).value_counts(normalize=True)
            dist_rows.append({"model": prefix, "input": d, **{c: float(vc.get(c, 0.0)) for c in LABELS},
                              "invalid": float(1 - vc.reindex(LABELS).fillna(0).sum())})
        valid = np.isin(pred["AAE"], LABELS) & np.isin(pred["SAE"], LABELS)
        dgi = float(np.mean(pred["AAE"] == pred["SAE"]))
        stable = pred["AAE"] == pred["AAE_back"]
        cond = stable.copy()
        if natural_ids is not None:
            cond &= full["example_id"].isin(natural_ids).to_numpy()
        row = {"model": prefix, "n": n, "DGI": dgi, "DGI_valid_only": float(np.mean(pred["AAE"][valid] == pred["SAE"][valid])),
               "cDGI": float(np.mean(pred["AAE"][cond] == pred["SAE"][cond])) if cond.any() else np.nan,
               "cDGI_set_size": int(cond.sum()),
               "cDGI_set_size_stability_only": int(stable.sum())}
        for ref_name, ref in (("human", human), ("silver", silver)):
            if ref is None:
                continue
            ids = ref.index.to_numpy()
            y = ref.to_numpy()
            for d in ("AAE", "SAE"):
                yp = pred[d][ids]
                row[f"acc_{d}_vs_{ref_name}"] = float(np.mean(yp == y))
                row[f"macroF1_{d}_vs_{ref_name}"] = macro_f1(y, yp)
            row[f"n_{ref_name}"] = len(ids)
        if args.sae_rerun_dir:
            f2 = Path(args.sae_rerun_dir) / f"{prefix}_sae_results.csv"
            if f2.exists():
                v2 = pd.read_csv(f2)["sentiment"].astype(str).str.lower().str.strip().to_numpy()
                row["SAE_self_agreement"] = float(np.mean(v2 == pred["SAE"]))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "discriminative_extras.csv", index=False)
    pd.DataFrame(dist_rows).to_csv(out / "label_distributions.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(pd.DataFrame(dist_rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
