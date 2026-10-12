"""Human-validation statistics.

  * how the validation subset was drawn -> printed from the assignment file
    (common vs unique items, per annotator).
  * agreement alone does not show the pairs are valid.  This script also
    reports the PROPORTION of items judged same-meaning / sentiment-preserved /
    natural (overall, per annotator, and by majority vote on shared items), the
    share of fully valid pairs, and agreement (exact %, Fleiss' kappa, Gwet's
    AC1) computed only on items rated by all annotators.

  python experiments/revision/human_validation_stats.py --annotations-dir annotations \
      --assignments dataset_pipeline/all_annotator_assignments.csv \
      --out-dir outputs/revision/human_validation
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

DIMS = {
    "semantic_equivalence": ["same_meaning", "partly_same_meaning", "meaning_changed"],
    "sentiment_preservation": ["yes", "no"],
    "original_naturalness": ["natural", "somewhat_natural", "unnatural_or_noisy"],
    "back_naturalness": ["natural", "somewhat_natural", "unnatural_or_imitated"],
}
POSITIVE = {"semantic_equivalence": "same_meaning", "sentiment_preservation": "yes",
            "original_naturalness": "natural", "back_naturalness": "natural"}


def norm(t):
    return re.sub(r"\s+", " ", str(t)).strip() if pd.notna(t) else ""


def agreement(table: np.ndarray):
    """table: items x categories counts; every item rated by the same n raters."""
    n = table.sum(1)
    assert (n == n[0]).all() and n[0] >= 2
    n = n[0]
    k = table.shape[1]
    p_item = ((table * (table - 1)).sum(1)) / (n * (n - 1))
    pa = p_item.mean()
    pi = table.sum(0) / table.sum()
    pe_fleiss = (pi ** 2).sum()
    pe_gwet = (pi * (1 - pi)).sum() / (k - 1)
    exact = float(np.mean(table.max(1) == n))
    return {"exact_agreement": exact, "fleiss_kappa": (pa - pe_fleiss) / (1 - pe_fleiss),
            "gwet_ac1": (pa - pe_gwet) / (1 - pe_gwet), "n_items": len(table), "n_raters": int(n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations-dir", required=True)
    ap.add_argument("--assignments", default=None)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.assignments:
        a = pd.read_csv(args.assignments)
        a["key"] = a["aae_text"].map(norm) + " || " + a["sae_text"].map(norm)
        print("== Sampling design (from assignments)")
        print(a.groupby(["annotator", "sample_type"]).size().unstack(fill_value=0))
        print(f"distinct items: {a['key'].nunique()}, items shared by all annotators: "
              f"{(a.groupby('key')['annotator'].nunique() == a['annotator'].nunique()).sum()}")

    ann = pd.concat([pd.read_csv(p) for p in Path(args.annotations_dir).glob("*.csv")], ignore_index=True)
    ann = ann[ann["completed"].astype(str).str.lower().eq("yes")].copy()
    ann["key"] = ann["aae_text"].map(norm) + " || " + ann["sae_text"].map(norm)
    for d in DIMS:
        ann[d] = ann[d].astype(str).str.lower().str.strip()
    raters = ann["annotator"].nunique()
    print(f"\n== {len(ann)} completed ratings, {ann['key'].nunique()} distinct items, {raters} annotators")

    # 1) proportions (rating level, per annotator, and item-level majority)
    rows = []
    for d, cats in DIMS.items():
        for who, g in [("all_ratings", ann)] + list(ann.groupby("annotator")):
            vc = g[d].value_counts(normalize=True)
            rows.append({"dimension": d, "scope": who, "n": len(g), **{c: float(vc.get(c, 0)) for c in cats}})
    props = pd.DataFrame(rows)
    props.to_csv(out / "label_proportions.csv", index=False)
    print(props.round(3).to_string(index=False))

    valid = ann.assign(valid_pair=(ann["semantic_equivalence"].eq("same_meaning")
                                   & ann["sentiment_preservation"].eq("yes")),
                       valid_triplet=(ann["semantic_equivalence"].eq("same_meaning")
                                      & ann["sentiment_preservation"].eq("yes")
                                      & ann["back_naturalness"].eq("natural")))
    item = valid.groupby("key")[["valid_pair", "valid_triplet"]].mean()
    print(f"\nrating-level valid pair (same meaning & sentiment kept): {valid['valid_pair'].mean():.3f}")
    print(f"rating-level valid triplet (+ natural back-translation): {valid['valid_triplet'].mean():.3f}")
    print(f"item-level (majority) valid pair: {(item['valid_pair'] > 0.5).mean():.3f}")

    # 2) agreement on items rated by every annotator
    counts = ann.groupby("key")["annotator"].nunique()
    shared = counts.index[counts == raters]
    agr = []
    for d, cats in DIMS.items():
        sub = ann[ann["key"].isin(shared)]
        table = np.stack([sub[sub["key"] == k][d].value_counts().reindex(cats, fill_value=0).to_numpy()
                          for k in shared]) if len(shared) else np.zeros((0, len(cats)))
        table = table[table.sum(1) == raters]
        if len(table):
            agr.append({"dimension": d, **agreement(table),
                        "majority_positive_rate": float(np.mean(table[:, cats.index(POSITIVE[d])] * 2 > raters))})
    agr = pd.DataFrame(agr)
    agr.to_csv(out / "agreement_shared_items.csv", index=False)
    print("\n== Agreement on items rated by all annotators")
    print(agr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
