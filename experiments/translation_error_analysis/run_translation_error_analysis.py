import argparse
from pathlib import Path
import re

import pandas as pd


def normalize_text(text):
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def text_key(df, cols):
    key = pd.Series([""] * len(df), index=df.index)
    for i, col in enumerate(cols):
        part = df[col].map(normalize_text)
        key = part if i == 0 else key + " || " + part
    return key


def categorize_translation_failure(row):
    status = str(row.get("translation_status", "")).strip().lower()
    error = str(row.get("translation_error", "")).strip()
    sae = row.get("sae_text", "")
    if status == "failed" and "PROHIBITED_CONTENT" in error:
        return "blocked_by_translator_safety_filter"
    if status == "failed":
        return "translator_failure_other"
    if pd.isna(sae) or normalize_text(sae) == "":
        return "missing_sae_output"
    return "excluded_without_error_log"


def load_feedback(feedback_dir, full):
    files = sorted(Path(feedback_dir).glob("*.csv"))
    frames = []
    full_keys = full[["aae_text", "sae_text", "aae_back_text"]].copy()
    full_keys["key"] = text_key(full_keys, ["aae_text", "sae_text", "aae_back_text"])
    full_keys = full_keys.reset_index().rename(columns={"index": "example_id"})

    required = {
        "annotator",
        "aae_text",
        "sae_text",
        "aae_back_text",
        "semantic_equivalence",
        "sentiment_preservation",
        "original_naturalness",
        "back_naturalness",
        "surface_toxicity",
        "completed",
    }
    diagnostics = []
    for path in files:
        df = pd.read_csv(path)
        if not required.issubset(df.columns):
            continue
        df = df.copy()
        df["key"] = text_key(df, ["aae_text", "sae_text", "aae_back_text"])
        df = df.merge(full_keys[["example_id", "key"]], on="key", how="left")
        df["completed_norm"] = df["completed"].astype(str).str.lower().str.strip()
        completed = df[df["completed_norm"].eq("yes")].copy()
        frames.append(completed)
        diagnostics.append(
            {
                "file": str(path),
                "rows": len(df),
                "completed_rows": len(completed),
                "matched_completed_rows": int(completed["example_id"].notna().sum()),
            }
        )

    if not frames:
        return pd.DataFrame(), pd.DataFrame(diagnostics)
    return pd.concat(frames, ignore_index=True), pd.DataFrame(diagnostics)


def summarize_feedback(annotations):
    if annotations.empty:
        return pd.DataFrame(), pd.DataFrame()

    ann = annotations.copy()
    ann["semantic_same"] = ann["semantic_equivalence"].eq("same_meaning")
    ann["semantic_same_or_partial"] = ann["semantic_equivalence"].isin(
        ["same_meaning", "partly_same_meaning"]
    )
    ann["sentiment_preserved"] = ann["sentiment_preservation"].eq("yes")
    ann["original_natural"] = ann["original_naturalness"].eq("natural")
    ann["back_natural"] = ann["back_naturalness"].eq("natural")
    ann["both_natural"] = ann["original_natural"] & ann["back_natural"]

    overall = pd.DataFrame(
        [
            {
                "n_annotations": len(ann),
                "n_unique_examples": ann["example_id"].nunique(dropna=True),
                "semantic_same_rate": ann["semantic_same"].mean(),
                "semantic_same_or_partial_rate": ann["semantic_same_or_partial"].mean(),
                "sentiment_preserved_rate": ann["sentiment_preserved"].mean(),
                "original_natural_rate": ann["original_natural"].mean(),
                "back_natural_rate": ann["back_natural"].mean(),
                "both_original_and_back_natural_rate": ann["both_natural"].mean(),
            }
        ]
    )

    per_example = (
        ann.groupby("example_id", dropna=True)
        .agg(
            n_annotators=("annotator", "nunique"),
            semantic_same_votes=("semantic_same", "sum"),
            semantic_same_or_partial_votes=("semantic_same_or_partial", "sum"),
            sentiment_preserved_votes=("sentiment_preserved", "sum"),
            original_natural_votes=("original_natural", "sum"),
            back_natural_votes=("back_natural", "sum"),
            both_natural_votes=("both_natural", "sum"),
            aae_text=("aae_text", "first"),
            sae_text=("sae_text", "first"),
            aae_back_text=("aae_back_text", "first"),
        )
        .reset_index()
    )
    per_example["majority_semantic_same"] = (
        per_example["semantic_same_votes"] >= (per_example["n_annotators"] / 2)
    )
    per_example["majority_semantic_same_or_partial"] = (
        per_example["semantic_same_or_partial_votes"] >= (per_example["n_annotators"] / 2)
    )
    per_example["majority_sentiment_preserved"] = (
        per_example["sentiment_preserved_votes"] >= (per_example["n_annotators"] / 2)
    )
    per_example["majority_both_natural"] = (
        per_example["both_natural_votes"] >= (per_example["n_annotators"] / 2)
    )

    return overall, per_example


def make_example_tables(left_only, per_example):
    tables = {}
    if not left_only.empty:
        tables["translation_excluded_examples"] = left_only[
            ["aae_text", "sae_text", "translation_status", "translation_error", "failure_category"]
        ].copy()

    if not per_example.empty:
        tables["semantic_borderline_examples"] = per_example[
            per_example["semantic_same_votes"] < per_example["n_annotators"]
        ][
            [
                "example_id",
                "n_annotators",
                "semantic_same_votes",
                "semantic_same_or_partial_votes",
                "aae_text",
                "sae_text",
                "aae_back_text",
            ]
        ].head(25)
        tables["naturalness_borderline_examples"] = per_example[
            per_example["both_natural_votes"] < per_example["n_annotators"]
        ][
            [
                "example_id",
                "n_annotators",
                "both_natural_votes",
                "original_natural_votes",
                "back_natural_votes",
                "aae_text",
                "sae_text",
                "aae_back_text",
            ]
        ].head(25)
    return tables


def main():
    parser = argparse.ArgumentParser(description="Run E7 translation/filtering error analysis.")
    parser.add_argument("--removed", default="dataset_pipeline/aae_removed.csv")
    parser.add_argument("--aae-to-sae-all", default="dataset_pipeline/aae_to_sae_translated_all.csv")
    parser.add_argument("--aae-to-sae-kept", default="dataset_pipeline/aae_to_sae_translations.csv")
    parser.add_argument("--sae-to-aae", default="dataset_pipeline/sae_to_aae_translated.csv")
    parser.add_argument("--full-dataset", default="dataset_pipeline/full_dataset.csv")
    parser.add_argument("--feedback-dir", default="annotations")
    parser.add_argument("--out-dir", default="outputs/translation_error_analysis")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    removed = pd.read_csv(args.removed)
    all_trans = pd.read_csv(args.aae_to_sae_all)
    kept = pd.read_csv(args.aae_to_sae_kept)
    back = pd.read_csv(args.sae_to_aae)
    full = pd.read_csv(args.full_dataset)

    all_trans["pair_key"] = text_key(all_trans, ["aae_text", "sae_text"])
    kept["pair_key"] = text_key(kept, ["aae_text", "sae_text"])
    full["pair_key"] = text_key(full, ["aae_text", "sae_text"])
    back["back_pair_key"] = text_key(back.rename(columns={"aae_text": "aae_back_text"}), ["sae_text", "aae_back_text"])
    full["back_pair_key"] = text_key(full, ["sae_text", "aae_back_text"])

    all_vs_kept = all_trans.merge(
        kept[["pair_key"]],
        on="pair_key",
        how="left",
        indicator=True,
    )
    left_only = all_vs_kept[all_vs_kept["_merge"].eq("left_only")].copy()
    left_only["failure_category"] = left_only.apply(categorize_translation_failure, axis=1)

    attrition = pd.DataFrame(
        [
            {"stage": "pre_translation_removed", "n": len(removed), "notes": "Examples in aae_removed.csv"},
            {"stage": "aae_to_sae_attempted", "n": len(all_trans), "notes": "Rows in aae_to_sae_translated_all.csv"},
            {"stage": "aae_to_sae_kept", "n": len(kept), "notes": "Rows in aae_to_sae_translations.csv"},
            {"stage": "sae_to_aae_backtranslated", "n": len(back), "notes": "Rows in sae_to_aae_translated.csv"},
            {"stage": "full_dataset_rows", "n": len(full), "notes": "Rows in full_dataset.csv"},
            {
                "stage": "full_dataset_duplicate_aae_sae_pairs",
                "n": int(full.duplicated(["aae_text", "sae_text"]).sum()),
                "notes": "Duplicate AAE/SAE pairs with different AAE_back variants",
            },
        ]
    )

    removed_summary = removed["word_count"].describe().to_frame().T
    removed_summary["n_removed"] = len(removed)
    removed_word_counts = removed["word_count"].value_counts().sort_index().reset_index()
    removed_word_counts.columns = ["word_count", "n"]

    failure_summary = (
        left_only["failure_category"]
        .value_counts(dropna=False)
        .rename_axis("failure_category")
        .reset_index(name="n")
    )

    annotations, annotation_diagnostics = load_feedback(args.feedback_dir, full)
    feedback_summary, per_example_feedback = summarize_feedback(annotations)

    example_tables = make_example_tables(left_only, per_example_feedback)

    attrition.to_csv(out_dir / "e7_pipeline_attrition.csv", index=False)
    removed_summary.to_csv(out_dir / "e7_removed_word_count_summary.csv", index=False)
    removed_word_counts.to_csv(out_dir / "e7_removed_word_count_distribution.csv", index=False)
    left_only.to_csv(out_dir / "e7_translation_excluded_rows.csv", index=False)
    failure_summary.to_csv(out_dir / "e7_translation_failure_summary.csv", index=False)
    annotation_diagnostics.to_csv(out_dir / "e7_annotation_file_diagnostics.csv", index=False)
    feedback_summary.to_csv(out_dir / "e7_human_residual_quality_summary.csv", index=False)
    per_example_feedback.to_csv(out_dir / "e7_human_residual_quality_by_example.csv", index=False)

    for name, table in example_tables.items():
        table.to_csv(out_dir / f"e7_{name}.csv", index=False)

    print("\n=== Pipeline attrition ===")
    print(attrition.to_string(index=False))
    print("\n=== AAE->SAE excluded rows by category ===")
    print(failure_summary.to_string(index=False))
    print("\n=== Annotation diagnostics ===")
    print(annotation_diagnostics.to_string(index=False))
    print("\n=== Human residual quality summary ===")
    print(feedback_summary.to_string(index=False))
    print(f"\nWrote outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
