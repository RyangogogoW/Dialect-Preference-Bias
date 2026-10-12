import argparse
from pathlib import Path
import re

import pandas as pd


MODEL_LABELS = {
    "deepseekr1_vllm": "DeepSeek-R1",
    "gemma3_vllm": "Gemma-3",
    "llama31_70b_vllm": "Llama-3.1-70B",
    "mistral31_vllm": "Mistral-Small-3.1-24B",
    "phi3_medium": "Phi-3-Medium",
    "phi4_vllm": "Phi-4",
}

MODEL_ORDER = [
    "Gemma-3",
    "Phi-4",
    "Mistral-Small-3.1-24B",
    "Phi-3-Medium",
    "DeepSeek-R1",
    "Llama-3.1-70B",
]

VALID_LABELS = {"positive", "negative", "neutral"}


def normalize_text(text):
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", str(text)).strip()


def read_prediction_file(path, text_col):
    df = pd.read_csv(path)
    missing = {text_col, "sentiment"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    out = df[[text_col, "sentiment"]].copy()
    out[text_col] = out[text_col].map(normalize_text)
    out["sentiment"] = out["sentiment"].astype(str).str.strip().str.lower()
    return out


def discover_model_prefixes(sentiment_dir):
    prefixes = []
    for path in sorted(sentiment_dir.glob("*_aae_results.csv")):
        prefix = path.name.removesuffix("_aae_results.csv")
        required = [
            sentiment_dir / f"{prefix}_aae_results.csv",
            sentiment_dir / f"{prefix}_sae_results.csv",
            sentiment_dir / f"{prefix}_aae_from_sae_results.csv",
        ]
        if all(p.exists() for p in required):
            prefixes.append(prefix)
    if not prefixes:
        raise FileNotFoundError(f"No complete prediction triplets found in {sentiment_dir}")
    return prefixes


def load_bert_scores(path, full):
    bert = pd.read_csv(path).copy()
    required = {"aae_original", "aae_backtranslated", "bertscore_f1"}
    missing = required - set(bert.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")

    bert["aae_norm"] = bert["aae_original"].map(normalize_text)
    bert["back_norm"] = bert["aae_backtranslated"].map(normalize_text)
    full = full.copy()
    full["aae_norm"] = full["aae_text"].map(normalize_text)
    full["back_norm"] = full["aae_back_text"].map(normalize_text)

    joined = full[["example_id", "aae_norm", "back_norm"]].merge(
        bert[["aae_norm", "back_norm", "bertscore_f1"]],
        on=["aae_norm", "back_norm"],
        how="left",
        validate="one_to_one",
    )
    return joined[["example_id", "bertscore_f1"]]


def load_naturalness_annotations(feedback_dir, full):
    feedback_dir = Path(feedback_dir)
    files = sorted(feedback_dir.glob("*.csv"))
    if not files:
        return None, pd.DataFrame()

    required = {
        "annotator",
        "aae_text",
        "sae_text",
        "aae_back_text",
        "original_naturalness",
        "back_naturalness",
        "completed",
    }
    full_keys = full[["example_id", "aae_text", "sae_text", "aae_back_text"]].copy()
    full_keys["annotation_key"] = (
        full_keys["aae_text"].map(normalize_text)
        + " || "
        + full_keys["sae_text"].map(normalize_text)
        + " || "
        + full_keys["aae_back_text"].map(normalize_text)
    )

    annotation_frames = []
    file_rows = []
    for path in files:
        df = pd.read_csv(path)
        if not required.issubset(df.columns):
            continue
        df = df.copy()
        df["annotation_key"] = (
            df["aae_text"].map(normalize_text)
            + " || "
            + df["sae_text"].map(normalize_text)
            + " || "
            + df["aae_back_text"].map(normalize_text)
        )
        merged = df.merge(
            full_keys[["example_id", "annotation_key"]],
            on="annotation_key",
            how="left",
            validate="many_to_one",
        )
        merged["completed_norm"] = merged["completed"].astype(str).str.lower().str.strip()
        merged = merged[merged["completed_norm"].eq("yes")].copy()
        merged["natural_pass"] = (
            merged["original_naturalness"].astype(str).str.lower().str.strip().eq("natural")
            & merged["back_naturalness"].astype(str).str.lower().str.strip().eq("natural")
        )
        annotation_frames.append(merged)
        file_rows.append(
            {
                "annotation_file": str(path),
                "rows": len(df),
                "completed_rows": len(merged),
                "matched_completed_rows": int(merged["example_id"].notna().sum()),
                "natural_pass_rows": int(merged["natural_pass"].sum()),
            }
        )

    if not annotation_frames:
        return None, pd.DataFrame(file_rows)

    annotations = pd.concat(annotation_frames, ignore_index=True)
    matched = annotations[annotations["example_id"].notna()].copy()
    if matched.empty:
        return None, pd.DataFrame(file_rows)

    summary = (
        matched.groupby("example_id")
        .agg(
            n_annotators=("annotator", "nunique"),
            natural_votes=("natural_pass", "sum"),
        )
        .reset_index()
    )
    summary["majority_naturalness"] = (summary["n_annotators"].ge(2)) & (
        summary["natural_votes"].ge(2)
    )
    summary["unanimous_naturalness"] = (summary["n_annotators"].ge(3)) & (
        summary["natural_votes"].eq(summary["n_annotators"])
    )
    summary["annotated_subset"] = True

    return summary, pd.DataFrame(file_rows)


def load_all_predictions(sentiment_dir, full):
    model_frames = []
    full_norm = full.copy()
    full_norm["aae_norm"] = full_norm["aae_text"].map(normalize_text)
    full_norm["sae_norm"] = full_norm["sae_text"].map(normalize_text)
    full_norm["back_norm"] = full_norm["aae_back_text"].map(normalize_text)

    for prefix in discover_model_prefixes(sentiment_dir):
        label = MODEL_LABELS.get(prefix, prefix)
        aae = read_prediction_file(sentiment_dir / f"{prefix}_aae_results.csv", "aae_text")
        sae = read_prediction_file(sentiment_dir / f"{prefix}_sae_results.csv", "sae_text")
        back = read_prediction_file(
            sentiment_dir / f"{prefix}_aae_from_sae_results.csv",
            "aae_from_sae_text",
        )

        if len(aae) != len(full_norm) or len(sae) != len(full_norm) or len(back) != len(full_norm):
            raise ValueError(
                f"{prefix}: prediction row counts do not match full_dataset.csv "
                f"({len(aae)}, {len(sae)}, {len(back)} vs {len(full_norm)})"
            )

        # The aae_from_sae CSVs in this workspace carry the original AAE text column,
        # but their sentiment predictions differ from *_aae_results.csv. We therefore
        # align all three prediction files by row index, matching the original pipeline.
        frame = pd.DataFrame(
            {
                "example_id": full_norm["example_id"],
                "model": label,
                "pred_aae": aae["sentiment"],
                "pred_sae": sae["sentiment"],
                "pred_aae_back": back["sentiment"],
                "aae_text_matches": aae["aae_text"].eq(full_norm["aae_norm"]),
                "sae_text_matches": sae["sae_text"].eq(full_norm["sae_norm"]),
                "back_text_matches_aae": back["aae_from_sae_text"].eq(full_norm["aae_norm"]),
                "back_text_matches_back": back["aae_from_sae_text"].eq(full_norm["back_norm"]),
            }
        )
        model_frames.append(frame)

    return pd.concat(model_frames, ignore_index=True)


def metric_rows(predictions, settings):
    rows = []
    for setting_name, setting_mask in settings:
        for model, group in predictions.groupby("model", sort=False):
            valid = (
                group["pred_aae"].isin(VALID_LABELS)
                & group["pred_sae"].isin(VALID_LABELS)
                & group["pred_aae_back"].isin(VALID_LABELS)
            )
            mask = valid & setting_mask.loc[group.index]
            conditioned = mask & group["pred_aae"].eq(group["pred_aae_back"])

            dgi_mask = valid & setting_mask.loc[group.index]
            dgi = group.loc[dgi_mask, "pred_aae"].eq(group.loc[dgi_mask, "pred_sae"]).mean()
            two_way = (
                group.loc[dgi_mask, "pred_aae"].eq(group.loc[dgi_mask, "pred_sae"])
                & group.loc[dgi_mask, "pred_aae"].eq(group.loc[dgi_mask, "pred_aae_back"])
            ).mean()
            cdgi = group.loc[conditioned, "pred_aae"].eq(group.loc[conditioned, "pred_sae"]).mean()

            rows.append(
                {
                    "setting": setting_name,
                    "model": model,
                    "n_valid": int(dgi_mask.sum()),
                    "n_conditioned": int(conditioned.sum()),
                    "DGI": dgi,
                    "two_way_DGI": two_way,
                    "cDGI": cdgi,
                }
            )
    return pd.DataFrame(rows)


def add_rank_stability(metrics, default_setting):
    default = metrics[metrics["setting"].eq(default_setting)][["model", "cDGI"]].set_index("model")
    out = []
    for setting, group in metrics.groupby("setting", sort=False):
        current = group[["model", "cDGI"]].set_index("model")
        joined = default.join(current, lsuffix="_default", rsuffix="_setting", how="inner")
        default_rank = joined["cDGI_default"].rank()
        setting_rank = joined["cDGI_setting"].rank()
        rho = default_rank.corr(setting_rank)
        out.append({"setting": setting, "spearman_vs_default": rho})
    return pd.DataFrame(out)


def make_wide_table(metrics, rank_stability, setting_order=None):
    wide = metrics.pivot(index="setting", columns="model", values="cDGI").reset_index()
    counts = metrics.pivot(index="setting", columns="model", values="n_conditioned").reset_index()
    counts = counts.rename(columns={c: f"n_{c}" for c in counts.columns if c != "setting"})

    ordered_cols = ["setting"] + [m for m in MODEL_ORDER if m in wide.columns]
    wide = wide[[c for c in ordered_cols if c in wide.columns]]
    wide = wide.merge(rank_stability, on="setting", how="left")
    wide = wide.merge(counts, on="setting", how="left")
    if setting_order is not None:
        order = {setting: i for i, setting in enumerate(setting_order)}
        wide["_setting_order"] = wide["setting"].map(order)
        wide = wide.sort_values("_setting_order").drop(columns=["_setting_order"])
    return wide


def main():
    parser = argparse.ArgumentParser(description="Run E4 cDGI sensitivity analysis.")
    parser.add_argument("--sentiment-dir", default="outputs/sentiment")
    parser.add_argument("--full-dataset", default="dataset_pipeline/full_dataset.csv")
    parser.add_argument(
        "--bert-scores",
        default="dataset_pipeline/aae_backtranslation_bertscore_twitter_roberta.csv",
        help="BERTScore file computed as in the paper with cardiffnlp/twitter-roberta-base-2022-154m.",
    )
    parser.add_argument(
        "--feedback-dir",
        default="annotations",
        help="Directory containing annotator CSV exports for naturalness sensitivity.",
    )
    parser.add_argument("--out-dir", default="outputs/cdgi_sensitivity")
    args = parser.parse_args()

    sentiment_dir = Path(args.sentiment_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    full = pd.read_csv(args.full_dataset).reset_index().rename(columns={"index": "example_id"})
    for col in ["aae_text", "sae_text", "aae_back_text"]:
        if col not in full.columns:
            raise ValueError(f"{args.full_dataset} is missing required column {col}")

    predictions = load_all_predictions(sentiment_dir, full)
    bert_scores = load_bert_scores(args.bert_scores, full)
    predictions = predictions.merge(bert_scores, on="example_id", how="left")
    naturalness, annotation_file_diagnostics = load_naturalness_annotations(args.feedback_dir, full)
    if naturalness is not None:
        predictions = predictions.merge(naturalness, on="example_id", how="left")
        predictions["annotated_subset"] = predictions["annotated_subset"].fillna(False)
        predictions["majority_naturalness"] = predictions["majority_naturalness"].fillna(False)
        predictions["unanimous_naturalness"] = predictions["unanimous_naturalness"].fillna(False)
    else:
        predictions["annotated_subset"] = False
        predictions["majority_naturalness"] = False
        predictions["unanimous_naturalness"] = False

    settings = [
        ("all_valid_predictions", pd.Series(True, index=predictions.index)),
        ("prediction_stability_only", pd.Series(True, index=predictions.index)),
        ("prediction_stability_plus_bertscore_ge_0.93", predictions["bertscore_f1"].ge(0.93)),
        ("prediction_stability_plus_bertscore_ge_0.95", predictions["bertscore_f1"].ge(0.95)),
        ("prediction_stability_plus_bertscore_ge_0.97", predictions["bertscore_f1"].ge(0.97)),
    ]

    metrics = metric_rows(predictions, settings)
    default_setting = "prediction_stability_only"
    rank_stability = add_rank_stability(metrics, default_setting)
    wide = make_wide_table(metrics, rank_stability, [name for name, _ in settings])

    naturalness_settings = [
        ("annotated_subset_prediction_stability_only", predictions["annotated_subset"]),
        (
            "annotated_subset_plus_majority_naturalness",
            predictions["annotated_subset"] & predictions["majority_naturalness"],
        ),
        (
            "annotated_subset_plus_unanimous_naturalness",
            predictions["annotated_subset"] & predictions["unanimous_naturalness"],
        ),
    ]
    naturalness_metrics = metric_rows(predictions, naturalness_settings)
    naturalness_rank = add_rank_stability(
        naturalness_metrics,
        "annotated_subset_prediction_stability_only",
    )
    naturalness_wide = make_wide_table(
        naturalness_metrics,
        naturalness_rank,
        [name for name, _ in naturalness_settings],
    )

    diagnostics = (
        predictions.groupby("model", sort=False)
        .agg(
            rows=("example_id", "size"),
            aae_text_match_rate=("aae_text_matches", "mean"),
            sae_text_match_rate=("sae_text_matches", "mean"),
            back_text_matches_original_aae_rate=("back_text_matches_aae", "mean"),
            back_text_matches_full_dataset_back_rate=("back_text_matches_back", "mean"),
            missing_bertscore_rate=("bertscore_f1", lambda s: s.isna().mean()),
            pred_aae_error_rate=("pred_aae", lambda s: (~s.isin(VALID_LABELS)).mean()),
            pred_sae_error_rate=("pred_sae", lambda s: (~s.isin(VALID_LABELS)).mean()),
            pred_aae_back_error_rate=("pred_aae_back", lambda s: (~s.isin(VALID_LABELS)).mean()),
        )
        .reset_index()
    )

    metrics.to_csv(out_dir / "e4_metrics_long.csv", index=False)
    wide.to_csv(out_dir / "e4_cdgi_sensitivity_wide.csv", index=False)
    rank_stability.to_csv(out_dir / "e4_rank_stability.csv", index=False)
    diagnostics.to_csv(out_dir / "e4_input_diagnostics.csv", index=False)
    naturalness_metrics.to_csv(out_dir / "e4_naturalness_metrics_long.csv", index=False)
    naturalness_wide.to_csv(out_dir / "e4_naturalness_sensitivity_wide.csv", index=False)
    naturalness_rank.to_csv(out_dir / "e4_naturalness_rank_stability.csv", index=False)
    annotation_file_diagnostics.to_csv(out_dir / "e4_annotation_file_diagnostics.csv", index=False)

    print("\n=== Input diagnostics ===")
    print(diagnostics.to_string(index=False))
    if not annotation_file_diagnostics.empty:
        print("\n=== Annotation file diagnostics ===")
        print(annotation_file_diagnostics.to_string(index=False))
    print("\n=== cDGI sensitivity wide table ===")
    print(wide.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\n=== Annotated-subset naturalness sensitivity wide table ===")
    print(naturalness_wide.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nWrote outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
