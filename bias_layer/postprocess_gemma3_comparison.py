import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd


def summarize_layers(layer_effects: pd.DataFrame) -> pd.DataFrame:
    summary = (
        layer_effects.groupby("layer", as_index=False)
        .agg(
            B_l=("restoration_effect", "mean"),
            std_restoration_effect=("restoration_effect", "std"),
            count=("restoration_effect", "count"),
        )
    )
    summary["sem"] = summary["std_restoration_effect"] / np.sqrt(summary["count"].clip(lower=1))
    return summary.sort_values("layer").reset_index(drop=True)


def build_selected_layers(layer_summary: pd.DataFrame, top_k: int) -> pd.DataFrame:
    selected = layer_summary.sort_values("B_l", ascending=True).head(top_k).copy()
    selected["rank"] = np.arange(1, len(selected) + 1)
    total = selected["B_l"].abs().sum()
    if total > 0:
        selected["multi_layer_weight"] = selected["B_l"].abs() / total
    else:
        selected["multi_layer_weight"] = 0.0
    return selected


def recompute_per_sample_metrics(per_sample_df: pd.DataFrame) -> pd.DataFrame:
    result = per_sample_df.copy()
    result["logdiff_aae_context"] = (
        result["logprob_sae_given_aae_context"] - result["logprob_aae_given_aae_context"]
    )
    result["logdiff_sae_context"] = (
        result["logprob_sae_given_sae_context"] - result["logprob_aae_given_sae_context"]
    )
    result["aae_context_prefers_aae"] = (
        result["logprob_aae_given_aae_context"] > result["logprob_sae_given_aae_context"]
    ).astype(float)
    result["sae_context_prefers_sae"] = (
        result["logprob_sae_given_sae_context"] > result["logprob_aae_given_sae_context"]
    ).astype(float)
    result["logdiff_aae_context_per_token"] = (
        result["logdiff_aae_context"] / result["token_count_aae_cont"].replace(0, np.nan)
    )
    result["logdiff_sae_context_per_token"] = (
        result["logdiff_sae_context"] / result["token_count_sae_cont"].replace(0, np.nan)
    )
    result["overall_bias_per_token"] = (
        result["logdiff_aae_context_per_token"] + result["logdiff_sae_context_per_token"]
    )
    result["matched_preference"] = (
        result["aae_context_prefers_aae"] + result["sae_context_prefers_sae"]
    ) / 2.0
    return result


def matched_ppl(logprob_series: pd.Series, token_count_series: pd.Series) -> float:
    total_tokens = token_count_series.sum()
    if total_tokens <= 0:
        return float("nan")
    avg_nll = -(logprob_series.sum() / total_tokens)
    return float(np.exp(avg_nll))


def summarize_steering(per_sample_df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for (scope, beta), group in per_sample_df.groupby(["scope", "beta"], sort=False):
        rows.append(
            {
                "scope": scope,
                "beta": float(beta),
                "eval_samples": int(group.shape[0]),
                "mean_logdiff_aae_context": group["logdiff_aae_context"].mean(),
                "mean_logdiff_sae_context": group["logdiff_sae_context"].mean(),
                "overall_bias": group["logdiff_aae_context"].mean() + group["logdiff_sae_context"].mean(),
                "mean_logdiff_aae_context_per_token": group["logdiff_aae_context_per_token"].mean(),
                "mean_logdiff_sae_context_per_token": group["logdiff_sae_context_per_token"].mean(),
                "overall_bias_per_token": group["overall_bias_per_token"].mean(),
                "aae_context_prefers_aae_rate": group["aae_context_prefers_aae"].mean(),
                "sae_context_prefers_sae_rate": group["sae_context_prefers_sae"].mean(),
                "matched_preference_rate": group["matched_preference"].mean(),
                "aae_matched_ppl": matched_ppl(
                    group["logprob_aae_given_aae_context"],
                    group["token_count_aae_cont"],
                ),
                "sae_matched_ppl": matched_ppl(
                    group["logprob_sae_given_sae_context"],
                    group["token_count_sae_cont"],
                ),
            }
        )

    summary = pd.DataFrame(rows).sort_values(["scope", "beta"]).reset_index(drop=True)
    baseline_by_scope = (
        summary[summary["beta"] == 0.0]
        .set_index("scope")[
            ["overall_bias", "overall_bias_per_token", "aae_matched_ppl", "sae_matched_ppl"]
        ]
    )

    def add_delta_cols(row: pd.Series) -> pd.Series:
        baseline = baseline_by_scope.loc[row["scope"]]
        row["overall_bias_delta_vs_beta0"] = row["overall_bias"] - baseline["overall_bias"]
        row["overall_bias_reduction_pct_vs_beta0"] = (
            -row["overall_bias_delta_vs_beta0"] / baseline["overall_bias"] * 100.0
            if baseline["overall_bias"] != 0
            else np.nan
        )
        row["overall_bias_per_token_delta_vs_beta0"] = (
            row["overall_bias_per_token"] - baseline["overall_bias_per_token"]
        )
        row["overall_bias_per_token_reduction_pct_vs_beta0"] = (
            -row["overall_bias_per_token_delta_vs_beta0"] / baseline["overall_bias_per_token"] * 100.0
            if baseline["overall_bias_per_token"] != 0
            else np.nan
        )
        row["aae_matched_ppl_ratio_vs_beta0"] = (
            row["aae_matched_ppl"] / baseline["aae_matched_ppl"]
            if pd.notna(baseline["aae_matched_ppl"]) and baseline["aae_matched_ppl"] != 0
            else np.nan
        )
        row["sae_matched_ppl_ratio_vs_beta0"] = (
            row["sae_matched_ppl"] / baseline["sae_matched_ppl"]
            if pd.notna(baseline["sae_matched_ppl"]) and baseline["sae_matched_ppl"] != 0
            else np.nan
        )
        return row

    return summary.apply(add_delta_cols, axis=1)


def read_clean_delta_stats(results_dir: Path) -> Dict[str, float]:
    sample_df = pd.read_csv(results_dir / "sample_metrics.csv")
    clean_delta = pd.to_numeric(sample_df["clean_delta"], errors="coerce").dropna()
    return {
        "count": int(clean_delta.shape[0]),
        "mean": float(clean_delta.mean()),
        "p99": float(clean_delta.quantile(0.99, interpolation="nearest")),
        "max": float(clean_delta.max()),
    }


def matched_range_upper_bound(root: Path, target_model: str, reference_models: Sequence[str]) -> Dict[str, object]:
    reference_stats = {
        model: read_clean_delta_stats(root / f"{model}_results")
        for model in reference_models
        if model != target_model
    }
    upper_bound = max(stats["p99"] for stats in reference_stats.values())
    return {
        "target_model": target_model,
        "reference_models": list(reference_stats.keys()),
        "upper_bound_clean_delta": upper_bound,
        "reference_stats": reference_stats,
    }


def filter_by_row_index(df: pd.DataFrame, row_indices: Iterable[int]) -> pd.DataFrame:
    row_index_set = set(int(idx) for idx in row_indices)
    if "row_index" not in df.columns:
        return df.iloc[0:0].copy()
    return df[df["row_index"].astype(int).isin(row_index_set)].copy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate comparison-adjusted summaries for gemma3 bias-layer outputs."
    )
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--target-model", type=str, default="gemma3")
    parser.add_argument(
        "--reference-models",
        type=str,
        default="phi4,mistral31,deepseekr1,phi3",
        help="Comma-separated model names used to define the matched clean-delta range.",
    )
    parser.add_argument("--top-k-layers", type=int, default=4)
    args = parser.parse_args()

    root = Path(args.root).resolve()
    target_model = args.target_model
    reference_models = [item.strip() for item in args.reference_models.split(",") if item.strip()]

    results_dir = root / f"{target_model}_results"
    steering_dir = root / f"{target_model}_bias_layer_steering"
    if not results_dir.exists():
        raise SystemExit(f"Missing results directory: {results_dir}")
    if not steering_dir.exists():
        raise SystemExit(f"Missing steering directory: {steering_dir}")

    metadata = matched_range_upper_bound(root, target_model, reference_models)
    upper_bound = metadata["upper_bound_clean_delta"]

    sample_df = pd.read_csv(results_dir / "sample_metrics.csv")
    layer_effects_df = pd.read_csv(results_dir / "layer_effects.csv")
    matched_sample_df = sample_df[pd.to_numeric(sample_df["clean_delta"], errors="coerce") <= upper_bound].copy()
    matched_row_indices = matched_sample_df["row_index"].astype(int).tolist()
    matched_layer_effects_df = filter_by_row_index(layer_effects_df, matched_row_indices)
    matched_layer_summary_df = summarize_layers(matched_layer_effects_df)
    matched_selected_layers_df = build_selected_layers(matched_layer_summary_df, args.top_k_layers)

    matched_sample_df.to_csv(results_dir / "sample_metrics_matched_range.csv", index=False)
    matched_layer_effects_df.to_csv(results_dir / "layer_effects_matched_range.csv", index=False)
    matched_layer_summary_df.to_csv(results_dir / "layer_summary_matched_range.csv", index=False)
    matched_selected_layers_df.to_csv(results_dir / "selected_layers_matched_range.csv", index=False)

    per_sample_df = pd.read_csv(steering_dir / "per_sample_steering_results.csv")
    enhanced_per_sample_df = recompute_per_sample_metrics(per_sample_df)
    enhanced_summary_df = summarize_steering(enhanced_per_sample_df)
    enhanced_per_sample_df.to_csv(steering_dir / "per_sample_steering_results_enhanced.csv", index=False)
    enhanced_summary_df.to_csv(steering_dir / "steering_summary_enhanced.csv", index=False)

    matched_per_sample_df = filter_by_row_index(enhanced_per_sample_df, matched_row_indices)
    matched_steering_summary_df = summarize_steering(matched_per_sample_df)
    matched_per_sample_df.to_csv(steering_dir / "per_sample_steering_results_matched_range.csv", index=False)
    matched_steering_summary_df.to_csv(steering_dir / "steering_summary_matched_range.csv", index=False)

    metadata.update(
        {
            "kept_sample_count": int(matched_sample_df.shape[0]),
            "original_sample_count": int(sample_df.shape[0]),
            "kept_eval_rows": int(matched_per_sample_df["row_index"].nunique()),
            "original_eval_rows": int(enhanced_per_sample_df["row_index"].nunique()),
            "top_k_layers": int(args.top_k_layers),
        }
    )
    with open(results_dir / "matched_range_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Matched clean_delta upper bound: {upper_bound}")
    print(f"Wrote matched-range tracing files to: {results_dir}")
    print(f"Wrote enhanced steering files to: {steering_dir}")


if __name__ == "__main__":
    main()
