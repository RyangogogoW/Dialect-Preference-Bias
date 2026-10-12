"""Aggregate sentiment predictions and compute DGI/cDGI with 95% CIs.

Expected filenames (one triplet per model prefix)::

    <prefix>_aae_results.csv
    <prefix>_sae_results.csv
    <prefix>_aae_from_sae_results.csv

Each file must contain a ``sentiment`` column. Predictions are aligned by row,
matching the sentiment-generation scripts in this repository.

DGI is AAE--SAE label agreement. Two-way DGI requires agreement among AAE,
SAE, and back-translated AAE. Following the paper, cDGI is AAE--SAE agreement
conditioned on (1) AAE and back-translated-AAE prediction stability and (2) a
majority of annotators judging the back-translation natural. If no usable
annotation exports are supplied, the script still computes cDGI using the
stability condition alone and labels that fallback explicitly.

Example::

    python experiments/revision/summarize_sentiment_dgi.py \
        --sentiment-dir outputs/sentiment \
        --full-dataset dataset_pipeline/full_dataset.csv \
        --annotations-dir annotations \
        --output outputs/sentiment/dgi_cdgi_summary.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


VALID_LABELS = {"positive", "negative", "neutral"}

MODEL_LABELS = {
    "deepseekr1_vllm": "DeepSeek-R1",
    "gemma3_vllm": "Gemma-3",
    "llama31_70b_vllm": "Llama-3.1-70B",
    "mistral31_vllm": "Mistral-Small-3.1-24B",
    "phi3_medium": "Phi-3-Medium",
    "phi4_vllm": "Phi-4",
}

MODEL_ORDER = {
    "Gemma-3": 0,
    "Phi-4": 1,
    "Mistral-Small-3.1-24B": 2,
    "Phi-3-Medium": 3,
    "DeepSeek-R1": 4,
    "Llama-3.1-70B": 5,
}

SUFFIXES = {
    "aae": "_aae_results.csv",
    "sae": "_sae_results.csv",
    "back": "_aae_from_sae_results.csv",
}


def normalize_text(value) -> str:
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def normalize_labels(values: pd.Series) -> np.ndarray:
    return values.astype(str).str.strip().str.lower().to_numpy()


def discover_triplets(sentiment_dir: Path) -> list[tuple[str, dict[str, Path]]]:
    # Discover from the AAE file only: an AAE-back filename also ends with
    # ``_sae_results.csv`` and would otherwise create a false extra prefix.
    aae_suffix = SUFFIXES["aae"]
    prefixes = {
        path.name[: -len(aae_suffix)]
        for path in sentiment_dir.glob(f"*{aae_suffix}")
    }

    complete = []
    incomplete = []
    for prefix in sorted(prefixes):
        files = {kind: sentiment_dir / f"{prefix}{suffix}" for kind, suffix in SUFFIXES.items()}
        missing = [path.name for path in files.values() if not path.exists()]
        if missing:
            incomplete.append((prefix, missing))
        else:
            complete.append((prefix, files))

    for prefix, missing in incomplete:
        print(f"WARNING: skipping incomplete prefix {prefix!r}; missing: {', '.join(missing)}")
    if not complete:
        raise FileNotFoundError(
            f"No complete AAE/SAE/AAE-back prediction triplets found in {sentiment_dir}"
        )
    return complete


def read_predictions(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_csv(path)
    if "sentiment" not in frame.columns:
        raise ValueError(f"{path} is missing the required 'sentiment' column")
    return frame, normalize_labels(frame["sentiment"])


def make_example_keys(full: pd.DataFrame) -> pd.Series:
    required = {"aae_text", "sae_text", "aae_back_text"}
    missing = required - set(full.columns)
    if missing:
        raise ValueError(f"full dataset is missing columns: {sorted(missing)}")
    return (
        full["aae_text"].map(normalize_text)
        + " || "
        + full["sae_text"].map(normalize_text)
        + " || "
        + full["aae_back_text"].map(normalize_text)
    )


def load_naturalness_mask(
    annotations_dir: Path | None, full: pd.DataFrame | None
) -> tuple[np.ndarray | None, pd.DataFrame]:
    """Return majority back-translation-naturalness mask and diagnostics."""
    if annotations_dir is None or not annotations_dir.is_dir():
        return None, pd.DataFrame()
    if full is None:
        raise ValueError("--full-dataset is required when using --annotations-dir")

    full_keys = make_example_keys(full)
    if full_keys.duplicated().any():
        raise ValueError("full dataset contains duplicate AAE/SAE/AAE-back triplets")
    key_to_id = pd.Series(np.arange(len(full)), index=full_keys)

    annotation_rows = []
    diagnostic_rows = []
    required = {"aae_text", "sae_text", "aae_back_text", "back_naturalness"}
    for path in sorted(annotations_dir.glob("*.csv")):
        frame = pd.read_csv(path)
        if not required.issubset(frame.columns):
            diagnostic_rows.append(
                {"file": str(path), "status": "skipped_missing_columns", "rows": len(frame), "matched": 0}
            )
            continue
        frame = frame.copy()
        if "completed" in frame.columns:
            frame = frame[
                frame["completed"].astype(str).str.strip().str.lower().eq("yes")
            ].copy()
        frame["key"] = (
            frame["aae_text"].map(normalize_text)
            + " || "
            + frame["sae_text"].map(normalize_text)
            + " || "
            + frame["aae_back_text"].map(normalize_text)
        )
        frame["example_id"] = frame["key"].map(key_to_id)
        matched = frame[frame["example_id"].notna()].copy()
        matched["example_id"] = matched["example_id"].astype(int)
        matched["back_natural"] = (
            matched["back_naturalness"].astype(str).str.strip().str.lower().eq("natural")
        )
        matched["annotator_key"] = (
            matched["annotator"].astype(str)
            if "annotator" in matched.columns
            else path.stem
        )
        annotation_rows.append(matched[["example_id", "annotator_key", "back_natural"]])
        diagnostic_rows.append(
            {
                "file": str(path),
                "status": "used",
                "rows": len(frame),
                "matched": len(matched),
            }
        )

    diagnostics = pd.DataFrame(diagnostic_rows)
    if not annotation_rows:
        return None, diagnostics

    annotations = pd.concat(annotation_rows, ignore_index=True)
    annotations = annotations.drop_duplicates(["example_id", "annotator_key"], keep="last")
    votes = annotations.groupby("example_id")["back_natural"].agg(["sum", "count"])
    natural_ids = votes.index[(votes["sum"] / votes["count"]) > 0.5]
    mask = np.zeros(len(full), dtype=bool)
    mask[natural_ids.to_numpy(dtype=int)] = True
    return mask, diagnostics


def bootstrap_proportion(
    values: np.ndarray, n_boot: int, rng: np.random.Generator
) -> dict[str, object]:
    """Percentile bootstrap CI for a binary proportion.

    Resampling an empirical binary vector is exactly Binomial(n, p), so drawing
    bootstrap success counts avoids constructing a very large n_boot-by-n index
    matrix for the 17k-example sentiment dataset.
    """
    values = np.asarray(values, dtype=bool)
    n = int(values.size)
    if n == 0:
        return {"value": np.nan, "lo": np.nan, "hi": np.nan, "pm": np.nan, "display": "NA"}
    value = float(values.mean())
    if n_boot > 0:
        boot = rng.binomial(n, value, size=n_boot) / n
        lo, hi = np.quantile(boot, [0.025, 0.975])
    else:
        se = np.sqrt(value * (1.0 - value) / n)
        lo, hi = max(0.0, value - 1.96 * se), min(1.0, value + 1.96 * se)
    pm = float((hi - lo) / 2.0)
    return {
        "value": value,
        "lo": float(lo),
        "hi": float(hi),
        "pm": pm,
        "display": f"{value:.3f} ± {pm:.3f}",
    }


def add_metric(row: dict, name: str, stats: dict[str, object]) -> None:
    row[name] = stats["value"]
    row[f"{name}_ci_lo"] = stats["lo"]
    row[f"{name}_ci_hi"] = stats["hi"]
    row[f"{name}_95ci_pm"] = stats["pm"]
    row[f"{name}_formatted"] = stats["display"]


def latex_escape(text: str) -> str:
    return text.replace("_", r"\_").replace("&", r"\&")


def write_latex_table(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{tabular}{lccc}",
        r"\toprule",
        r"Model & DGI & Two-way DGI & cDGI \\",
        r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        dgi = str(row.DGI_formatted).replace("±", r"\pm")
        two = str(row.two_way_DGI_formatted).replace("±", r"\pm")
        cdgi = str(row.cDGI_formatted).replace("±", r"\pm")
        lines.append(
            f"{latex_escape(str(row.model))} & ${dgi}$ & ${two}$ & ${cdgi}$ " + r"\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def text_match_rate(frame: pd.DataFrame, column: str, expected: pd.Series | None) -> float:
    if expected is None or column not in frame.columns or len(frame) != len(expected):
        return np.nan
    observed = frame[column].map(normalize_text).reset_index(drop=True)
    wanted = expected.map(normalize_text).reset_index(drop=True)
    return float(observed.eq(wanted).mean())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sentiment-dir", default="outputs/sentiment")
    parser.add_argument("--full-dataset", default="dataset_pipeline/full_dataset.csv")
    parser.add_argument(
        "--annotations-dir",
        default="annotations",
        help="Annotator CSV directory; set to an empty string to use stability-only cDGI",
    )
    parser.add_argument("--output", default="outputs/sentiment/dgi_cdgi_summary.csv")
    parser.add_argument("--n-bootstrap", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()

    sentiment_dir = Path(args.sentiment_dir)
    if not sentiment_dir.is_dir():
        raise FileNotFoundError(f"sentiment directory not found: {sentiment_dir}")

    full_path = Path(args.full_dataset) if args.full_dataset else None
    full = pd.read_csv(full_path) if full_path and full_path.exists() else None
    annotations_dir = Path(args.annotations_dir) if args.annotations_dir else None
    natural_mask, annotation_diagnostics = load_naturalness_mask(annotations_dir, full)
    if natural_mask is None:
        print(
            "WARNING: no usable back-naturalness annotations found; "
            "cDGI will use prediction stability only."
        )

    rng = np.random.default_rng(args.seed)
    rows = []
    for prefix, files in discover_triplets(sentiment_dir):
        frames_and_predictions = {kind: read_predictions(path) for kind, path in files.items()}
        frames = {kind: item[0] for kind, item in frames_and_predictions.items()}
        pred = {kind: item[1] for kind, item in frames_and_predictions.items()}
        lengths = {kind: len(labels) for kind, labels in pred.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{prefix}: row counts differ across prediction files: {lengths}")
        n = next(iter(lengths.values()))
        if full is not None and n != len(full):
            raise ValueError(
                f"{prefix}: prediction files contain {n} rows, but {full_path} contains {len(full)}"
            )
        if natural_mask is not None and len(natural_mask) != n:
            raise ValueError(f"{prefix}: naturalness mask length does not match prediction rows")

        aae_match_rate = text_match_rate(
            frames["aae"], "aae_text", full["aae_text"] if full is not None else None
        )
        sae_match_rate = text_match_rate(
            frames["sae"], "sae_text", full["sae_text"] if full is not None else None
        )
        back_match_rate = text_match_rate(
            frames["back"],
            "aae_from_sae_text",
            full["aae_back_text"] if full is not None else None,
        )
        for input_name, rate in (
            ("AAE", aae_match_rate),
            ("SAE", sae_match_rate),
            ("AAE-back", back_match_rate),
        ):
            if np.isfinite(rate) and rate < 0.99:
                print(
                    f"WARNING: {prefix} {input_name} text matches the full dataset on only "
                    f"{rate:.1%} of rows; metrics still assume row-order alignment."
                )

        valid_aae = np.isin(pred["aae"], list(VALID_LABELS))
        valid_sae = np.isin(pred["sae"], list(VALID_LABELS))
        valid_back = np.isin(pred["back"], list(VALID_LABELS))
        valid_pair = valid_aae & valid_sae
        valid_all = valid_pair & valid_back

        dgi_values = pred["aae"][valid_pair] == pred["sae"][valid_pair]
        two_way_values = (
            (pred["aae"][valid_all] == pred["sae"][valid_all])
            & (pred["aae"][valid_all] == pred["back"][valid_all])
        )
        stable = valid_all & (pred["aae"] == pred["back"])
        stable_values = pred["aae"][stable] == pred["sae"][stable]

        if natural_mask is None:
            conditioned = stable
            condition_name = "prediction_stability_only_NO_ANNOTATIONS"
        else:
            conditioned = stable & natural_mask
            condition_name = "prediction_stability+majority_back_naturalness"
        cdgi_values = pred["aae"][conditioned] == pred["sae"][conditioned]

        row = {
            "model_prefix": prefix,
            "model": MODEL_LABELS.get(prefix.lower(), prefix),
            "n_rows": n,
            "n_valid_DGI": int(valid_pair.sum()),
            "n_valid_two_way_DGI": int(valid_all.sum()),
            "n_conditioned_stability_only": int(stable.sum()),
            "n_conditioned_cDGI": int(conditioned.sum()),
            "cDGI_condition": condition_name,
            "invalid_AAE": int((~valid_aae).sum()),
            "invalid_SAE": int((~valid_sae).sum()),
            "invalid_AAE_back": int((~valid_back).sum()),
            "AAE_text_match_rate": aae_match_rate,
            "SAE_text_match_rate": sae_match_rate,
            "AAE_back_text_match_rate": back_match_rate,
        }
        add_metric(row, "DGI", bootstrap_proportion(dgi_values, args.n_bootstrap, rng))
        add_metric(
            row,
            "two_way_DGI",
            bootstrap_proportion(two_way_values, args.n_bootstrap, rng),
        )
        add_metric(
            row,
            "cDGI_stability_only",
            bootstrap_proportion(stable_values, args.n_bootstrap, rng),
        )
        add_metric(row, "cDGI", bootstrap_proportion(cdgi_values, args.n_bootstrap, rng))
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary["_order"] = summary["model"].map(MODEL_ORDER).fillna(len(MODEL_ORDER))
    summary = summary.sort_values(["_order", "model"]).drop(columns="_order").reset_index(drop=True)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output, index=False)
    formatted_path = output.with_name(f"{output.stem}_formatted.csv")
    formatted_columns = [
        "model",
        "DGI_formatted",
        "two_way_DGI_formatted",
        "cDGI_formatted",
        "n_valid_DGI",
        "n_conditioned_cDGI",
        "cDGI_condition",
    ]
    summary[formatted_columns].to_csv(formatted_path, index=False)
    latex_path = output.with_suffix(".tex")
    write_latex_table(summary, latex_path)
    if not annotation_diagnostics.empty:
        annotation_diagnostics.to_csv(
            output.with_name(f"{output.stem}_annotation_diagnostics.csv"), index=False
        )

    terminal = summary[
        [
            "model",
            "DGI_formatted",
            "two_way_DGI_formatted",
            "cDGI_formatted",
            "n_valid_DGI",
            "n_conditioned_cDGI",
            "cDGI_condition",
        ]
    ].rename(
        columns={
            "DGI_formatted": "DGI (95% CI)",
            "two_way_DGI_formatted": "Two-way DGI (95% CI)",
            "cDGI_formatted": "cDGI (95% CI)",
        }
    )
    print("\n=== Sentiment DGI/cDGI summary ===")
    print(terminal.to_string(index=False))
    print(f"\nSaved numeric summary:   {output}")
    print(f"Saved formatted summary: {formatted_path}")
    print(f"Saved LaTeX table:       {latex_path}")


if __name__ == "__main__":
    main()
