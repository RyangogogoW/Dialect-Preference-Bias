"""Reparse GSM8K generations and rewrite prediction/correct columns."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from e3_base_mmlu import normalize_gsm8k_prediction, normalize_numeric_answer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.input)
    if "generation" not in df.columns:
        raise ValueError("Input CSV must contain a generation column.")
    if "gold" not in df.columns:
        raise ValueError("Input CSV must contain a gold column.")

    df["prediction"] = df["generation"].map(normalize_gsm8k_prediction)
    df["gold_normalized"] = df["gold"].map(normalize_numeric_answer)
    df["correct"] = df["prediction"].astype(str) == df["gold_normalized"].astype(str)
    df["parse_failed"] = df["prediction"].astype(str).eq("")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)

    summary = pd.DataFrame(
        [
            {
                "n": len(df),
                "accuracy": df["correct"].mean(),
                "parse_failure_rate": df["parse_failed"].mean(),
            }
        ]
    )
    if args.summary_output is not None:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.summary_output, index=False)
    print(summary.to_string(index=False))
    print(f"Wrote reparsed predictions: {args.output}")


if __name__ == "__main__":
    main()

