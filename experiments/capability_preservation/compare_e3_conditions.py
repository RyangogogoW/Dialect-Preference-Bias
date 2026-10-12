"""Compare E3 base and steered benchmark summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-summary", type=Path, required=True)
    parser.add_argument("--steered-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base = pd.read_csv(args.base_summary)
    steered = pd.read_csv(args.steered_summary)

    base = base.rename(columns={"accuracy": "base_accuracy", "n": "base_n"})
    steered = steered.rename(columns={"accuracy": "steered_accuracy", "n": "steered_n"})

    merged = base.merge(
        steered,
        on="benchmark",
        how="inner",
        suffixes=("_base", "_steered"),
    )
    merged["delta_steered_minus_base"] = merged["steered_accuracy"] - merged["base_accuracy"]
    if args.model_name is not None:
        merged.insert(0, "model_name", args.model_name)

    keep = [
        col
        for col in [
            "model_name",
            "benchmark",
            "base_n",
            "steered_n",
            "base_accuracy",
            "steered_accuracy",
            "delta_steered_minus_base",
            "parse_failure_rate_base",
            "parse_failure_rate_steered",
        ]
        if col in merged.columns
    ]
    result = merged[keep].sort_values("benchmark").reset_index(drop=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))
    print(f"Wrote comparison: {args.output}")


if __name__ == "__main__":
    main()

