"""Write the input files that the experiment scripts expect from data/real_aae/real_aae.csv.

  dataset_pipeline/full_dataset.csv     aae_text, sae_text, aae_back_text      (sentiment / DGI / cDGI)
  dataset_pipeline/splited_sae_aae.csv  the triplets plus the aligned context /
                                        continuation split                     (PPL, LP, MC, steering)

  python data/prepare_inputs.py
"""
import argparse
from pathlib import Path

import pandas as pd

SPLIT_COLS = ["aae_text", "sae_text", "aae_back_text", "sae_context", "sae_continuation",
              "sae_split_idx", "sae_split_score", "aae_split_idx", "aae_context",
              "aae_continuation", "n_align_pairs", "align_mean_score", "split_status"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/real_aae/real_aae.csv")
    ap.add_argument("--out-dir", default="dataset_pipeline")
    args = ap.parse_args()

    df = pd.read_csv(args.input).sort_values("id").reset_index(drop=True)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df[["aae_text", "sae_text", "aae_back_text"]].to_csv(out / "full_dataset.csv", index=False)
    df[SPLIT_COLS].to_csv(out / "splited_sae_aae.csv", index=False)
    print(f"wrote {len(df)} rows to {out}/full_dataset.csv and {out}/splited_sae_aae.csv")


if __name__ == "__main__":
    main()
