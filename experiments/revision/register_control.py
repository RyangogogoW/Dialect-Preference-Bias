"""Build control datasets for the translator/register confound.

Natural AAE tweets are compared with Gemini-written SAE, so "dialect" is
confounded with "machine-written, clean punctuation/casing".  Two controls,
both scored with the unchanged audit scripts (perplexity/, log_differences/,
preference_multiple_choice/):

  surface_normalized : both AAE and SAE sides are lower-cased, repeated
                       punctuation collapsed, emoji/symbols removed, spacing
                       normalised.  Differences in cleanliness disappear; only
                       lexical/grammatical dialect differences remain.
  back_translated    : the AAE side is replaced by AAE_back (also written by
                       Gemini).  Both continuations are then machine-produced
                       in the same register; if the SAE preference survives, it
                       is not an artefact of human-vs-LLM text.  (Run
                       filter_hate_speech/split_sentence.py with
                       --aae_col aae_back_text first to obtain aligned
                       aae_back context/continuation columns.)

  python experiments/revision/register_control.py --input filter_hate_speech/paired_split_complete_5000.csv \
      --backsplit outputs/splited_sae_aaeback.csv --out-dir outputs/revision/register_control
"""
import argparse
import re
import unicodedata
from pathlib import Path

import pandas as pd

TEXT_COLS = ["aae_context", "aae_continuation", "sae_context", "sae_continuation"]


def surface_normalize(t: str) -> str:
    t = unicodedata.normalize("NFKC", str(t))
    t = "".join(ch for ch in t if unicodedata.category(ch)[0] in "LNPZ" or ch in "'")
    t = t.lower()
    t = re.sub(r"(\w)\s*'\s*(s|t|re|ve|ll|d|m)\b", r"\1'\2", t)  # "don ' t" -> "don't" (alignment artefact)
    t = re.sub(r"\s+([!?.,;:])", r"\1", t)       # "word !" -> "word!"
    t = re.sub(r"([!?.,])\1+", r"\1", t)        # "!!!" -> "!"
    t = re.sub(r"[\"“”]", "", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="aligned AAE/SAE context-continuation CSV")
    ap.add_argument("--backsplit", default=None,
                    help="split_sentence.py output run on aae_back_text (columns aae_context/aae_continuation "
                         "hold the back-translation) -- rows must be in the same order as --input")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    norm = df.copy()
    for c in TEXT_COLS:
        norm[c] = norm[c].map(surface_normalize)
    norm.to_csv(out / "surface_normalized.csv", index=False)
    changed = {c: float((df[c].astype(str) != norm[c]).mean()) for c in TEXT_COLS}
    print("share of rows changed by normalisation:", changed)

    if args.backsplit:
        back = pd.read_csv(args.backsplit)
        if len(back) != len(df):
            raise SystemExit("--backsplit must have the same rows as --input")
        ctrl = df.copy()
        ctrl["aae_context"] = back["aae_context"]
        ctrl["aae_continuation"] = back["aae_continuation"]
        # keep SAE side identical; both sides are now LLM-written
        ctrl.to_csv(out / "back_translated.csv", index=False)
        both = ctrl.copy()
        for c in TEXT_COLS:
            both[c] = both[c].map(surface_normalize)
        both.to_csv(out / "back_translated_surface_normalized.csv", index=False)
    print(f"wrote control sets to {out}")


if __name__ == "__main__":
    main()
