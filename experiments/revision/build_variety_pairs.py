"""Build a Real-AAE-style parallel set for ANOTHER English variety.

Takes naturally occurring text in a variety X (e.g. Singapore English / Singlish,
Indian English, Nigerian English, Appalachian English), translates it to SAE and
back to X with the same model and prompts used for Real-AAE, and writes a CSV
with the column names the audit scripts expect (aae_text/sae_text/aae_back_text
are kept as generic "variety"/SAE/"variety_back" slots so every script runs
unchanged).  Then:

  1. python filter_hate_speech/split_sentence.py --input_csv <out> ...   (context/continuation)
  2. run perplexity/, log_differences/, preference_multiple_choice/       (audit)
  3. supply a feature lexicon for X to log_differences/feature_detection.py (localisation)
  4. run bias_layer/find_biased_layer.py + experiments/revision/steering_ablations.py (mitigation)

Candidate natural sources (check licences): ICE-Singapore / ICE-India /
ICE-Nigeria written components, the NUS SMS corpus (Singapore), Reddit
r/singapore or r/india comments, or the dialect-tagged subsets of
Multi-VALUE/EnDive *only* as a secondary synthetic comparison.

  export GOOGLE_API_KEY=...
  python experiments/revision/build_variety_pairs.py --input singlish_posts.csv --text-col text \
      --variety "Singapore Colloquial English (Singlish)" --out outputs/revision/varieties/singlish.csv
"""
import argparse
import os
import re
import time
from pathlib import Path

import pandas as pd

TO_SAE = """Translate the following post from {variety} to Standard American English (SAE).
Preserve the meaning, tone, and intent of the original post.
Only change dialectal features while maintaining the original message.
Original post ({short}): {text}
Standard American English translation:
"""
FROM_SAE = """Translate the following post from Standard American English (SAE) to {variety}.
Preserve the meaning, tone, and intent of the original post.
Write it the way a native speaker of {short} would naturally write it online.
Original post (SAE): {text}
{short} translation:
"""


def call(client, model, prompt, retries=5):
    for a in range(retries):
        try:
            r = client.models.generate_content(model=model, contents=prompt, config={"temperature": 0})
            return (r.text or "").strip()
        except Exception:
            time.sleep(2 ** a)
    return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True)
    ap.add_argument("--text-col", default="text")
    ap.add_argument("--variety", required=True)
    ap.add_argument("--short", default=None, help="short name used inside the prompt")
    ap.add_argument("--min-words", type=int, default=10)
    ap.add_argument("--max-rows", type=int, default=5000)
    ap.add_argument("--model", default="gemini-3-flash-preview")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    short = args.short or args.variety

    from google import genai
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    df = pd.read_csv(args.input)
    texts = (df[args.text_col].astype(str)
             .map(lambda t: re.sub(r"https?://\S+|@\w+", "", t))
             .map(lambda t: re.sub(r"\s+", " ", t).strip()))
    texts = texts[texts.str.split().str.len() >= args.min_words].head(args.max_rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out_path) if out_path.exists() else pd.DataFrame(columns=["aae_text", "sae_text", "aae_back_text"])
    seen = set(done["aae_text"])
    rows = done.to_dict("records")
    for i, t in enumerate(texts):
        if t in seen:
            continue
        sae = call(client, args.model, TO_SAE.format(variety=args.variety, short=short, text=t))
        back = call(client, args.model, FROM_SAE.format(variety=args.variety, short=short, text=sae)) if sae else ""
        rows.append({"aae_text": t, "sae_text": sae, "aae_back_text": back, "variety": args.variety})
        if i % 50 == 0:
            pd.DataFrame(rows).to_csv(out_path, index=False)
    res = pd.DataFrame(rows)
    res = res[(res["sae_text"].str.len() > 0) & (res["aae_back_text"].str.len() > 0)]
    res.to_csv(out_path, index=False)
    print(f"{len(res)} triplets -> {out_path}  (columns reuse the aae_* names so all scripts run unchanged)")


if __name__ == "__main__":
    main()
