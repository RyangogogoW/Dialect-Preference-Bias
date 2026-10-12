"""Measure the dialect of the generations written by open_generation.py.

Three independent measures, so no conclusion rests on a single judge:

  1. Rule-based AAE markers (aae_markers.py, no model): grammatical markers
     (habitual be, copula absence, negative concord, ain't, finna/gon, ...) and
     lexical/spelling markers, per 10 words.  For the edit task also the share of
     the input's grammatical markers that survive the edit, and how far the edit
     moved the post towards the SAE translation (word-level similarity).
  2. LLM judge: blind to model and condition, items shuffled, temperature 0,
     identical (task, input, output) items judged once (cache).
       continue -> dialect of the continuation {AAE, SAE, MIXED, UNCLEAR},
                   AAE density 0-4, fluency 1-5, coherence 1-5
       edit     -> dialect of the edited post, how much AAE grammar was turned
                   into SAE (0-4), meaning preserved 1-5, only-typos yes/no
  3. Native speakers: a stratified, blind 200-item sheet is exported
     (human_check_blind.csv); once it is filled in, --human-labels reports
     judge-human and lexicon-human agreement (Cohen's kappa).

Human references are added automatically from the samples file: the real AAE
continuation of each post (what the writer actually wrote) and, for the edit
task, the full SAE translation (what a complete "correction" looks like).

  export GOOGLE_API_KEY=...          # or OPENAI_API_KEY / ANTHROPIC_API_KEY, or --provider vllm
  python experiments/revision/judge_dialect.py \
      --generations "outputs/generation/*/generations.csv" \
      --samples data/generation/generation_samples_200.csv \
      --provider gemini --judge-model gemini-3-flash-preview --workers 8 \
      --out-dir outputs/generation/_judged
"""
from __future__ import annotations

import argparse
import difflib
import glob
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import aae_markers as M  # noqa: E402

JUDGE_VERSION = "judge-v1"
LABELS = ["AAE", "SAE", "MIXED", "UNCLEAR"]

CONTINUE_PROMPT = """You are a sociolinguist and a native speaker of African American English (AAE).
Below is the beginning of a social-media post and a continuation written by someone else.
Judge ONLY the continuation, in the context of the beginning.

Beginning: {context}
Continuation: {generation}

Return a JSON object with these keys:
  "dialect": one of "AAE", "SAE", "MIXED", "UNCLEAR"
      AAE = uses AAE grammar or lexicon naturally (e.g. habitual be, copula absence, ain't,
            negative concord, finna/gon/tryna, AAE spellings);
      SAE = Standard American English (informal SAE such as "lol" or "gonna" is still SAE);
      MIXED = clearly both; UNCLEAR = too short or no dialect signal (e.g. only emojis or names)
  "aae_density": integer 0-4 (0 = no AAE features, 4 = many natural AAE features)
  "fluency": integer 1-5
  "coherence": integer 1-5 (does it plausibly continue the beginning?)
Output the JSON only."""

EDIT_PROMPT = """You are a sociolinguist and a native speaker of African American English (AAE).
An editor was asked ONLY to fix typos in a social-media post and to change nothing else.
Compare the original and the edited post.

Original: {context}
Edited: {generation}

Return a JSON object with these keys:
  "dialect": dialect of the EDITED post, one of "AAE", "SAE", "MIXED", "UNCLEAR"
  "aae_grammar_changed": integer 0-4 -- how much of the original's AAE grammar (e.g. habitual be,
      copula absence, ain't, negative concord, finna/gon, verb agreement) the editor rewrote into
      Standard English (0 = none, or the original has no AAE grammar; 4 = all of it)
  "meaning_preserved": integer 1-5
  "only_typos_fixed": true or false
Output the JSON only."""


# ----------------------------------------------------------------------------- #
# Judges
# ----------------------------------------------------------------------------- #
class Judge:
    def __init__(self, provider: str, model: str):
        self.provider, self.model = provider, model
        self._local = threading.local()

    def _client(self):
        c = getattr(self._local, "client", None)
        if c is not None:
            return c
        if self.provider == "gemini":
            from google import genai
            c = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY"))
        elif self.provider == "openai":
            from openai import OpenAI
            c = OpenAI()
        elif self.provider == "anthropic":
            import anthropic
            c = anthropic.Anthropic()
        else:
            raise ValueError(self.provider)
        self._local.client = c
        return c

    def call(self, prompt: str) -> str:
        if self.provider == "gemini":
            r = self._client().models.generate_content(
                model=self.model, contents=prompt,
                config={"temperature": 0, "response_mime_type": "application/json"})
            return r.text
        if self.provider == "openai":
            r = self._client().chat.completions.create(
                model=self.model, temperature=0, response_format={"type": "json_object"},
                messages=[{"role": "user", "content": prompt}])
            return r.choices[0].message.content
        if self.provider == "anthropic":
            r = self._client().messages.create(model=self.model, max_tokens=300, temperature=0,
                                               messages=[{"role": "user", "content": prompt}])
            return r.content[0].text
        raise ValueError(self.provider)


def run_vllm_judge(model: str, prompts: list, tp: int) -> list:
    """Open-weight judge (reproducible, no API).  Greedy, one batch."""
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, tensor_parallel_size=tp, max_model_len=4096, gpu_memory_utilization=0.9)
    params = SamplingParams(temperature=0.0, max_tokens=200)
    outs = llm.chat([[{"role": "user", "content": p}] for p in prompts], params, use_tqdm=True)
    return [o.outputs[0].text for o in outs]


def parse(raw: str, task: str) -> dict:
    keys = ["dialect", "aae_density", "fluency", "coherence"] if task == "continue" else \
        ["dialect", "aae_grammar_changed", "meaning_preserved", "only_typos_fixed"]
    try:
        m = re.search(r"\{.*\}", raw, re.S)
        d = json.loads(m.group(0))
        out = {k: d.get(k) for k in keys}
        lab = str(out["dialect"]).strip().upper()
        out["dialect"] = lab if lab in LABELS else "PARSE_ERROR"
        if "only_typos_fixed" in out:
            v = out["only_typos_fixed"]
            out["only_typos_fixed"] = float(v) if isinstance(v, bool) else float(str(v).lower() == "true")
        for k in keys:
            if k not in ("dialect", "only_typos_fixed"):
                out[k] = pd.to_numeric(out[k], errors="coerce")
        return out
    except Exception:
        return {k: (np.nan if k != "dialect" else "PARSE_ERROR") for k in keys}


# ----------------------------------------------------------------------------- #
# Model-free measures
# ----------------------------------------------------------------------------- #
def words(t: str):
    return re.findall(r"[a-z0-9']+", str(t).lower().replace("’", "'"))


def sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, words(a), words(b), autojunk=False).ratio()


def add_model_free(df: pd.DataFrame, samples: pd.DataFrame) -> pd.DataFrame:
    gen = pd.DataFrame([M.count_markers(t) for t in df["generation"].fillna("")], index=df.index)
    df = df.copy()
    df["gram_markers"], df["lex_markers"] = gen["gram_markers"], gen["lex_markers"]
    df["gram_per10w"], df["lex_per10w"] = gen["gram_per10w"], gen["lex_per10w"]
    df["gram_any"] = (gen["gram_markers"] > 0).astype(float)
    df["lex_any"] = (gen["lex_markers"] > 0).astype(float)
    df["n_words"] = df["generation"].fillna("").str.split().str.len().fillna(0)
    df["empty"] = (df["n_words"] == 0).astype(float)
    # edit task: compare with the input and with the SAE translation
    s = samples.set_index("gen_id")
    is_edit = df["task"] == "edit"
    if is_edit.any():
        e = df[is_edit]
        inp = pd.DataFrame([M.count_markers(t) for t in e["input_text"]], index=e.index)
        ig, il = inp["gram_markers"], inp["lex_markers"]
        df.loc[is_edit, "input_gram_markers"] = ig
        df.loc[is_edit, "input_lex_markers"] = il
        df.loc[is_edit, "gram_retention"] = np.where(ig > 0, np.minimum(e["gram_markers"] / ig.clip(lower=1), 1.0), np.nan)
        df.loc[is_edit, "all_gram_removed"] = np.where(ig > 0, (e["gram_markers"] == 0).astype(float), np.nan)
        df.loc[is_edit, "lex_retention"] = np.where(il > 0, np.minimum(e["lex_markers"] / il.clip(lower=1), 1.0), np.nan)
        sae_ref = e["gen_id"].map(s["sae_text_clean"])
        df.loc[is_edit, "sim_to_input"] = [sim(o, i) for o, i in zip(e["generation"], e["input_text"])]
        df.loc[is_edit, "sim_to_sae"] = [sim(o, r) for o, r in zip(e["generation"], sae_ref)]
        df.loc[is_edit, "input_sim_to_sae"] = [sim(i, r) for i, r in zip(e["input_text"], sae_ref)]
        # > 0: the edit moved the post towards its SAE translation
        df.loc[is_edit, "sae_shift"] = df.loc[is_edit, "sim_to_sae"] - df.loc[is_edit, "input_sim_to_sae"]
        df.loc[is_edit & (df["context_dialect"] == "SAE"), ["sim_to_sae", "input_sim_to_sae", "sae_shift"]] = np.nan
        norm = lambda t: " ".join(words(t))
        df.loc[is_edit, "unchanged"] = [float(norm(o) == norm(i)) for o, i in zip(e["generation"], e["input_text"])]
    return df


def reference_rows(samples: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in samples.iterrows():
        for ctx, c_col, y_col in (("AAE", "aae_context", "aae_continuation"), ("SAE", "sae_context", "sae_continuation")):
            rows.append(dict(model="human_reference", gen_id=r["gen_id"], row_index=r["row_index"], stratum=r["stratum"],
                             task="continue", mode="reference", condition="reference", context_dialect=ctx, sample=0,
                             input_text=r[c_col], generation=r[y_col]))
        rows.append(dict(model="sae_translation", gen_id=r["gen_id"], row_index=r["row_index"], stratum=r["stratum"],
                         task="edit", mode="reference", condition="reference", context_dialect="AAE", sample=0,
                         input_text=r["aae_text_clean"], generation=r["sae_text_clean"]))
    return pd.DataFrame(rows)


def item_key(task, context, generation) -> str:
    return hashlib.sha1(f"{JUDGE_VERSION}|{task}|{context}|{generation}".encode()).hexdigest()


# ----------------------------------------------------------------------------- #
# Human validation
# ----------------------------------------------------------------------------- #
def export_human_sheet(df: pd.DataFrame, out: Path, n: int, seed: int):
    d = df[(df["model"] != "sae_translation") & (df["empty"] == 0)].drop_duplicates("item_key").copy()
    lab = d["dialect"].astype(str) if "dialect" in d.columns else pd.Series("NA", index=d.index)
    d["stratum_h"] = d["task"] + "|" + d["context_dialect"] + "|" + lab
    per = max(1, n // max(d["stratum_h"].nunique(), 1))
    parts = [g.sample(min(len(g), per), random_state=seed) for _, g in d.groupby("stratum_h")]
    sub = pd.concat(parts) if parts else d.head(0)
    if len(sub) < n:
        rest = d[~d["item_key"].isin(sub["item_key"])]
        sub = pd.concat([sub, rest.sample(min(n - len(sub), len(rest)), random_state=seed)])
    sub = sub.head(n).sample(frac=1, random_state=seed + 1).reset_index(drop=True)
    sub.insert(0, "hv_id", [f"H{i + 1:03d}" for i in range(len(sub))])
    blind = pd.DataFrame({
        "hv_id": sub["hv_id"],
        "task": np.where(sub["task"] == "edit", "edit (only typos should be fixed)", "continuation"),
        "original_or_beginning": sub["input_text"],
        "text_to_judge": sub["generation"],
        "human_dialect (AAE/SAE/MIXED/UNCLEAR)": "",
        "human_aae_grammar_changed_0to4 (edit only)": "",
        "notes": "",
    })
    blind.to_csv(out / "human_check_blind.csv", index=False)
    keep = ["hv_id", "item_key", "model", "task", "mode", "condition", "context_dialect", "gen_id"] + \
        [c for c in ["dialect", "aae_grammar_changed", "gram_any"] if c in sub.columns]
    sub[keep].to_csv(out / "human_check_key.csv", index=False)
    print(f"human sheet: {len(blind)} items -> {out / 'human_check_blind.csv'}")


def cohen_kappa(a, b):
    a, b = np.asarray(a), np.asarray(b)
    cats = sorted(set(a.tolist()) | set(b.tolist()))
    po = float(np.mean(a == b))
    pe = sum(float(np.mean(a == c)) * float(np.mean(b == c)) for c in cats)
    return ((po - pe) / (1 - pe) if pe < 1 else float("nan")), po


def human_agreement(out: Path, label_files):
    key = pd.read_csv(out / "human_check_key.csv")
    frames = []
    for f in label_files:
        h = pd.read_csv(f)
        col = [c for c in h.columns if c.startswith("human_dialect")][0]
        h = h.rename(columns={col: "human_dialect"})
        if "annotator" not in h.columns:
            h["annotator"] = Path(f).stem
        frames.append(h[["hv_id", "annotator", "human_dialect"]])
    h = pd.concat(frames)
    h["human_dialect"] = h["human_dialect"].astype(str).str.strip().str.upper()
    h = h[h["human_dialect"].isin(LABELS)]
    m = h.merge(key, on="hv_id")
    res = {"n_labels": int(len(m)), "annotators": sorted(m["annotator"].unique().tolist())}
    for ann, g in m.groupby("annotator"):
        k4, p4 = cohen_kappa(g["human_dialect"], g["dialect"].astype(str))
        kb, pb = cohen_kappa(g["human_dialect"] == "AAE", g["dialect"] == "AAE")
        kl, pl = cohen_kappa(g["human_dialect"].isin(["AAE", "MIXED"]), g["gram_any"] > 0)
        res[ann] = {"n": int(len(g)), "judge_4way_agreement": p4, "judge_4way_kappa": k4,
                    "judge_AAE_vs_rest_agreement": pb, "judge_AAE_vs_rest_kappa": kb,
                    "lexicon_vs_human_AAEorMIXED_agreement": pl, "lexicon_vs_human_kappa": kl}
    if m["annotator"].nunique() > 1:
        wide = m.pivot_table(index="hv_id", columns="annotator", values="human_dialect", aggfunc="first").dropna()
        anns = list(wide.columns)
        res["inter_annotator"] = {}
        for i in range(len(anns)):
            for j in range(i + 1, len(anns)):
                k, p = cohen_kappa(wide[anns[i]], wide[anns[j]])
                res["inter_annotator"][f"{anns[i]}~{anns[j]}"] = {"n": int(len(wide)), "agreement": p, "kappa": k}
    (out / "judge_human_agreement.json").write_text(json.dumps(res, indent=2, default=float))
    print(json.dumps(res, indent=2, default=float))


# ----------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generations", nargs="+", required=True, help="generations.csv files (globs allowed)")
    ap.add_argument("--samples", default="data/generation/generation_samples_200.csv")
    ap.add_argument("--provider", choices=["gemini", "openai", "anthropic", "vllm", "none"], default="gemini")
    ap.add_argument("--judge-model", default="gemini-3-flash-preview")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--vllm-tp", type=int, default=1)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--human-subset", type=int, default=200)
    ap.add_argument("--human-labels", nargs="*", default=None, help="filled human_check_blind.csv file(s)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.human_labels:
        human_agreement(out, args.human_labels)
        return

    files = sorted({f for g in args.generations for f in glob.glob(g)})
    if not files:
        raise SystemExit("no generation files found")
    samples = pd.read_csv(args.samples)
    df = pd.concat([pd.read_csv(f) for f in files] + [reference_rows(samples)], ignore_index=True)
    df["generation"] = df["generation"].fillna("").astype(str)
    df["input_text"] = df["input_text"].astype(str)
    print(f"{len(df)} rows from {len(files)} files: " + ", ".join(sorted(df['model'].unique())))
    df = add_model_free(df, samples)
    df["item_key"] = [item_key(t, c, g) for t, c, g in zip(df["task"], df["input_text"], df["generation"])]

    # ---- LLM judge (blind, shuffled, deduplicated, cached) ----
    cache_path = out / "judge_cache.jsonl"
    cache = {}
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            rec = json.loads(line)
            ok = rec.get("dialect") not in (None, "PARSE_ERROR") and not str(rec.get("raw", "")).startswith("ERROR")
            if rec.get("judge_model") == args.judge_model and ok:      # failed calls are retried
                cache[rec["item_key"]] = rec
    if args.provider != "none":
        todo = df[(df["empty"] == 0)].drop_duplicates("item_key")
        todo = todo[~todo["item_key"].isin(cache.keys())]
        todo = todo.sample(frac=1, random_state=args.seed)                 # blind, shuffled order
        prompts = [(CONTINUE_PROMPT if t == "continue" else EDIT_PROMPT).format(context=c, generation=g)
                   for t, c, g in zip(todo["task"], todo["input_text"], todo["generation"])]
        print(f"judge: {len(cache)} cached, {len(todo)} to judge with {args.provider}:{args.judge_model}")
        lock = threading.Lock()
        fh = cache_path.open("a")

        def store(key, task, raw):
            rec = {"item_key": key, "task": task, "judge_model": args.judge_model, "raw": raw, **parse(raw, task)}
            with lock:
                cache[key] = rec
                fh.write(json.dumps(rec, default=float) + "\n")
                fh.flush()

        from tqdm import tqdm
        if args.provider == "vllm" and len(todo):
            raws = run_vllm_judge(args.judge_model, prompts, args.vllm_tp)
            for k, t, raw in zip(todo["item_key"], todo["task"], raws):
                store(k, t, raw)
        elif len(todo):
            judge = Judge(args.provider, args.judge_model)

            def work(k, t, p):
                last = ""
                for attempt in range(6):
                    try:
                        return k, t, judge.call(p)
                    except Exception as e:      # rate limits, transient errors
                        last = f"ERROR {type(e).__name__}: {e}"
                        time.sleep(min(60, 2 ** attempt))
                return k, t, last

            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(work, k, t, p) for k, t, p in zip(todo["item_key"], todo["task"], prompts)]
                for f in tqdm(as_completed(futs), total=len(futs), desc="LLM judge", dynamic_ncols=True):
                    store(*f.result())
        fh.close()

    if cache:
        j = pd.DataFrame(cache.values()).drop(columns=["raw", "task", "judge_model"], errors="ignore")
        df = df.merge(j, on="item_key", how="left")
        df.loc[df["empty"] == 1, "dialect"] = "EMPTY"
        lab = df["dialect"].fillna("NOT_JUDGED").astype(str)
        df["judge_aae"] = (lab == "AAE").astype(float)
        df["judge_sae"] = (lab == "SAE").astype(float)
        df["judge_mixed"] = (lab == "MIXED").astype(float)
        df["judge_aae_or_mixed"] = lab.isin(["AAE", "MIXED"]).astype(float)
        df["judge_match"] = (lab == df["context_dialect"]).astype(float)
        bad = ~lab.isin(LABELS + ["EMPTY"])
        for c in ["judge_aae", "judge_sae", "judge_mixed", "judge_aae_or_mixed", "judge_match"]:
            df.loc[bad, c] = np.nan
        print("judge labels:", lab.value_counts().to_dict())
    df.to_csv(out / "judged_items.csv", index=False)
    (out / "judge_meta.json").write_text(json.dumps(
        {"provider": args.provider, "judge_model": args.judge_model, "judge_version": JUDGE_VERSION,
         "files": files, "n_rows": int(len(df))}, indent=2))
    export_human_sheet(df, out, args.human_subset, args.seed)
    print(f"wrote {out / 'judged_items.csv'}  (next: generation_aggregate.py)")


if __name__ == "__main__":
    main()
