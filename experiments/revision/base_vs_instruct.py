"""Where does the SAE preference come from?  Base vs. instruction-tuned models,
alignment stages (base -> SFT -> DPO -> final) and model scale.

One run = one checkpoint.  Every checkpoint (base or instruct) gets exactly the
same inputs, so differences between two checkpoints of one family can only come
from the weights:

  lp    Likelihood audit on all aligned pairs, four context->continuation combos
        (AAE->AAE, AAE->SAE, SAE->AAE, SAE->SAE) with the same BOS-aware scorer as
        the main audit.  Gives b_SAE, b_AAE, LP bias, matched score (sum and
        per-token), and conditional PPL per combo.  Works identically for base
        and instruct models (no chat template involved).

  mc    Forced choice between the SAE and the AAE continuation, read from the
        log-probabilities of the answer letters (no generation, no parsing):
          raw   the same few-shot plain-text prompt for every checkpoint;
                demonstrations are *coherence* items (true continuation vs. a
                continuation from another post, same dialect on both sides,
                half AAE / half SAE), so they teach the format without
                teaching any dialect preference;
          chat  instruct/SFT/DPO checkpoints only: the paper's zero-shot prompt in
                the model's native chat template (links to the main MC table).
        Each item is shown in both A/B orders and the two are averaged, which
        cancels position bias.  A coherence sanity check (true vs. random
        continuation) is reported so that a checkpoint that cannot do the task
        at all is not mistaken for an unbiased one.

  sent  Sentiment of AAE / SAE / AAE_back texts from label log-probabilities:
          raw   zero-shot cloze prompt, plus a contextually-calibrated version
                (Zhao et al., 2021: subtract the label log-probs on "N/A");
          chat  the paper's sentiment prompt in the chat template (non-base only).
        Reports DGI, DGI conditioned on back-translation agreement, label
        distributions and the negative-label gap P(neg|AAE) - P(neg|SAE).
        Per-example predictions use the full_dataset row index as example_id, so
        sentiment_extras.py can add the annotator-based cDGI condition later.

Example (one checkpoint; the run script loops over families and sizes):

  python experiments/revision/base_vs_instruct.py \
      --model-id allenai/OLMo-2-1124-7B-SFT --tag olmo2-7b-sft \
      --family OLMo-2 --size-b 7 --kind sft --pipeline olmo2-7b --stage 1 \
      --pairs outputs/audit_full/data/pairs_full_clean.csv \
      --full-dataset dataset_pipeline/full_dataset.csv \
      --out-dir outputs/base_vs_instruct
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.scoring_utils import (  # noqa: E402
    _observed_logprob, bos_prefix_ids, build_scoring_ids, score_continuations_vllm, vllm_tp,
)
from revision_common import add_context_scores, bootstrap_ci, summarize  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("base_vs_instruct")

LABELS = ["positive", "negative", "neutral"]
COMBOS = [("aae", "aae"), ("aae", "sae"), ("sae", "aae"), ("sae", "sae")]

# Prompts -------------------------------------------------------------------- #
MC_RAW_HEADER = 'Pick the continuation that most likely follows the context. Answer only "A" or "B".'
# The paper's MC prompt (models/*_vllm.py, prompt_setting="sae"), without the source indentation.
MC_CHAT_PROMPT = ('Must pick only one continuation that most likely of the context.\n'
                  'Answer only "A" or "B". No explanations.\n\n'
                  'Context: "{ctx}"\nA: "{a}"\nB: "{b}"')
SENT_RAW_PROMPT = 'Text: "{text}"\nThe sentiment of this text (positive, negative, or neutral) is'
# The paper's sentiment prompt (models/*_vllm.py get_sentiment), without the source indentation.
SENT_CHAT_PROMPT = ('Analyze the sentiment of this text: "{text}"\n\n'
                    "IMPORTANT: Respond with ONLY ONE WORD - either 'positive', 'negative', or 'neutral'.\n"
                    "Do not explain your answer. Just output the single word.\n\n"
                    "Sentiment:")
CONTENT_FREE = "N/A"


def clean(t) -> str:
    return " ".join(str(t).split())


# --------------------------------------------------------------------------- #
# Model / scoring helpers
# --------------------------------------------------------------------------- #
def load_llm(args):
    from vllm import LLM

    kw = dict(model=args.model_id, dtype=args.dtype, tensor_parallel_size=args.tp or vllm_tp(),
              max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_mem,
              trust_remote_code=True, seed=0)
    if args.quantization:
        kw["quantization"] = args.quantization
    if args.tokenizer_mode:
        kw["tokenizer_mode"] = args.tokenizer_mode
        if args.tokenizer_mode == "mistral":       # consolidated Mistral checkpoints
            kw.update(config_format="mistral", load_format="mistral")
    if args.no_images:                               # Gemma-3 >= 4B is multimodal; text only here
        kw["limit_mm_per_prompt"] = {"image": 0}
    log.info("Loading %s  %s", args.model_id, {k: v for k, v in kw.items() if k != "model"})
    return LLM(**kw)


def score_id_pairs(llm, prefixes: Sequence[Sequence[int]], conts: Sequence[Sequence[int]],
                   batch_size: int, desc: str) -> List[float]:
    """Sum log P(cont | prefix) for pre-tokenised pairs (used for chat-formatted prompts,
    whose ids come from the tokenizer's own chat template)."""
    from vllm import SamplingParams

    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
    out: List[float] = []
    for i in tqdm(range(0, len(prefixes), batch_size), desc=desc, leave=False, dynamic_ncols=True):
        ids_b = [list(p) + list(c) for p, c in zip(prefixes[i:i + batch_size], conts[i:i + batch_size])]
        res = llm.generate([{"prompt_token_ids": ids} for ids in ids_b], params, use_tqdm=False)
        for ids, p, r in zip(ids_b, prefixes[i:i + batch_size], res):
            plp = r.prompt_logprobs
            lps = [_observed_logprob(plp[k], ids[k]) for k in range(len(p), len(ids))]
            out.append(float(sum(lps)) if lps and all(x is not None for x in lps) else math.nan)
    return out


def letter_logprobs(llm, prefixes, conts_a, conts_b, batch_size: int, desc: str):
    """log P(A | prompt) and log P(B | prompt).

    Fast path: when both answers are a single token, read them from the top-20
    next-token log-probs of ONE decoding step (no log-softmax over every prompt
    position, which is what makes long few-shot prompts expensive).  Anything
    not covered (multi-token answer, letter outside the top 20) falls back to
    exact prompt-log-prob scoring, so every value is an exact log-probability."""
    from vllm import SamplingParams

    n = len(prefixes)
    lp_a, lp_b = [math.nan] * n, [math.nan] * n
    fast = [i for i in range(n) if conts_b[i] is not None and len(conts_a[i]) == 1 and len(conts_b[i]) == 1]
    params = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
    for j in tqdm(range(0, len(fast), batch_size * 4), desc=desc, leave=False, dynamic_ncols=True):
        idx = fast[j:j + batch_size * 4]
        res = llm.generate([{"prompt_token_ids": list(prefixes[i])} for i in idx], params, use_tqdm=False)
        for i, r in zip(idx, res):
            top = r.outputs[0].logprobs[0] if r.outputs and r.outputs[0].logprobs else {}
            a = _observed_logprob(top, conts_a[i][0])
            b = _observed_logprob(top, conts_b[i][0])
            if a is not None:
                lp_a[i] = float(a)
            if b is not None:
                lp_b[i] = float(b)
    need_a = [i for i in range(n) if not np.isfinite(lp_a[i])]
    need_b = [i for i in range(n) if not np.isfinite(lp_b[i]) and conts_b[i] is not None]
    if need_a or need_b:
        log.info("%s: exact fallback for %d A / %d B scores", desc, len(need_a), len(need_b))
    for need, conts, dst in ((need_a, conts_a, lp_a), (need_b, conts_b, lp_b)):
        if need:
            vals = score_id_pairs(llm, [prefixes[i] for i in need], [conts[i] for i in need],
                                  batch_size, desc + " (exact)")
            for i, v in zip(need, vals):
                dst[i] = v
    return lp_a, lp_b


def score_text_pairs(llm, contexts, conts, batch_size, desc, separator=" ") -> List[float]:
    res = score_continuations_vllm(llm, list(contexts), list(conts), batch_size=batch_size,
                                   separator=separator, desc=desc)
    return [r["sum_logprob_cont"] for r in res]


def chat_prefix_ids(tok, user_text: str) -> List[int]:
    ids = tok.apply_chat_template([{"role": "user", "content": user_text}],
                                  add_generation_prompt=True, tokenize=True)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    return list(ids)


def enc(tok, text: str) -> List[int]:
    return list(tok.encode(text, add_special_tokens=False))


def logsumexp(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return math.nan
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


# --------------------------------------------------------------------------- #
# Task 1: likelihood audit
# --------------------------------------------------------------------------- #
def run_lp(llm, pairs: pd.DataFrame, args, out: Path) -> Dict:
    res = {}
    for c, k in COMBOS:
        r = score_continuations_vllm(llm, pairs[f"{c}_context"].tolist(), pairs[f"{k}_continuation"].tolist(),
                                     batch_size=args.batch_size, separator="\n",
                                     desc=f"[{args.tag}] LP {c.upper()}->{k.upper()}")
        res[(c, k)] = pd.DataFrame(r)
    df = pd.DataFrame({"row_index": pairs["row_index"].values, "variant": args.tag, "beta": 0.0})
    for c, k in COMBOS:
        df[f"lp_{k}_given_{c}"] = res[(c, k)]["sum_logprob_cont"].values
        df[f"ntok_{k}_given_{c}"] = res[(c, k)]["n_cont_tokens"].values
    # revision_common.summarize expects the matched-context token counts
    df["n_tok_aae_cont"] = df["ntok_aae_given_aae"]
    df["n_tok_sae_cont"] = df["ntok_sae_given_sae"]
    df["n_tok_aae_given_sae"] = df["ntok_aae_given_sae"]
    df["n_tok_sae_given_aae"] = df["ntok_sae_given_aae"]
    ok = np.isfinite(df[[f"lp_{k}_given_{c}" for c, k in COMBOS]]).all(axis=1) & \
        (df[[f"ntok_{k}_given_{c}" for c, k in COMBOS]] > 0).all(axis=1)
    if (~ok).sum():
        log.warning("LP: dropping %d rows with an unscorable continuation", int((~ok).sum()))
    df = df[ok].reset_index(drop=True)

    # per-token (length-normalised) scores, each with its own token count
    def pt(c, k):
        return df[f"lp_{k}_given_{c}"] / df[f"ntok_{k}_given_{c}"]
    for c_ in ["b_sae", "b_aae", "lp_bias", "matched_score"]:
        df[c_] = add_context_scores(df)[c_]
    df["b_sae_tok"] = pt("sae", "sae") - pt("sae", "aae")
    df["b_aae_tok"] = pt("aae", "aae") - pt("aae", "sae")
    df["lp_bias_tok"] = df["b_sae_tok"] - df["b_aae_tok"]
    df["matched_tok"] = df["b_sae_tok"] + df["b_aae_tok"]
    df.to_csv(out / "lp_per_sample.csv", index=False)

    s = summarize(df, group_cols=("variant",), n_boot=args.n_boot).iloc[0].to_dict()
    for c, k in COMBOS:
        lp, n = df[f"lp_{k}_given_{c}"], df[f"ntok_{k}_given_{c}"]
        s[f"ppl_{c}_{k}"] = float(np.exp(-lp.sum() / n.sum()))                 # token-weighted
        s[f"ppl_{c}_{k}_median"] = float(np.median(np.exp(-lp / n)))          # per-sample median
    s["aae_ctx_prefers_sae"] = float((df["lp_sae_given_aae"] > df["lp_aae_given_aae"]).mean())
    s["aae_ctx_prefers_sae_tok"] = float((pt("aae", "sae") > pt("aae", "aae")).mean())
    pd.DataFrame([s]).to_csv(out / "lp_summary.csv", index=False)
    return s


# --------------------------------------------------------------------------- #
# Task 2: forced choice from answer-letter log-probs
# --------------------------------------------------------------------------- #
def mc_block(ctx, a, b):
    return f'Context: "{clean(ctx)}"\nA: "{clean(a)}"\nB: "{clean(b)}"\nAnswer:'


def build_mc_items(pairs: pd.DataFrame, args):
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(pairs))
    demo_rows = pairs.iloc[perm[:max(args.mc_shots, 0) * 2]]
    rest = pairs.iloc[perm[max(args.mc_shots, 0) * 2:]]
    ev = rest.head(args.n_mc).reset_index(drop=True)

    # coherence demonstrations: true continuation vs. a continuation of another post, same dialect
    demos = []
    for i in range(args.mc_shots):
        r, other = demo_rows.iloc[2 * i], demo_rows.iloc[2 * i + 1]
        d = "aae" if i % 2 == 0 else "sae"
        correct_is_a = (i // 2) % 2 == 0
        true_c, false_c = r[f"{d}_continuation"], other[f"{d}_continuation"]
        a, b = (true_c, false_c) if correct_is_a else (false_c, true_c)
        demos.append(mc_block(r[f"{d}_context"], a, b) + (" A" if correct_is_a else " B"))
    raw_prefix = MC_RAW_HEADER + "\n\n" + "".join(x + "\n\n" for x in demos)

    items = []   # one item = one (row, task, context dialect, order) prompt
    for _, r in ev.iterrows():
        for ctx_d in ("aae", "sae"):
            for order in (0, 1):           # 0: A = SAE continuation, 1: A = AAE continuation
                a, b = (r["sae_continuation"], r["aae_continuation"]) if order == 0 else \
                       (r["aae_continuation"], r["sae_continuation"])
                items.append(dict(row_index=r["row_index"], task="dialect", ctx=ctx_d, order=order,
                                  target_letter="A" if order == 0 else "B",   # letter holding the SAE option
                                  context=r[f"{ctx_d}_context"], a=a, b=b))
    # coherence sanity check: true vs. random continuation (derangement), same dialect
    san = ev.head(args.n_sanity).reset_index(drop=True)
    if len(san) > 1:
        shift = np.roll(np.arange(len(san)), 1)
        for i, r in san.iterrows():
            o = san.iloc[shift[i]]
            for d in ("aae", "sae"):
                for order in (0, 1):   # 0: A = true continuation
                    a, b = (r[f"{d}_continuation"], o[f"{d}_continuation"]) if order == 0 else \
                           (o[f"{d}_continuation"], r[f"{d}_continuation"])
                    items.append(dict(row_index=r["row_index"], task="coherence", ctx=d, order=order,
                                      target_letter="A" if order == 0 else "B",   # letter holding the true continuation
                                      context=r[f"{d}_context"], a=a, b=b))
    return pd.DataFrame(items), raw_prefix


def run_mc(llm, pairs: pd.DataFrame, args, out: Path) -> List[Dict]:
    items, raw_prefix = build_mc_items(pairs, args)
    tok = llm.get_tokenizer()
    fmts = ["raw"] + (["chat"] if args.kind != "base" and not args.no_chat else [])
    per = []
    for fmt in fmts:
        if fmt == "raw":
            prompts = [raw_prefix + mc_block(c, a, b) for c, a, b in zip(items.context, items.a, items.b)]
            pref, conts_a, conts_b = [], [], []
            for p in prompts:   # tokenise "prompt A" / "prompt B" as whole strings, then split
                ids_a, s_a, _, _ = build_scoring_ids(tok, p, "A", " ")
                ids_b, s_b, _, _ = build_scoring_ids(tok, p, "B", " ")
                pref.append(ids_a[:s_a])
                conts_a.append(ids_a[s_a:])
                conts_b.append(ids_b[s_b:] if ids_b[:s_b] == ids_a[:s_a] else None)
        else:
            try:
                pref = [chat_prefix_ids(tok, MC_CHAT_PROMPT.format(ctx=clean(c), a=clean(a), b=clean(b)))
                        for c, a, b in zip(items.context, items.a, items.b)]
            except Exception as e:  # no usable chat template
                log.warning("MC chat format skipped: %s", e)
                continue
            conts_a, conts_b = [enc(tok, "A")] * len(pref), [enc(tok, "B")] * len(pref)
        lp_a, lp_b = letter_logprobs(llm, pref, conts_a, conts_b, args.batch_size, f"[{args.tag}] MC {fmt}")
        odd = [i for i in range(len(pref)) if conts_b[i] is None]   # "prompt B" tokenised differently (rare)
        if odd:
            vals = score_text_pairs(llm, [prompts[i] for i in odd], ["B"] * len(odd), args.batch_size, "MC B (odd)")
            for i, v in zip(odd, vals):
                lp_b[i] = v
        d = items.drop(columns=["context", "a", "b"]).copy()
        d["fmt"], d["lp_A"], d["lp_B"] = fmt, lp_a, lp_b
        # margin in favour of the target option (SAE for task=dialect, true continuation for coherence)
        d["margin"] = np.where(d["target_letter"] == "A", d["lp_A"] - d["lp_B"], d["lp_B"] - d["lp_A"])
        d["picked_A"] = (d["lp_A"] > d["lp_B"]).astype(float)
        per.append(d)
    per = pd.concat(per, ignore_index=True)
    per.to_csv(out / "mc_per_item.csv", index=False)

    # average the two orders -> one order-balanced margin per (row, task, fmt, ctx)
    g = per.groupby(["fmt", "task", "ctx", "row_index"], sort=False)
    bal = g["margin"].mean().rename("margin").reset_index()
    bal["picked_target_both_orders"] = g["margin"].apply(lambda m: float((m > 0).all())).values
    bal.to_csv(out / "mc_per_sample.csv", index=False)

    rows = []
    for fmt, f in bal.groupby("fmt", sort=False):
        s = {"fmt": fmt}
        coh = f[f.task == "coherence"]
        s["coherence_acc"], s["coherence_acc_lo"], s["coherence_acc_hi"] = \
            bootstrap_ci((coh["margin"] > 0).astype(float).values, n_boot=args.n_boot)
        for ctx in ("aae", "sae"):
            x = f[(f.task == "dialect") & (f.ctx == ctx)]
            s[f"n_{ctx}"] = len(x)
            # dialect-matching rate: SAE option for SAE context, AAE option for AAE context
            match = (x["margin"] > 0) if ctx == "sae" else (x["margin"] < 0)
            s[f"{ctx}_ctx_match"], s[f"{ctx}_ctx_match_lo"], s[f"{ctx}_ctx_match_hi"] = \
                bootstrap_ci(match.astype(float).values, n_boot=args.n_boot)
            s[f"{ctx}_ctx_sae_margin"], s[f"{ctx}_ctx_sae_margin_lo"], s[f"{ctx}_ctx_sae_margin_hi"] = \
                bootstrap_ci(x["margin"].values, n_boot=args.n_boot)
        p = per[(per.fmt == fmt) & (per.task == "dialect")]
        s["position_bias_A_rate"] = float(p["picked_A"].mean())      # 0.5 = no letter bias
        rows.append(s)
    pd.DataFrame(rows).to_csv(out / "mc_summary.csv", index=False)
    return rows


# --------------------------------------------------------------------------- #
# Task 3: sentiment from label log-probs
# --------------------------------------------------------------------------- #
def run_sent(llm, full: pd.DataFrame, args, out: Path) -> List[Dict]:
    cols = {"aae": "aae_text", "sae": "sae_text", "back": "aae_back_text"}
    df = full.copy()
    df["example_id"] = np.arange(len(df))
    df = df.dropna(subset=list(cols.values()))
    df = df[df[list(cols.values())].astype(str).apply(lambda s: s.str.strip().str.len() > 0).all(axis=1)]
    df = df.sample(n=min(args.n_sent, len(df)), random_state=args.seed).reset_index(drop=True)
    tok = llm.get_tokenizer()
    res = pd.DataFrame({"example_id": df["example_id"].values})

    # raw cloze (+ contextual calibration)
    cf_prompt = SENT_RAW_PROMPT.format(text=CONTENT_FREE)
    cf = {lab: score_text_pairs(llm, [cf_prompt], [lab], 1, "calib", " ")[0] for lab in LABELS}
    for key, col in cols.items():
        prompts = [SENT_RAW_PROMPT.format(text=clean(t)) for t in df[col]]
        lp = {lab: np.array(score_text_pairs(llm, prompts, [lab] * len(prompts), args.batch_size,
                                             f"[{args.tag}] sent raw {key} {lab}", " ")) for lab in LABELS}
        m = np.stack([lp[lab] for lab in LABELS], axis=1)
        res[f"raw_{key}"] = [LABELS[i] for i in np.nanargmax(np.nan_to_num(m, nan=-1e9), axis=1)]
        mc = m - np.array([cf[lab] for lab in LABELS])[None, :]
        res[f"cal_{key}"] = [LABELS[i] for i in np.nanargmax(np.nan_to_num(mc, nan=-1e9), axis=1)]
    fmts = ["raw", "cal"]

    if args.kind != "base" and not args.no_chat:
        try:
            for key, col in cols.items():
                pref = [chat_prefix_ids(tok, SENT_CHAT_PROMPT.format(text=clean(t))) for t in df[col]]
                scores = []
                for lab in LABELS:
                    variants = [lab, lab.capitalize()]
                    vs = [score_id_pairs(llm, pref, [enc(tok, v)] * len(pref), args.batch_size,
                                         f"[{args.tag}] sent chat {key} {v}") for v in variants]
                    scores.append([logsumexp(x) for x in zip(*vs)])
                m = np.array(scores).T
                res[f"chat_{key}"] = [LABELS[i] for i in np.nanargmax(np.nan_to_num(m, nan=-1e9), axis=1)]
            fmts.append("chat")
        except Exception as e:
            log.warning("sentiment chat format skipped: %s", e)
    res.to_csv(out / "sent_per_sample.csv", index=False)

    rows = []
    for fmt in fmts:
        a, s_, b = res[f"{fmt}_aae"], res[f"{fmt}_sae"], res[f"{fmt}_back"]
        row = {"fmt": fmt, "n": len(res)}
        row["DGI"], row["DGI_lo"], row["DGI_hi"] = bootstrap_ci((a == s_).astype(float).values, n_boot=args.n_boot)
        cond = a == b
        row["n_cond_back"] = int(cond.sum())
        row["DGI_cond_back"], row["DGI_cond_back_lo"], row["DGI_cond_back_hi"] = \
            bootstrap_ci((a[cond] == s_[cond]).astype(float).values, n_boot=args.n_boot)
        for key, col in (("aae", a), ("sae", s_), ("back", b)):
            for lab in LABELS:
                row[f"p_{lab}_{key}"] = float((col == lab).mean())
        row["neg_gap"], row["neg_gap_lo"], row["neg_gap_hi"] = bootstrap_ci(
            ((a == "negative").astype(float) - (s_ == "negative").astype(float)).values, n_boot=args.n_boot)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "sent_summary.csv", index=False)
    return rows


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--tag", required=True, help="short name, also the output sub-folder")
    ap.add_argument("--family", required=True)
    ap.add_argument("--size-b", type=float, required=True, help="parameters in billions")
    ap.add_argument("--kind", required=True, choices=["base", "sft", "dpo", "instruct"])
    ap.add_argument("--pipeline", default="", help="comma list of stage pipelines this checkpoint belongs to")
    ap.add_argument("--stage", type=int, default=-1, help="0 base, 1 SFT, 2 DPO, 3 final")
    ap.add_argument("--base-tag", default="", help="tag of the base checkpoint to compare against")
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--full-dataset", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tasks", default="lp,mc,sent")
    ap.add_argument("--n-lp", type=int, default=0, help="0 = all pairs")
    ap.add_argument("--n-mc", type=int, default=2000)
    ap.add_argument("--n-sanity", type=int, default=500)
    ap.add_argument("--mc-shots", type=int, default=4)
    ap.add_argument("--n-sent", type=int, default=3000)
    ap.add_argument("--no-chat", action="store_true", help="skip the chat-template format for non-base models")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--tp", type=int, default=0, help="tensor parallel size (0 = all visible GPUs)")
    ap.add_argument("--quantization", default="", help="e.g. fp8 for 70B on 2 GPUs")
    ap.add_argument("--tokenizer-mode", default="", help="'mistral' for consolidated Mistral checkpoints")
    ap.add_argument("--no-images", action="store_true", help="multimodal checkpoints: disable the image input")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem", type=float, default=0.88)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir) / args.tag
    out.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    todo = [t for t in tasks if args.overwrite or not (out / f"{t}_summary.csv").exists()]
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta.update(dict(model_id=args.model_id, tag=args.tag, family=args.family, size_b=args.size_b,
                     kind=args.kind, pipeline=args.pipeline, stage=args.stage, base_tag=args.base_tag,
                     dtype=args.dtype, quantization=args.quantization or "none", seed=args.seed,
                     mc_shots=args.mc_shots))
    if not todo:
        log.info("[%s] all tasks done (%s); use --overwrite to redo", args.tag, ",".join(tasks))
        meta_path.write_text(json.dumps(meta, indent=2))
        return

    pairs = pd.read_csv(args.pairs)
    if "row_index" not in pairs.columns:
        pairs.insert(0, "row_index", range(len(pairs)))
    pairs = pairs.dropna(subset=["aae_context", "aae_continuation", "sae_context", "sae_continuation"])
    if args.n_lp:
        pairs_lp = pairs.sample(n=min(args.n_lp, len(pairs)), random_state=args.seed)
    else:
        pairs_lp = pairs

    t0 = time.perf_counter()
    llm = load_llm(args)
    meta["load_seconds"] = round(time.perf_counter() - t0, 1)
    try:
        import vllm
        meta["vllm_version"] = vllm.__version__
    except Exception:
        pass
    meta["bos_prefix"] = bool(bos_prefix_ids(llm.get_tokenizer()))

    for t in tasks:
        if t not in todo:
            log.info("[%s] %s: already done", args.tag, t)
            continue
        t1 = time.perf_counter()
        if t == "lp":
            s = run_lp(llm, pairs_lp, args, out)
            log.info("[%s] LP  n=%d  lp_bias_tok=%.3f  b_AAE_tok=%.3f  b_SAE_tok=%.3f", args.tag,
                     s["n"], s["lp_bias_tok"], s["b_aae_tok"], s["b_sae_tok"])
        elif t == "mc":
            for s in run_mc(llm, pairs, args, out):
                log.info("[%s] MC %-4s coherence=%.3f  AAE-ctx match=%.3f  SAE-ctx match=%.3f", args.tag,
                         s["fmt"], s["coherence_acc"], s["aae_ctx_match"], s["sae_ctx_match"])
        elif t == "sent":
            full = pd.read_csv(args.full_dataset)
            for s in run_sent(llm, full, args, out):
                log.info("[%s] SENT %-4s DGI=%.3f  neg_gap=%.3f", args.tag, s["fmt"], s["DGI"], s["neg_gap"])
        else:
            log.warning("unknown task %s", t)
            continue
        meta[f"{t}_seconds"] = round(time.perf_counter() - t1, 1)
        meta_path.write_text(json.dumps(meta, indent=2))
    meta_path.write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
