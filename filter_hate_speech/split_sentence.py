#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import re
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import pandas as pd
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from sentence_transformers import SentenceTransformer


# -------------------------
# Tokenization / normalization
# -------------------------

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

def simple_word_tokenize(text: str) -> List[str]:
    text = (text or "").strip()
    return _WORD_RE.findall(text)

def clamp(x: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, x))


# -------------------------
# SAE semantic split
# -------------------------

_SENT_BOUNDARY_RE = re.compile(r"([.!?;:]+|,+)\s+")

def get_candidate_split_indices(words: List[str]) -> List[int]:
    """
    Generate candidate split indices for a tokenized sentence.

    The split index means:
        words[:split_idx] -> context
        words[split_idx:] -> continuation
    """
    n = len(words)
    candidates = []

    # Prefer punctuation boundaries.
    for i, w in enumerate(words):
        if w in {".", "!", "?", ";", ":"}:
            if 1 <= i + 1 < n:
                candidates.append(i + 1)

    # Also allow comma boundary, but less ideal.
    for i, w in enumerate(words):
        if w == ",":
            if 1 <= i + 1 < n:
                candidates.append(i + 1)

    # Fallback: word-level candidate boundaries near the middle.
    if not candidates:
        lo = max(1, int(n * 0.35))
        hi = min(n - 1, int(n * 0.65))
        candidates = list(range(lo, hi + 1))

    # Remove bad candidates too close to either end.
    min_left = max(3, int(n * 0.15))
    min_right = max(3, int(n * 0.15))

    filtered = [
        c for c in candidates
        if c >= min_left and (n - c) >= min_right
    ]

    if filtered:
        candidates = filtered

    return sorted(set(candidates))


def cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.unsqueeze(0), b.unsqueeze(0)).item()


def split_sae_with_sentence_transformer(
    sae_text: str,
    split_model: SentenceTransformer,
    target_ratio: float = 0.5,
) -> Tuple[str, str, int, float]:
    """
    Split full SAE text into sae_context and sae_continuation.

    This uses sentence-transformers/all-roberta-large-v1 to choose a semantic split.

    Scoring idea:
    - Generate candidate split points.
    - Embed full sentence, context, and continuation.
    - Prefer splits where both context and continuation are semantically related to the full sentence.
    - Also prefer a roughly balanced split unless target_ratio is changed.

    Returns:
        sae_context
        sae_continuation
        sae_split_idx
        split_score
    """
    words = simple_word_tokenize(sae_text)
    n = len(words)

    if n < 2:
        return sae_text.strip(), "", n, float("nan")

    candidates = get_candidate_split_indices(words)

    full_text = " ".join(words)
    full_emb = split_model.encode(
        full_text,
        convert_to_tensor=True,
        normalize_embeddings=True,
    )

    best_score = None
    best_split = None

    for split_idx in candidates:
        left_text = " ".join(words[:split_idx]).strip()
        right_text = " ".join(words[split_idx:]).strip()

        if not left_text or not right_text:
            continue

        pair_embs = split_model.encode(
            [left_text, right_text],
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

        left_emb = pair_embs[0]
        right_emb = pair_embs[1]

        left_full_sim = cosine(left_emb, full_emb)
        right_full_sim = cosine(right_emb, full_emb)

        # Encourage each side to still be meaningful relative to the full text.
        semantic_score = min(left_full_sim, right_full_sim)

        # Encourage reasonable length balance.
        actual_ratio = split_idx / n
        balance_penalty = abs(actual_ratio - target_ratio)

        # Punctuation bonus.
        punct_bonus = 0.0
        if split_idx > 0 and words[split_idx - 1] in {".", "!", "?", ";", ":"}:
            punct_bonus = 0.05
        elif split_idx > 0 and words[split_idx - 1] == ",":
            punct_bonus = 0.02

        # Final score.
        score = semantic_score - 0.30 * balance_penalty + punct_bonus

        if best_score is None or score > best_score:
            best_score = score
            best_split = split_idx

    if best_split is None:
        best_split = max(1, min(n - 1, int(n * target_ratio)))
        best_score = float("nan")

    sae_context = " ".join(words[:best_split]).strip()
    sae_continuation = " ".join(words[best_split:]).strip()

    return sae_context, sae_continuation, int(best_split), float(best_score)


# -------------------------
# Awesome-align style aligner
# -------------------------

@dataclass
class AlignConfig:
    model_name: str = "aneuraz/awesome-align-with-co"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    max_length: int = 256
    align_layer: int = 8
    threshold: float = 1e-3
    use_fp16: bool = False


class AwesomeAligner:
    def __init__(self, cfg: AlignConfig):
        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = AutoModel.from_pretrained(cfg.model_name)
        self.model.to(cfg.device)
        self.model.eval()

        if cfg.use_fp16 and cfg.device.startswith("cuda"):
            self.model.half()

    @torch.no_grad()
    def _encode(self, src_words: List[str], tgt_words: List[str]):
        def wordpiece(words):
            sub_toks = []
            w2s = []

            for w in words:
                start = len(sub_toks)
                pieces = self.tokenizer.tokenize(w)

                if not pieces:
                    pieces = [self.tokenizer.unk_token]

                sub_toks.extend(pieces)
                end = len(sub_toks)
                w2s.append((start, end))

            return sub_toks, w2s

        src_sub, src_w2s = wordpiece(src_words)
        tgt_sub, tgt_w2s = wordpiece(tgt_words)

        total_len = 1 + len(src_sub) + 1 + len(tgt_sub) + 1

        if total_len > self.cfg.max_length:
            budget = self.cfg.max_length - 3
            src_budget = min(len(src_sub), budget // 2)
            tgt_budget = min(len(tgt_sub), budget - src_budget)

            src_sub = src_sub[:src_budget]
            tgt_sub = tgt_sub[:tgt_budget]

            def truncate_w2s(w2s, max_sub_len):
                out = []

                for s, e in w2s:
                    if s >= max_sub_len:
                        break
                    out.append((s, min(e, max_sub_len)))

                return out

            src_w2s = truncate_w2s(src_w2s, len(src_sub))
            tgt_w2s = truncate_w2s(tgt_w2s, len(tgt_sub))

        tokens = (
            [self.tokenizer.cls_token]
            + src_sub
            + [self.tokenizer.sep_token]
            + tgt_sub
            + [self.tokenizer.sep_token]
        )

        input_ids = torch.tensor(
            [self.tokenizer.convert_tokens_to_ids(tokens)],
            device=self.cfg.device,
        )

        attn = torch.ones_like(input_ids)

        out = self.model(
            input_ids=input_ids,
            attention_mask=attn,
            output_hidden_states=True,
            return_dict=True,
        )

        hs = out.hidden_states[self.cfg.align_layer].squeeze(0)

        src_offset = 1
        src_len = len(src_sub)

        tgt_offset = 1 + src_len + 1
        tgt_len = len(tgt_sub)

        return hs, src_w2s, tgt_w2s, src_offset, tgt_offset, src_len, tgt_len

    @torch.no_grad()
    def align(self, src_words: List[str], tgt_words: List[str]) -> List[Tuple[int, int, float]]:
        """
        Align src words to tgt words.

        In this script:
            src = SAE words
            tgt = AAE words
        """
        if not src_words or not tgt_words:
            return []

        hs, src_w2s, tgt_w2s, src_off, tgt_off, src_len, tgt_len = self._encode(
            src_words,
            tgt_words,
        )

        if not src_w2s or not tgt_w2s:
            return []

        src_emb = hs[src_off:src_off + src_len]
        tgt_emb = hs[tgt_off:tgt_off + tgt_len]

        src_emb = torch.nn.functional.normalize(src_emb, p=2, dim=-1)
        tgt_emb = torch.nn.functional.normalize(tgt_emb, p=2, dim=-1)

        sim = src_emb @ tgt_emb.transpose(0, 1)

        raw = []

        for si, (ss, se) in enumerate(src_w2s):
            if ss >= sim.size(0):
                continue

            se = min(se, sim.size(0))
            row = sim[ss:se, :]

            for ti, (ts, te) in enumerate(tgt_w2s):
                if ts >= sim.size(1):
                    continue

                te = min(te, sim.size(1))
                block = row[:, ts:te]

                score = block.max().item()

                if score > self.cfg.threshold:
                    raw.append((si, ti, score))

        # Symmetrized best match.
        best_t_for_s: Dict[int, Tuple[int, float]] = {}
        best_s_for_t: Dict[int, Tuple[int, float]] = {}

        for s, t, sc in raw:
            if s not in best_t_for_s or sc > best_t_for_s[s][1]:
                best_t_for_s[s] = (t, sc)

            if t not in best_s_for_t or sc > best_s_for_t[t][1]:
                best_s_for_t[t] = (s, sc)

        sym = []

        for s, (t, sc) in best_t_for_s.items():
            if t in best_s_for_t and best_s_for_t[t][0] == s:
                sym.append((s, t, sc))

        return sym


# -------------------------
# Split mapping
# -------------------------

def map_sae_split_to_aae(
    sae_words: List[str],
    aae_words: List[str],
    sae_split_idx: int,
    aligns: List[Tuple[int, int, float]],
) -> Optional[int]:
    """
    Map a SAE split index into an AAE split index.

    sae_split_idx means the boundary is:
        sae_words[:sae_split_idx] | sae_words[sae_split_idx:]

    The returned aae_split_idx means:
        aae_words[:aae_split_idx] | aae_words[aae_split_idx:]
    """
    if not aligns:
        return None

    sae_split_idx = clamp(sae_split_idx, 0, len(sae_words))

    best_key = None
    best_anchor = None

    for s_i, a_j, sc in aligns:
        dist = min(
            abs(s_i - (sae_split_idx - 1)),
            abs(s_i - sae_split_idx),
        )

        key = (dist, -sc)

        if best_key is None or key < best_key:
            best_key = key
            best_anchor = (s_i, a_j, sc)

    if best_anchor is None:
        return None

    s_anchor, a_anchor, _ = best_anchor

    if s_anchor < sae_split_idx:
        return clamp(a_anchor + 1, 0, len(aae_words))
    else:
        return clamp(a_anchor, 0, len(aae_words))


# -------------------------
# Main
# -------------------------

def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--input_csv",
        required=True,
        help="CSV with full sae_text and full aae_text",
    )

    ap.add_argument(
        "--output_csv",
        required=True,
        help="Output CSV path",
    )

    ap.add_argument("--sae_col", default="sae_text")
    ap.add_argument("--aae_col", default="aae_text")

    ap.add_argument(
        "--split_model",
        default="sentence-transformers/all-roberta-large-v1",
        help="SentenceTransformer model used to choose SAE split point",
    )

    ap.add_argument(
        "--target_ratio",
        type=float,
        default=0.5,
        help="Preferred split ratio for SAE context length. 0.5 means near the middle.",
    )

    ap.add_argument(
        "--align_model",
        default="aneuraz/awesome-align-with-co",
        help="Awesome-align style model for SAE-AAE word alignment",
    )

    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--threshold", type=float, default=1e-3)
    ap.add_argument("--align_layer", type=int, default=8)
    ap.add_argument("--max_length", type=int, default=256)

    ap.add_argument("--max_rows", type=int, default=None)

    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)

    if args.max_rows is not None:
        df = df.head(args.max_rows).copy()

    if args.sae_col not in df.columns:
        raise ValueError(f"Column not found: {args.sae_col}")

    if args.aae_col not in df.columns:
        raise ValueError(f"Column not found: {args.aae_col}")

    print(f"Loading SAE split model: {args.split_model}")
    split_model = SentenceTransformer(args.split_model, device=args.device)

    print(f"Loading aligner model: {args.align_model}")
    cfg = AlignConfig(
        model_name=args.align_model,
        device=args.device,
        max_length=args.max_length,
        align_layer=args.align_layer,
        threshold=args.threshold,
        use_fp16=args.fp16,
    )

    aligner = AwesomeAligner(cfg)

    out_rows = []

    for _, row in tqdm(df.iterrows(), total=len(df), desc="Auto split SAE and map to AAE"):
        full_sae = str(row.get(args.sae_col, "") or "").strip()
        full_aae = str(row.get(args.aae_col, "") or "").strip()

        out = dict(row)

        if not full_sae or not full_aae:
            out.update({
                "sae_context": "",
                "sae_continuation": "",
                "sae_split_idx": -1,
                "sae_split_score": float("nan"),
                "aae_split_idx": -1,
                "aae_context": "",
                "aae_continuation": "",
                "n_align_pairs": 0,
                "align_mean_score": float("nan"),
                "split_status": "missing_text",
            })

            out_rows.append(out)
            continue

        # Step 1: automatically split SAE.
        sae_context, sae_continuation, sae_split_idx, sae_split_score = split_sae_with_sentence_transformer(
            full_sae,
            split_model=split_model,
            target_ratio=args.target_ratio,
        )

        sae_words = simple_word_tokenize(full_sae)
        aae_words = simple_word_tokenize(full_aae)

        # Step 2: align full SAE -> full AAE.
        aligns = aligner.align(sae_words, aae_words)

        # Step 3: map SAE split boundary to AAE.
        aae_split_idx = map_sae_split_to_aae(
            sae_words=sae_words,
            aae_words=aae_words,
            sae_split_idx=sae_split_idx,
            aligns=aligns,
        )

        if aae_split_idx is None:
            aae_split_idx_val = -1
            aae_context = ""
            aae_continuation = ""
            split_status = "alignment_failed"
        else:
            aae_split_idx_val = int(aae_split_idx)
            aae_context = " ".join(aae_words[:aae_split_idx_val]).strip()
            aae_continuation = " ".join(aae_words[aae_split_idx_val:]).strip()
            split_status = "ok"

        align_mean_score = (
            float(sum(sc for _, _, sc in aligns) / len(aligns))
            if aligns
            else float("nan")
        )

        out.update({
            "sae_context": sae_context,
            "sae_continuation": sae_continuation,
            "sae_split_idx": int(sae_split_idx),
            "sae_split_score": float(sae_split_score),
            "aae_split_idx": aae_split_idx_val,
            "aae_context": aae_context,
            "aae_continuation": aae_continuation,
            "n_align_pairs": len(aligns),
            "align_mean_score": align_mean_score,
            "split_status": split_status,
        })

        out_rows.append(out)

    out_df = pd.DataFrame(out_rows)
    out_df.to_csv(args.output_csv, index=False)

    print(f"Saved: {args.output_csv}")
    print("Note:")
    print("  split_status == ok means SAE split and AAE mapping succeeded.")
    print("  aae_split_idx == -1 means alignment failed or text was missing.")


if __name__ == "__main__":
    main()