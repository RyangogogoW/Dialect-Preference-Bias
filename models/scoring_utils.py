"""Shared helpers for chat-formatted generation and continuation scoring.

Fixes three issues found in an earlier version of the pipeline:

1. Chat templates.  Several vLLM wrappers wrapped prompts in a hard-coded
   ``<|user|> ... <|assistant|>`` string, which is not the native template of
   Gemma-3, Llama-3.1, Mistral-Small-3.1 or Phi-4.  ``chat_generate`` routes
   every request through ``LLM.chat`` so vLLM applies each model's own template
   (including its BOS handling).

2. BOS / index alignment in vLLM prompt scoring.  ``LLM.generate`` on a raw
   string adds the tokenizer's special tokens (BOS for Llama, Gemma, Mistral,
   DeepSeek-R1-Distill), but the continuation boundaries were computed with
   ``add_special_tokens=False``.  For BOS-adding tokenizers the scored slice was
   shifted by one token (it included the separator and dropped the last
   continuation token).  ``score_continuations_vllm`` builds token ids itself,
   prepends BOS explicitly, and reads the log-probability of the *observed*
   token id at each position.

3. BOS in Hugging Face scoring.  ``bos_prefix_ids`` lets the HF causal-tracing
   and steering code prepend BOS.  Gemma models are known to degrade severely
   without it, which is the most likely cause of the ~100x Gemma-3 perplexities
   reported in the submission.
"""
from __future__ import annotations

import logging
import math
import os
from typing import Dict, List, Sequence

_log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# BOS handling
# --------------------------------------------------------------------------- #
def tokenizer_adds_bos(tokenizer) -> bool:
    """True if the tokenizer prepends BOS when called with default settings."""
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return False
    try:
        ids = tokenizer("a")["input_ids"]
    except Exception:  # pragma: no cover - exotic tokenizers
        ids = tokenizer.encode("a")
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return bool(ids) and ids[0] == bos_id


def bos_prefix_ids(tokenizer) -> List[int]:
    """[bos_id] if the model expects a BOS token, otherwise []."""
    return [tokenizer.bos_token_id] if tokenizer_adds_bos(tokenizer) else []


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def build_scoring_ids(tokenizer, context: str, continuation: str, separator: str = "\n"):
    """Token ids for ``context + separator + continuation`` with BOS, plus the
    [start, end) slice that belongs to the continuation.

    If the tokenizer merges tokens across the boundary, the continuation is
    taken to start at the first position where the full sequence diverges from
    the context-only tokenization (so no continuation token is ever counted as
    context, and vice versa).
    """
    ctx = str(context).rstrip()
    cont = str(continuation).lstrip()
    ctx_for_boundary = ctx + separator
    full_text = ctx_for_boundary + cont

    ctx_ids = tokenizer.encode(ctx_for_boundary, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    prefix = bos_prefix_ids(tokenizer)

    boundary = _common_prefix_len(ctx_ids, full_ids)
    ids = prefix + full_ids
    start = len(prefix) + boundary
    end = len(ids)
    return ids, start, end, len(ctx_ids)


# --------------------------------------------------------------------------- #
# vLLM helpers
# --------------------------------------------------------------------------- #
def chat_generate(llm, user_texts: Sequence[str], sampling_params, system_prompt: str | None = None):
    """Generate with the model's native chat template (via ``LLM.chat``)."""
    conversations = []
    for text in user_texts:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": str(text)})
        conversations.append(messages)
    return llm.chat(conversations, sampling_params, use_tqdm=False)


def _observed_logprob(item, token_id):
    if item is None:
        return None
    if isinstance(item, dict):
        lp = item.get(token_id)
        if lp is None:
            return None
        return getattr(lp, "logprob", lp)
    return getattr(item, "logprob", None)


def score_continuations_vllm(
    llm,
    contexts: Sequence[str],
    continuations: Sequence[str],
    batch_size: int = 16,
    separator: str = "\n",
    progress: bool = True,
    desc: str = "Scoring log P(cont|ctx)",
) -> List[Dict[str, float]]:
    """Conditional log-probability of each continuation given its context.

    Returns one dict per pair with the same keys as the original
    ``get_log_probs`` methods, plus ``sum_logprob_cont`` (sequence log-prob).
    """
    from vllm import SamplingParams

    tok = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)

    prompts, spans, n_ctx = [], [], []
    for ctx, cont in zip(contexts, continuations):
        ids, s, e, nc = build_scoring_ids(tok, ctx, cont, separator)
        prompts.append({"prompt_token_ids": ids})
        spans.append((s, e, ids))
        n_ctx.append(nc)

    results: List[Dict[str, float]] = []
    from tqdm import tqdm
    for i in tqdm(range(0, len(prompts), batch_size), desc=desc, disable=not progress,
                  leave=False, dynamic_ncols=True):
        outs = llm.generate(prompts[i:i + batch_size], params, use_tqdm=False)
        for j, out in enumerate(outs):
            s, e, ids = spans[i + j]
            prompt_lp = getattr(out, "prompt_logprobs", None)
            if prompt_lp is None:
                raise RuntimeError("vLLM did not return prompt_logprobs.")
            if len(prompt_lp) != len(ids):
                raise RuntimeError(
                    f"prompt_logprobs length {len(prompt_lp)} != prompt length {len(ids)}; "
                    "check that vLLM is not adding extra special tokens."
                )
            lps = [_observed_logprob(prompt_lp[p], ids[p]) for p in range(s, e)]
            missing = sum(x is None for x in lps)
            lps = [x for x in lps if x is not None]
            n = len(lps)
            if n == 0:
                results.append({
                    "n_ctx_tokens": float(n_ctx[i + j]), "n_cont_tokens": 0.0,
                    "sum_logprob_cont": float("-inf"), "avg_nll_cont": float("inf"),
                    "log_ppl_cont": float("inf"), "ppl_cont": float("inf"),
                    "n_missing_logprobs": float(missing),
                })
                continue
            total = sum(lps)
            avg_nll = -total / n
            results.append({
                "n_ctx_tokens": float(n_ctx[i + j]),
                "n_cont_tokens": float(n),
                "sum_logprob_cont": float(total),
                "avg_nll_cont": float(avg_nll),
                "log_ppl_cont": float(avg_nll),
                "ppl_cont": float(math.exp(avg_nll)),
                "n_missing_logprobs": float(missing),
            })
    return results


# --------------------------------------------------------------------------- #
# GPU placement (revision: every model must run on 1 or 2 GPUs)
# --------------------------------------------------------------------------- #
def vllm_tp() -> int:
    """Tensor-parallel size = number of visible GPUs (override with VLLM_TP).
    Restricted to 1/2/4/8 so it divides the attention-head counts of all models."""
    if os.environ.get("VLLM_TP"):
        return int(os.environ["VLLM_TP"])
    import torch
    n = max(1, torch.cuda.device_count())
    return max(k for k in (1, 2, 4, 8) if k <= n)


LLAMA_1GPU_DEFAULT = "hugging-quants/Meta-Llama-3.1-70B-Instruct-AWQ-INT4"


def llama70b_vllm_config(model_id: str, dtype: str):
    """How to fit Llama-3.1-70B-Instruct on the visible GPUs (H100 80GB):
         >=4 GPUs : bf16 (original precision)
          2 GPUs  : bf16 weights quantised to FP8 on load (~70 GB)
          1 GPU   : pre-quantised AWQ INT4 checkpoint (~37 GB)
    Overrides: LLAMA_QUANT=none|fp8, LLAMA_MODEL_ID=<hf id>.
    The precision used must be reported in the paper."""
    tp = vllm_tp()
    kwargs = dict(tensor_parallel_size=tp, gpu_memory_utilization=0.90, max_model_len=8192, max_num_seqs=16)
    quant = os.environ.get("LLAMA_QUANT")
    mid = os.environ.get("LLAMA_MODEL_ID")
    if mid is None:
        mid = LLAMA_1GPU_DEFAULT if tp == 1 and quant is None else model_id
    if quant is None:
        quant = "fp8" if tp in (2,) and mid == model_id else "none"
    if quant != "none":
        kwargs["quantization"] = quant
    if tp == 1:
        kwargs.update(max_model_len=4096, gpu_memory_utilization=0.92)
    if "awq" in mid.lower():
        dtype = "float16"   # AWQ kernels expect fp16 activations
    _log.warning("Llama-3.1-70B on %d GPU(s): checkpoint=%s quantization=%s", tp, mid, quant)
    return mid, dict(dtype=dtype, **kwargs)
