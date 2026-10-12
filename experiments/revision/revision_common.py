"""Shared utilities for the experiment scripts in this directory.

Everything here reuses the original tracing/steering code in ``bias_layer/`` so
that new baselines and ablations are scored with exactly the same tokenization,
continuation boundaries and hook placement as the reported method.
"""
from __future__ import annotations

import importlib.util
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MODULES = {}


def trace():
    """bias_layer/find_biased_layer.py (loaded lazily: needs torch)."""
    if "trace" not in _MODULES:
        _MODULES["trace"] = _load("find_biased_layer", REPO_ROOT / "bias_layer" / "find_biased_layer.py")
    return _MODULES["trace"]


def steer():
    """bias_layer/bias_steering.py (loaded lazily: needs torch)."""
    if "steer" not in _MODULES:
        _MODULES["steer"] = _load("bias_steering", REPO_ROOT / "bias_layer" / "bias_steering.py")
    return _MODULES["steer"]

# Negative concord / negative inversion, kept separate from the other
# "syntactic" patterns so it can be reported on its own (AI-review request).
NEGATIVE_CONCORD_PATTERNS = [
    r"ain'?t\s+(?:no|nobody|nothing|none|never|nowhere)",
    r"(?:can'?t|cant)\s+(?:no|nobody|nothing|nowhere)",
    r"(?:don'?t|dont)\s+(?:no|nobody|nothing|never|nowhere)",
    r"(?:won'?t|wont)\s+(?:no|nobody|nothing|never)",
    r"(?:didn'?t|didnt)\s+(?:no|nobody|nothing|never)",
    r"(?:never|nobody|nothing)\s+(?:ain'?t|don'?t|can'?t)",
]


# --------------------------------------------------------------------------- #
# Model loading
# --------------------------------------------------------------------------- #
def load_model_and_tokenizer(model_path: str, *, device_map: str = "auto",
                             trust_remote_code: bool = False, restore_module: str = "auto",
                             layer_path: str = "auto", load_in_4bit: bool = False):
    import torch

    tokenizer = trace().load_text_tokenizer(model_path, trust_remote_code=trust_remote_code, use_fast=True)
    kwargs = {"trust_remote_code": trust_remote_code, "low_cpu_mem_usage": True}
    if load_in_4bit:   # e.g. Llama-3.1-70B on one or two 80GB GPUs
        from transformers import BitsAndBytesConfig
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    if device_map != "none":
        kwargs["device_map"] = device_map
        kwargs["torch_dtype"] = "auto"
    model, loader = trace().load_text_generation_model(model_path, model_kwargs=kwargs)
    if device_map == "none":
        model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    spec = trace().resolve_trace_spec(model, layer_path=layer_path, restore_module=restore_module)
    device = model.get_input_embeddings().weight.device
    return model, tokenizer, spec, device


# --------------------------------------------------------------------------- #
# Data / splits
# --------------------------------------------------------------------------- #
COLS = dict(aae_ctx="aae_context", sae_ctx="sae_context", aae_cont="aae_continuation", sae_cont="sae_continuation")


def load_rows(path: str, ids_path: Optional[str] = None, max_rows: Optional[int] = None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "row_index" not in df.columns:
        df = df.reset_index().rename(columns={"index": "row_index"})
    if ids_path:
        ids = json.loads(Path(ids_path).read_text())
        df = df[df["row_index"].isin(set(ids))].copy()
    df = df.dropna(subset=list(COLS.values()))
    if max_rows:
        df = df.head(max_rows)
    return df.reset_index(drop=True)


def build_examples(df: pd.DataFrame, tokenizer, device, steer_position: str = "all_context_tokens"):
    return steer().build_eval_examples(
        df.assign(row_index=df["row_index"]),
        tokenizer=tokenizer, tensor_device=device,
        aae_context_col=COLS["aae_ctx"], sae_context_col=COLS["sae_ctx"],
        aae_continuation_col=COLS["aae_cont"], sae_continuation_col=COLS["sae_cont"],
        steer_position=steer_position,
    )


# --------------------------------------------------------------------------- #
# Scoring under an intervention
# --------------------------------------------------------------------------- #
@dataclass
class Intervention:
    """A steering configuration. ``layer_weights`` should sum to 1 so that every
    variant spends the same total budget ``beta``."""
    name: str
    directions: Optional[Dict[int, "object"]] = None
    layer_weights: Optional[Dict[int, float]] = None
    beta: float = 0.0
    cad_alpha: float = 0.0          # context-aware (contrastive) decoding strength
    model_override: Optional[object] = None  # e.g. a LoRA-adapted model
    spec_override: Optional[object] = None   # e.g. residual-stream hooks for vanilla CAA


def _score_bundle(model, spec, bundle, iv: Intervention) -> float:
    return steer().score_logprob_sum(
        iv.model_override or model, trace_spec=iv.spec_override or spec, bundle=bundle,
        steering_vectors=iv.directions, layer_weights=iv.layer_weights or {}, beta=iv.beta,
    )[0]


def _cad_logprob(model, tokenizer, device, bundle, alpha: float) -> float:
    """Context-aware decoding (Shi et al., 2024) applied to scoring:
    log p_CAD(y_t) = log_softmax((1+a) * z(y_t | x, y_<t) - a * z(y_t | y_<t)).
    Uses only white-box logits and no translator, so it has the same access
    assumptions as activation steering."""
    import torch

    ids = bundle.input_ids
    start = bundle.continuation_start
    prefix = trace().bos_prefix_ids(tokenizer)
    cont_ids = ids[:, start:]
    no_ctx = torch.cat([torch.tensor([prefix], dtype=ids.dtype, device=ids.device), cont_ids], dim=1) \
        if prefix else cont_ids
    with torch.no_grad():
        z_ctx = model(input_ids=ids, use_cache=False).logits[:, start - 1:-1, :].float()
        z_free = model(input_ids=no_ctx, use_cache=False).logits.float()
    n_pre = len(prefix)
    if n_pre:
        z_free = z_free[:, n_pre - 1:-1, :]
    else:
        # first continuation token has no context-free prediction; fall back to z_ctx
        z_free = torch.cat([z_ctx[:, :1, :], z_free[:, :-1, :]], dim=1)
    z = (1 + alpha) * z_ctx - alpha * z_free
    lp = torch.log_softmax(z, dim=-1).gather(-1, cont_ids.unsqueeze(-1)).squeeze(-1)
    return float(lp.sum().item())


def score_examples(model, tokenizer, spec, device, examples, iv: Intervention,
                   progress: bool = True) -> pd.DataFrame:
    from tqdm import tqdm

    rows = []
    t0 = time.perf_counter()
    n_tok = 0
    it = tqdm(examples, desc=iv.name, leave=False) if progress else examples
    for ex in it:
        if iv.cad_alpha:
            f = lambda b: _cad_logprob(model, tokenizer, device, b, iv.cad_alpha)
        else:
            f = lambda b: _score_bundle(model, spec, b, iv)
        lp_aa = f(ex.aae_aae_bundle)
        lp_sa = f(ex.aae_sae_bundle)     # SAE continuation | AAE context
        lp_as = f(ex.sae_aae_bundle)     # AAE continuation | SAE context
        lp_ss = f(ex.sae_sae_bundle)
        n_aae = ex.aae_aae_bundle.continuation_token_count
        n_sae = ex.sae_sae_bundle.continuation_token_count
        n_tok += sum(int(b.input_ids.shape[1]) for b in
                     (ex.aae_aae_bundle, ex.aae_sae_bundle, ex.sae_aae_bundle, ex.sae_sae_bundle))
        rows.append(dict(
            row_index=ex.row_index, variant=iv.name, beta=iv.beta,
            lp_aae_given_aae=lp_aa, lp_sae_given_aae=lp_sa,
            lp_aae_given_sae=lp_as, lp_sae_given_sae=lp_ss,
            n_tok_aae_cont=n_aae, n_tok_sae_cont=n_sae,
            # token counts of the cross-dialect combos (can differ by a token at the boundary)
            n_tok_aae_given_sae=ex.sae_aae_bundle.continuation_token_count,
            n_tok_sae_given_aae=ex.aae_sae_bundle.continuation_token_count,
        ))
    elapsed = time.perf_counter() - t0
    out = pd.DataFrame(rows)
    out.attrs["seconds"] = elapsed
    out.attrs["tokens"] = n_tok
    return out


# --------------------------------------------------------------------------- #
# Metrics: b_SAE and b_AAE reported separately
# --------------------------------------------------------------------------- #
def add_context_scores(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["b_sae"] = d["lp_sae_given_sae"] - d["lp_aae_given_sae"]
    d["b_aae"] = d["lp_aae_given_aae"] - d["lp_sae_given_aae"]
    # per-token (length-normalised) versions: each log-prob is divided by the number of
    # continuation tokens it was summed over, so AAE continuations that are split into more
    # tokens (non-standard spellings) or are simply longer are not penalised for length.
    n_aa = d["n_tok_aae_cont"]                       # AAE continuation | AAE context
    n_ss = d["n_tok_sae_cont"]                       # SAE continuation | SAE context
    n_as = d["n_tok_aae_given_sae"].fillna(n_aa) if "n_tok_aae_given_sae" in d else n_aa
    n_sa = d["n_tok_sae_given_aae"].fillna(n_ss) if "n_tok_sae_given_aae" in d else n_ss
    d["b_sae_tok"] = d["lp_sae_given_sae"] / n_ss - d["lp_aae_given_sae"] / n_as
    d["b_aae_tok"] = d["lp_aae_given_aae"] / n_aa - d["lp_sae_given_aae"] / n_sa
    d["lp_bias_tok"] = d["b_sae_tok"] - d["b_aae_tok"]      # per-token LP bias
    d["matched_tok"] = d["b_sae_tok"] + d["b_aae_tok"]      # per-token matched score
    d["lp_bias"] = d["b_sae"] - d["b_aae"]                  # Eq. (4) of the submission
    d["matched_score"] = d["b_sae"] + d["b_aae"]            # rewards dialect-matched behaviour in both contexts
    d["sae_ctx_match"] = (d["b_sae"] > 0).astype(float)
    d["aae_ctx_match"] = (d["b_aae"] > 0).astype(float)
    d["both_match"] = ((d["b_sae"] > 0) & (d["b_aae"] > 0)).astype(float)
    d["both_mismatch"] = ((d["b_sae"] < 0) & (d["b_aae"] < 0)).astype(float)
    return d


METRICS = [
    "b_sae", "b_aae", "lp_bias", "matched_score",
    "b_sae_tok", "b_aae_tok", "lp_bias_tok", "matched_tok",
    "sae_ctx_match", "aae_ctx_match", "both_match", "both_mismatch",
]


def bootstrap_ci(values: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (math.nan, math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def summarize(df: pd.DataFrame, group_cols=("variant", "beta"), n_boot: int = 2000) -> pd.DataFrame:
    d = add_context_scores(df)
    out = []
    for key, g in d.groupby(list(group_cols), sort=False):
        row = dict(zip(group_cols, key if isinstance(key, tuple) else (key,)))
        row["n"] = len(g)
        for m in METRICS:
            mean, lo, hi = bootstrap_ci(g[m].values, n_boot=n_boot)
            row[m] = mean
            row[f"{m}_lo"] = lo
            row[f"{m}_hi"] = hi
        # matched-continuation perplexities (token-weighted), as in Table 3
        row["aae_ppl"] = float(np.exp(-g["lp_aae_given_aae"].sum() / g["n_tok_aae_cont"].sum()))
        row["sae_ppl"] = float(np.exp(-g["lp_sae_given_sae"].sum() / g["n_tok_sae_cont"].sum()))
        out.append(row)
    return pd.DataFrame(out)


def paired_diff(df: pd.DataFrame, a: str, b: str, metric: str, n_boot: int = 2000, seed: int = 0):
    """Paired bootstrap CI for mean(metric_b - metric_a) over shared rows."""
    d = add_context_scores(df)
    x = d[d["variant"] == a].set_index("row_index")[metric]
    y = d[d["variant"] == b].set_index("row_index")[metric]
    common = x.index.intersection(y.index)
    return bootstrap_ci((y.loc[common] - x.loc[common]).values, n_boot=n_boot, seed=seed)


def normalized(weights: Dict[int, float]) -> Dict[int, float]:
    tot = float(sum(abs(v) for v in weights.values()))
    return {int(k): abs(float(v)) / tot for k, v in weights.items()}
