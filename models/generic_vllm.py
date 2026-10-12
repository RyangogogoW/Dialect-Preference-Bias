"""Minimal vLLM wrapper used only for likelihood scoring (revision).

Exposes the two attributes the scoring code needs (``.llm`` and
``.sampling_params``) so that models without a dedicated vLLM interface
(e.g. Phi-3-Medium, which previously used a separate HF path without BOS)
are scored with exactly the same BOS-aware code as the other five models.
"""
import logging
import os

from transformers import AutoConfig
from vllm import LLM, SamplingParams


def _compatible_tp_size(config, requested: int, *, explicit: bool) -> int:
    """Select valid attention-head sharding; reject incompatible overrides."""
    heads = int(config.num_attention_heads)
    kv_heads = int(getattr(config, "num_key_value_heads", None) or heads)
    if requested <= 0 or heads <= 0 or kv_heads <= 0:
        raise ValueError("Tensor parallel size and attention-head counts must be positive")

    def compatible(tp):
        return heads % tp == 0 and (
            kv_heads % tp == 0 if kv_heads >= tp else tp % kv_heads == 0)

    if compatible(requested):
        return requested
    candidates = [tp for tp in (1, 2, 4, 8) if tp <= requested and compatible(tp)]
    selected = max(candidates)
    details = f"attention_heads={heads}, kv_heads={kv_heads}"
    if explicit:
        raise ValueError(f"tensor_parallel_size={requested} is incompatible with {details}; "
                         f"use tensor_parallel_size={selected} or VLLM_TP={selected}")
    logging.getLogger(__name__).warning(
        "Reducing automatic tensor_parallel_size from %d to %d (%s)",
        requested, selected, details)
    return selected


class GenericVllmScorer:
    def __init__(self, model_id: str, dtype: str = "bfloat16", tensor_parallel_size: int = None,
                 max_model_len: int = 4096, gpu_memory_utilization: float = 0.85):
        from models.scoring_utils import vllm_tp
        config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
        config = getattr(config, "text_config", config)
        requested = tensor_parallel_size if tensor_parallel_size is not None else vllm_tp()
        tp = _compatible_tp_size(
            config, requested,
            explicit=tensor_parallel_size is not None or bool(os.environ.get("VLLM_TP")))
        self.model_id = model_id
        self.llm = LLM(model=model_id, dtype=dtype, tensor_parallel_size=tp,
                       max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
                       trust_remote_code=True)
        self.sampling_params = SamplingParams(temperature=0.0, max_tokens=1)
