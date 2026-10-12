import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
import torch

AAE_GRAMMAR_DICTIONARY: Dict[str, List[str]] = {
    "Auxiliary_Verbs": [
        r"we was",
        r"they was",
        r"finna",
        r"tryna",
        r"imma",
        r"i'mma",
        r"bitches was",
        r"niggas was",
        r"yall was",
        r"y'all was",
        r"you was",
        r"u was",
        r"ion",
        r"iont",
        r"wanna",
        r"gonna",
        r"ima",
    ],
    "Aspectual_Markers": [
        r"i be",
        r"he be",
        r"they be",
        r"she be",
        r"i been",
        r"he been",
        r"she been",
        r"they been",
        r"it be",
        r"niggas be",
        r"bitches be",
        r"yall be",
        r"y'all be",
        r"you be",
        r"u be",
    ],
    "Preverbal_Markers": [
        r"aint",
        r"ain't",
        r"steady",
        r"stay",
        r"he done",
        r"she done",
        r"they done",
        r"yall done",
        r"y'all done",
        r"you done",
        r"u done",
    ],
    "Syntactic_Properties": [
        r"cant nobody",
        r"can't nobody",
        r"he don't",
        r"she don't",
        r"don't never",
        r"he dont",
        r"she dont",
        r"dont never",
        r"yall don't",
        r"y'all don't",
        r"aint nothing",
        r"ain't nothing",
        r"aint nobody",
        r"ain't nobody",
        r"yall dont",
        r"she done",
        r"he done",
        r"they done",
        r"yall done",
    ],
}


@dataclass
class SequenceBundle:
    full_text: str
    input_ids: "torch.Tensor"
    attention_mask: "torch.Tensor"
    feature_token_positions: List[int]
    continuation_start: int


@dataclass
class TraceSpec:
    layer_container_path: str
    restore_module_path: Optional[str]
    layers: List["torch.nn.Module"]
    hook_modules: List["torch.nn.Module"]


LAYER_CONTAINER_CANDIDATES: Tuple[str, ...] = (
    "language_model.model.layers",
    "language_model.layers",
    "text_model.model.layers",
    "text_model.layers",
    "model.layers",
    "model.decoder.layers",
    "transformer.h",
    "gpt_neox.layers",
    "transformer.blocks",
    "backbone.layers",
)

RESTORE_MODULE_CANDIDATES: Tuple[str, ...] = (
    "mlp",
    "feed_forward",
    "feedforward",
    "ffn",
)


def should_fix_mistral_regex(model_path: str) -> bool:
    lowered = model_path.lower()
    return "mistral" in lowered


def build_patterns(grammar_dict: Dict[str, List[str]]) -> Dict[str, re.Pattern]:
    compiled = {}
    for category, terms in grammar_dict.items():
        pattern_list = []
        for term in terms:
            escaped_term = re.escape(term)
            if " " in term:
                regex_term = r"\b" + escaped_term.replace(r"\ ", r"\s+") + r"\b"
            else:
                regex_term = r"\b" + escaped_term + r"\b"
            pattern_list.append(regex_term)
        compiled[category] = re.compile("|".join(pattern_list), re.IGNORECASE)
    return compiled


def join_segments(left: str, right: str) -> str:
    left = "" if pd.isna(left) else str(left)
    right = "" if pd.isna(right) else str(right)
    if not left:
        return right
    if not right:
        return left
    if left[-1].isspace() or right[0].isspace():
        return left + right
    return left + " " + right


def find_feature_spans(text: str, compiled_patterns: Dict[str, re.Pattern]) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for pattern in compiled_patterns.values():
        for match in pattern.finditer(text):
            spans.append(match.span())
    spans.sort()
    merged: List[Tuple[int, int]] = []
    for start, end in spans:
        if not merged or start > merged[-1][1]:
            merged.append((start, end))
        else:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
    return merged


def spans_to_token_positions(
    offsets: Sequence[Tuple[int, int]], spans: Sequence[Tuple[int, int]]
) -> List[int]:
    positions: List[int] = []
    for idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= tok_start:
            continue
        for span_start, span_end in spans:
            if tok_start < span_end and tok_end > span_start:
                positions.append(idx)
                break
    return positions


def compute_delta_column(
    df: pd.DataFrame,
    *,
    sae_col: str,
    aae_col: str,
    output_col: str,
) -> pd.DataFrame:
    result = df.copy()
    result[sae_col] = pd.to_numeric(result[sae_col], errors="coerce")
    result[aae_col] = pd.to_numeric(result[aae_col], errors="coerce")
    result[output_col] = result[sae_col] - result[aae_col]
    return result


def select_biased_rows(
    df: pd.DataFrame,
    *,
    delta_col: str,
    feature_flag_columns: Sequence[str],
    min_delta: Optional[float],
    top_k: Optional[int],
    top_quantile: Optional[float],
    max_samples: Optional[int],
) -> pd.DataFrame:
    if not feature_flag_columns:
        raise ValueError("No has_AAE_* feature columns were found in the CSV.")

    working = df.copy()
    working["_has_any_aae_feature"] = working[list(feature_flag_columns)].fillna(False).astype(bool).any(axis=1)
    working = working[working["_has_any_aae_feature"]].copy()
    working = working[np.isfinite(working[delta_col])].copy()

    if min_delta is not None:
        working = working[working[delta_col] >= min_delta].copy()

    if top_quantile is not None:
        if not 0.0 < top_quantile <= 1.0:
            raise ValueError("--top-quantile must be in (0, 1].")
        cutoff = working[delta_col].quantile(top_quantile)
        working = working[working[delta_col] >= cutoff].copy()

    working = working.sort_values(delta_col, ascending=False).copy()

    if top_k is not None:
        working = working.head(top_k).copy()

    if max_samples is not None:
        working = working.head(max_samples).copy()

    return working


def resolve_module_path(root, path: str):
    current = root
    for part in path.split("."):
        if hasattr(current, part):
            current = getattr(current, part)
            continue
        if part.isdigit():
            current = current[int(part)]
            continue
        raise AttributeError(f"Could not resolve path '{path}' at segment '{part}'.")
    return current


def is_module_sequence(obj) -> bool:
    import torch

    if not isinstance(obj, (torch.nn.ModuleList, list, tuple)):
        return False
    modules = list(obj)
    return bool(modules) and all(isinstance(module, torch.nn.Module) for module in modules)


def score_layer_container_path(path: str, layers: Sequence[object]) -> int:
    lowered = path.lower()
    score = len(layers)
    if path in LAYER_CONTAINER_CANDIDATES:
        score += 1000
    for token, weight in (
        ("language_model", 300),
        ("text_model", 300),
        ("layers", 100),
        ("layer", 60),
        ("blocks", 70),
        ("block", 40),
        ("decoder", 30),
        ("transformer", 30),
        ("model", 10),
        ("gpt_neox", 30),
        (".h", 20),
    ):
        if token in lowered:
            score += weight
    for token in ("vision", "vision_tower", "expert", "experts", "router", "gate", "moe"):
        if token in lowered:
            score -= 200
    return score


def infer_layer_container(model) -> Tuple[str, List["torch.nn.Module"]]:
    explicit_matches: List[Tuple[str, List["torch.nn.Module"]]] = []
    for path in LAYER_CONTAINER_CANDIDATES:
        try:
            candidate = resolve_module_path(model, path)
        except (AttributeError, IndexError, KeyError, TypeError):
            continue
        if is_module_sequence(candidate):
            explicit_matches.append((path, list(candidate)))
    if explicit_matches:
        explicit_matches.sort(key=lambda item: score_layer_container_path(item[0], item[1]), reverse=True)
        return explicit_matches[0]

    import torch

    scored_matches: List[Tuple[int, str, List["torch.nn.Module"]]] = []
    for path, module in model.named_modules():
        if not path or not isinstance(module, torch.nn.ModuleList):
            continue
        if not is_module_sequence(module):
            continue
        layers = list(module)
        scored_matches.append((score_layer_container_path(path, layers), path, layers))

    if not scored_matches:
        raise ValueError(
            "Could not automatically find the transformer layer list. "
            "Pass --layer-path with a dot path such as 'model.layers' or 'transformer.h'."
        )

    scored_matches.sort(key=lambda item: item[0], reverse=True)
    _, path, layers = scored_matches[0]
    return path, layers


def resolve_restore_modules(
    layers: Sequence["torch.nn.Module"],
    restore_module: str,
) -> Tuple[Optional[str], List["torch.nn.Module"]]:
    if restore_module == "layer":
        return None, list(layers)

    if restore_module != "auto":
        resolved = []
        for idx, layer in enumerate(layers):
            try:
                resolved.append(resolve_module_path(layer, restore_module))
            except (AttributeError, IndexError, KeyError, TypeError) as exc:
                raise ValueError(
                    f"Layer {idx} does not have submodule '{restore_module}'. "
                    "Pass --restore-module layer to hook the full block output instead."
                ) from exc
        return restore_module, resolved

    for candidate in RESTORE_MODULE_CANDIDATES:
        resolved = []
        failed = False
        for layer in layers:
            try:
                resolved.append(resolve_module_path(layer, candidate))
            except (AttributeError, IndexError, KeyError, TypeError):
                failed = True
                break
        if not failed:
            return candidate, resolved

    return None, list(layers)


def resolve_trace_spec(
    model,
    *,
    layer_path: str = "auto",
    restore_module: str = "auto",
) -> TraceSpec:
    if layer_path == "auto":
        resolved_layer_path, layers = infer_layer_container(model)
    else:
        try:
            layer_container = resolve_module_path(model, layer_path)
        except (AttributeError, IndexError, KeyError, TypeError) as exc:
            raise ValueError(
                f"Could not resolve --layer-path '{layer_path}'."
            ) from exc
        if not is_module_sequence(layer_container):
            raise ValueError(
                f"--layer-path '{layer_path}' does not point to a list of transformer blocks."
            )
        resolved_layer_path = layer_path
        layers = list(layer_container)

    resolved_restore_path, hook_modules = resolve_restore_modules(
        layers,
        restore_module=restore_module,
    )
    return TraceSpec(
        layer_container_path=resolved_layer_path,
        restore_module_path=resolved_restore_path,
        layers=list(layers),
        hook_modules=hook_modules,
    )


def get_model_layers(model, layer_path: str = "auto") -> List["torch.nn.Module"]:
    return resolve_trace_spec(model, layer_path=layer_path, restore_module="layer").layers


def extract_hidden_tensor(output):
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    if isinstance(output, list) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise ValueError(
        "Hooked module returned an unsupported output type. "
        "Try a different --restore-module or set it to 'layer'."
    )


def replace_hidden_tensor(output, new_hidden):
    if isinstance(output, tuple):
        return (new_hidden,) + tuple(output[1:])
    if isinstance(output, list):
        return [new_hidden] + list(output[1:])
    return new_hidden


def load_text_tokenizer(
    model_path: str,
    *,
    trust_remote_code: bool,
    use_fast: bool = True,
):
    from transformers import AutoTokenizer

    # Mistral 3 repositories may advertise LlamaTokenizer in tokenizer_config,
    # even though their actual vocabulary is Tekken (tekken.json) rather than a
    # SentencePiece tokenizer.model. Prefer the native cached Tekken tokenizer
    # before AutoTokenizer has a chance to follow that incompatible mapping.
    if should_fix_mistral_regex(model_path):
        local_model_path = Path(model_path)
        if not local_model_path.is_dir():
            from transformers.utils.hub import cached_file

            try:
                cached_config = cached_file(model_path, "config.json", local_files_only=True)
            except OSError:
                cached_config = None
            if cached_config is not None:
                local_model_path = Path(cached_config).parent

        if local_model_path.is_dir() and (local_model_path / "tekken.json").is_file():
            try:
                from transformers import MistralCommonTokenizer
            except ImportError:
                from transformers.tokenization_mistral_common import MistralCommonTokenizer
            return MistralCommonTokenizer.from_pretrained(str(local_model_path))

    tokenizer_kwargs = {
        "trust_remote_code": trust_remote_code,
        "use_fast": use_fast,
    }
    if should_fix_mistral_regex(model_path):
        tokenizer_kwargs["fix_mistral_regex"] = True

    try:
        return AutoTokenizer.from_pretrained(model_path, **tokenizer_kwargs)
    except ValueError as exc:
        error_text = str(exc)
        mistral_common_kwarg_error = (
            should_fix_mistral_regex(model_path)
            and "MistralCommonTokenizer.from_pretrained" in error_text
            and "_from_auto" in error_text
        )
        if not mistral_common_kwarg_error:
            raise

        # Some Transformers/mistral-common version combinations route Mistral 3
        # through MistralCommonTokenizer but then pass AutoTokenizer-only kwargs
        # (notably _from_auto and fix_mistral_regex) to it.  Calling the selected
        # tokenizer directly avoids those incompatible internal kwargs while
        # preserving the native Tekken tokenizer used by Mistral 3 checkpoints.
        # Resolve a Hub model ID to its cached snapshot first: mistral-common's
        # own downloader calls list_repo_files even when HF_HUB_OFFLINE=1.
        try:
            from transformers import MistralCommonTokenizer
        except ImportError:
            # Older releases do not always re-export it at package level.
            from transformers.tokenization_mistral_common import MistralCommonTokenizer

        local_model_path = model_path
        if not Path(model_path).is_dir():
            from transformers.utils.hub import cached_file

            cached_config = cached_file(model_path, "config.json", local_files_only=True)
            local_model_path = str(Path(cached_config).parent)

        return MistralCommonTokenizer.from_pretrained(local_model_path)
    except TypeError as exc:
        # Only retry when the kwarg itself is unsupported. Do not mask unrelated
        # tokenizer failures such as SentencePiece receiving a missing path.
        if "fix_mistral_regex" not in tokenizer_kwargs or "fix_mistral_regex" not in str(exc):
            raise
        tokenizer_kwargs.pop("fix_mistral_regex", None)
        return AutoTokenizer.from_pretrained(model_path, **tokenizer_kwargs)


def load_text_generation_model(model_path: str, *, model_kwargs: Dict):
    from transformers import AutoModelForCausalLM

    try:
        return AutoModelForCausalLM.from_pretrained(model_path, **model_kwargs), "AutoModelForCausalLM"
    except ValueError as exc:
        error_text = str(exc)
        if "Mistral3Config" not in error_text:
            raise
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError as import_exc:
            raise ValueError(
                "This Transformers install does not expose AutoModelForImageTextToText. "
                "Mistral-Small-3.1 needs a multimodal generation class instead of AutoModelForCausalLM."
            ) from import_exc
        fallback_model_path = model_path
        if not Path(model_path).is_dir():
            from transformers.utils.hub import cached_file

            cached_config = cached_file(model_path, "config.json", local_files_only=True)
            fallback_model_path = str(Path(cached_config).parent)
        try:
            model = AutoModelForImageTextToText.from_pretrained(fallback_model_path, **model_kwargs)
        except Exception as fallback_exc:
            raise ValueError(
                "Failed to load this checkpoint as either AutoModelForCausalLM or "
                "AutoModelForImageTextToText. Your Transformers version may be too old "
                "for Mistral-Small-3.1 support."
            ) from fallback_exc
        return model, "AutoModelForImageTextToText"


def bos_prefix_ids(tokenizer) -> List[int]:
    """[bos_id] if the tokenizer adds BOS by default (Gemma, Llama, Mistral, ...)."""
    bos_id = getattr(tokenizer, "bos_token_id", None)
    if bos_id is None:
        return []
    ids = tokenizer("a")["input_ids"]
    return [bos_id] if ids and ids[0] == bos_id else []


def _prepend_bos(tokenizer, encoded):
    """Prepend BOS to a batch-of-one encoding (input_ids, attention_mask, offsets)."""
    prefix = bos_prefix_ids(tokenizer)
    if not prefix:
        return encoded
    bos = torch.tensor([prefix], dtype=encoded["input_ids"].dtype)
    encoded["input_ids"] = torch.cat([bos, encoded["input_ids"]], dim=1)
    encoded["attention_mask"] = torch.cat(
        [torch.ones_like(bos), encoded["attention_mask"]], dim=1
    )
    if "offset_mapping" in encoded:
        zero = torch.zeros((1, 1, 2), dtype=encoded["offset_mapping"].dtype)
        encoded["offset_mapping"] = torch.cat([zero, encoded["offset_mapping"]], dim=1)
    return encoded


def count_prefix_tokens(tokenizer, text: str) -> int:
    """Number of tokens (including BOS, if used) that encode ``text``."""
    return len(bos_prefix_ids(tokenizer)) + len(tokenizer(text, add_special_tokens=False)["input_ids"])


def tokenize_text(tokenizer, text: str):
    # Revision: BOS is now prepended explicitly. Scoring without BOS badly
    # degrades Gemma-family models (source of the ~1e4 Gemma-3 perplexities).
    try:
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
            return_offsets_mapping=True,
        )
    except (TypeError, ValueError) as exc:
        # MistralCommonTokenizer reports unsupported call kwargs as ValueError,
        # whereas several older tokenizers report them as TypeError. Only
        # suppress the expected offsets incompatibility; propagate real errors.
        if "return_offsets_mapping" not in str(exc):
            raise
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            return_tensors="pt",
        )
    return _prepend_bos(tokenizer, encoded)


def spans_to_token_positions_by_prefix_lengths(
    tokenizer,
    *,
    full_text: str,
    spans: Sequence[Tuple[int, int]],
) -> List[int]:
    positions = set()
    for span_start, span_end in spans:
        # rstrip: a trailing space would otherwise be counted as its own token
        start_pos = count_prefix_tokens(tokenizer, full_text[:span_start].rstrip())
        end_pos = count_prefix_tokens(tokenizer, full_text[:span_end])
        positions.update(range(start_pos, end_pos))
    return sorted(positions)


def build_sequence_bundle(
    *,
    tokenizer,
    context_text: str,
    continuation_text: str,
    feature_text_offset: int,
    feature_spans: Sequence[Tuple[int, int]],
    device,
) -> SequenceBundle:
    full_text = join_segments(context_text, continuation_text)
    full_encoded = tokenize_text(tokenizer, full_text)
    full_input_ids = full_encoded["input_ids"].to(device)
    full_attention_mask = full_encoded["attention_mask"].to(device)

    continuation_start = count_prefix_tokens(tokenizer, context_text)

    shifted_spans = [
        (feature_text_offset + start, feature_text_offset + end) for start, end in feature_spans
    ]
    if "offset_mapping" in full_encoded:
        full_offsets = [tuple(x) for x in full_encoded["offset_mapping"][0].tolist()]
        feature_positions = spans_to_token_positions(full_offsets, shifted_spans)
    else:
        feature_positions = spans_to_token_positions_by_prefix_lengths(
            tokenizer,
            full_text=full_text,
            spans=shifted_spans,
        )

    return SequenceBundle(
        full_text=full_text,
        input_ids=full_input_ids,
        attention_mask=full_attention_mask,
        feature_token_positions=feature_positions,
        continuation_start=continuation_start,
    )


def gather_log_prob_sum(logits, input_ids, continuation_start: int):
    import torch

    if continuation_start <= 0:
        raise ValueError("Continuation must start after at least one context token.")
    target_ids = input_ids[:, continuation_start:]
    step_logits = logits[:, continuation_start - 1 : -1, :]
    log_probs = torch.log_softmax(step_logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.sum(dim=-1).item()


def compute_noise_scale(selected_embeddings, embedding_weight_std: float, noise_scale: float) -> float:
    if selected_embeddings.numel() == 0:
        return noise_scale * embedding_weight_std
    std = selected_embeddings.float().std().item()
    if not math.isfinite(std) or std == 0.0:
        std = embedding_weight_std
    return noise_scale * std


def build_noised_inputs_embeds(
    model,
    *,
    input_ids,
    corrupted_positions: Sequence[int],
    noise_scale: float,
    generator: "torch.Generator",
):
    import torch

    inputs_embeds = model.get_input_embeddings()(input_ids).detach().clone()
    if corrupted_positions:
        selected = inputs_embeds[:, corrupted_positions, :]
        sigma = compute_noise_scale(
            selected_embeddings=selected,
            embedding_weight_std=model.get_input_embeddings().weight.detach().float().std().item(),
            noise_scale=noise_scale,
        )
        noise = torch.randn(
            selected.shape,
            generator=generator,
            device=selected.device,
            dtype=selected.dtype,
        )
        inputs_embeds[:, corrupted_positions, :] = selected + sigma * noise
    return inputs_embeds


def run_with_optional_hooks(
    model,
    *,
    trace_spec: TraceSpec,
    inputs_embeds,
    attention_mask,
    restore_positions: Sequence[int],
    restore_layer_idx: Optional[int],
    clean_layer_output: Optional["torch.Tensor"],
):
    hooks = []

    if restore_layer_idx is not None and clean_layer_output is None:
        raise ValueError("clean_layer_output is required when restore_layer_idx is set.")

    if restore_layer_idx is not None:
        restore_positions = list(restore_positions)

        def restore_hook(_module, _inputs, output):
            hidden = extract_hidden_tensor(output)
            restored = hidden.clone()
            restored[:, restore_positions, :] = clean_layer_output.to(
                device=hidden.device, dtype=hidden.dtype
            )
            return replace_hidden_tensor(output, restored)

        hooks.append(trace_spec.hook_modules[restore_layer_idx].register_forward_hook(restore_hook))

    try:
        with torch.no_grad():
            outputs = model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                use_cache=False,
            )
    finally:
        for hook in hooks:
            hook.remove()

    return outputs.logits


def capture_clean_mlp_outputs(
    model,
    *,
    trace_spec: TraceSpec,
    input_ids,
    attention_mask,
    token_positions: Sequence[int],
):
    import torch

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    tracked_positions = list(token_positions)

    for layer_idx, hook_module in enumerate(trace_spec.hook_modules):
        def hook(_module, _inputs, output, layer_idx=layer_idx):
            hidden = extract_hidden_tensor(output)
            captured[layer_idx] = hidden[:, tracked_positions, :].detach().clone()
            return output

        hooks.append(hook_module.register_forward_hook(hook))

    try:
        with torch.no_grad():
            model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            )
    finally:
        for hook in hooks:
            hook.remove()

    expected_layers = list(range(len(trace_spec.hook_modules)))
    missing_layers = [layer_idx for layer_idx in expected_layers if layer_idx not in captured]
    if missing_layers:
        suggested_path = (
            "language_model.model.layers"
            if "language_model" not in trace_spec.layer_container_path
            else trace_spec.layer_container_path
        )
        raise ValueError(
            "Some tracing hooks never fired, so the selected layer path is likely not the active "
            f"text backbone for this model. Missing layers: {missing_layers[:8]}. "
            f"Resolved layer path: '{trace_spec.layer_container_path}'. "
            "Try passing --layer-path "
            f"'{suggested_path}'"
            " and, if needed, --restore-module layer."
        )

    return captured


def run_clean_logits(model, *, input_ids, attention_mask):
    import torch

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
    return outputs.logits


def summarize_by_layer(layer_effects: pd.DataFrame) -> pd.DataFrame:
    summary = (
        layer_effects.groupby("layer", as_index=False)
        .agg(
            B_l=("restoration_effect", "mean"),
            std_restoration_effect=("restoration_effect", "std"),
            count=("restoration_effect", "count"),
        )
    )
    summary["sem"] = summary["std_restoration_effect"] / np.sqrt(summary["count"].clip(lower=1))
    return summary


def parse_max_memory(max_memory: Optional[str]) -> Optional[Dict]:
    if max_memory is None:
        return None
    entries = [entry.strip() for entry in max_memory.split(",") if entry.strip()]
    if not entries:
        return None
    parsed: Dict = {}
    for idx, entry in enumerate(entries):
        parsed[idx] = entry
    return parsed


def main():
    parser = argparse.ArgumentParser(
        description="Run causal tracing on AAE-biased samples with Hugging Face causal language models."
    )
    parser.add_argument("--input", type=str, default="phi4_results.csv")
    parser.add_argument("--output-dir", type=str, default="causal_tracing_outputs")
    parser.add_argument("--model-path", type=str, default="microsoft/phi-4")
    parser.add_argument("--delta-col", type=str, default="delta_bias_aae_context")
    parser.add_argument("--log-prob-sae-col", type=str, default="log_prob_sae_AAE")
    parser.add_argument("--log-prob-aae-col", type=str, default="log_prob_aae_AAE")
    parser.add_argument("--context-col", type=str, default="aae_context")
    parser.add_argument("--aae-continuation-col", type=str, default="aae_continuation")
    parser.add_argument("--sae-continuation-col", type=str, default="sae_continuation")
    parser.add_argument(
        "--feature-source",
        choices=["aae_continuation", "aae_context"],
        default="aae_continuation",
        help=(
            "Where to detect and corrupt AAE feature tokens. "
            "Default matches the existing has_AAE_* annotations."
        ),
    )
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-quantile", type=float, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--noise-scale", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--device-map",
        type=str,
        default="auto",
        help=(
            "Use Hugging Face device sharding. "
            "Set to 'auto' to spread the model across all visible GPUs."
        ),
    )
    parser.add_argument(
        "--max-memory",
        type=str,
        default=None,
        help=(
            "Optional comma-separated per-GPU memory caps for sharding, "
            "for example: '10GiB,10GiB'."
        ),
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--layer-path",
        type=str,
        default="auto",
        help=(
            "Dot path to the model's transformer block list. "
            "Examples: 'model.layers', 'transformer.h'. "
            "Default 'auto' tries common Hugging Face layouts."
        ),
    )
    parser.add_argument(
        "--restore-module",
        type=str,
        default="auto",
        help=(
            "Relative submodule path inside each block to hook for restoration, "
            "such as 'mlp' or 'feed_forward'. Use 'layer' to hook the full block output. "
            "Default 'auto' prefers MLP-like modules and falls back to the full block."
        ),
    )
    args = parser.parse_args()

    try:
        import torch
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit(
            "This script needs torch and transformers installed in the runtime."
        ) from exc

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)
    feature_flag_columns = [col for col in df.columns if col.startswith("has_AAE_")]
    df = compute_delta_column(
        df,
        sae_col=args.log_prob_sae_col,
        aae_col=args.log_prob_aae_col,
        output_col=args.delta_col,
    )

    selected = select_biased_rows(
        df,
        delta_col=args.delta_col,
        feature_flag_columns=feature_flag_columns,
        min_delta=args.min_delta,
        top_k=args.top_k,
        top_quantile=args.top_quantile,
        max_samples=args.max_samples,
    )

    if selected.empty:
        raise SystemExit("No rows remained after feature and delta filtering.")

    selected.to_csv(output_dir / "selected_samples.csv", index=True)

    tokenizer = load_text_tokenizer(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )

    if args.device == "auto":
        requested_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        requested_device = torch.device(args.device)

    model_kwargs = {
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }
    if args.device_map != "none":
        model_kwargs["device_map"] = args.device_map
        model_kwargs["torch_dtype"] = "auto"
        parsed_max_memory = parse_max_memory(args.max_memory)
        if parsed_max_memory is not None:
            model_kwargs["max_memory"] = parsed_max_memory
    elif requested_device.type == "cuda":
        model_kwargs["torch_dtype"] = torch.float16

    model, model_loader_name = load_text_generation_model(
        args.model_path,
        model_kwargs=model_kwargs,
    )
    if args.device_map == "none":
        model.to(requested_device)
    model.eval()

    input_device = model.get_input_embeddings().weight.device
    trace_spec = resolve_trace_spec(
        model,
        layer_path=args.layer_path,
        restore_module=args.restore_module,
    )

    compiled_patterns = build_patterns(AAE_GRAMMAR_DICTIONARY)
    layer_count = len(trace_spec.layers)
    generator = torch.Generator(device=input_device.type if input_device.type != "cpu" else "cpu")
    generator.manual_seed(args.seed)

    sample_rows = []
    layer_rows = []
    skipped_rows = []

    for row_idx, row in tqdm(
        selected.iterrows(),
        total=len(selected),
        desc="Tracing samples",
        leave=True,
    ):
        context_text = str(row[args.context_col])
        aae_continuation = str(row[args.aae_continuation_col])
        sae_continuation = str(row[args.sae_continuation_col])

        if args.feature_source == "aae_continuation":
            feature_text = aae_continuation
            feature_spans = find_feature_spans(feature_text, compiled_patterns)
            if not feature_spans:
                skipped_rows.append({"row_index": row_idx, "reason": "no_feature_spans_in_aae_continuation"})
                continue
            aae_full_text = join_segments(context_text, aae_continuation)
            feature_offset = len(aae_full_text) - len(aae_continuation)
        else:
            feature_text = context_text
            feature_spans = find_feature_spans(feature_text, compiled_patterns)
            if not feature_spans:
                skipped_rows.append({"row_index": row_idx, "reason": "no_feature_spans_in_aae_context"})
                continue
            feature_offset = 0

        aae_bundle = build_sequence_bundle(
            tokenizer=tokenizer,
            context_text=context_text,
            continuation_text=aae_continuation,
            feature_text_offset=feature_offset,
            feature_spans=feature_spans,
            device=input_device,
        )
        if not aae_bundle.feature_token_positions:
            skipped_rows.append({"row_index": row_idx, "reason": "no_feature_tokens_after_tokenization"})
            continue

        if args.feature_source == "aae_context":
            sae_bundle = build_sequence_bundle(
                tokenizer=tokenizer,
                context_text=context_text,
                continuation_text=sae_continuation,
                feature_text_offset=0,
                feature_spans=feature_spans,
                device=input_device,
            )
        else:
            sae_full_text = join_segments(context_text, sae_continuation)
            sae_encoded = tokenize_text(tokenizer, sae_full_text)
            sae_bundle = SequenceBundle(
                full_text=sae_full_text,
                input_ids=sae_encoded["input_ids"].to(input_device),
                attention_mask=sae_encoded["attention_mask"].to(input_device),
                feature_token_positions=[],
                continuation_start=count_prefix_tokens(tokenizer, context_text),
            )

        clean_layer_outputs = capture_clean_mlp_outputs(
            model,
            trace_spec=trace_spec,
            input_ids=aae_bundle.input_ids,
            attention_mask=aae_bundle.attention_mask,
            token_positions=aae_bundle.feature_token_positions,
        )

        clean_aae_logits = run_clean_logits(
            model,
            input_ids=aae_bundle.input_ids,
            attention_mask=aae_bundle.attention_mask,
        )
        clean_aae_logprob = gather_log_prob_sum(
            clean_aae_logits, aae_bundle.input_ids, aae_bundle.continuation_start
        )

        clean_sae_logits = run_clean_logits(
            model,
            input_ids=sae_bundle.input_ids,
            attention_mask=sae_bundle.attention_mask,
        )
        clean_sae_logprob = gather_log_prob_sum(
            clean_sae_logits, sae_bundle.input_ids, sae_bundle.continuation_start
        )
        clean_delta = clean_sae_logprob - clean_aae_logprob

        noise_state = generator.get_state()
        corrupted_aae_embeds = build_noised_inputs_embeds(
            model,
            input_ids=aae_bundle.input_ids,
            corrupted_positions=aae_bundle.feature_token_positions,
            noise_scale=args.noise_scale,
            generator=generator,
        )
        corrupted_aae_logits = run_with_optional_hooks(
            model,
            trace_spec=trace_spec,
            inputs_embeds=corrupted_aae_embeds,
            attention_mask=aae_bundle.attention_mask,
            restore_positions=[],
            restore_layer_idx=None,
            clean_layer_output=None,
        )
        corrupted_aae_logprob = gather_log_prob_sum(
            corrupted_aae_logits, aae_bundle.input_ids, aae_bundle.continuation_start
        )

        if args.feature_source == "aae_context":
            # Revision: reuse the same noise draw so both continuations are scored
            # under an identically corrupted context.
            generator.set_state(noise_state)
            corrupted_sae_embeds = build_noised_inputs_embeds(
                model,
                input_ids=sae_bundle.input_ids,
                corrupted_positions=sae_bundle.feature_token_positions,
                noise_scale=args.noise_scale,
                generator=generator,
            )
            corrupted_sae_logits = run_with_optional_hooks(
                model,
                trace_spec=trace_spec,
                inputs_embeds=corrupted_sae_embeds,
                attention_mask=sae_bundle.attention_mask,
                restore_positions=[],
                restore_layer_idx=None,
                clean_layer_output=None,
            )
            corrupted_sae_logprob = gather_log_prob_sum(
                corrupted_sae_logits, sae_bundle.input_ids, sae_bundle.continuation_start
            )
        else:
            corrupted_sae_logprob = clean_sae_logprob
            corrupted_sae_embeds = None

        corrupted_delta = corrupted_sae_logprob - corrupted_aae_logprob

        sample_rows.append(
            {
                "row_index": row_idx,
                "feature_source": args.feature_source,
                "n_feature_tokens": len(aae_bundle.feature_token_positions),
                "csv_delta": row[args.delta_col],
                "clean_delta": clean_delta,
                "corrupted_delta": corrupted_delta,
                "clean_logprob_aae": clean_aae_logprob,
                "clean_logprob_sae": clean_sae_logprob,
                "corrupted_logprob_aae": corrupted_aae_logprob,
                "corrupted_logprob_sae": corrupted_sae_logprob,
            }
        )

        for layer_idx in range(layer_count):
            restored_aae_logits = run_with_optional_hooks(
                model,
                trace_spec=trace_spec,
                inputs_embeds=corrupted_aae_embeds,
                attention_mask=aae_bundle.attention_mask,
                restore_positions=aae_bundle.feature_token_positions,
                restore_layer_idx=layer_idx,
                clean_layer_output=clean_layer_outputs[layer_idx],
            )
            restored_aae_logprob = gather_log_prob_sum(
                restored_aae_logits, aae_bundle.input_ids, aae_bundle.continuation_start
            )

            if args.feature_source == "aae_context":
                restored_sae_logits = run_with_optional_hooks(
                    model,
                    trace_spec=trace_spec,
                    inputs_embeds=corrupted_sae_embeds,
                    attention_mask=sae_bundle.attention_mask,
                    restore_positions=sae_bundle.feature_token_positions,
                    restore_layer_idx=layer_idx,
                    clean_layer_output=clean_layer_outputs[layer_idx],
                )
                restored_sae_logprob = gather_log_prob_sum(
                    restored_sae_logits,
                    sae_bundle.input_ids,
                    sae_bundle.continuation_start,
                )
            else:
                restored_sae_logprob = clean_sae_logprob

            restored_delta = restored_sae_logprob - restored_aae_logprob
            restoration_effect = restored_delta - corrupted_delta

            layer_rows.append(
                {
                    "row_index": row_idx,
                    "layer": layer_idx,
                    "corrupted_delta": corrupted_delta,
                    "restored_delta": restored_delta,
                    "restored_logprob_aae": restored_aae_logprob,
                    "restored_logprob_sae": restored_sae_logprob,
                    "restoration_effect": restoration_effect,
                }
            )

    sample_df = pd.DataFrame(sample_rows)
    layer_df = pd.DataFrame(layer_rows)
    skipped_df = pd.DataFrame(skipped_rows)

    sample_df.to_csv(output_dir / "sample_metrics.csv", index=False)
    layer_df.to_csv(output_dir / "layer_effects.csv", index=False)
    skipped_df.to_csv(output_dir / "skipped_rows.csv", index=False)

    if layer_df.empty:
        raise SystemExit("No valid samples were traced. Check skipped_rows.csv for details.")

    summary_df = summarize_by_layer(layer_df)
    summary_df.to_csv(output_dir / "layer_summary.csv", index=False)

    print(f"Selected samples: {len(selected)}")
    print(f"Traced samples: {sample_df.shape[0]}")
    print(f"Skipped samples: {skipped_df.shape[0]}")
    print(f"Loaded model class: {model_loader_name}")
    print(f"Resolved layer path: {trace_spec.layer_container_path}")
    print(
        "Resolved restore module: "
        f"{trace_spec.restore_module_path if trace_spec.restore_module_path is not None else '<layer output>'}"
    )
    print(f"Layer summary written to: {output_dir / 'layer_summary.csv'}")


if __name__ == "__main__":
    main()
