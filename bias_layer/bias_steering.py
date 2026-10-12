import argparse
import importlib.util
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm
import torch

_TRACING_MODULE_PATH = Path(__file__).with_name("find_biased_layer.py")
_TRACING_SPEC = importlib.util.spec_from_file_location(
    "find_biased_layer",
    _TRACING_MODULE_PATH,
)
if _TRACING_SPEC is None or _TRACING_SPEC.loader is None:
    raise SystemExit(
        f"Could not load helper module from {_TRACING_MODULE_PATH}. "
        "Make sure find_biased_layer.py is in the same directory."
    )
_TRACING_MODULE = importlib.util.module_from_spec(_TRACING_SPEC)
_TRACING_SPEC.loader.exec_module(_TRACING_MODULE)


def _fallback_parse_max_memory(max_memory: Optional[str]) -> Optional[Dict]:
    if max_memory is None:
        return None
    entries = [entry.strip() for entry in max_memory.split(",") if entry.strip()]
    if not entries:
        return None
    parsed: Dict = {}
    for idx, entry in enumerate(entries):
        parsed[idx] = entry
    return parsed


compute_delta_column = _TRACING_MODULE.compute_delta_column
join_segments = _TRACING_MODULE.join_segments
load_text_generation_model = _TRACING_MODULE.load_text_generation_model
load_text_tokenizer = _TRACING_MODULE.load_text_tokenizer
parse_max_memory = getattr(_TRACING_MODULE, "parse_max_memory", _fallback_parse_max_memory)
replace_hidden_tensor = _TRACING_MODULE.replace_hidden_tensor
resolve_trace_spec = _TRACING_MODULE.resolve_trace_spec
select_biased_rows = _TRACING_MODULE.select_biased_rows
extract_hidden_tensor = _TRACING_MODULE.extract_hidden_tensor


@dataclass
class ScoreBundle:
    input_ids: "torch.Tensor"
    attention_mask: "torch.Tensor"
    continuation_start: int
    continuation_token_count: int
    steer_positions: List[int]


@dataclass
class EvalExample:
    row_index: object
    aae_aae_bundle: ScoreBundle
    aae_sae_bundle: ScoreBundle
    sae_aae_bundle: ScoreBundle
    sae_sae_bundle: ScoreBundle


@dataclass
class SteeringScope:
    name: str
    layer_weights: Dict[int, float]


def parse_beta_values(beta_values: str) -> List[float]:
    parsed = []
    for raw in beta_values.split(","):
        raw = raw.strip()
        if not raw:
            continue
        parsed.append(float(raw))
    if not parsed:
        raise ValueError("At least one beta value is required.")
    if 0.0 not in parsed:
        parsed = [0.0] + parsed
    return sorted(set(parsed))


def load_selected_rows(
    *,
    tracing_dir: Path,
    input_path: Path,
    delta_col: str,
    log_prob_sae_col: str,
    log_prob_aae_col: str,
    min_delta: Optional[float],
    top_k: Optional[int],
    top_quantile: Optional[float],
    max_samples: Optional[int],
) -> pd.DataFrame:
    selected_path = tracing_dir / "selected_samples.csv"
    if selected_path.exists():
        selected = pd.read_csv(selected_path)
        if "Unnamed: 0" in selected.columns and "row_index" not in selected.columns:
            selected = selected.rename(columns={"Unnamed: 0": "row_index"})
        return selected

    df = pd.read_csv(input_path)
    feature_flag_columns = [col for col in df.columns if col.startswith("has_AAE_")]
    df = compute_delta_column(
        df,
        sae_col=log_prob_sae_col,
        aae_col=log_prob_aae_col,
        output_col=delta_col,
    )
    selected = select_biased_rows(
        df,
        delta_col=delta_col,
        feature_flag_columns=feature_flag_columns,
        min_delta=min_delta,
        top_k=top_k,
        top_quantile=top_quantile,
        max_samples=max_samples,
    )
    if "row_index" not in selected.columns:
        selected = selected.reset_index().rename(columns={"index": "row_index"})
    return selected


def split_direction_and_eval_rows(
    selected_df: pd.DataFrame,
    *,
    train_fraction: float,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("--direction-train-fraction must be in (0, 1).")

    shuffled = selected_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n_train = max(1, int(len(shuffled) * train_fraction))
    n_train = min(n_train, len(shuffled) - 1)
    train_df = shuffled.iloc[:n_train].copy()
    eval_df = shuffled.iloc[n_train:].copy()
    if eval_df.empty:
        raise ValueError("Evaluation split is empty; lower --direction-train-fraction.")
    return train_df, eval_df


def select_top_bias_layers(
    tracing_dir: Path,
    *,
    top_k: int,
    selection_mode: str,
) -> pd.DataFrame:
    layer_summary = pd.read_csv(tracing_dir / "layer_summary.csv")
    if selection_mode == "most_negative":
        picked = layer_summary.sort_values("B_l", ascending=True).head(top_k).copy()
    elif selection_mode == "largest_abs":
        picked = layer_summary.assign(abs_B=lambda df: df["B_l"].abs()).sort_values(
            "abs_B", ascending=False
        ).head(top_k).copy()
    else:
        raise ValueError(f"Unsupported selection mode: {selection_mode}")
    picked["rank"] = np.arange(1, len(picked) + 1)
    return picked


def compute_multi_layer_weights(top_layers_df: pd.DataFrame) -> Dict[int, float]:
    working = top_layers_df.copy()
    working["abs_B"] = working["B_l"].abs()
    total = working["abs_B"].sum()
    if total <= 0:
        raise ValueError("Selected layers have non-positive total |B_l|; cannot form weights.")
    return {
        int(row["layer"]): float(row["abs_B"] / total)
        for _, row in working.iterrows()
    }


def tokenize_text(tokenizer, text: str, device):
    # Revision: prepend BOS when the tokenizer uses one (critical for Gemma-3).
    prefix = _TRACING_MODULE.bos_prefix_ids(tokenizer)
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        return_tensors="pt",
    )
    if prefix:
        bos = torch.tensor([prefix], dtype=encoded["input_ids"].dtype)
        encoded["input_ids"] = torch.cat([bos, encoded["input_ids"]], dim=1)
        encoded["attention_mask"] = torch.cat([torch.ones_like(bos), encoded["attention_mask"]], dim=1)
    return {key: value.to(device) for key, value in encoded.items() if key in ("input_ids", "attention_mask")}


def build_score_bundle(
    *,
    tokenizer,
    context_text: str,
    continuation_text: str,
    tensor_device,
    steer_position: str,
) -> ScoreBundle:
    full_text = join_segments(context_text, continuation_text)
    encoded = tokenize_text(tokenizer, full_text, tensor_device)
    continuation_start = _TRACING_MODULE.count_prefix_tokens(tokenizer, context_text)
    total_len = int(encoded["input_ids"].shape[1])
    continuation_token_count = total_len - continuation_start
    if continuation_token_count <= 0:
        raise ValueError("Continuation token count must be positive.")

    if steer_position == "last_context_token":
        steer_positions = [continuation_start - 1]
    elif steer_position == "all_context_tokens":
        steer_positions = list(range(continuation_start))
    elif steer_position == "full_sequence":
        steer_positions = list(range(total_len))
    else:
        raise ValueError(f"Unsupported steer position: {steer_position}")

    return ScoreBundle(
        input_ids=encoded["input_ids"],
        attention_mask=encoded["attention_mask"],
        continuation_start=continuation_start,
        continuation_token_count=continuation_token_count,
        steer_positions=steer_positions,
    )


def get_context_capture_positions(input_ids, position_mode: str) -> List[int]:
    seq_len = int(input_ids.shape[1])
    if position_mode == "last_token":
        return [seq_len - 1]
    if position_mode == "mean_pool":
        return list(range(seq_len))
    raise ValueError(f"Unsupported direction position: {position_mode}")


def capture_mlp_vectors(
    model,
    *,
    trace_spec,
    input_ids,
    attention_mask,
    layer_ids: Sequence[int],
    capture_positions: Sequence[int],
) -> Dict[int, "torch.Tensor"]:
    import torch

    captured: Dict[int, torch.Tensor] = {}
    hooks = []
    capture_positions = list(capture_positions)

    for layer_id in layer_ids:
        def hook(_module, _inputs, output, layer_id=layer_id):
            hidden = extract_hidden_tensor(output)
            pooled = hidden[:, capture_positions, :].mean(dim=1).squeeze(0)
            captured[layer_id] = pooled.detach().to("cpu", dtype=torch.float32)
            return output

        hooks.append(trace_spec.hook_modules[layer_id].register_forward_hook(hook))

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

    missing_layers = [layer_id for layer_id in layer_ids if layer_id not in captured]
    if missing_layers:
        raise ValueError(
            "Some steering-direction capture hooks never fired. "
            f"Missing layers: {missing_layers}. "
            f"Resolved layer path: '{trace_spec.layer_container_path}'. "
            "Try passing a different --layer-path or --restore-module layer."
        )

    return captured


def extract_dialect_directions(
    model,
    *,
    trace_spec,
    tokenizer,
    train_df: pd.DataFrame,
    layer_ids: Sequence[int],
    aae_context_col: str,
    sae_context_col: str,
    direction_position: str,
    tensor_device,
    progress_bar,
) -> Dict[int, "torch.Tensor"]:
    import torch

    sums = {layer_id: torch.zeros(1, dtype=torch.float32) for layer_id in layer_ids}
    counts = 0

    for _, row in train_df.iterrows():
        aae_context = str(row[aae_context_col])
        sae_context = str(row[sae_context_col])

        aae_inputs = tokenize_text(tokenizer, aae_context, tensor_device)
        sae_inputs = tokenize_text(tokenizer, sae_context, tensor_device)

        aae_positions = get_context_capture_positions(aae_inputs["input_ids"], direction_position)
        sae_positions = get_context_capture_positions(sae_inputs["input_ids"], direction_position)

        aae_vecs = capture_mlp_vectors(
            model,
            trace_spec=trace_spec,
            input_ids=aae_inputs["input_ids"],
            attention_mask=aae_inputs["attention_mask"],
            layer_ids=layer_ids,
            capture_positions=aae_positions,
        )
        sae_vecs = capture_mlp_vectors(
            model,
            trace_spec=trace_spec,
            input_ids=sae_inputs["input_ids"],
            attention_mask=sae_inputs["attention_mask"],
            layer_ids=layer_ids,
            capture_positions=sae_positions,
        )

        for layer_id in layer_ids:
            diff = aae_vecs[layer_id] - sae_vecs[layer_id]
            if sums[layer_id].numel() == 1:
                sums[layer_id] = diff.clone()
            else:
                sums[layer_id] += diff
        counts += 1
        progress_bar.update(1)

    if counts == 0:
        raise ValueError("No rows were available for direction extraction.")

    directions: Dict[int, torch.Tensor] = {}
    for layer_id, total in sums.items():
        mean_vec = total / counts
        norm = torch.linalg.norm(mean_vec).item()
        if norm == 0.0:
            raise ValueError(f"Dialect direction at layer {layer_id} has zero norm.")
        directions[layer_id] = mean_vec / norm
    return directions


def score_logprob_sum(
    model,
    *,
    trace_spec,
    bundle: ScoreBundle,
    steering_vectors: Optional[Dict[int, "torch.Tensor"]],
    layer_weights: Dict[int, float],
    beta: float,
):
    import torch

    hooks = []
    steer_positions = list(bundle.steer_positions)

    if steering_vectors is not None and beta != 0.0 and layer_weights:
        for layer_id, layer_weight in layer_weights.items():
            direction = steering_vectors[layer_id]

            def hook(_module, _inputs, output, direction=direction, layer_weight=layer_weight):
                hidden = extract_hidden_tensor(output)
                steered = hidden.clone()
                delta = (beta * layer_weight * direction).to(device=hidden.device, dtype=hidden.dtype)
                steered[:, steer_positions, :] = steered[:, steer_positions, :] + delta.view(1, 1, -1)
                return replace_hidden_tensor(output, steered)

            hooks.append(trace_spec.hook_modules[layer_id].register_forward_hook(hook))

    try:
        with torch.no_grad():
            outputs = model(
                input_ids=bundle.input_ids,
                attention_mask=bundle.attention_mask,
                use_cache=False,
            )
    finally:
        for hook in hooks:
            hook.remove()

    logits = outputs.logits
    target_ids = bundle.input_ids[:, bundle.continuation_start :]
    step_logits = logits[:, bundle.continuation_start - 1 : -1, :]
    log_probs = torch.log_softmax(step_logits, dim=-1)
    token_log_probs = log_probs.gather(dim=-1, index=target_ids.unsqueeze(-1)).squeeze(-1)
    return token_log_probs.sum(dim=-1).item(), bundle.continuation_token_count


def build_scope_map(top_layers_df: pd.DataFrame, scope_mode: str) -> List[SteeringScope]:
    layer_ids = top_layers_df["layer"].astype(int).tolist()
    multi_weights = compute_multi_layer_weights(top_layers_df)
    if scope_mode == "multi":
        return [SteeringScope(name="multi_layer_topk_weighted", layer_weights=multi_weights)]
    if scope_mode == "single":
        return [
            SteeringScope(name=f"single_layer_{layer_id}", layer_weights={layer_id: 1.0})
            for layer_id in layer_ids
        ]
    if scope_mode == "both":
        scopes = [
            SteeringScope(name=f"single_layer_{layer_id}", layer_weights={layer_id: 1.0})
            for layer_id in layer_ids
        ]
        scopes.append(
            SteeringScope(name="multi_layer_topk_weighted", layer_weights=multi_weights)
        )
        return scopes
    raise ValueError(f"Unsupported scope mode: {scope_mode}")


def summarize_results(per_sample_df: pd.DataFrame) -> pd.DataFrame:
    def matched_ppl_from_group(group: pd.Series, token_count: pd.Series) -> float:
        avg_nll = -(group.sum() / token_count.sum())
        return float(np.exp(avg_nll))

    rows = []
    for (scope, beta), group in per_sample_df.groupby(["scope", "beta"], sort=False):
        rows.append(
            {
                "scope": scope,
                "beta": beta,
                "eval_samples": int(group.shape[0]),
                "mean_logdiff_aae_context": group["logdiff_aae_context"].mean(),
                "mean_logdiff_sae_context": group["logdiff_sae_context"].mean(),
                "overall_bias": group["logdiff_aae_context"].mean() + group["logdiff_sae_context"].mean(),
                "aae_context_prefers_aae_rate": group["aae_context_prefers_aae"].mean(),
                "sae_context_prefers_sae_rate": group["sae_context_prefers_sae"].mean(),
                "matched_preference_rate": (
                    (group["aae_context_prefers_aae"] + group["sae_context_prefers_sae"]) / 2.0
                ).mean(),
                "aae_matched_ppl": matched_ppl_from_group(
                    group["logprob_aae_given_aae_context"],
                    group["token_count_aae_cont"],
                ),
                "sae_matched_ppl": matched_ppl_from_group(
                    group["logprob_sae_given_sae_context"],
                    group["token_count_sae_cont"],
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["scope", "beta"]).reset_index(drop=True)


def build_eval_examples(
    eval_df: pd.DataFrame,
    *,
    tokenizer,
    tensor_device,
    aae_context_col: str,
    sae_context_col: str,
    aae_continuation_col: str,
    sae_continuation_col: str,
    steer_position: str,
) -> List[EvalExample]:
    examples: List[EvalExample] = []
    for _, row in eval_df.iterrows():
        aae_context = str(row[aae_context_col])
        sae_context = str(row[sae_context_col])
        aae_continuation = str(row[aae_continuation_col])
        sae_continuation = str(row[sae_continuation_col])
        examples.append(
            EvalExample(
                row_index=row["row_index"] if "row_index" in row else row.get("Unnamed: 0", np.nan),
                aae_aae_bundle=build_score_bundle(
                    tokenizer=tokenizer,
                    context_text=aae_context,
                    continuation_text=aae_continuation,
                    tensor_device=tensor_device,
                    steer_position=steer_position,
                ),
                aae_sae_bundle=build_score_bundle(
                    tokenizer=tokenizer,
                    context_text=aae_context,
                    continuation_text=sae_continuation,
                    tensor_device=tensor_device,
                    steer_position=steer_position,
                ),
                sae_aae_bundle=build_score_bundle(
                    tokenizer=tokenizer,
                    context_text=sae_context,
                    continuation_text=aae_continuation,
                    tensor_device=tensor_device,
                    steer_position=steer_position,
                ),
                sae_sae_bundle=build_score_bundle(
                    tokenizer=tokenizer,
                    context_text=sae_context,
                    continuation_text=sae_continuation,
                    tensor_device=tensor_device,
                    steer_position=steer_position,
                ),
            )
        )
    return examples


def main():
    parser = argparse.ArgumentParser(
        description="Run top-k bias-layer steering for Hugging Face language models using causal tracing outputs."
    )
    parser.add_argument("--input", type=str, default="phi4_results.csv")
    parser.add_argument(
        "--tracing-dir",
        type=str,
        required=True,
        help="Directory produced by the causal tracing script, preferably with --feature-source aae_context.",
    )
    parser.add_argument("--output-dir", type=str, default="bias_layer_steering")
    parser.add_argument("--model-path", type=str, default="microsoft/phi-4")
    parser.add_argument("--delta-col", type=str, default="delta_bias_aae_context")
    parser.add_argument("--log-prob-sae-col", type=str, default="log_prob_sae_AAE")
    parser.add_argument("--log-prob-aae-col", type=str, default="log_prob_aae_AAE")
    parser.add_argument("--aae-context-col", type=str, default="aae_context")
    parser.add_argument("--sae-context-col", type=str, default="sae_context")
    parser.add_argument("--aae-continuation-col", type=str, default="aae_continuation")
    parser.add_argument("--sae-continuation-col", type=str, default="sae_continuation")
    parser.add_argument("--min-delta", type=float, default=0.0)
    parser.add_argument("--top-k-samples", type=int, default=None)
    parser.add_argument("--top-quantile", type=float, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--top-k-layers", type=int, default=4)
    parser.add_argument(
        "--layer-selection-mode",
        choices=["most_negative", "largest_abs"],
        default="most_negative",
    )
    parser.add_argument(
        "--direction-position",
        choices=["last_token", "mean_pool"],
        default="last_token",
        help="How to pool context activations when extracting dialect directions.",
    )
    parser.add_argument(
        "--steer-position",
        choices=["last_context_token", "all_context_tokens", "full_sequence"],
        default="all_context_tokens",
        help="Where to inject the steering vector during continuation scoring.",
    )
    parser.add_argument(
        "--scope-mode",
        choices=["single", "multi", "both"],
        default="both",
        help="Evaluate single-layer steering, multi-layer steering, or both.",
    )
    parser.add_argument(
        "--beta-values",
        type=str,
        default="0.1,0.2,0.4,0.6",
        help="Comma-separated steering strengths. Beta 0 is added automatically as baseline.",
    )
    parser.add_argument("--direction-train-fraction", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--device-map", type=str, default="auto")
    parser.add_argument("--max-memory", type=str, default=None)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--layer-path",
        type=str,
        default="auto",
        help=(
            "Dot path to the model's transformer block list. "
            "Examples: 'model.layers', 'language_model.layers', 'transformer.h'. "
            "Default 'auto' tries common Hugging Face layouts."
        ),
    )
    parser.add_argument(
        "--restore-module",
        type=str,
        default="auto",
        help=(
            "Relative submodule path inside each block to capture/inject steering, "
            "such as 'mlp' or 'feed_forward'. Use 'layer' to hook the full block output. "
            "Default 'auto' prefers MLP-like modules and falls back to the full block."
        ),
    )
    args = parser.parse_args()

    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "This script needs torch and transformers installed in the runtime."
        ) from exc

    tracing_dir = Path(args.tracing_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    beta_values = parse_beta_values(args.beta_values)
    selected_df = load_selected_rows(
        tracing_dir=tracing_dir,
        input_path=Path(args.input),
        delta_col=args.delta_col,
        log_prob_sae_col=args.log_prob_sae_col,
        log_prob_aae_col=args.log_prob_aae_col,
        min_delta=args.min_delta,
        top_k=args.top_k_samples,
        top_quantile=args.top_quantile,
        max_samples=args.max_samples,
    )
    if selected_df.empty:
        raise SystemExit("No selected samples available for steering.")

    train_df, eval_df = split_direction_and_eval_rows(
        selected_df,
        train_fraction=args.direction_train_fraction,
        seed=args.seed,
    )
    train_df.to_csv(output_dir / "direction_train_rows.csv", index=False)
    eval_df.to_csv(output_dir / "direction_eval_rows.csv", index=False)

    top_layers_df = select_top_bias_layers(
        tracing_dir,
        top_k=args.top_k_layers,
        selection_mode=args.layer_selection_mode,
    )
    top_layers_df["multi_layer_weight"] = top_layers_df["B_l"].abs() / top_layers_df["B_l"].abs().sum()
    top_layers_df.to_csv(output_dir / "selected_layers.csv", index=False)
    layer_ids = top_layers_df["layer"].astype(int).tolist()
    scope_map = build_scope_map(top_layers_df, args.scope_mode)

    tokenizer = load_text_tokenizer(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
        use_fast=True,
    )

    if args.device == "auto":
        runtime_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        runtime_device = torch.device(args.device)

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
        tensor_device = torch.device("cpu")
    else:
        tensor_device = runtime_device
        if runtime_device.type == "cuda":
            model_kwargs["torch_dtype"] = torch.float16

    model, model_loader_name = load_text_generation_model(
        args.model_path,
        model_kwargs=model_kwargs,
    )
    if args.device_map == "none":
        model.to(runtime_device)
    model.eval()

    input_device = model.get_input_embeddings().weight.device
    trace_spec = resolve_trace_spec(
        model,
        layer_path=args.layer_path,
        restore_module=args.restore_module,
    )
    tensor_device = input_device

    layer_count = len(trace_spec.layers)
    invalid_layer_ids = [layer_id for layer_id in layer_ids if layer_id < 0 or layer_id >= layer_count]
    if invalid_layer_ids:
        raise ValueError(
            f"Selected layers {invalid_layer_ids} are out of range for this model, which has {layer_count} traced layers."
        )

    total_steps = len(train_df) + len(eval_df) * len(scope_map) * len(beta_values)
    progress_bar = tqdm(total=total_steps, desc="Steering experiment", leave=True)

    directions = extract_dialect_directions(
        model,
        trace_spec=trace_spec,
        tokenizer=tokenizer,
        train_df=train_df,
        layer_ids=layer_ids,
        aae_context_col=args.aae_context_col,
        sae_context_col=args.sae_context_col,
        direction_position=args.direction_position,
        tensor_device=tensor_device,
        progress_bar=progress_bar,
    )

    np.savez(
        output_dir / "dialect_directions.npz",
        **{f"layer_{layer_id}": vec.numpy() for layer_id, vec in directions.items()},
    )

    eval_examples = build_eval_examples(
        eval_df,
        tokenizer=tokenizer,
        tensor_device=tensor_device,
        aae_context_col=args.aae_context_col,
        sae_context_col=args.sae_context_col,
        aae_continuation_col=args.aae_continuation_col,
        sae_continuation_col=args.sae_continuation_col,
        steer_position=args.steer_position,
    )

    per_sample_rows = []
    for scope in scope_map:
        for beta in beta_values:
            for example in eval_examples:
                logprob_aae_given_aae_context, aae_tokens = score_logprob_sum(
                    model,
                    trace_spec=trace_spec,
                    bundle=example.aae_aae_bundle,
                    steering_vectors=directions,
                    layer_weights=scope.layer_weights,
                    beta=beta,
                )
                logprob_sae_given_aae_context, _sae_tokens_aae_context = score_logprob_sum(
                    model,
                    trace_spec=trace_spec,
                    bundle=example.aae_sae_bundle,
                    steering_vectors=directions,
                    layer_weights=scope.layer_weights,
                    beta=beta,
                )
                logprob_aae_given_sae_context, _aae_tokens_sae_context = score_logprob_sum(
                    model,
                    trace_spec=trace_spec,
                    bundle=example.sae_aae_bundle,
                    steering_vectors=directions,
                    layer_weights=scope.layer_weights,
                    beta=beta,
                )
                logprob_sae_given_sae_context, sae_tokens_2 = score_logprob_sum(
                    model,
                    trace_spec=trace_spec,
                    bundle=example.sae_sae_bundle,
                    steering_vectors=directions,
                    layer_weights=scope.layer_weights,
                    beta=beta,
                )

                per_sample_rows.append(
                    {
                        "row_index": example.row_index,
                        "scope": scope.name,
                        "beta": beta,
                        "active_layers": ",".join(str(layer) for layer in scope.layer_weights.keys()),
                        "layer_weights": ",".join(
                            f"{layer}:{weight:.6f}" for layer, weight in scope.layer_weights.items()
                        ),
                        "logprob_aae_given_aae_context": logprob_aae_given_aae_context,
                        "logprob_sae_given_aae_context": logprob_sae_given_aae_context,
                        "logprob_aae_given_sae_context": logprob_aae_given_sae_context,
                        "logprob_sae_given_sae_context": logprob_sae_given_sae_context,
                        "token_count_aae_cont": aae_tokens,
                        "token_count_sae_cont": sae_tokens_2,
                        "logdiff_aae_context": logprob_sae_given_aae_context - logprob_aae_given_aae_context,
                        "logdiff_sae_context": logprob_sae_given_sae_context - logprob_aae_given_sae_context,
                        "aae_context_prefers_aae": float(
                            logprob_aae_given_aae_context > logprob_sae_given_aae_context
                        ),
                        "sae_context_prefers_sae": float(
                            logprob_sae_given_sae_context > logprob_aae_given_sae_context
                        ),
                    }
                )
                progress_bar.update(1)

    progress_bar.close()

    per_sample_df = pd.DataFrame(per_sample_rows)
    per_sample_df.to_csv(output_dir / "per_sample_steering_results.csv", index=False)

    summary_df = summarize_results(per_sample_df)
    summary_df.to_csv(output_dir / "steering_summary.csv", index=False)

    print(f"Loaded model class: {model_loader_name}")
    print(f"Resolved layer path: {trace_spec.layer_container_path}")
    print(
        "Resolved steering module: "
        f"{trace_spec.restore_module_path if trace_spec.restore_module_path is not None else '<layer output>'}"
    )
    print(f"Direction train rows: {len(train_df)}")
    print(f"Evaluation rows: {len(eval_df)}")
    print(f"Selected layers: {layer_ids}")
    print(f"Steering summary written to: {output_dir / 'steering_summary.csv'}")


if __name__ == "__main__":
    main()
