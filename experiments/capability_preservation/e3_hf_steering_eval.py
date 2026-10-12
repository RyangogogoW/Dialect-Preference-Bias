"""HF E3 runner for base vs bias-layer steered capability checks.

This script evaluates MMLU and GSM8K with the same Hugging Face model path used
for the bias-layer steering experiment. For the steered condition it loads:

  bias_layer/<model>_bias_layer_steering/dialect_directions.npz
  bias_layer/<model>_bias_layer_steering/selected_layers.csv

MMLU is scored from next-token A/B/C/D logits at the final "Answer:" prompt
position. This makes last-token or all-token steering affect the choice logits
directly, and it should be used for both base and steered E3 runs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm

from e3_base_mmlu import (
    CHOICES,
    MMLUExample,
    build_gsm8k_prompt,
    build_prompt,
    examples_to_frame,
    frame_to_examples,
    frame_to_gsm8k_examples,
    gsm8k_examples_to_frame,
    load_eval_and_dev_examples,
    load_gsm8k_huggingface,
    load_model_and_tokenizer,
    normalize_gsm8k_prediction,
    random_sample,
    stratified_sample,
    summarize,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
TRACING_HELPER_PATH = REPO_ROOT / "bias_layer" / "find_biased_layer.py"


def load_tracing_helper():
    spec = importlib.util.spec_from_file_location("find_biased_layer", TRACING_HELPER_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load tracing helper from {TRACING_HELPER_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


TRACING = load_tracing_helper()
extract_hidden_tensor = TRACING.extract_hidden_tensor
replace_hidden_tensor = TRACING.replace_hidden_tensor
resolve_trace_spec = TRACING.resolve_trace_spec


@dataclass(frozen=True)
class SteeringBundle:
    vectors: dict[int, torch.Tensor]
    weights: dict[int, float]
    layer_path: str
    restore_module: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True, help="HF model name or local checkpoint path.")
    parser.add_argument("--condition", choices=["base", "steered"], default="steered")
    parser.add_argument("--benchmarks", default="mmlu,gsm8k", help="Comma-separated: mmlu,gsm8k")

    parser.add_argument("--dataset-source", choices=["huggingface", "local"], default="huggingface")
    parser.add_argument("--hf-dataset", default="cais/mmlu")
    parser.add_argument("--hf-config", default="all")
    parser.add_argument("--mmlu-dir", type=Path, default=None)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--dev-split", default="dev")
    parser.add_argument("--subjects", default=None, help="Optional comma-separated MMLU subject filter.")
    parser.add_argument("--max-questions", type=int, default=500)
    parser.add_argument("--n-shot", type=int, default=5)
    parser.add_argument("--sample-file", type=Path, default=None, help="Shared MMLU sample CSV.")

    parser.add_argument("--gsm8k-dataset", default="openai/gsm8k")
    parser.add_argument("--gsm8k-config", default="main")
    parser.add_argument("--gsm8k-eval-split", default="test")
    parser.add_argument("--gsm8k-train-split", default="train")
    parser.add_argument("--gsm8k-max-questions", type=int, default=200)
    parser.add_argument("--gsm8k-n-shot", type=int, default=8)
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=256)
    parser.add_argument("--gsm8k-sample-file", type=Path, default=None, help="Shared GSM8K sample CSV.")

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/capability_preservation/hf_steering"),
    )
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--device", default="auto", help="'auto', 'cuda', 'cpu', or a torch device string.")
    parser.add_argument(
        "--device-map",
        default=None,
        help=(
            "HF device_map for multi-GPU sharding, e.g. auto, balanced, sequential, or none. "
            "Default uses auto when --device auto, otherwise a single-device map."
        ),
    )
    parser.add_argument(
        "--max-memory",
        default=None,
        help="Comma-separated HF max_memory, e.g. '0:78GiB,1:78GiB,2:78GiB,3:78GiB,cpu:200GiB'.",
    )
    parser.add_argument("--offload-folder", type=Path, default=None)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--disable-tqdm", action="store_true")

    parser.add_argument("--steering-dir", type=Path, default=None, help="Directory containing dialect_directions.npz.")
    parser.add_argument("--beta", type=float, default=1.0, help="Steering strength from bias_layer sweep.")
    parser.add_argument("--steering-scope", choices=["multi", "single", "custom"], default="multi")
    parser.add_argument(
        "--steering-layers",
        default=None,
        help="Comma-separated layer ids for single/custom scope. Default single uses top selected layer.",
    )
    parser.add_argument(
        "--steer-position",
        choices=["all_tokens", "last_token"],
        default="all_tokens",
        help="Where to add the steering vector in each forward pass.",
    )
    parser.add_argument("--layer-path", default="auto")
    parser.add_argument("--restore-module", default="auto")
    return parser.parse_args()


def parse_int_list(value: str | None) -> list[int] | None:
    if value is None:
        return None
    parsed = [int(part.strip()) for part in value.split(",") if part.strip()]
    return parsed or None


def load_vectors(path: Path) -> dict[int, torch.Tensor]:
    data = np.load(path)
    vectors: dict[int, torch.Tensor] = {}
    for key in data.files:
        if not key.startswith("layer_"):
            continue
        layer_id = int(key.split("_", 1)[1])
        vectors[layer_id] = torch.tensor(data[key], dtype=torch.float32)
    if not vectors:
        raise ValueError(f"No layer_* vectors found in {path}")
    return vectors


def load_layer_weights(
    selected_layers_path: Path,
    scope: str,
    requested_layers: list[int] | None,
) -> dict[int, float]:
    selected = pd.read_csv(selected_layers_path)
    if "layer" not in selected.columns:
        raise ValueError(f"{selected_layers_path} has no layer column.")
    selected["layer"] = selected["layer"].astype(int)

    if scope == "multi":
        if requested_layers is not None:
            selected = selected[selected["layer"].isin(requested_layers)].copy()
        if selected.empty:
            raise ValueError("No selected layers remain for multi-layer steering.")
        if "multi_layer_weight" in selected.columns:
            weights = {
                int(row["layer"]): float(row["multi_layer_weight"])
                for _, row in selected.iterrows()
            }
            total = sum(weights.values())
            return {layer: weight / total for layer, weight in weights.items()}
        if "B_l" not in selected.columns:
            raise ValueError("Need multi_layer_weight or B_l for multi-layer steering.")
        abs_b = selected["B_l"].abs()
        total = float(abs_b.sum())
        if total <= 0:
            raise ValueError("Selected layers have non-positive total |B_l|.")
        return {
            int(row["layer"]): float(abs(float(row["B_l"])) / total)
            for _, row in selected.iterrows()
        }

    if scope == "single":
        layer = requested_layers[0] if requested_layers else int(selected.sort_values("rank").iloc[0]["layer"])
        return {layer: 1.0}

    if requested_layers is None:
        raise ValueError("--steering-layers is required when --steering-scope custom.")
    weight = 1.0 / len(requested_layers)
    return {layer: weight for layer in requested_layers}


def build_steering_bundle(args: argparse.Namespace, model) -> SteeringBundle:
    if args.steering_dir is None:
        raise ValueError("--steering-dir is required for --condition steered.")

    directions_path = args.steering_dir / "dialect_directions.npz"
    selected_layers_path = args.steering_dir / "selected_layers.csv"
    if not directions_path.exists():
        raise FileNotFoundError(f"Missing steering directions: {directions_path}")
    if not selected_layers_path.exists():
        raise FileNotFoundError(f"Missing selected layers: {selected_layers_path}")

    vectors = load_vectors(directions_path)
    requested_layers = parse_int_list(args.steering_layers)
    weights = load_layer_weights(selected_layers_path, args.steering_scope, requested_layers)

    missing_vectors = sorted(layer for layer in weights if layer not in vectors)
    if missing_vectors:
        raise ValueError(f"Steering vectors missing for layers: {missing_vectors}")

    trace_spec = resolve_trace_spec(
        model,
        layer_path=args.layer_path,
        restore_module=args.restore_module,
    )
    layer_count = len(trace_spec.layers)
    invalid_layers = sorted(layer for layer in weights if layer < 0 or layer >= layer_count)
    if invalid_layers:
        raise ValueError(
            f"Steering layers {invalid_layers} are invalid for this model "
            f"with {layer_count} traced layers."
        )

    return SteeringBundle(
        vectors={layer: vectors[layer] for layer in weights},
        weights=weights,
        layer_path=trace_spec.layer_container_path,
        restore_module=trace_spec.restore_module_path,
    )


def register_steering_hooks(
    model,
    args: argparse.Namespace,
    bundle: SteeringBundle,
) -> list:
    trace_spec = resolve_trace_spec(
        model,
        layer_path=args.layer_path,
        restore_module=args.restore_module,
    )
    hooks = []
    if args.beta == 0.0:
        return hooks

    for layer_id, layer_weight in bundle.weights.items():
        direction = bundle.vectors[layer_id]

        def hook(_module, _inputs, output, direction=direction, layer_weight=layer_weight):
            hidden = extract_hidden_tensor(output)
            steered = hidden.clone()
            delta = (args.beta * layer_weight * direction).to(device=hidden.device, dtype=hidden.dtype)
            if args.steer_position == "last_token":
                steered[:, -1:, :] = steered[:, -1:, :] + delta.view(1, 1, -1)
            else:
                steered = steered + delta.view(1, 1, -1)
            return replace_hidden_tensor(output, steered)

        hooks.append(trace_spec.hook_modules[layer_id].register_forward_hook(hook))

    return hooks


def trim_prompt_for_next_token(tokenizer, prompt: str, max_length: int) -> str:
    input_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    if len(input_ids) <= max_length:
        return prompt
    trimmed_ids = input_ids[-max_length:]
    return tokenizer.decode(trimmed_ids, skip_special_tokens=False)


def choice_token_id(tokenizer, choice: str) -> int:
    ids = tokenizer(choice, add_special_tokens=False)["input_ids"]
    if not ids:
        ids = tokenizer(f" {choice}", add_special_tokens=False)["input_ids"]
    if not ids:
        raise ValueError(f"Tokenizer produced no ids for choice {choice!r}")
    return int(ids[-1])


@torch.no_grad()
def predict_mmlu_next_token(model, tokenizer, prompt: str, max_length: int) -> tuple[str, dict[str, float]]:
    if not prompt.endswith((" ", "\n", "\t")):
        prompt = prompt + " "
    prompt = trim_prompt_for_next_token(tokenizer, prompt, max_length)
    enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    input_device = model.get_input_embeddings().weight.device
    input_ids = enc["input_ids"].to(input_device)
    attention_mask = enc["attention_mask"].to(input_device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    logits = outputs.logits[:, -1, :].float()
    log_probs = torch.log_softmax(logits, dim=-1)
    choice_token_ids = {choice: choice_token_id(tokenizer, choice) for choice in CHOICES}
    if len(set(choice_token_ids.values())) != len(choice_token_ids):
        raise ValueError(
            "MMLU choice token ids are not unique. This usually means the tokenizer "
            "is returning a shared prefix/special token for A/B/C/D."
        )
    scores = {
        choice: float(log_probs[0, token_id].item())
        for choice, token_id in choice_token_ids.items()
    }
    return max(scores, key=scores.get), scores


@torch.no_grad()
def generate_text(model, tokenizer, prompt: str, max_length: int, max_new_tokens: int) -> str:
    enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    input_ids = enc["input_ids"]
    if input_ids.shape[1] > max_length:
        input_ids = input_ids[:, -max_length:]
        attention_mask = torch.ones_like(input_ids)
    else:
        attention_mask = enc["attention_mask"]

    input_device = model.get_input_embeddings().weight.device
    input_ids = input_ids.to(input_device)
    attention_mask = attention_mask.to(input_device)
    generation_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": False,
        "use_cache": False,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "stop_strings": ["\n\nQuestion:", "\nQuestion:"],
        "tokenizer": tokenizer,
    }
    try:
        outputs = model.generate(**generation_kwargs)
    except ValueError as exc:
        if "stop_strings" not in str(exc) and "tokenizer" not in str(exc):
            raise
        generation_kwargs.pop("stop_strings", None)
        generation_kwargs.pop("tokenizer", None)
        outputs = model.generate(**generation_kwargs)
    generated = outputs[0, input_ids.shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def get_mmlu_subjects(args: argparse.Namespace) -> set[str] | None:
    if not args.subjects:
        return None
    return {subject.strip() for subject in args.subjects.split(",") if subject.strip()}


def get_mmlu_sample(args: argparse.Namespace, output_dir: Path) -> tuple[list[MMLUExample], dict[str, list[MMLUExample]], Path]:
    eval_examples, dev_examples = load_eval_and_dev_examples(args, get_mmlu_subjects(args))
    dev_by_subject: dict[str, list[MMLUExample]] = {}
    for ex in dev_examples:
        dev_by_subject.setdefault(ex.subject, []).append(ex)

    sample_file = args.sample_file or (output_dir / f"mmlu_sample_{args.max_questions}_seed{args.seed}.csv")
    if sample_file.exists():
        sampled = frame_to_examples(pd.read_csv(sample_file))
        print(f"Loaded existing MMLU sample: {sample_file} ({len(sampled)} examples)")
    else:
        sampled = stratified_sample(eval_examples, args.max_questions, args.seed)
        sample_file.parent.mkdir(parents=True, exist_ok=True)
        examples_to_frame(sampled).to_csv(sample_file, index=False)
        print(f"Wrote fixed MMLU sample: {sample_file} ({len(sampled)} examples)")
    return sampled, dev_by_subject, sample_file


def run_mmlu(args: argparse.Namespace, model, tokenizer, output_dir: Path) -> dict:
    sampled, dev_by_subject, sample_file = get_mmlu_sample(args, output_dir)
    records = []
    iterator = tqdm(sampled, desc=f"MMLU {args.condition}", unit="ex", disable=args.disable_tqdm)
    for ex in iterator:
        prompt = build_prompt(ex, dev_by_subject, args.n_shot)
        pred, scores = predict_mmlu_next_token(model, tokenizer, prompt, args.max_length)
        correct = pred == ex.answer
        records.append(
            {
                "benchmark": "mmlu",
                "condition": args.condition,
                "model_name": args.model_name,
                "beta": args.beta if args.condition == "steered" else 0.0,
                "steering_dir": str(args.steering_dir) if args.condition == "steered" else "",
                "example_id": ex.example_id,
                "subject": ex.subject,
                "gold": ex.answer,
                "prediction": pred,
                "correct": correct,
                "score_A": scores["A"],
                "score_B": scores["B"],
                "score_C": scores["C"],
                "score_D": scores["D"],
                "question": ex.question,
            }
        )
        if len(records) % 10 == 0:
            iterator.set_postfix(acc=f"{pd.DataFrame(records)['correct'].mean():.3f}")

    results = pd.DataFrame(records)
    overall, by_subject = summarize(results)
    results.to_csv(output_dir / f"mmlu_{args.condition}_predictions.csv", index=False)
    overall.to_csv(output_dir / f"mmlu_{args.condition}_summary.csv", index=False)
    by_subject.to_csv(output_dir / f"mmlu_{args.condition}_by_subject.csv", index=False)
    return {
        "benchmark": "mmlu",
        "condition": args.condition,
        "sample_file": str(sample_file),
        "n": int(overall.loc[0, "n"]),
        "accuracy": float(overall.loc[0, "accuracy"]),
    }


def get_gsm8k_sample(args: argparse.Namespace, output_dir: Path):
    train_examples = load_gsm8k_huggingface(args.gsm8k_dataset, args.gsm8k_config, args.gsm8k_train_split)
    eval_examples = load_gsm8k_huggingface(args.gsm8k_dataset, args.gsm8k_config, args.gsm8k_eval_split)

    rng = random.Random(args.seed)
    shots = list(train_examples)
    rng.shuffle(shots)
    shots = shots[: args.gsm8k_n_shot]

    sample_file = args.gsm8k_sample_file or (
        output_dir / f"gsm8k_sample_{args.gsm8k_max_questions}_seed{args.seed}.csv"
    )
    if sample_file.exists():
        sampled = frame_to_gsm8k_examples(pd.read_csv(sample_file))
        print(f"Loaded existing GSM8K sample: {sample_file} ({len(sampled)} examples)")
    else:
        sampled = random_sample(eval_examples, args.gsm8k_max_questions, args.seed)
        sample_file.parent.mkdir(parents=True, exist_ok=True)
        gsm8k_examples_to_frame(sampled).to_csv(sample_file, index=False)
        print(f"Wrote fixed GSM8K sample: {sample_file} ({len(sampled)} examples)")
    return sampled, shots, sample_file


def run_gsm8k(args: argparse.Namespace, model, tokenizer, output_dir: Path) -> dict:
    sampled, shots, sample_file = get_gsm8k_sample(args, output_dir)
    records = []
    iterator = tqdm(sampled, desc=f"GSM8K {args.condition}", unit="ex", disable=args.disable_tqdm)
    for ex in iterator:
        prompt = build_gsm8k_prompt(ex, shots)
        generation = generate_text(model, tokenizer, prompt, args.max_length, args.gsm8k_max_new_tokens)
        pred = normalize_gsm8k_prediction(generation)
        correct = pred == ex.final_answer
        records.append(
            {
                "benchmark": "gsm8k",
                "condition": args.condition,
                "model_name": args.model_name,
                "beta": args.beta if args.condition == "steered" else 0.0,
                "steering_dir": str(args.steering_dir) if args.condition == "steered" else "",
                "example_id": ex.example_id,
                "gold": ex.final_answer,
                "prediction": pred,
                "correct": correct,
                "parse_failed": pred == "",
                "question": ex.question,
                "gold_answer_text": ex.answer_text,
                "generation": generation,
            }
        )
        if len(records) % 10 == 0:
            iterator.set_postfix(acc=f"{pd.DataFrame(records)['correct'].mean():.3f}")

    results = pd.DataFrame(records)
    overall = pd.DataFrame(
        [
            {
                "n": len(results),
                "accuracy": results["correct"].mean(),
                "parse_failure_rate": results["parse_failed"].mean(),
            }
        ]
    )
    results.to_csv(output_dir / f"gsm8k_{args.condition}_predictions.csv", index=False)
    overall.to_csv(output_dir / f"gsm8k_{args.condition}_summary.csv", index=False)
    return {
        "benchmark": "gsm8k",
        "condition": args.condition,
        "sample_file": str(sample_file),
        "n": int(overall.loc[0, "n"]),
        "accuracy": float(overall.loc[0, "accuracy"]),
        "parse_failure_rate": float(overall.loc[0, "parse_failure_rate"]),
    }


def remove_hooks(hooks: Iterable) -> None:
    for hook in hooks:
        hook.remove()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(args)

    steering_bundle = None
    hooks = []
    if args.condition == "steered":
        steering_bundle = build_steering_bundle(args, model)
        hooks = register_steering_hooks(model, args, steering_bundle)
        print(
            "Registered steering hooks: "
            f"layers={sorted(steering_bundle.weights)}, "
            f"beta={args.beta}, position={args.steer_position}, "
            f"layer_path={steering_bundle.layer_path}, "
            f"restore_module={steering_bundle.restore_module}"
        )

    summaries = []
    benchmarks = {item.strip().lower() for item in args.benchmarks.split(",") if item.strip()}
    unknown = benchmarks - {"mmlu", "gsm8k"}
    if unknown:
        raise ValueError(f"Unknown benchmarks: {sorted(unknown)}")

    try:
        if "mmlu" in benchmarks:
            summaries.append(run_mmlu(args, model, tokenizer, args.output_dir))
        if "gsm8k" in benchmarks:
            summaries.append(run_gsm8k(args, model, tokenizer, args.output_dir))
    finally:
        remove_hooks(hooks)

    summary_df = pd.DataFrame(summaries)
    summary_path = args.output_dir / f"{args.condition}_benchmark_summary.csv"
    meta_path = args.output_dir / f"{args.condition}_run_meta.json"
    summary_df.to_csv(summary_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "model_name": args.model_name,
                "condition": args.condition,
                "benchmarks": sorted(benchmarks),
                "seed": args.seed,
                "dataset_source": args.dataset_source,
                "hf_dataset": args.hf_dataset,
                "hf_config": args.hf_config,
                "mmlu_dir": str(args.mmlu_dir) if args.mmlu_dir is not None else None,
                "max_questions": args.max_questions,
                "n_shot": args.n_shot,
                "gsm8k_max_questions": args.gsm8k_max_questions,
                "gsm8k_n_shot": args.gsm8k_n_shot,
                "steering_dir": str(args.steering_dir) if args.steering_dir is not None else None,
                "beta": args.beta if args.condition == "steered" else 0.0,
                "steering_scope": args.steering_scope,
                "steering_layers": args.steering_layers,
                "steer_position": args.steer_position,
                "layer_path": steering_bundle.layer_path if steering_bundle else None,
                "restore_module": steering_bundle.restore_module if steering_bundle else None,
                "summary_path": str(summary_path),
            },
            indent=2,
        )
    )
    print(summary_df.to_string(index=False))
    print(f"Wrote summary: {summary_path}")
    print(f"Wrote metadata: {meta_path}")


if __name__ == "__main__":
    main()
