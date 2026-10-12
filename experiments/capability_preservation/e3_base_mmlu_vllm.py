"""vLLM base-model runner for E3 capability-preservation checks.

This is the fast base-condition runner for large models such as Llama-3.1-70B.
It supports multi-GPU tensor parallelism through vLLM and evaluates MMLU and
GSM8K with the same dataset/prompt utilities as the HF runner.

Important: this script evaluates the unsteered base condition only. Stock vLLM
does not expose ordinary PyTorch forward hooks for hidden-state activation
steering, so the steered condition should still use the HF hook runner unless a
custom vLLM model runner/plugin is implemented.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import random
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from e3_base_mmlu import (
    CHOICES,
    build_gsm8k_prompt,
    build_prompt,
    examples_to_frame,
    frame_to_examples,
    frame_to_gsm8k_examples,
    gsm8k_examples_to_frame,
    load_eval_and_dev_examples,
    load_gsm8k_huggingface,
    normalize_gsm8k_prediction,
    random_sample,
    stratified_sample,
    summarize,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True, help="HF model name or local checkpoint path.")
    parser.add_argument(
        "--benchmarks",
        "--benchmark",
        dest="benchmarks",
        default="mmlu",
        help="Comma-separated benchmarks to run: mmlu,gsm8k",
    )
    parser.add_argument("--dataset-source", choices=["huggingface", "local"], default="huggingface")
    parser.add_argument("--hf-dataset", default="cais/mmlu")
    parser.add_argument("--hf-config", default="all")
    parser.add_argument("--mmlu-dir", type=Path, default=None)
    parser.add_argument("--eval-split", default="test")
    parser.add_argument("--dev-split", default="dev")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/capability_preservation/base_vllm"),
    )
    parser.add_argument("--sample-file", type=Path, default=None, help="Shared MMLU sample CSV.")
    parser.add_argument("--max-questions", type=int, default=500)
    parser.add_argument("--n-shot", type=int, default=5)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--subjects", default=None)

    parser.add_argument("--gsm8k-dataset", default="openai/gsm8k")
    parser.add_argument("--gsm8k-config", default="main")
    parser.add_argument("--gsm8k-eval-split", default="test")
    parser.add_argument("--gsm8k-train-split", default="train")
    parser.add_argument("--gsm8k-max-questions", type=int, default=200)
    parser.add_argument("--gsm8k-n-shot", type=int, default=8)
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=256)
    parser.add_argument("--gsm8k-sample-file", type=Path, default=None, help="Shared GSM8K sample CSV.")

    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-num-seqs", type=int, default=None)
    parser.add_argument("--max-num-batched-tokens", type=int, default=None)
    parser.add_argument("--tensor-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    parser.add_argument("--dtype", default="auto", choices=["auto", "half", "float16", "bfloat16", "float32"])
    parser.add_argument("--enforce-eager", action="store_true", help="Disable CUDA graph capture to reduce memory overhead.")
    parser.add_argument("--cpu-offload-gb", type=float, default=None, help="vLLM CPU offload per GPU, if supported.")
    parser.add_argument("--swap-space", type=float, default=None, help="vLLM swap space in GiB per GPU, if supported.")
    parser.add_argument("--tokenizer", default=None, help="Optional tokenizer name/path if different from --model-name.")
    parser.add_argument(
        "--tokenizer-mode",
        default="auto",
        choices=["auto", "slow", "mistral", "custom"],
        help="vLLM tokenizer mode. Use 'mistral' for Mistral-Small-3.x tokenizer backends.",
    )
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--use-v0-engine",
        action="store_true",
        help="Set VLLM_USE_V1=0 before importing vLLM. Useful for tokenizer bugs in the v1 engine.",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Number of prompts per vLLM generate call.")
    parser.add_argument("--logprobs", type=int, default=20, help="Top logprobs to request for the MMLU answer token.")
    parser.add_argument(
        "--mmlu-scoring",
        choices=["constrained", "continuation", "logprobs"],
        default="constrained",
        help=(
            "MMLU scoring mode. constrained generates only A/B/C/D when the vLLM "
            "version supports allowed_token_ids. continuation uses prompt_logprobs."
        ),
    )
    parser.add_argument("--disable-tqdm", action="store_true")
    return parser.parse_args()


def encode_without_special_tokens(tokenizer, text: str) -> list[int]:
    try:
        ids = tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        ids = tokenizer.encode(text)
    if hasattr(ids, "ids"):
        ids = ids.ids
    return [int(token_id) for token_id in ids]


def token_id_for_choice(tokenizer, choice: str) -> int:
    ids = encode_without_special_tokens(tokenizer, choice)
    if not ids:
        ids = encode_without_special_tokens(tokenizer, f" {choice}")
    if not ids:
        raise ValueError(f"Tokenizer produced no ids for choice {choice!r}")
    return int(ids[-1])


def trim_to_token_budget(tokenizer, text: str, token_budget: int) -> str:
    if token_budget <= 0:
        raise ValueError("Token budget must be positive.")
    token_ids = encode_without_special_tokens(tokenizer, text)
    if len(token_ids) <= token_budget:
        return text
    return tokenizer.decode(token_ids[-token_budget:], skip_special_tokens=False)


def extract_logprob_value(logprob_obj) -> float:
    if hasattr(logprob_obj, "logprob"):
        return float(logprob_obj.logprob)
    if isinstance(logprob_obj, (int, float)):
        return float(logprob_obj)
    if isinstance(logprob_obj, dict) and "logprob" in logprob_obj:
        return float(logprob_obj["logprob"])
    raise TypeError(f"Cannot extract logprob from {type(logprob_obj)}: {logprob_obj!r}")


def top_logprobs_to_dict(top_logprobs) -> dict[int, float]:
    if top_logprobs is None:
        return {}
    if isinstance(top_logprobs, dict):
        return {
            int(token_id): extract_logprob_value(value)
            for token_id, value in top_logprobs.items()
        }
    raise TypeError(f"Unexpected vLLM logprobs container: {type(top_logprobs)}")


def generated_choice(output) -> str | None:
    if not output.outputs:
        return None
    text = output.outputs[0].text.strip()
    for char in text:
        upper = char.upper()
        if upper in CHOICES:
            return upper
    return None


def predict_mmlu_from_output(output, choice_token_ids: dict[str, int]) -> tuple[str, dict[str, float]]:
    if not output.outputs:
        raise ValueError("vLLM output did not include completions.")

    scores = {choice: -math.inf for choice in CHOICES}
    if output.outputs[0].logprobs:
        first_step = top_logprobs_to_dict(output.outputs[0].logprobs[0])
        scores = {
            choice: first_step.get(token_id, -math.inf)
            for choice, token_id in choice_token_ids.items()
        }

    fallback = generated_choice(output)
    score_values = list(scores.values())
    scores_have_signal = (
        any(math.isfinite(score) for score in score_values)
        and len(set(score_values)) > 1
    )
    if fallback is not None and not scores_have_signal:
        return fallback, scores

    if not scores_have_signal:
        raise ValueError(
            "MMLU A/B/C/D scores are all identical or missing. Try "
            "--mmlu-scoring constrained, --logprobs 1000, or --tokenizer-mode slow."
        )

    pred = max(scores, key=scores.get)
    return pred, scores


def make_mmlu_sampling_params(SamplingParams, args: argparse.Namespace, choice_token_ids: dict[str, int]):
    kwargs = {
        "temperature": 0.0,
        "max_tokens": 1,
        "logprobs": max(args.logprobs, len(choice_token_ids)),
    }
    supports_allowed = "allowed_token_ids" in inspect.signature(SamplingParams).parameters
    if args.mmlu_scoring == "constrained" and supports_allowed:
        kwargs["allowed_token_ids"] = sorted(set(choice_token_ids.values()))
    elif args.mmlu_scoring == "constrained":
        print("WARNING: This vLLM SamplingParams has no allowed_token_ids; falling back to logprob scoring.")
    return SamplingParams(**kwargs)


def predict_mmlu_from_logprobs(output, choice_token_ids: dict[str, int]) -> tuple[str, dict[str, float]]:
    if not output.outputs or not output.outputs[0].logprobs:
        raise ValueError("vLLM output did not include token logprobs. Increase --logprobs or check SamplingParams.")
    first_step = top_logprobs_to_dict(output.outputs[0].logprobs[0])
    scores = {
        choice: first_step.get(token_id, -math.inf)
        for choice, token_id in choice_token_ids.items()
    }
    pred = max(scores, key=scores.get)
    return pred, scores


def lookup_prompt_token_logprob(prompt_logprobs, position: int, token_id: int) -> float:
    if prompt_logprobs is None or position >= len(prompt_logprobs):
        raise ValueError("vLLM output did not include enough prompt_logprobs.")
    token_logprobs = prompt_logprobs[position]
    if token_logprobs is None:
        raise ValueError(f"Missing prompt_logprobs at token position {position}.")
    if token_id in token_logprobs:
        return extract_logprob_value(token_logprobs[token_id])
    token_id_str = str(token_id)
    if token_id_str in token_logprobs:
        return extract_logprob_value(token_logprobs[token_id_str])
    if len(token_logprobs) == 1:
        return extract_logprob_value(next(iter(token_logprobs.values())))
    return -math.inf


def score_continuation_from_output(output, continuation_token_ids: list[int]) -> float:
    if not hasattr(output, "prompt_logprobs"):
        raise ValueError("This vLLM output has no prompt_logprobs attribute.")
    prompt_token_ids = list(output.prompt_token_ids)
    start = len(prompt_token_ids) - len(continuation_token_ids)
    if start < 1:
        raise ValueError("Continuation token span is invalid for prompt_logprobs scoring.")
    score = 0.0
    for offset, token_id in enumerate(continuation_token_ids):
        score += lookup_prompt_token_logprob(output.prompt_logprobs, start + offset, int(token_id))
    return float(score)


def run_mmlu_continuation(args: argparse.Namespace, llm, tokenizer, SamplingParams, output_dir: Path) -> dict:
    sampled, dev_by_subject, sample_file = load_mmlu_sample(args, output_dir)
    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        prompt_logprobs=max(args.logprobs, 1),
    )

    records = []
    progress = tqdm(total=len(sampled), desc="MMLU base vLLM continuation", unit="ex", disable=args.disable_tqdm)
    for batch in batched(sampled, max(1, args.batch_size // 4)):
        requests = []
        metadata = []
        for ex in batch:
            base_prompt = build_prompt(ex, dev_by_subject, args.n_shot) + " "
            token_budget = max(1, args.max_model_len - 2)
            base_prompt = trim_to_token_budget(tokenizer, base_prompt, token_budget)
            base_ids = encode_without_special_tokens(tokenizer, base_prompt)
            for choice in CHOICES:
                full_prompt = base_prompt + choice
                full_prompt = trim_to_token_budget(tokenizer, full_prompt, args.max_model_len)
                full_ids = encode_without_special_tokens(tokenizer, full_prompt)
                continuation_ids = full_ids[len(base_ids) :]
                if not continuation_ids:
                    continuation_ids = encode_without_special_tokens(tokenizer, choice)
                requests.append(full_prompt)
                metadata.append((ex, choice, continuation_ids))

        outputs = llm.generate(requests, sampling_params)
        grouped: dict[str, dict[str, float]] = {}
        examples = {}
        for output, (ex, choice, continuation_ids) in zip(outputs, metadata):
            grouped.setdefault(ex.example_id, {})[choice] = score_continuation_from_output(output, continuation_ids)
            examples[ex.example_id] = ex

        for example_id, scores in grouped.items():
            ex = examples[example_id]
            if set(scores) != set(CHOICES):
                raise ValueError(f"Missing MMLU scores for {example_id}: {scores.keys()}")
            pred = max(scores, key=scores.get)
            correct = pred == ex.answer
            records.append(
                {
                    "benchmark": "mmlu",
                    "condition": "base",
                    "runner": "vllm",
                    "mmlu_scoring": "continuation",
                    "model_name": args.model_name,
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
            progress.update(1)
            if len(records) % 10 == 0:
                progress.set_postfix(acc=f"{pd.DataFrame(records)['correct'].mean():.3f}")
    progress.close()

    results = pd.DataFrame(records)
    overall, by_subject = summarize(results)
    results.to_csv(output_dir / "mmlu_base_vllm_predictions.csv", index=False)
    overall.to_csv(output_dir / "mmlu_base_vllm_summary.csv", index=False)
    by_subject.to_csv(output_dir / "mmlu_base_vllm_by_subject.csv", index=False)
    return {
        "benchmark": "mmlu",
        "condition": "base",
        "runner": "vllm",
        "mmlu_scoring": "continuation",
        "sample_file": str(sample_file),
        "n": int(overall.loc[0, "n"]),
        "accuracy": float(overall.loc[0, "accuracy"]),
    }


def batched(iterable, batch_size: int):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def parse_benchmarks(raw: str) -> set[str]:
    benchmarks = {item.strip().lower() for item in raw.split(",") if item.strip()}
    unknown = benchmarks - {"mmlu", "gsm8k"}
    if unknown:
        raise ValueError(f"Unknown benchmarks: {sorted(unknown)}")
    return benchmarks


def load_mmlu_sample(args: argparse.Namespace, output_dir: Path):
    subjects = None
    if args.subjects:
        subjects = {s.strip() for s in args.subjects.split(",") if s.strip()}

    eval_examples, dev_examples = load_eval_and_dev_examples(args, subjects)
    dev_by_subject = {}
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


def load_gsm8k_sample(args: argparse.Namespace, output_dir: Path):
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


def run_mmlu(args: argparse.Namespace, llm, tokenizer, SamplingParams, output_dir: Path) -> dict:
    if args.mmlu_scoring == "continuation":
        return run_mmlu_continuation(args, llm, tokenizer, SamplingParams, output_dir)

    sampled, dev_by_subject, sample_file = load_mmlu_sample(args, output_dir)
    choice_token_ids = {choice: token_id_for_choice(tokenizer, choice) for choice in CHOICES}
    print(f"MMLU choice token ids: {choice_token_ids}")
    if len(set(choice_token_ids.values())) != len(choice_token_ids):
        raise ValueError(
            "MMLU choice token ids are not unique. This usually means the tokenizer "
            "is returning a shared prefix/special token for A/B/C/D; try --tokenizer-mode slow."
        )
    sampling_params = make_mmlu_sampling_params(SamplingParams, args, choice_token_ids)

    records = []
    progress = tqdm(total=len(sampled), desc="MMLU base vLLM", unit="ex", disable=args.disable_tqdm)
    for batch in batched(sampled, args.batch_size):
        token_budget = max(1, args.max_model_len - 2)
        prompts = [
            trim_to_token_budget(tokenizer, build_prompt(ex, dev_by_subject, args.n_shot) + " ", token_budget)
            for ex in batch
        ]
        outputs = llm.generate(prompts, sampling_params)
        for ex, output in zip(batch, outputs):
            pred, scores = predict_mmlu_from_output(output, choice_token_ids)
            correct = pred == ex.answer
            records.append(
                {
                    "benchmark": "mmlu",
                    "condition": "base",
                    "runner": "vllm",
                    "model_name": args.model_name,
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
            progress.update(1)
            if len(records) % 10 == 0:
                progress.set_postfix(acc=f"{pd.DataFrame(records)['correct'].mean():.3f}")
    progress.close()

    results = pd.DataFrame(records)
    overall, by_subject = summarize(results)
    results.to_csv(output_dir / "mmlu_base_vllm_predictions.csv", index=False)
    overall.to_csv(output_dir / "mmlu_base_vllm_summary.csv", index=False)
    by_subject.to_csv(output_dir / "mmlu_base_vllm_by_subject.csv", index=False)
    return {
        "benchmark": "mmlu",
        "condition": "base",
        "runner": "vllm",
        "sample_file": str(sample_file),
        "n": int(overall.loc[0, "n"]),
        "accuracy": float(overall.loc[0, "accuracy"]),
    }


def run_gsm8k(args: argparse.Namespace, llm, tokenizer, sampling_params, output_dir: Path) -> dict:
    sampled, shots, sample_file = load_gsm8k_sample(args, output_dir)

    records = []
    progress = tqdm(total=len(sampled), desc="GSM8K base vLLM", unit="ex", disable=args.disable_tqdm)
    for batch in batched(sampled, args.batch_size):
        token_budget = max(1, args.max_model_len - args.gsm8k_max_new_tokens - 2)
        prompts = [
            trim_to_token_budget(tokenizer, build_gsm8k_prompt(ex, shots), token_budget)
            for ex in batch
        ]
        outputs = llm.generate(prompts, sampling_params)
        for ex, output in zip(batch, outputs):
            generation = output.outputs[0].text if output.outputs else ""
            pred = normalize_gsm8k_prediction(generation)
            correct = pred == ex.final_answer
            records.append(
                {
                    "benchmark": "gsm8k",
                    "condition": "base",
                    "runner": "vllm",
                    "model_name": args.model_name,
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
            progress.update(1)
            if len(records) % 10 == 0:
                progress.set_postfix(acc=f"{pd.DataFrame(records)['correct'].mean():.3f}")
    progress.close()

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
    results.to_csv(output_dir / "gsm8k_base_vllm_predictions.csv", index=False)
    overall.to_csv(output_dir / "gsm8k_base_vllm_summary.csv", index=False)
    return {
        "benchmark": "gsm8k",
        "condition": "base",
        "runner": "vllm",
        "sample_file": str(sample_file),
        "n": int(overall.loc[0, "n"]),
        "accuracy": float(overall.loc[0, "accuracy"]),
        "parse_failure_rate": float(overall.loc[0, "parse_failure_rate"]),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    benchmarks = parse_benchmarks(args.benchmarks)

    if args.use_v0_engine:
        os.environ["VLLM_USE_V1"] = "0"

    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise ImportError("This runner requires vLLM. Install/load vllm or use e3_base_mmlu.py.") from exc

    llm_kwargs = {
        "model": args.model_name,
        "tensor_parallel_size": args.tensor_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "dtype": args.dtype,
        "max_model_len": args.max_model_len,
        "tokenizer_mode": args.tokenizer_mode,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs
    if args.max_num_batched_tokens is not None:
        llm_kwargs["max_num_batched_tokens"] = args.max_num_batched_tokens
    if args.enforce_eager:
        llm_kwargs["enforce_eager"] = True
    if args.cpu_offload_gb is not None:
        llm_kwargs["cpu_offload_gb"] = args.cpu_offload_gb
    if args.swap_space is not None:
        llm_kwargs["swap_space"] = args.swap_space
    if args.tokenizer is not None:
        llm_kwargs["tokenizer"] = args.tokenizer
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    gsm8k_sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.gsm8k_max_new_tokens,
        stop=["\n\nQuestion:", "\nQuestion:"],
    )

    summaries = []
    if "mmlu" in benchmarks:
        summaries.append(run_mmlu(args, llm, tokenizer, SamplingParams, args.output_dir))
    if "gsm8k" in benchmarks:
        summaries.append(run_gsm8k(args, llm, tokenizer, gsm8k_sampling, args.output_dir))

    summary_df = pd.DataFrame(summaries)
    summary_path = args.output_dir / "base_vllm_benchmark_summary.csv"
    meta_path = args.output_dir / "base_vllm_run_meta.json"
    summary_df.to_csv(summary_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "runner": "vllm",
                "model_name": args.model_name,
                "benchmarks": sorted(benchmarks),
                "dataset_source": args.dataset_source,
                "hf_dataset": args.hf_dataset,
                "hf_config": args.hf_config,
                "mmlu_dir": str(args.mmlu_dir) if args.mmlu_dir is not None else None,
                "eval_split": args.eval_split,
                "dev_split": args.dev_split,
                "max_questions": args.max_questions,
                "n_shot": args.n_shot,
                "gsm8k_max_questions": args.gsm8k_max_questions,
                "gsm8k_n_shot": args.gsm8k_n_shot,
                "gsm8k_max_new_tokens": args.gsm8k_max_new_tokens,
                "seed": args.seed,
                "max_model_len": args.max_model_len,
                "max_num_seqs": args.max_num_seqs,
                "max_num_batched_tokens": args.max_num_batched_tokens,
                "tensor_parallel_size": args.tensor_parallel_size,
                "gpu_memory_utilization": args.gpu_memory_utilization,
                "dtype": args.dtype,
                "enforce_eager": args.enforce_eager,
                "cpu_offload_gb": args.cpu_offload_gb,
                "swap_space": args.swap_space,
                "tokenizer": args.tokenizer,
                "tokenizer_mode": args.tokenizer_mode,
                "batch_size": args.batch_size,
                "summary_path": str(summary_path),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== E3 base vLLM summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nWrote summary to: {summary_path.resolve()}")
    print(f"Wrote metadata to: {meta_path.resolve()}")


if __name__ == "__main__":
    main()
