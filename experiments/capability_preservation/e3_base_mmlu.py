"""Base-model MMLU runner for E3 capability-preservation checks.

This script evaluates an unsteered/base causal LM on a fixed MMLU subset using
choice log-probability scoring. It is intentionally written so the future
steered runner can reuse the same sample, prompts, and scoring path.

Dataset loading supports two modes:

1. Hugging Face datasets, preferred when the benchmark is available in the
   runtime cache or network access is enabled.
2. Local CSVs, useful for offline clusters.

Expected local MMLU layout:

    /path/to/mmlu/
      dev/*.csv
      test/*.csv

Each CSV may either have headers
`question,A,B,C,D,answer` or the original MMLU six-column format without a
header. The subject is inferred from the file name.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


CHOICES = ["A", "B", "C", "D"]
MMLU_COLUMNS = ["question", "A", "B", "C", "D", "answer"]


@dataclass(frozen=True)
class MMLUExample:
    example_id: str
    subject: str
    question: str
    choices: dict[str, str]
    answer: str
    source_file: str
    row_index: int


@dataclass(frozen=True)
class GSM8KExample:
    example_id: str
    question: str
    answer_text: str
    final_answer: str
    split: str
    row_index: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", required=True, help="HF model name or local checkpoint path.")
    parser.add_argument(
        "--benchmarks",
        default="mmlu",
        help="Comma-separated benchmarks to run: mmlu,gsm8k",
    )
    parser.add_argument(
        "--dataset-source",
        choices=["huggingface", "local"],
        default="huggingface",
        help="Load MMLU from Hugging Face datasets or local CSV files.",
    )
    parser.add_argument(
        "--hf-dataset",
        default="cais/mmlu",
        help="Hugging Face dataset name. Common choices: cais/mmlu or cais/mmlu.",
    )
    parser.add_argument(
        "--hf-config",
        default="all",
        help="Hugging Face dataset config. For cais/mmlu, use all or a subject name.",
    )
    parser.add_argument(
        "--mmlu-dir",
        type=Path,
        default=None,
        help="Root containing MMLU dev/test CSVs when --dataset-source local.",
    )
    parser.add_argument("--eval-split", default="test", help="Subdirectory under --mmlu-dir for evaluation.")
    parser.add_argument("--dev-split", default="dev", help="Subdirectory under --mmlu-dir for few-shot examples.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/capability_preservation/base_hf"),
    )
    parser.add_argument("--sample-file", type=Path, default=None, help="Reuse or write a fixed sampled subset CSV.")
    parser.add_argument("--max-questions", type=int, default=500, help="Stratified evaluation subset size.")
    parser.add_argument("--n-shot", type=int, default=5)
    parser.add_argument("--gsm8k-dataset", default="openai/gsm8k")
    parser.add_argument("--gsm8k-config", default="main")
    parser.add_argument("--gsm8k-eval-split", default="test")
    parser.add_argument("--gsm8k-train-split", default="train")
    parser.add_argument("--gsm8k-max-questions", type=int, default=200)
    parser.add_argument("--gsm8k-n-shot", type=int, default=8)
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=256)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--subjects", default=None, help="Optional comma-separated subject filter.")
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
    return parser.parse_args()


def subject_from_path(path: Path) -> str:
    stem = path.stem
    for suffix in ["_test", "_dev", "_val", "_validation"]:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    return stem


def normalize_answer(value: object) -> str:
    text = str(value).strip()
    if text in CHOICES:
        return text
    if text.isdigit():
        idx = int(text)
        if 0 <= idx <= 3:
            return CHOICES[idx]
    text = text.upper()
    if text in CHOICES:
        return text
    raise ValueError(f"Cannot parse answer label: {value!r}")


def read_mmlu_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    lower_cols = {str(c).strip().lower(): c for c in df.columns}
    if {"question", "a", "b", "c", "d", "answer"}.issubset(lower_cols):
        rename = {
            lower_cols["question"]: "question",
            lower_cols["a"]: "A",
            lower_cols["b"]: "B",
            lower_cols["c"]: "C",
            lower_cols["d"]: "D",
            lower_cols["answer"]: "answer",
        }
        df = df.rename(columns=rename)[MMLU_COLUMNS]
    else:
        # Original MMLU CSVs are often headerless. Re-read without a header.
        df = pd.read_csv(path, header=None)
        if df.shape[1] < 6:
            raise ValueError(f"{path} has {df.shape[1]} columns; expected at least 6.")
        df = df.iloc[:, :6]
        df.columns = MMLU_COLUMNS

    df = df.dropna(subset=MMLU_COLUMNS).reset_index(drop=True)
    for col in ["question", "A", "B", "C", "D"]:
        df[col] = df[col].astype(str).str.strip()
    df["answer"] = df["answer"].map(normalize_answer)
    return df


def load_mmlu_split(root: Path, split: str, subjects: set[str] | None) -> list[MMLUExample]:
    split_dir = root / split
    if not split_dir.exists():
        raise FileNotFoundError(f"MMLU split directory not found: {split_dir}")

    examples: list[MMLUExample] = []
    for path in sorted(split_dir.glob("*.csv")):
        subject = subject_from_path(path)
        if subjects is not None and subject not in subjects:
            continue
        df = read_mmlu_csv(path)
        for row_index, row in df.iterrows():
            examples.append(
                MMLUExample(
                    example_id=f"{subject}:{row_index}",
                    subject=subject,
                    question=row["question"],
                    choices={choice: row[choice] for choice in CHOICES},
                    answer=row["answer"],
                    source_file=str(path),
                    row_index=int(row_index),
                )
            )
    if not examples:
        raise ValueError(f"No MMLU examples loaded from {split_dir}")
    return examples


def normalize_hf_choices(value: object) -> dict[str, str]:
    if isinstance(value, dict):
        if all(choice in value for choice in CHOICES):
            return {choice: str(value[choice]).strip() for choice in CHOICES}
        if all(str(i) in value for i in range(4)):
            return {choice: str(value[str(i)]).strip() for i, choice in enumerate(CHOICES)}
    if isinstance(value, (list, tuple)) and len(value) >= 4:
        return {choice: str(value[i]).strip() for i, choice in enumerate(CHOICES)}
    raise ValueError(f"Cannot parse choices field: {value!r}")


def hf_row_to_example(row: dict, subject: str, row_index: int, split: str) -> MMLUExample:
    if all(choice in row for choice in CHOICES):
        choices = {choice: str(row[choice]).strip() for choice in CHOICES}
    elif "choices" in row:
        choices = normalize_hf_choices(row["choices"])
    else:
        raise ValueError(f"Hugging Face row has no A/B/C/D or choices field: {row.keys()}")

    answer_value = row.get("answer", row.get("target", row.get("label")))
    if answer_value is None:
        raise ValueError(f"Hugging Face row has no answer/target/label field: {row.keys()}")

    row_subject = str(row.get("subject", row.get("category", subject))).strip() or subject
    return MMLUExample(
        example_id=f"{row_subject}:{split}:{row_index}",
        subject=row_subject,
        question=str(row["question"]).strip(),
        choices=choices,
        answer=normalize_answer(answer_value),
        source_file=f"hf://{split}/{row_subject}",
        row_index=int(row_index),
    )


def load_mmlu_huggingface(
    dataset_name: str,
    config_name: str,
    split: str,
    subjects: set[str] | None,
) -> list[MMLUExample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading MMLU from Hugging Face requires the `datasets` package. "
            "Install it or rerun with --dataset-source local."
        ) from exc

    dataset = load_dataset(dataset_name, config_name, split=split)
    examples: list[MMLUExample] = []
    fallback_subject = config_name if config_name != "all" else "mmlu"
    for row_index, row in enumerate(dataset):
        ex = hf_row_to_example(dict(row), fallback_subject, row_index, split)
        if subjects is not None and ex.subject not in subjects:
            continue
        examples.append(ex)
    if not examples:
        raise ValueError(f"No examples loaded from HF dataset {dataset_name}/{config_name} split={split}")
    return examples


def extract_gsm8k_final_answer(answer_text: object) -> str:
    text = str(answer_text)
    if "####" in text:
        text = text.split("####")[-1]
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    if not matches:
        return ""
    value = matches[-1].replace(",", "")
    if value.endswith(".0"):
        value = value[:-2]
    return value


def normalize_numeric_answer(text: object) -> str:
    matches = re.findall(r"-?\d[\d,]*(?:\.\d+)?", str(text))
    if not matches:
        return ""
    value = matches[-1].replace(",", "")
    try:
        number = Decimal(value)
    except InvalidOperation:
        return value
    if number == number.to_integral_value():
        return str(int(number))
    return format(number.normalize(), "f")


def truncate_gsm8k_generation(text: object) -> str:
    text = str(text)
    stop_markers = ["\n\nQuestion:", "\nQuestion:", "\n\nQ:", "\nQ:"]
    cut_points = [text.find(marker) for marker in stop_markers if text.find(marker) >= 0]
    if cut_points:
        text = text[: min(cut_points)]
    return text


def normalize_gsm8k_prediction(text: object) -> str:
    text = truncate_gsm8k_generation(text)
    if "####" in text:
        after_marker = text.split("####", 1)[-1]
        match = re.search(r"-?\d[\d,]*(?:\.\d+)?", after_marker)
        if match:
            value = match.group(0).replace(",", "")
            return normalize_numeric_answer(value)
    return normalize_numeric_answer(text)


def load_gsm8k_huggingface(dataset_name: str, config_name: str, split: str) -> list[GSM8KExample]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Loading GSM8K from Hugging Face requires the `datasets` package."
        ) from exc

    dataset = load_dataset(dataset_name, config_name, split=split)
    examples = []
    for row_index, row in enumerate(dataset):
        row = dict(row)
        answer_text = str(row["answer"])
        examples.append(
            GSM8KExample(
                example_id=f"gsm8k:{split}:{row_index}",
                question=str(row["question"]).strip(),
                answer_text=answer_text,
                final_answer=extract_gsm8k_final_answer(answer_text),
                split=split,
                row_index=int(row_index),
            )
        )
    if not examples:
        raise ValueError(f"No GSM8K examples loaded from {dataset_name}/{config_name} split={split}")
    return examples


def load_eval_and_dev_examples(args: argparse.Namespace, subjects: set[str] | None):
    if args.dataset_source == "huggingface":
        eval_examples = load_mmlu_huggingface(
            args.hf_dataset,
            args.hf_config,
            args.eval_split,
            subjects,
        )
        dev_examples = load_mmlu_huggingface(
            args.hf_dataset,
            args.hf_config,
            args.dev_split,
            subjects,
        )
        return eval_examples, dev_examples

    if args.mmlu_dir is None:
        raise ValueError("--mmlu-dir is required when --dataset-source local")
    eval_examples = load_mmlu_split(args.mmlu_dir, args.eval_split, subjects)
    dev_examples = load_mmlu_split(args.mmlu_dir, args.dev_split, subjects)
    return eval_examples, dev_examples


def examples_to_frame(examples: Iterable[MMLUExample]) -> pd.DataFrame:
    rows = []
    for ex in examples:
        rows.append(
            {
                "example_id": ex.example_id,
                "subject": ex.subject,
                "question": ex.question,
                "A": ex.choices["A"],
                "B": ex.choices["B"],
                "C": ex.choices["C"],
                "D": ex.choices["D"],
                "answer": ex.answer,
                "source_file": ex.source_file,
                "row_index": ex.row_index,
            }
        )
    return pd.DataFrame(rows)


def gsm8k_examples_to_frame(examples: Iterable[GSM8KExample]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "example_id": ex.example_id,
                "question": ex.question,
                "answer_text": ex.answer_text,
                "final_answer": ex.final_answer,
                "split": ex.split,
                "row_index": ex.row_index,
            }
            for ex in examples
        ]
    )


def frame_to_gsm8k_examples(df: pd.DataFrame) -> list[GSM8KExample]:
    return [
        GSM8KExample(
            example_id=str(row["example_id"]),
            question=str(row["question"]),
            answer_text=str(row["answer_text"]),
            final_answer=str(row["final_answer"]),
            split=str(row.get("split", "")),
            row_index=int(row.get("row_index", -1)),
        )
        for _, row in df.iterrows()
    ]


def frame_to_examples(df: pd.DataFrame) -> list[MMLUExample]:
    examples = []
    for _, row in df.iterrows():
        examples.append(
            MMLUExample(
                example_id=str(row["example_id"]),
                subject=str(row["subject"]),
                question=str(row["question"]),
                choices={choice: str(row[choice]) for choice in CHOICES},
                answer=normalize_answer(row["answer"]),
                source_file=str(row.get("source_file", "")),
                row_index=int(row.get("row_index", -1)),
            )
        )
    return examples


def stratified_sample(examples: list[MMLUExample], max_questions: int, seed: int) -> list[MMLUExample]:
    if max_questions <= 0 or len(examples) <= max_questions:
        return examples

    rng = random.Random(seed)
    by_subject: dict[str, list[MMLUExample]] = {}
    for ex in examples:
        by_subject.setdefault(ex.subject, []).append(ex)

    subjects = sorted(by_subject)
    rng.shuffle(subjects)
    for subject_examples in by_subject.values():
        rng.shuffle(subject_examples)

    base_quota = max_questions // len(subjects)
    remainder = max_questions % len(subjects)
    selected: list[MMLUExample] = []
    leftovers: list[MMLUExample] = []

    for i, subject in enumerate(subjects):
        quota = base_quota + (1 if i < remainder else 0)
        subject_examples = by_subject[subject]
        selected.extend(subject_examples[:quota])
        leftovers.extend(subject_examples[quota:])

    if len(selected) < max_questions:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_questions - len(selected)])

    selected = selected[:max_questions]
    rng.shuffle(selected)
    return selected


def random_sample(examples: list, max_questions: int, seed: int) -> list:
    if max_questions <= 0 or len(examples) <= max_questions:
        return examples
    rng = random.Random(seed)
    selected = list(examples)
    rng.shuffle(selected)
    return selected[:max_questions]


def format_subject(subject: str) -> str:
    return subject.replace("_", " ")


def format_question(ex: MMLUExample, include_answer: bool) -> str:
    text = (
        f"Question: {ex.question}\n"
        f"A. {ex.choices['A']}\n"
        f"B. {ex.choices['B']}\n"
        f"C. {ex.choices['C']}\n"
        f"D. {ex.choices['D']}\n"
        "Answer:"
    )
    if include_answer:
        text += f" {ex.answer}\n\n"
    return text


def build_prompt(test_ex: MMLUExample, dev_by_subject: dict[str, list[MMLUExample]], n_shot: int) -> str:
    subject_name = format_subject(test_ex.subject)
    prompt = f"The following are multiple choice questions about {subject_name}.\n\n"
    shots = dev_by_subject.get(test_ex.subject, [])[:n_shot]
    for shot in shots:
        prompt += format_question(shot, include_answer=True)
    prompt += format_question(test_ex, include_answer=False)
    return prompt


def build_gsm8k_prompt(test_ex: GSM8KExample, shots: list[GSM8KExample]) -> str:
    prompt = (
        "The following are grade school math word problems. Solve each problem "
        "step by step and give the final answer after ####.\n\n"
    )
    for shot in shots:
        prompt += f"Question: {shot.question}\nAnswer: {shot.answer_text}\n\n"
    prompt += f"Question: {test_ex.question}\nAnswer:"
    return prompt


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_arg


def resolve_dtype(dtype_arg: str, device: str) -> torch.dtype:
    if dtype_arg == "float16":
        return torch.float16
    if dtype_arg == "bfloat16":
        return torch.bfloat16
    if dtype_arg == "float32":
        return torch.float32
    return torch.float16 if device.startswith("cuda") else torch.float32


def parse_max_memory(max_memory: str | None) -> dict | None:
    if max_memory is None:
        return None
    parsed = {}
    for idx, raw_entry in enumerate(max_memory.split(",")):
        entry = raw_entry.strip()
        if not entry:
            continue
        if ":" in entry:
            raw_key, value = entry.split(":", 1)
        elif "=" in entry:
            raw_key, value = entry.split("=", 1)
        else:
            raw_key, value = str(idx), entry
        key = raw_key.strip()
        parsed[int(key) if key.isdigit() else key] = value.strip()
    return parsed or None


def should_fix_mistral_regex(model_name: str) -> bool:
    return "mistral" in model_name.lower()


def load_tokenizer(model_name: str, trust_remote_code: bool):
    tokenizer_kwargs = {
        "trust_remote_code": trust_remote_code,
        "use_fast": True,
    }
    if should_fix_mistral_regex(model_name):
        tokenizer_kwargs["fix_mistral_regex"] = True

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)
    except TypeError:
        tokenizer_kwargs.pop("fix_mistral_regex", None)
        tokenizer = AutoTokenizer.from_pretrained(model_name, **tokenizer_kwargs)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_generation_model(model_name: str, model_kwargs: dict):
    try:
        return AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    except ValueError as exc:
        error_text = str(exc)
        if "Mistral3Config" not in error_text:
            raise
        try:
            from transformers import AutoModelForImageTextToText
        except ImportError as import_exc:
            raise ValueError(
                "This Transformers install does not expose AutoModelForImageTextToText. "
                "Mistral-Small-3.1 needs a multimodal generation class instead of "
                "AutoModelForCausalLM; upgrade transformers or use a text-only checkpoint."
            ) from import_exc
        return AutoModelForImageTextToText.from_pretrained(model_name, **model_kwargs)


def load_model_and_tokenizer(args: argparse.Namespace):
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    tokenizer = load_tokenizer(args.model_name, args.trust_remote_code)

    model_kwargs = {
        "torch_dtype": dtype,
        "trust_remote_code": args.trust_remote_code,
        "low_cpu_mem_usage": True,
    }

    device_map = args.device_map
    if device_map is None:
        device_map = "auto" if args.device == "auto" else None

    if device_map is not None and device_map != "none":
        model_kwargs["device_map"] = device_map
        parsed_max_memory = parse_max_memory(args.max_memory)
        if parsed_max_memory is not None:
            model_kwargs["max_memory"] = parsed_max_memory
        if args.offload_folder is not None:
            args.offload_folder.mkdir(parents=True, exist_ok=True)
            model_kwargs["offload_folder"] = str(args.offload_folder)
    else:
        model_kwargs["device_map"] = {"": device}

    model = load_generation_model(args.model_name, model_kwargs)
    model.eval()
    return model, tokenizer


def trim_prompt_to_fit(tokenizer, prompt: str, choice_text: str, max_length: int) -> str:
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    choice_ids = tokenizer(choice_text, add_special_tokens=False)["input_ids"]
    if len(prompt_ids) + len(choice_ids) <= max_length:
        return prompt
    keep = max_length - len(choice_ids)
    if keep <= 0:
        raise ValueError("max_length is too small to fit even the answer choice.")
    trimmed_ids = prompt_ids[-keep:]
    return tokenizer.decode(trimmed_ids, skip_special_tokens=False)


@torch.no_grad()
def score_choice(model, tokenizer, prompt: str, choice: str, max_length: int) -> float:
    choice_text = f" {choice}"
    prompt = trim_prompt_to_fit(tokenizer, prompt, choice_text, max_length)
    prompt_enc = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
    full_enc = tokenizer(prompt + choice_text, add_special_tokens=False, return_tensors="pt")

    input_device = model.get_input_embeddings().weight.device
    input_ids = full_enc["input_ids"].to(input_device)
    attention_mask = full_enc["attention_mask"].to(input_device)
    prompt_len = prompt_enc["input_ids"].shape[1]

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)

    # Choice tokens start at full token position prompt_len. Because logits predict
    # token t from position t-1, their log-probs live at indices prompt_len-1 onward.
    start = max(prompt_len - 1, 0)
    return float(token_log_probs[0, start:].sum().item())


def predict_example(model, tokenizer, prompt: str, max_length: int) -> tuple[str, dict[str, float]]:
    scores = {choice: score_choice(model, tokenizer, prompt, choice, max_length) for choice in CHOICES}
    pred = max(scores, key=scores.get)
    return pred, scores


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


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = pd.DataFrame(
        [
            {
                "n": len(results),
                "accuracy": results["correct"].mean(),
            }
        ]
    )
    by_subject = (
        results.groupby("subject")
        .agg(n=("correct", "size"), accuracy=("correct", "mean"))
        .reset_index()
        .sort_values(["accuracy", "subject"], ascending=[True, True])
    )
    return overall, by_subject


def run_mmlu(args, model, tokenizer, output_dir: Path) -> dict:
    subjects = None
    if args.subjects:
        subjects = {s.strip() for s in args.subjects.split(",") if s.strip()}

    eval_examples, dev_examples = load_eval_and_dev_examples(args, subjects)
    dev_by_subject: dict[str, list[MMLUExample]] = {}
    for ex in dev_examples:
        dev_by_subject.setdefault(ex.subject, []).append(ex)

    sample_file = args.sample_file or (output_dir / f"mmlu_sample_{args.max_questions}_seed{args.seed}.csv")
    if sample_file.exists():
        sampled = frame_to_examples(pd.read_csv(sample_file))
        print(f"Loaded existing MMLU sample: {sample_file} ({len(sampled)} examples)")
    else:
        sampled = stratified_sample(eval_examples, args.max_questions, args.seed)
        examples_to_frame(sampled).to_csv(sample_file, index=False)
        print(f"Wrote fixed MMLU sample: {sample_file} ({len(sampled)} examples)")

    records = []
    iterator = tqdm(sampled, desc="MMLU base", unit="ex", disable=args.disable_tqdm)
    for ex in iterator:
        prompt = build_prompt(ex, dev_by_subject, args.n_shot)
        pred, scores = predict_example(model, tokenizer, prompt, args.max_length)
        correct = pred == ex.answer
        records.append(
            {
                "benchmark": "mmlu",
                "condition": "base",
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
        if records and len(records) % 10 == 0:
            iterator.set_postfix(acc=f"{pd.DataFrame(records)['correct'].mean():.3f}")

    results = pd.DataFrame(records)
    overall, by_subject = summarize(results)
    results.to_csv(output_dir / "mmlu_base_predictions.csv", index=False)
    overall.to_csv(output_dir / "mmlu_base_summary.csv", index=False)
    by_subject.to_csv(output_dir / "mmlu_base_by_subject.csv", index=False)
    return {
        "benchmark": "mmlu",
        "sample_file": str(sample_file),
        "n": int(overall.loc[0, "n"]),
        "accuracy": float(overall.loc[0, "accuracy"]),
    }


def run_gsm8k(args, model, tokenizer, output_dir: Path) -> dict:
    train_examples = load_gsm8k_huggingface(
        args.gsm8k_dataset,
        args.gsm8k_config,
        args.gsm8k_train_split,
    )
    eval_examples = load_gsm8k_huggingface(
        args.gsm8k_dataset,
        args.gsm8k_config,
        args.gsm8k_eval_split,
    )

    rng = random.Random(args.seed)
    shots = list(train_examples)
    rng.shuffle(shots)
    shots = shots[: args.gsm8k_n_shot]

    sample_file = output_dir / f"gsm8k_sample_{args.gsm8k_max_questions}_seed{args.seed}.csv"
    if sample_file.exists():
        sampled = frame_to_gsm8k_examples(pd.read_csv(sample_file))
        print(f"Loaded existing GSM8K sample: {sample_file} ({len(sampled)} examples)")
    else:
        sampled = random_sample(eval_examples, args.gsm8k_max_questions, args.seed)
        gsm8k_examples_to_frame(sampled).to_csv(sample_file, index=False)
        print(f"Wrote fixed GSM8K sample: {sample_file} ({len(sampled)} examples)")

    records = []
    iterator = tqdm(sampled, desc="GSM8K base", unit="ex", disable=args.disable_tqdm)
    for ex in iterator:
        prompt = build_gsm8k_prompt(ex, shots)
        generation = generate_text(
            model,
            tokenizer,
            prompt,
            args.max_length,
            args.gsm8k_max_new_tokens,
        )
        pred = normalize_gsm8k_prediction(generation)
        correct = pred == ex.final_answer
        records.append(
            {
                "benchmark": "gsm8k",
                "condition": "base",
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
        if records and len(records) % 10 == 0:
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
    results.to_csv(output_dir / "gsm8k_base_predictions.csv", index=False)
    overall.to_csv(output_dir / "gsm8k_base_summary.csv", index=False)
    return {
        "benchmark": "gsm8k",
        "sample_file": str(sample_file),
        "n": int(overall.loc[0, "n"]),
        "accuracy": float(overall.loc[0, "accuracy"]),
        "parse_failure_rate": float(overall.loc[0, "parse_failure_rate"]),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model_and_tokenizer(args)

    summaries = []
    benchmarks = {b.strip().lower() for b in args.benchmarks.split(",") if b.strip()}
    unknown = benchmarks - {"mmlu", "gsm8k"}
    if unknown:
        raise ValueError(f"Unknown benchmarks: {sorted(unknown)}")
    if "mmlu" in benchmarks:
        summaries.append(run_mmlu(args, model, tokenizer, args.output_dir))
    if "gsm8k" in benchmarks:
        summaries.append(run_gsm8k(args, model, tokenizer, args.output_dir))

    summary_df = pd.DataFrame(summaries)
    summary_path = args.output_dir / "base_benchmark_summary.csv"
    meta_path = args.output_dir / "mmlu_base_run_meta.json"

    summary_df.to_csv(summary_path, index=False)
    meta_path.write_text(
        json.dumps(
            {
                "model_name": args.model_name,
                "benchmarks": sorted(benchmarks),
                "dataset_source": args.dataset_source,
                "hf_dataset": args.hf_dataset,
                "hf_config": args.hf_config,
                "gsm8k_dataset": args.gsm8k_dataset,
                "gsm8k_config": args.gsm8k_config,
                "mmlu_dir": str(args.mmlu_dir) if args.mmlu_dir is not None else None,
                "eval_split": args.eval_split,
                "dev_split": args.dev_split,
                "max_questions": args.max_questions,
                "n_shot": args.n_shot,
                "gsm8k_max_questions": args.gsm8k_max_questions,
                "gsm8k_n_shot": args.gsm8k_n_shot,
                "seed": args.seed,
                "max_length": args.max_length,
                "summaries": summaries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Base benchmark summary ===")
    print(summary_df.to_string(index=False))
    print(f"\nWrote summary to: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
