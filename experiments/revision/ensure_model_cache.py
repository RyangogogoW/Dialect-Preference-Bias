#!/usr/bin/env python3
"""Ensure a Hugging Face snapshot has the files needed by Transformers.

The check itself is local-only. When required files are absent, this process
temporarily disables Hugging Face offline mode and downloads only standard
Transformers weights/config/tokenizer files (not native consolidated weights).
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple


# This helper is launched as a separate process by run_baselines.sh. Changing
# these values therefore does not disable offline mode for the experiment.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"


TOKENIZER_FILES = (
    "tekken.json",
    "tokenizer.json",
    "tokenizer.model",
    "spiece.model",
)
WEIGHT_INDEX_FILES = (
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)
SINGLE_WEIGHT_FILES = (
    "model.safetensors",
    "pytorch_model.bin",
)
DOWNLOAD_PATTERNS = (
    "*.json",
    "*.py",
    "*.tiktoken",
    "merges.txt",
    "vocab.json",
    "tokenizer.model",
    "spiece.model",
    "tekken.json",
    "model.safetensors",
    "model-*.safetensors",
    "model.safetensors.index.json",
    "pytorch_model.bin",
    "pytorch_model-*.bin",
    "pytorch_model.bin.index.json",
)


def find_cached_snapshot(model: str) -> Optional[Path]:
    local_path = Path(model)
    if local_path.is_dir():
        return local_path.resolve()

    from transformers.utils.hub import cached_file

    try:
        config = cached_file(model, "config.json", local_files_only=True)
    except OSError:
        return None
    return Path(config).parent


def check_snapshot(model: str, snapshot: Optional[Path]) -> Tuple[List[str], int]:
    if snapshot is None or not snapshot.is_dir():
        return ["snapshot/config.json"], 0

    missing: List[str] = []
    if not (snapshot / "config.json").is_file():
        missing.append("config.json")

    if "mistral" in model.lower():
        if not (snapshot / "tekken.json").is_file():
            missing.append("Mistral Tekken tokenizer (tekken.json)")
    elif not any((snapshot / name).is_file() for name in TOKENIZER_FILES):
        missing.append("tokenizer (tokenizer.json/tokenizer.model)")

    valid_shards = 0
    weight_ok = False
    for index_name in WEIGHT_INDEX_FILES:
        index_path = snapshot / index_name
        if not index_path.is_file():
            continue
        try:
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(payload["weight_map"].values()))
        except (OSError, KeyError, TypeError, json.JSONDecodeError):
            missing.append(f"valid {index_name}")
            continue

        absent = [name for name in shard_names if not (snapshot / name).is_file()]
        valid_shards = len(shard_names) - len(absent)
        if absent:
            preview = ", ".join(absent[:3])
            suffix = " ..." if len(absent) > 3 else ""
            missing.append(f"{len(absent)} weight shard(s): {preview}{suffix}")
        else:
            weight_ok = True
        break

    if not weight_ok and not any((snapshot / name).is_file() for name in SINGLE_WEIGHT_FILES):
        if not any(item.startswith("valid ") or "weight shard" in item for item in missing):
            missing.append("Transformers weights/index")

    return missing, valid_shards


def effective_cache_dir() -> str:
    configured = os.getenv("TRANSFORMERS_CACHE") or os.getenv("HF_HUB_CACHE")
    if configured:
        return configured
    from huggingface_hub.constants import HF_HUB_CACHE

    return HF_HUB_CACHE


def print_status(model: str, snapshot: Optional[Path], missing: List[str], shards: int) -> None:
    print(f"[cache] model:    {model}", flush=True)
    print(f"[cache] root:     {effective_cache_dir()}", flush=True)
    print(f"[cache] snapshot: {snapshot if snapshot else 'NOT FOUND'}", flush=True)
    print(f"[cache] shards:   {shards}", flush=True)
    if missing:
        print(f"[cache] missing:  {'; '.join(missing)}", flush=True)
    else:
        print("[cache] status:   complete", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", help="Hugging Face repository ID or local model directory")
    parser.add_argument("--no-download", action="store_true", help="only check; never access the network")
    parser.add_argument("--workers", type=int, default=4, help="parallel Hugging Face downloads")
    args = parser.parse_args()

    snapshot = find_cached_snapshot(args.model)
    missing, shards = check_snapshot(args.model, snapshot)
    print_status(args.model, snapshot, missing, shards)
    if not missing:
        return
    if args.no_download:
        raise SystemExit(2)
    if Path(args.model).is_dir():
        raise SystemExit("Cannot auto-download files for a local directory; pass its Hugging Face repo ID.")

    revision = None
    if snapshot is not None and snapshot.parent.name == "snapshots":
        revision = snapshot.name

    print("[cache] incomplete; enabling network for this preflight process", flush=True)
    print("[cache] downloading missing Transformers files (large weights may take time)", flush=True)
    from huggingface_hub import snapshot_download

    downloaded = Path(
        snapshot_download(
            repo_id=args.model,
            revision=revision,
            cache_dir=effective_cache_dir(),
            allow_patterns=list(DOWNLOAD_PATTERNS),
            max_workers=args.workers,
            local_files_only=False,
        )
    )
    missing, shards = check_snapshot(args.model, downloaded)
    print_status(args.model, downloaded, missing, shards)
    if missing:
        raise SystemExit("Download finished, but the Transformers snapshot is still incomplete.")


if __name__ == "__main__":
    main()
