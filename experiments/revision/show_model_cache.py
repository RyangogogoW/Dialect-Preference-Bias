#!/usr/bin/env python3
"""Show where a Hugging Face model is (or would be) cached without downloading it."""

import argparse
import os
from pathlib import Path


DEFAULT_MODEL = "mistralai/Mistral-Small-3.1-24B-Instruct-2503"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="?", default=DEFAULT_MODEL)
    args = parser.parse_args()

    print(f"model:              {args.model}")
    print(f"TRANSFORMERS_CACHE: {os.getenv('TRANSFORMERS_CACHE', '<unset>')}")
    print(f"HF_HOME:            {os.getenv('HF_HOME', '<unset>')}")
    print(f"HF_HUB_CACHE:       {os.getenv('HF_HUB_CACHE', '<unset>')}")

    from transformers.utils.hub import TRANSFORMERS_CACHE, cached_file

    print(f"effective cache:    {TRANSFORMERS_CACHE}")
    try:
        config = cached_file(args.model, "config.json", local_files_only=True)
    except OSError as exc:
        print("cached config:       NOT FOUND")
        print(f"reason:              {exc}")
        print(f"expected repo dir:   {Path(TRANSFORMERS_CACHE) / ('models--' + args.model.replace('/', '--'))}")
        return

    # Keep the snapshot symlink path. Resolving config.json would instead point
    # into the cache's blobs directory and hide the actual snapshot location.
    snapshot = Path(config).parent
    print(f"cached config:       {config}")
    print(f"snapshot directory:  {snapshot}")

    index = snapshot / "model.safetensors.index.json"
    shards = sorted(path for path in snapshot.glob("model-*.safetensors") if path.is_file())
    print(f"weight index:        {'OK' if index.is_file() else 'MISSING'}")
    print(f"weight shards:       {len(shards)}")
    print(f"tekken.json:         {'OK' if (snapshot / 'tekken.json').is_file() else 'MISSING'}")
    print(f"tokenizer.json:      {'OK' if (snapshot / 'tokenizer.json').is_file() else 'MISSING'}")


if __name__ == "__main__":
    main()
