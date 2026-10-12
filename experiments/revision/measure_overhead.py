"""Compute cost of Phase 1 and inference overhead of the hooks.

  Phase 1a  direction extraction : 2 forward passes per direction pair
  Phase 1b  causal tracing       : (2L + 5) forward passes per traced example
                                   (clean capture, clean AAE/SAE, corrupted AAE/SAE,
                                    and one restored AAE + SAE run per layer)
  Phase 2   steering             : no extra forward passes; one vector add per
                                   steered layer per token

The script times a small sample of each phase on the current GPU(s) and
extrapolates to the split sizes used in the paper, then measures generation
throughput and peak memory with and without the steering hooks.

  python experiments/revision/measure_overhead.py --model-path microsoft/phi-4 \
     --tracing-csv outputs/splits/tracing.csv --direction-csv outputs/splits/direction.csv \
     --tracing-dir outputs/causal_tracing/phi4 --out outputs/revision/overhead/phi4.json
"""
import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revision_common as rc  # noqa: E402
from open_generation import SteeringHooks  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tracing-csv", required=True, help="feature-tagged rows (input of find_biased_layer.py)")
    ap.add_argument("--direction-csv", required=True)
    ap.add_argument("--tracing-dir", required=True, help="existing tracing output (for selected layers)")
    ap.add_argument("--n-trace", type=int, default=20)
    ap.add_argument("--n-direction", type=int, default=200)
    ap.add_argument("--n-generate", type=int, default=50)
    ap.add_argument("--paper-n-trace", type=int, default=1200)
    ap.add_argument("--paper-n-direction", type=int, default=7000)
    ap.add_argument("--beta", type=float, default=0.4)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    res = {"model": args.model_path, "gpus": torch.cuda.device_count(),
           "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}

    # Phase 1b: run the real tracing script on a few examples (includes model load time,
    # which is subtracted using a 1-example run)
    script = rc.REPO_ROOT / "bias_layer" / "find_biased_layer.py"
    times = {}
    for n in (1, args.n_trace):
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.perf_counter()
            subprocess.run([sys.executable, str(script), "--input", args.tracing_csv, "--output-dir", tmp,
                            "--model-path", args.model_path, "--feature-source", "aae_context",
                            "--max-samples", str(n)], check=True)
            times[n] = time.perf_counter() - t0
    per_example = (times[args.n_trace] - times[1]) / max(args.n_trace - 1, 1)
    if per_example <= 0:  # load time dominated; fall back to an upper bound
        per_example = times[args.n_trace] / args.n_trace
    model, tok, spec, device = rc.load_model_and_tokenizer(args.model_path)
    L = len(spec.layers)
    res.update({"layers": L, "tracing_forwards_per_example": 2 * L + 5,
                "tracing_seconds_per_example": per_example,
                "tracing_gpu_hours_paper_split": per_example * args.paper_n_trace * max(res["gpus"], 1) / 3600})

    # Phase 1a
    df = rc.load_rows(args.direction_csv, max_rows=args.n_direction)
    summ = pd.read_csv(Path(args.tracing_dir) / "layer_summary.csv").sort_values("B_l").head(4)
    layers = summ["layer"].astype(int).tolist()
    from tqdm import tqdm
    t0 = time.perf_counter()
    dirs = rc.steer().extract_dialect_directions(
        model, trace_spec=spec, tokenizer=tok, train_df=df, layer_ids=layers,
        aae_context_col="aae_context", sae_context_col="sae_context", direction_position="last_token",
        tensor_device=device, progress_bar=tqdm(total=len(df), leave=False))
    per_pair = (time.perf_counter() - t0) / len(df)
    res.update({"direction_seconds_per_pair": per_pair,
                "direction_gpu_hours_paper_split": per_pair * args.paper_n_direction * max(res["gpus"], 1) / 3600})

    # Phase 2: generation throughput with / without hooks
    weights = rc.normalized(dict(zip(layers, summ["B_l"])))
    prompts = df["aae_context"].astype(str).tolist()[: args.n_generate]

    def run(steer):
        torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
        n_tok, t0 = 0, time.perf_counter()
        for p in prompts:
            ids = rc.trace().tokenize_text(tok, p)["input_ids"].to(device)
            kw = dict(max_new_tokens=args.max_new_tokens, min_new_tokens=args.max_new_tokens, do_sample=False,
                      pad_token_id=tok.pad_token_id or tok.eos_token_id)
            with torch.no_grad():
                if steer:
                    with SteeringHooks(spec, dirs, weights, args.beta):
                        o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
                else:
                    o = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), **kw)
            n_tok += o.shape[1] - ids.shape[1]
        dt = time.perf_counter() - t0
        mem = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else float("nan")
        return n_tok / dt, dt / n_tok * 1000, mem

    run(False)  # warm-up
    b = run(False)
    s = run(True)
    res.update({"base_tokens_per_s": b[0], "steered_tokens_per_s": s[0],
                "base_ms_per_token": b[1], "steered_ms_per_token": s[1],
                "per_token_overhead_pct": 100 * (s[1] / b[1] - 1),
                "base_peak_mem_gib": b[2], "steered_peak_mem_gib": s[2],
                "extra_parameters_stored": int(sum(v.numel() for v in dirs.values()))})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
