"""Ablations and same-access baselines for dialect activation steering.

Variants:
  * how much of the gain comes from causal-tracing layer selection and from the
    causal-importance weights w_l, versus the dialect direction itself?
    (traced_uniform, random_k, all_layers_uniform)
  * tracing-based selection versus *direct* selection (steer each layer alone
    on validation, keep the most responsive k).
  * vanilla Contrastive Activation Addition (Rimsky et al., 2024) on the
    residual stream with a validation-selected single layer (caa).
  * a white-box, training-free contrastive-decoding baseline (context-aware
    decoding, cad).
  * every variant is reported with b_SAE and b_AAE separately (plus LP and the
    matched score b_SAE + b_AAE).
  * wall-clock and tokens/s for every variant (hook overhead).

All variants use weights that sum to 1, i.e. the same total steering budget
beta, and beta is chosen on the validation split with one rule for everyone:
maximise the per-token matched score subject to SAE-matched perplexity rising
by at most --max-sae-ppl-increase (relative).

Example (Phi-4):
  python experiments/revision/steering_ablations.py \
    --model-path microsoft/phi-4 \
    --tracing-dir outputs/causal_tracing/phi4 \
    --direction-csv outputs/splits/direction.csv \
    --val-csv outputs/splits/validation.csv --test-csv outputs/splits/test.csv \
    --out-dir outputs/revision/ablations/phi4
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revision_common as rc  # noqa: E402


def parse_floats(s):
    return [float(x) for x in s.split(",") if x.strip()]


def extract_directions(model, tokenizer, spec, device, df, layer_ids, position):
    from tqdm import tqdm
    bar = tqdm(total=len(df), desc="directions", leave=False)
    dirs = rc.steer().extract_dialect_directions(
        model, trace_spec=spec, tokenizer=tokenizer, train_df=df, layer_ids=layer_ids,
        aae_context_col=rc.COLS["aae_ctx"], sae_context_col=rc.COLS["sae_ctx"],
        direction_position=position, tensor_device=device, progress_bar=bar,
    )
    bar.close()
    return dirs


def pick_beta(model, tok, spec, device, val_ex, make_iv, betas, max_ppl_inc, base_sum, log_rows):
    """Evaluate make_iv(beta) on validation for every beta; return best beta."""
    best, best_score = None, -np.inf
    # Evaluate only the requested candidates; prefer the smaller beta on exact ties.
    for b in sorted(set(betas)):
        iv = make_iv(b)
        res = rc.score_examples(model, tok, spec, device, val_ex, iv)
        summ = rc.summarize(res, n_boot=200).iloc[0].to_dict()
        ok = summ["sae_ppl"] <= base_sum["sae_ppl"] * (1 + max_ppl_inc)
        log_rows.append({**summ, "variant": iv.name, "beta": b, "split": "validation", "admissible": ok})
        # selection criterion: per-token matched score (b_SAE + b_AAE), length-robust
        score = rc.add_context_scores(res)[["b_sae_tok", "b_aae_tok"]].sum(axis=1).mean()
        if ok and score > best_score:
            best, best_score = b, score
    if best is None:
        raise ValueError("No beta candidate satisfies the validation SAE PPL constraint; "
                         "inspect validation_sweep.csv. No test evaluation was run.")
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--tracing-dir", default=None, help="output of find_biased_layer.py (layer_summary.csv); needed for traced_* variants")
    ap.add_argument("--direction-csv", default=None, help="needed for every steering variant (not for cad)")
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--beta-grid", default="0.1,0.2,0.4,0.6,0.8,1.0")
    ap.add_argument("--paper-beta", type=float, default=None,
                    help="also report the proposed method at the beta frozen in the paper")
    ap.add_argument("--max-sae-ppl-increase", type=float, default=0.05)
    ap.add_argument("--variants", default="traced_causal,traced_uniform,random,all_layers,direct,caa,cad")
    ap.add_argument("--random-seeds", type=int, default=5)
    ap.add_argument("--direct-beta", type=float, default=0.4, help="beta used to screen single layers")
    ap.add_argument("--direct-rows", type=int, default=200, help="validation rows used to screen layers")
    ap.add_argument("--caa-layer-stride", type=int, default=4, help="screen every n-th layer for CAA")
    ap.add_argument("--caa-beta-grid", default="1,2,4,8,16")
    ap.add_argument("--cad-alpha-grid", default="0.1,0.25,0.5,1.0")
    ap.add_argument("--max-direction-rows", type=int, default=None)
    ap.add_argument("--max-val-rows", type=int, default=300)
    ap.add_argument("--max-test-rows", type=int, default=None)
    ap.add_argument("--direction-position", default="last_token", choices=["last_token", "mean_pool"])
    ap.add_argument("--steer-position", default="all_context_tokens",
                    choices=["last_context_token", "all_context_tokens", "full_sequence"])
    ap.add_argument("--restore-module", default="auto")
    ap.add_argument("--layer-path", default="auto")
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--load-in-4bit", action="store_true", help="bitsandbytes NF4 (Llama-70B on 1-2 GPUs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-steering-dir", default=None,
                    help="write the selected configuration of the proposed method (traced_causal) as "
                         "dialect_directions.npz + selected_layers.csv + steering_config.json, the format read by "
                         "open_generation.py, steered_sentiment.py and capability_preservation/e3_hf_steering_eval.py")
    ap.add_argument("--exclude-direction-ids", nargs="*", default=[],
                    help="CSV files with a row_index column whose rows are removed from the DIRECTION split only "
                         "(e.g. the generation items, so steering never saw them)")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    completion_path = out / "steering_complete.json"
    completion_path.unlink(missing_ok=True)
    variants = set(v.strip() for v in args.variants.split(","))
    betas = parse_floats(args.beta_grid)

    model, tok, spec, device = rc.load_model_and_tokenizer(
        args.model_path, device_map=args.device_map, trust_remote_code=args.trust_remote_code,
        restore_module=args.restore_module, layer_path=args.layer_path, load_in_4bit=args.load_in_4bit)
    n_layers = len(spec.layers)

    needs_dirs = bool(variants & {"traced_causal", "traced_uniform", "random", "all_layers", "direct", "caa"})
    needs_tracing = bool(variants & {"traced_causal", "traced_uniform"})
    if needs_dirs and not args.direction_csv:
        raise SystemExit("--direction-csv is required for steering variants")
    if needs_tracing and not args.tracing_dir:
        raise SystemExit("--tracing-dir is required for traced_* variants")
    import pandas as _pd
    dir_df = rc.load_rows(args.direction_csv, max_rows=args.max_direction_rows) if args.direction_csv \
        else _pd.DataFrame({"row_index": []})
    if args.exclude_direction_ids:
        excl = set()
        for f in args.exclude_direction_ids:
            excl |= set(_pd.read_csv(f)["row_index"].astype(int))
        before = len(dir_df)
        dir_df = dir_df[~dir_df["row_index"].isin(excl)].reset_index(drop=True)
        print(f"direction rows: {before} -> {len(dir_df)} after --exclude-direction-ids")
    val_df = rc.load_rows(args.val_csv, max_rows=args.max_val_rows)
    test_df = rc.load_rows(args.test_csv, max_rows=args.max_test_rows)
    overlap = set(dir_df.row_index) & (set(val_df.row_index) | set(test_df.row_index)) | (set(val_df.row_index) & set(test_df.row_index))
    if overlap:
        raise SystemExit(f"{len(overlap)} rows overlap between splits; use make_splits.py")
    val_ex = rc.build_examples(val_df, tok, device, args.steer_position)
    test_ex = rc.build_examples(test_df, tok, device, args.steer_position)

    timing = {}
    all_layers = list(range(n_layers))
    traced_layers, causal_w = [], {}
    traced = None
    if needs_tracing:
        layer_summary = pd.read_csv(Path(args.tracing_dir) / "layer_summary.csv")
        # Eq. (8): only layers whose restoration moves the model TOWARD the matched continuation (B_l < 0)
        neg = layer_summary[layer_summary["B_l"] < 0]
        if len(neg) < args.top_k:
            print(f"WARNING: only {len(neg)} layers with B_l < 0; using them" if len(neg) else
                  "WARNING: no layer with B_l < 0; falling back to the most negative layers")
        traced = (neg if len(neg) else layer_summary).sort_values("B_l").head(args.top_k)
        traced_layers = traced["layer"].astype(int).tolist()
        causal_w = rc.normalized(dict(zip(traced["layer"].astype(int), traced["B_l"])))
    directions = None
    if needs_dirs and variants - {"caa"}:
        # traced_* variants only need the traced layers; random/all/direct need every layer
        need_layers = all_layers if variants & {"random", "all_layers", "direct"} else traced_layers
        t0 = time.perf_counter()
        directions = extract_directions(model, tok, spec, device, dir_df, need_layers, args.direction_position)
        timing["direction_extraction_s"] = time.perf_counter() - t0
        timing["direction_rows"] = len(dir_df)
        timing["direction_layers"] = len(need_layers)
    uniform = lambda layers: {int(l): 1.0 / len(layers) for l in layers}

    base_iv = rc.Intervention("base")
    base_val = rc.score_examples(model, tok, spec, device, val_ex, base_iv)
    base_val_sum = rc.summarize(base_val, n_boot=200).iloc[0].to_dict()
    val_log = [{**base_val_sum, "split": "validation", "admissible": True}]

    # ---------------- build variant factories: name -> (make_iv(beta), beta grid)
    factories = {}
    if "traced_causal" in variants:
        factories["traced_causal (ours)"] = (lambda b: rc.Intervention("traced_causal (ours)", directions, causal_w, b), betas)
    if "traced_uniform" in variants:
        factories["traced_uniform"] = (lambda b: rc.Intervention("traced_uniform", directions, uniform(traced_layers), b), betas)
    if "random" in variants:
        rng = np.random.default_rng(args.seed)
        for s in range(args.random_seeds):
            layers = sorted(rng.choice(n_layers, size=args.top_k, replace=False).tolist())
            name = f"random_k{args.top_k}_seed{s}"
            factories[name] = (lambda b, L=layers, n=name: rc.Intervention(n, directions, uniform(L), b), betas)
    if "all_layers" in variants:
        factories["all_layers_uniform"] = (lambda b: rc.Intervention("all_layers_uniform", directions, uniform(all_layers), b), betas)

    selection_info = {"traced_layers": traced_layers, "traced_weights": causal_w}

    if "direct" in variants:
        # screen each layer alone on a validation subset
        t0 = time.perf_counter()
        screen_ex = val_ex[: args.direct_rows]
        base_screen = rc.add_context_scores(rc.score_examples(model, tok, spec, device, screen_ex, base_iv, progress=False))
        base_m = (base_screen["b_sae_tok"] + base_screen["b_aae_tok"]).mean()
        gains = {}
        for l in all_layers:
            r = rc.add_context_scores(rc.score_examples(
                model, tok, spec, device, screen_ex,
                rc.Intervention(f"screen_l{l}", directions, {l: 1.0}, args.direct_beta), progress=False))
            gains[l] = float((r["b_sae_tok"] + r["b_aae_tok"]).mean() - base_m)
        timing["direct_screening_s"] = time.perf_counter() - t0
        timing["direct_screening_forwards"] = 4 * len(screen_ex) * (n_layers + 1)
        pd.DataFrame({"layer": list(gains), "gain_matched_tok": list(gains.values())}).to_csv(out / "direct_layer_screen.csv", index=False)
        top = sorted(gains, key=gains.get, reverse=True)[: args.top_k]
        pos = {l: max(gains[l], 1e-9) for l in top}
        selection_info["direct_layers"] = top
        selection_info["direct_gains"] = {l: gains[l] for l in top}
        selection_info["traced_vs_direct_overlap"] = sorted(set(top) & set(traced_layers))
        factories["direct_topk_uniform"] = (lambda b: rc.Intervention("direct_topk_uniform", directions, uniform(top), b), betas)
        factories["direct_topk_gainweighted"] = (lambda b: rc.Intervention("direct_topk_gainweighted", directions, rc.normalized(pos), b), betas)

    if "caa" in variants:
        # vanilla CAA: residual-stream (block output) direction at ONE layer
        res_spec = rc.trace().resolve_trace_spec(model, layer_path=args.layer_path, restore_module="layer")
        cand = list(range(args.caa_layer_stride // 2, n_layers, args.caa_layer_stride))
        res_dirs = extract_directions(model, tok, res_spec, device, dir_df, cand, "last_token")
        best = (None, None, -np.inf)
        caa_log = []
        for l in cand:
            for b in parse_floats(args.caa_beta_grid):
                r = rc.score_examples(model, tok, spec, device, val_ex[: args.direct_rows],
                                      rc.Intervention("caa", res_dirs, {l: 1.0}, b, spec_override=res_spec), progress=False)
                s = rc.summarize(r, n_boot=100).iloc[0]
                d = rc.add_context_scores(r)
                score = float((d["b_sae_tok"] + d["b_aae_tok"]).mean())
                ok = s["sae_ppl"] <= base_val_sum["sae_ppl"] * (1 + args.max_sae_ppl_increase)
                caa_log.append({"layer": l, "beta": b, "matched_tok": score, "sae_ppl": s["sae_ppl"], "admissible": ok})
                if ok and score > best[2]:
                    best = (l, b, score)
        pd.DataFrame(caa_log).to_csv(out / "caa_screen.csv", index=False)
        if best[0] is not None:
            l, b, _ = best
            selection_info["caa_layer"], selection_info["caa_beta"] = l, b
            factories["caa_residual_1layer"] = (lambda bb, l=l: rc.Intervention("caa_residual_1layer", res_dirs, {l: 1.0}, bb, spec_override=res_spec), [b])

    if "cad" in variants:
        # for CAD the "beta" column stores the contrast strength alpha
        factories["cad"] = (lambda a: rc.Intervention("cad", cad_alpha=a, beta=a), parse_floats(args.cad_alpha_grid))

    # ---------------- choose beta on validation, evaluate once on test
    chosen = {}
    try:
        for name, (make_iv, grid) in factories.items():
            chosen[name] = pick_beta(
                model, tok, spec, device, val_ex, make_iv, grid, args.max_sae_ppl_increase, base_val_sum, val_log)
    finally:
        pd.DataFrame(val_log).to_csv(out / "validation_sweep.csv", index=False)

    if args.save_steering_dir and "traced_causal (ours)" in factories:
        sd = Path(args.save_steering_dir)
        sd.mkdir(parents=True, exist_ok=True)
        np.savez(sd / "dialect_directions.npz",
                 **{f"layer_{l}": directions[l].detach().float().cpu().numpy() for l in traced_layers})
        sel = traced[["layer", "B_l"]].copy()
        sel["rank"] = np.arange(1, len(sel) + 1)
        sel["multi_layer_weight"] = sel["layer"].astype(int).map(causal_w)
        sel.to_csv(sd / "selected_layers.csv", index=False)
        cfg = dict(model_path=args.model_path, beta=chosen["traced_causal (ours)"], paper_beta=args.paper_beta,
                   beta_grid=betas, selection="max per-token matched score on validation, SAE PPL increase <= "
                   f"{args.max_sae_ppl_increase:.0%}", layers=traced_layers, weights=causal_w,
                   restore_module=spec.restore_module_path, direction_position=args.direction_position,
                   steer_position=args.steer_position, direction_rows=int(len(dir_df)),
                   tracing_dir=args.tracing_dir, direction_csv=args.direction_csv, val_csv=args.val_csv,
                   test_csv=args.test_csv, validation_rows=int(len(val_df)), test_rows=int(len(test_df)),
                   seed=args.seed, load_in_4bit=args.load_in_4bit)
        (sd / "steering_config.json").write_text(json.dumps(cfg, indent=2, default=str))
        print(f"steering configuration (beta={cfg['beta']}, layers={traced_layers}) saved to {sd}")

    results = []
    r = rc.score_examples(model, tok, spec, device, test_ex, base_iv)
    timing["test_base_s"], timing["test_base_tokens"] = r.attrs["seconds"], r.attrs["tokens"]
    results.append(r)
    for name, (make_iv, _) in factories.items():
        iv = make_iv(chosen[name])
        r = rc.score_examples(model, tok, spec, device, test_ex, iv)
        timing[f"test_{name}_s"], timing[f"test_{name}_tokens"] = r.attrs["seconds"], r.attrs["tokens"]
        results.append(r)
    if args.paper_beta is not None and "traced_causal (ours)" in factories:
        iv = factories["traced_causal (ours)"][0](args.paper_beta)
        iv.name = "traced_causal (paper beta)"
        results.append(rc.score_examples(model, tok, spec, device, test_ex, iv))

    per_sample = pd.concat(results, ignore_index=True)
    per_sample.to_csv(out / "test_per_sample.csv", index=False)
    summary = rc.summarize(per_sample)
    summary.to_csv(out / "test_summary.csv", index=False)

    # Paired differences use the same derived scores as the summary.
    diffs = []
    for variant in summary["variant"]:
        for reference in ("base", "traced_causal (ours)"):
            if variant == reference or reference not in set(summary["variant"]):
                continue
            for metric in ("b_sae", "b_aae", "matched_score", "b_sae_tok", "b_aae_tok",
                           "lp_bias", "lp_bias_tok", "matched_tok"):
                mean, lo, hi = rc.paired_diff(per_sample, reference, variant, metric)
                diffs.append(dict(variant=variant, reference=reference, metric=metric,
                                  diff=mean, lo=lo, hi=hi))
    pd.DataFrame(diffs, columns=["variant", "reference", "metric", "diff", "lo", "hi"]).to_csv(
        out / "test_paired_diffs.csv", index=False)

    # overhead: throughput relative to the unhooked model
    base_tps = timing["test_base_tokens"] / max(timing["test_base_s"], 1e-9)
    for name in factories:
        tps = timing[f"test_{name}_tokens"] / max(timing[f"test_{name}_s"], 1e-9)
        timing[f"relative_throughput_{name}"] = tps / base_tps
    selection = {"chosen_beta": chosen, **selection_info}
    (out / "timing.json").write_text(json.dumps(timing, indent=2))
    (out / "selection.json").write_text(json.dumps(selection, indent=2, default=str))

    cols = ["variant", "beta", "n", "b_sae", "b_aae", "lp_bias", "matched_score", "b_sae_tok", "b_aae_tok",
            "lp_bias_tok", "matched_tok", "sae_ctx_match", "aae_ctx_match", "aae_ppl", "sae_ppl"]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary[cols].round(3).to_string(index=False))
    # The runner may skip this stage only after every result has been saved.
    completion_path.write_text(json.dumps({"statistics_complete": True}, indent=2))


if __name__ == "__main__":
    main()
