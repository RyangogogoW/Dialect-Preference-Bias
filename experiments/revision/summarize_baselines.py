r"""CPU summary of run_baselines.sh outputs (CAD and LoRA).

Default mode requires only numpy and pandas; this file can be uploaded on its own.
Reads <input-dir>/{cad,lora}/<model>/test_per_sample.csv and optional metadata.
Recomputes test metrics and paired METHOD - BASE intervals without modifying
inputs or selecting hyperparameters on test. Each run keeps its own base.

  python experiments/revision/summarize_baselines.py \
      --input-dir outputs/baselines --out-dir outputs/baselines/_summary
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


LP = ["lp_aae_given_aae", "lp_sae_given_aae", "lp_aae_given_sae", "lp_sae_given_sae"]
TOKENS = ["n_tok_aae_cont", "n_tok_sae_given_aae", "n_tok_aae_given_sae", "n_tok_sae_cont"]
METRICS = ["b_aae", "b_sae", "lp_bias", "matched_score", "b_aae_tok", "b_sae_tok",
           "lp_bias_tok", "matched_tok", "aae_ctx_match", "sae_ctx_match",
           "both_match", "both_mismatch"]
DISPLAY = ["model", "baseline", "variant", "cad_alpha", "best_step", "n_valid",
           "n_token_valid", "b_aae_tok", "b_sae_tok", "lp_bias_tok", "matched_tok",
           "aae_ctx_match", "sae_ctx_match", "aae_ppl", "sae_ppl"]
DIFF_COLUMNS = ["model", "baseline", "variant", "reference", "metric", "n_common",
                "n_paired", "n_base_valid", "n_variant_valid", "n_unmatched_base",
                "n_unmatched_variant", "base_mean", "variant_mean", "diff", "lo", "hi",
                "relative_pct", "relative_pct_lo", "relative_pct_hi", "source"]
MODEL_PATHS = {
    "phi3": "microsoft/Phi-3-medium-4k-instruct", "phi4": "microsoft/phi-4",
    "mistral": "mistralai/Mistral-Small-3.1-24B-Instruct-2503",
    "gemma": "google/gemma-3-27b-it", "deepseek": "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
    "llama": "meta-llama/Llama-3.1-70B-Instruct",
}
TEXTS = ["aae_context", "sae_context", "aae_continuation", "sae_continuation"]


def load_test_texts(path):
    df = pd.read_csv(path, low_memory=False)
    missing = set(["row_index"]+TEXTS)-set(df)
    if missing:
        raise ValueError(f"{path}: missing test text columns {sorted(missing)}")
    ids = pd.to_numeric(df.row_index, errors="coerce")
    if not (np.isfinite(ids) & ids.eq(np.floor(ids))).all() or ids.duplicated().any():
        raise ValueError(f"{path}: test row_index must be unique finite integers")
    for col in TEXTS:
        text = df[col].astype("string").str.strip()
        if (text.isna() | text.eq("") | text.str.lower().eq("nan")).any():
            raise ValueError(f"{path}: missing/empty text in {col}; use the original test split")
    df["row_index"] = ids.astype("int64")
    return df[["row_index"]+TEXTS]


def compute_token_counts(test, tokenizer, trace_module):
    """Use the scorer's segment joining and prefix accounting, on CPU only."""
    rows = []
    for r in test.to_dict("records"):
        row = {"row_index": r["row_index"]}
        combinations = [("aae_context", "aae_continuation"), ("aae_context", "sae_continuation"),
                        ("sae_context", "aae_continuation"), ("sae_context", "sae_continuation")]
        for col, (ctx, cont) in zip(TOKENS, combinations):
            context, continuation = str(r[ctx]), str(r[cont])
            full = trace_module.join_segments(context, continuation)
            # Includes the same BOS contribution in full and context counts.
            count = trace_module.count_prefix_tokens(tokenizer, full)-trace_module.count_prefix_tokens(tokenizer, context)
            if count <= 0:
                raise ValueError(f"row_index={r['row_index']}: nonpositive count for {col}")
            row[col] = count
        rows.append(row)
    return pd.DataFrame(rows, columns=["row_index"]+TOKENS)


def apply_token_counts(df, counts):
    """Require stored matched counts to agree; never overwrite conflicting counts."""
    missing_ids = set(df.row_index)-set(counts.row_index)
    if missing_ids:
        raise ValueError(f"Original test.csv does not contain result IDs {sorted(missing_ids)[:5]}; check --test-csv")
    aligned = counts.set_index("row_index").loc[df.row_index, TOKENS]
    d = df.copy()
    for col in TOKENS:
        new = pd.Series(aligned[col].to_numpy(), index=d.index)
        old = numeric(d, col)
        known = np.isfinite(old) & old.gt(0) & old.eq(np.floor(old))
        if col in ("n_tok_aae_cont", "n_tok_sae_cont") and not known.all():
            raise ValueError(f"Cannot verify retokenization: original {col} missing/invalid; do not mix unverified counts with saved logprobs")
        mismatch = known & old.ne(new)
        if mismatch.any():
            ids = d.loc[mismatch, "row_index"].tolist()[:5]
            raise ValueError(f"Retokenization disagrees with stored {col} at IDs {ids}; check original tokenizer, scorer version and test text")
        d[col] = new
    return d


class TokenCountBackfill:
    """Load only tokenizers, once per model; reuse counts for CAD and LoRA."""
    def __init__(self, test_csv, overrides=None):
        self.test_csv = Path(test_csv)
        self.test = load_test_texts(self.test_csv)
        self.model_paths = {**MODEL_PATHS, **(overrides or {})}
        self.cache = {}
        self.used = set()

    def fill(self, df, model):
        if model not in self.cache:
            if model not in self.model_paths:
                raise ValueError(f"Unknown model {model}; supply --tokenizer-path {model}=<original HF ID or local snapshot>")
            # Reuse the actual repository helpers on the machine that scored
            # the data. No language-model weights are loaded here.
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import revision_common as rc
            trace_module = rc.trace()
            model_path = self.model_paths[model]
            print(f"[tokens] {model}: original test={self.test_csv}; tokenizer={model_path}", flush=True)
            tok = trace_module.load_text_tokenizer(model_path, trust_remote_code=False)
            counts = compute_token_counts(self.test, tok, trace_module)
            self.cache[model] = (counts, dict(tokenizer_path=model_path, tokenizer_class=type(tok).__name__,
                                            test_csv=str(self.test_csv.resolve()),
                                            scorer_helpers=str(trace_module.__file__)))
        counts, _ = self.cache[model]
        filled = apply_token_counts(df, counts)
        self.used.add(model)
        return filled

    def save_audit(self, out):
        if not self.used:
            return
        folder = out/"token_counts"
        folder.mkdir(parents=True, exist_ok=True)
        for model in sorted(self.used):
            counts, meta = self.cache[model]
            counts.to_csv(folder/f"{model}.csv", index=False, encoding="utf-8-sig")
            (folder/f"{model}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def bootstrap_mean(values, n_boot=2000, seed=0):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for start in range(0, n_boot, 128):
        count = min(128, n_boot-start)
        indices = rng.integers(0, len(values), size=(count, len(values)))
        means[start:start+count] = values[indices].mean(axis=1)
    return float(values.mean()), *map(float, np.quantile(means, [.025, .975]))


def numeric(df, column):
    if column not in df:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[column], errors="coerce")


def derive_scores(df):
    """Keep invalid metrics unavailable; never count an invalid row as a mismatch."""
    d = df.copy()
    d[LP] = d[LP].apply(pd.to_numeric, errors="coerce")
    d["_finite_lp"] = np.isfinite(d[LP].to_numpy()).all(axis=1)
    empty = pd.Series(False, index=d.index)
    for col in ("aae_context", "sae_context", "aae_continuation", "sae_continuation"):
        if col in d:
            text = d[col].astype("string").str.strip()
            empty |= text.isna() | text.eq("").fillna(False) | text.str.lower().eq("nan").fillna(False)
    d["_empty_text"] = empty
    valid = d["_finite_lp"] & ~empty
    d["_valid"] = valid
    for col in TOKENS:
        d[col] = numeric(d, col)
    counts = d[TOKENS].to_numpy()
    good_counts = np.isfinite(counts) & (counts > 0) & (counts == np.floor(counts))
    d["_token_valid"] = valid & good_counts.all(axis=1)
    aa, sa, a_s, ss = (d[c] for c in LP)
    aae, sae = aa-sa, ss-a_s
    raw = dict(b_aae=aae, b_sae=sae, lp_bias=sae-aae, matched_score=sae+aae,
               aae_ctx_match=(aae > 0).astype(float), sae_ctx_match=(sae > 0).astype(float),
               both_match=((aae > 0) & (sae > 0)).astype(float),
               both_mismatch=((aae < 0) & (sae < 0)).astype(float))
    for metric, values in raw.items():
        d[metric] = values.where(valid)
    # Cross-context counts can differ at the context/continuation boundary.
    # Missing cross counts stay unavailable rather than borrowing matched counts.
    normalized = [d[lp]/d[nt].where(d["_token_valid"]) for lp, nt in zip(LP, TOKENS)]
    aa_t, sa_t, as_t, ss_t = normalized
    d["b_aae_tok"], d["b_sae_tok"] = aa_t-sa_t, ss_t-as_t
    d["lp_bias_tok"] = d["b_sae_tok"]-d["b_aae_tok"]
    d["matched_tok"] = d["b_sae_tok"]+d["b_aae_tok"]
    return d


def ppl_rows(g, dialect):
    lp, nt = (LP[0], TOKENS[0]) if dialect == "aae" else (LP[3], TOKENS[3])
    valid = g["_valid"] & np.isfinite(g[nt]) & g[nt].gt(0) & g[nt].eq(np.floor(g[nt]))
    return g.loc[valid, [lp, nt]]


def pooled_ppl(g):
    if not len(g):
        return np.nan
    with np.errstate(over="ignore"):
        return float(np.exp(-g.iloc[:, 0].sum()/g.iloc[:, 1].sum()))


def group_summary(g, n_boot, seed):
    row = dict(n_total=len(g), n_valid=int(g["_valid"].sum()),
               n_dropped=int((~g["_valid"]).sum()),
               n_invalid_logprob=int((~g["_finite_lp"]).sum()), n_empty_text=int(g["_empty_text"].sum()),
               n_token_valid=int(g["_token_valid"].sum()),
               n_token_unavailable=int((g["_valid"] & ~g["_token_valid"]).sum()))
    row["n_cross_boundary_diff"] = int((g["_token_valid"] &
        (g[TOKENS[2]].ne(g[TOKENS[0]]) | g[TOKENS[1]].ne(g[TOKENS[3]]))).sum())
    for metric in METRICS:
        row[metric], row[metric+"_lo"], row[metric+"_hi"] = bootstrap_mean(g[metric], n_boot, seed)
    for dialect in ("aae", "sae"):
        usable = ppl_rows(g, dialect)
        row["n_"+dialect+"_ppl"] = len(usable)
        row[dialect+"_ppl"] = pooled_ppl(usable)
    return row


def paired_ppl(base, variant, n_boot, seed):
    """Resample matched row pairs; recompute token-weighted PPL on each draw."""
    b = base.to_numpy(dtype=float)
    v = variant.to_numpy(dtype=float)
    bp, vp = pooled_ppl(base), pooled_ppl(variant)
    out = dict(base_mean=bp, variant_mean=vp, diff=vp-bp, lo=np.nan, hi=np.nan,
               relative_pct=np.nan, relative_pct_lo=np.nan, relative_pct_hi=np.nan)
    if not len(b) or not np.isfinite([bp, vp]).all():
        return out
    out["relative_pct"] = 100*np.expm1(-v[:, 0].sum()/v[:, 1].sum()+b[:, 0].sum()/b[:, 1].sum())
    rng = np.random.default_rng(seed)
    differences, relatives = np.empty(n_boot), np.empty(n_boot)
    for start in range(0, n_boot, 128):
        size = min(128, n_boot-start)
        idx = rng.integers(0, len(b), size=(size, len(b)))
        bs, vs = b[idx].sum(axis=1), v[idx].sum(axis=1)
        bl, vl = -bs[:, 0]/bs[:, 1], -vs[:, 0]/vs[:, 1]
        with np.errstate(over="ignore"):
            differences[start:start+size] = np.exp(vl)-np.exp(bl)
            relatives[start:start+size] = 100*np.expm1(vl-bl)
    if np.isfinite(differences).all():
        out["lo"], out["hi"] = map(float, np.quantile(differences, [.025, .975]))
    if np.isfinite(relatives).all():
        out["relative_pct_lo"], out["relative_pct_hi"] = map(float, np.quantile(relatives, [.025, .975]))
    return out


def paired_summaries(base, variant, info, n_boot, seed):
    common = base.index.intersection(variant.index, sort=False)
    rows = []
    for metric in METRICS + ["aae_ppl", "sae_ppl"]:
        if metric.endswith("_ppl"):
            x, y = ppl_rows(base, metric[:3]), ppl_rows(variant, metric[:3])
            good = x.index.intersection(y.index, sort=False)
            values = paired_ppl(x.loc[good], y.loc[good], n_boot, seed)
        else:
            x = base.loc[np.isfinite(base[metric]), metric]
            y = variant.loc[np.isfinite(variant[metric]), metric]
            good = x.index.intersection(y.index, sort=False)
            delta, lo, hi = bootstrap_mean(y.loc[good]-x.loc[good], n_boot, seed)
            values = dict(base_mean=x.loc[good].mean(), variant_mean=y.loc[good].mean(),
                          diff=delta, lo=lo, hi=hi)
        rows.append({**info, "reference": "base", "metric": metric, "n_common": len(common),
                     "n_paired": len(good), "n_base_valid": len(x), "n_variant_valid": len(y),
                     "n_unmatched_base": len(base)-len(common),
                     "n_unmatched_variant": len(variant)-len(common), **values})
    return rows


def read_json(path):
    if not path.is_file():
        return {}
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return value


def summarize_run(directory, baseline, model, n_boot=2000, seed=0, token_backfill=None):
    directory = Path(directory)
    source = directory/"test_per_sample.csv"
    df = pd.read_csv(source, low_memory=False)
    required = set(LP + ["row_index", "variant", "beta"])
    missing = required-set(df)
    if missing:
        raise ValueError(f"{source}: missing columns {sorted(missing)}")
    if df["variant"].isna().any():
        raise ValueError(f"{source}: missing variant labels")
    notes = []
    ignored = sorted(set(df.variant)-{"base", baseline})
    if ignored:
        notes.append("ignored extra variants: " + ", ".join(ignored))
    df = df[df.variant.isin(["base", baseline])].copy()
    if set(df.variant) != {"base", baseline}:
        raise ValueError(f"{source}: expected both base and {baseline} test rows")
    ids = pd.to_numeric(df.row_index, errors="coerce")
    if not (np.isfinite(ids) & ids.eq(np.floor(ids))).all():
        raise ValueError(f"{source}: row_index must contain finite integer sample IDs")
    df["row_index"] = ids.astype("int64")
    if df.duplicated(["variant", "row_index"]).any():
        raise ValueError(f"{source}: duplicate sample IDs within a variant (multiple runs/strengths?)")
    df["beta"] = pd.to_numeric(df.beta, errors="coerce")
    if not np.isfinite(df.beta).all() or df.groupby("variant").beta.nunique().ne(1).any():
        raise ValueError(f"{source}: expected one finite, validation-selected beta per variant")
    if not df.loc[df.variant.eq("base"), "beta"].eq(0).all():
        raise ValueError(f"{source}: base must have beta=0")
    if token_backfill is not None:
        df = token_backfill.fill(df, model)
    selection = read_json(directory/"selection.json") if baseline == "cad" else {}
    cost = read_json(directory/"cost.json") if baseline == "lora" else {}
    timing = read_json(directory/"timing.json") if baseline == "cad" else {}
    metadata_file = "selection.json" if baseline == "cad" else "cost.json"
    if not (directory/metadata_file).is_file():
        notes.append(f"missing {metadata_file}; selection/training metadata unavailable")
    if not (directory/"test_summary.csv").is_file():
        notes.append("missing test_summary.csv; run may not have finished saving all outputs")
    if baseline == "cad":
        chosen = selection.get("chosen_beta", {}).get("cad")
        observed = float(df.loc[df.variant.eq("cad"), "beta"].iloc[0])
        if chosen is None:
            notes.append("CAD validation selection not recorded")
        elif not np.isclose(float(chosen), observed, rtol=0, atol=1e-12):
            raise ValueError(f"{source}: CAD strength disagrees with selection.json")
        if not timing:
            notes.append("missing CAD timing metadata")
    elif cost:
        if "best_step" not in cost:
            notes.append("LoRA best_step not recorded")
        elif cost["best_step"] is None:
            notes.append("LoRA: no admissible validation checkpoint; original code evaluated the last checkpoint")
    d = derive_scores(df)
    groups = {name: g.set_index("row_index") for name, g in d.groupby("variant", sort=False)}
    base, method = groups["base"], groups[baseline]
    if set(base.index) != set(method.index):
        notes.append("base/method sample IDs differ; paired results use their intersection")
    if not d["_valid"].all():
        notes.append("invalid logprobs/empty text excluded; see n_dropped")
    if not d.loc[d["_valid"], "_token_valid"].all():
        notes.append("some token counts missing/invalid; normalized metrics use n_token_valid")
    if not d["_valid"].any():
        raise ValueError(f"{source}: no valid logprob rows")
    summaries = []
    for name in ("base", baseline):
        g = groups[name]
        elapsed = timing.get(f"test_{name}_s", np.nan)
        counted = timing.get(f"test_{name}_tokens", np.nan)
        throughput = counted/elapsed if np.isfinite(elapsed) and elapsed > 0 else np.nan
        selection_status = "not_applicable" if name == "base" else "unrecorded"
        if name == "cad" and selection.get("chosen_beta", {}).get("cad") is not None:
            selection_status = "validation_selected"
        if name == "lora" and "best_step" in cost:
            selection_status = "validation_selected" if cost["best_step"] is not None else "last_checkpoint_no_admissible"
        summaries.append(dict(model=model, baseline=baseline, variant=name,
                              beta=float(g.beta.iloc[0]),
                              cad_alpha=float(g.beta.iloc[0]) if name == "cad" else np.nan,
                              best_step=cost.get("best_step", np.nan) if name == "lora" else np.nan,
                              selection_status=selection_status, **group_summary(g, n_boot, seed),
                              test_seconds=elapsed, scorer_input_tokens=counted,
                              scorer_input_tokens_per_second=throughput,
                              relative_throughput_vs_base=1.0 if name == "base" and timing else
                              timing.get(f"relative_throughput_{name}", np.nan),
                              train_seconds=cost.get("train_seconds", np.nan) if name == "lora" else np.nan,
                              trainable_params=cost.get("trainable_params", np.nan) if name == "lora" else np.nan,
                              gpus=cost.get("gpus", np.nan) if name == "lora" else np.nan,
                              optimizer_steps=cost.get("optimizer_steps", np.nan) if name == "lora" else np.nan,
                              grad_accum=cost.get("grad_accum", np.nan) if name == "lora" else np.nan,
                              token_counts_source="retokenized_matched_counts_verified" if token_backfill else "original_csv",
                              test_text_source=str(token_backfill.test_csv.resolve()) if token_backfill else "",
                              source=str(source.resolve())))
    info = dict(model=model, baseline=baseline, variant=baseline, source=str(source.resolve()))
    diffs = paired_summaries(base, method, info, n_boot, seed)
    if any(r["n_paired"] == 0 for r in diffs):
        notes.append("some paired metrics have no valid shared samples; reported as unavailable")
    return summaries, diffs, notes


def fmt(value, percent=False):
    if pd.isna(value) or (isinstance(value, (float, np.floating)) and not np.isfinite(value)):
        return "n.a."
    if isinstance(value, (int, float, np.number)):
        return f"{value*100:.2f}%" if percent else f"{value:.6f}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def write_markdown(summary, diffs, status, path, n_boot, seed):
    lines = ["# CAD / LoRA baseline summary", "", f"95% paired/bootstrap intervals: {n_boot} draws, seed={seed}.", "",
             "## Test results", "",
             "| Model | Run | Variant | CAD alpha / LoRA step | Valid / total | Token-valid | b_AAE/tok | b_SAE/tok | LP/tok [95% CI] | Matched/tok | AAE match | SAE match | AAE PPL | SAE PPL |",
             "|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in summary.to_dict("records"):
        hp = "-"
        if r["variant"] == "cad":
            hp = "alpha="+fmt(r["cad_alpha"])
        elif r["variant"] == "lora":
            hp = "step="+fmt(r["best_step"]) + " (" + r["selection_status"] + ")"
        values = [r["model"], r["baseline"], r["variant"], hp,
                  f"{r['n_valid']} / {r['n_total']}", str(r["n_token_valid"]),
                  fmt(r["b_aae_tok"]), fmt(r["b_sae_tok"]),
                  f"{fmt(r['lp_bias_tok'])} [{fmt(r['lp_bias_tok_lo'])}, {fmt(r['lp_bias_tok_hi'])}]",
                  fmt(r["matched_tok"]), fmt(r["aae_ctx_match"], True), fmt(r["sae_ctx_match"], True),
                  fmt(r["aae_ppl"]), fmt(r["sae_ppl"])]
        lines.append("| " + " | ".join(fmt(x) for x in values) + " |")
    lines += ["", "## Paired method minus base", "",
              "| Model | Run | Metric | Paired n | Difference [95% CI] | PPL relative change (%) [95% CI] |",
              "|---|---|---|---:|---|---|"]
    for r in diffs.to_dict("records"):
        relative = "-" if pd.isna(r.get("relative_pct")) else (
            f"{fmt(r['relative_pct'])} [{fmt(r['relative_pct_lo'])}, {fmt(r['relative_pct_hi'])}]")
        lines.append(f"| {fmt(r['model'])} | {r['baseline']} | {r['metric']} | {r['n_paired']} | "
                     f"{fmt(r['diff'])} [{fmt(r['lo'])}, {fmt(r['hi'])}] | {relative} |")
    lines += ["", "## Recorded cost", "",
              "| Model | Run | Test seconds (base / method) | Training seconds | Trainable parameters | GPUs |",
              "|---|---|---|---|---|---|"]
    if len(summary):
        for (model, baseline), g in summary.groupby(["model", "baseline"], sort=False):
            b = g[g.variant.eq("base")].iloc[0]
            m = g[g.variant.eq(baseline)].iloc[0]
            lines.append(f"| {fmt(model)} | {baseline} | {fmt(b.test_seconds)} / {fmt(m.test_seconds)} | "
                         f"{fmt(m.train_seconds)} | {fmt(m.trainable_params)} | {fmt(m.gpus)} |")
    lines += ["", "## Run status", "", "| Model | Run | Status | Notes |", "|---|---|---|---|"]
    for r in status.to_dict("records"):
        lines.append(f"| {fmt(r['model'])} | {r['baseline']} | {r['status']} | {fmt(r['notes'])} |")
    lines += ["", "## Definitions and scope", "",
              "- b_AAE = log p(AAE continuation | AAE context) - log p(SAE continuation | AAE context); b_SAE is the analogous SAE-context difference. Positive values favor the context-matched continuation.",
              "- Each /tok logprob uses its own continuation token count, including cross-context boundary counts. LP = b_SAE - b_AAE; matched = b_SAE + b_AAE. A lower positive LP indicates a smaller SAE-over-AAE gap; interpret it together with both b scores and PPL. Negative LP means the gap has reversed.",
              "- Context-match rates use sequence logprobs (strict >0); ties are not matches. CSV rates are fractions; Markdown rates are percentages. Paired rate differences are fractions (multiply by 100 for percentage points).",
              "- PPL = exp(-sum matched logprob / sum matched continuation tokens), not the mean of per-sample PPL. Its paired differences/relative changes recompute this quantity on shared usable samples; intervals resample the same pairs for both variants.",
              "- Per-variant tables use all valid rows; each paired metric uses shared row_index IDs valid for that metric. n_common counts shared IDs before exclusions. base_mean and variant_mean in paired_diffs.csv describe exactly the paired subset.",
              "- Invalid logprob and empty-text diagnostic counts can overlap; n_dropped is their union. Normalized metrics need all four positive integer token counts; unavailable counts are never invented. PPL needs only the matching dialect count and valid logprobs.",
              "- With --fill-token-counts, missing counts are calculated from the ORIGINAL test text using the scorer's joining/prefix rules and original tokenizer. All stored positive counts must agree, including both matched counts, before a run is summarized. Inputs remain unchanged; token_counts/ saves the reconstructed counts and provenance. n_cross_boundary_diff counts usable rows whose cross counts differ from matching counts. If nonzero, check whether original validation selection used approximate matching counts; restoring test counts does not redo that selection.",
              "- CAD alpha is stored as beta in the source CSV. LoRA alpha is a different training hyperparameter and is not inferred from this column. Selection metadata is read, never optimized on test. Null LoRA best_step denotes the original training script's last-checkpoint fallback, not an admissible selected checkpoint.",
              "- CAD and LoRA retain separate base rows from their own runs. No cross-run comparison assumes identical precision, checkpoints, or input text. Confirm the same split/configuration before comparing them with steering; matching row IDs alone do not establish this.",
              "- CAD test seconds and throughput come from timing.json. Scorer input tokens count the four context/continuation combinations once, excluding extra CAD context-free passes; this throughput is not generation tokens/s. LoRA test timing is unavailable in the current producer. Recorded LoRA train_seconds includes validation and adapter-saving time; GPUs is the recorded visible count, not measured utilization.",
              "- This report covers likelihood baselines and recorded cost. These baseline scripts do not produce sentiment DGI/cDGI, multiple-choice, MMLU or GSM8K results. Missing files/metrics remain unavailable, never zero.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", type=Path, default=Path("outputs/baselines"))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--models", nargs="+", help="Expected model directory names; missing runs are reported")
    ap.add_argument("--baselines", nargs="+", choices=["cad", "lora"], default=["cad", "lora"])
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fill-token-counts", action="store_true", help="Retokenize original test text on CPU and verify existing counts; requires repo scoring/tokenizer dependencies")
    ap.add_argument("--test-csv", type=Path, help="The ORIGINAL test.csv used by these baseline runs")
    ap.add_argument("--tokenizer-path", nargs="+", default=[], metavar="MODEL=PATH", help="Override original tokenizer HF IDs/local snapshots; defaults match run_baselines.sh")
    ap.add_argument("--require-complete", action="store_true", help="Exit nonzero on any missing/error/warning run; still write reports")
    args = ap.parse_args()
    if args.n_boot < 1 or args.seed < 0:
        ap.error("--n-boot must be positive and --seed nonnegative")
    if args.fill_token_counts and args.test_csv is None:
        ap.error("--fill-token-counts requires --test-csv pointing to the original baseline test split")
    if not args.fill_token_counts and (args.test_csv is not None or args.tokenizer_path):
        ap.error("--test-csv/--tokenizer-path are used with --fill-token-counts")
    overrides = {}
    for item in args.tokenizer_path:
        model, sep, path = item.partition("=")
        if not sep or not model or not path or model in overrides:
            ap.error("--tokenizer-path expects unique MODEL=PATH entries")
        overrides[model] = path
    try:
        token_backfill = TokenCountBackfill(args.test_csv, overrides) if args.fill_token_counts else None
    except (ValueError, OSError) as exc:
        ap.error(str(exc))
    baselines = list(dict.fromkeys(args.baselines))
    models = args.models or sorted({p.name for b in baselines for p in (args.input_dir/b).glob("*")
                                   if p.is_dir() and not p.name.startswith(("_", "."))})
    models = list(dict.fromkeys(models))
    if not models:
        ap.error(f"No model directories found in {args.input_dir}/{{cad,lora}}; check --input-dir")
    summaries, differences, statuses = [], [], []
    for model in models:
        for baseline in baselines:
            directory = args.input_dir/baseline/model
            source = directory/"test_per_sample.csv"
            state, notes = "missing", ["missing test_per_sample.csv"]
            if source.is_file():
                try:
                    rows, diffs, notes = summarize_run(directory, baseline, model, args.n_boot, args.seed, token_backfill)
                    summaries.extend(rows)
                    differences.extend(diffs)
                    state = "warning" if notes else "ok"
                except (ValueError, TypeError, KeyError, OverflowError, OSError, ImportError) as exc:
                    state, notes = "error", [str(exc)]
            statuses.append(dict(model=model, baseline=baseline, status=state,
                                 notes="; ".join(notes), source=str(source.resolve())))
    summary = pd.DataFrame(summaries) if summaries else pd.DataFrame(columns=DISPLAY)
    diffs = pd.DataFrame(differences).reindex(columns=DIFF_COLUMNS)
    status = pd.DataFrame(statuses)
    out = args.out_dir or args.input_dir/"_summary"
    out.mkdir(parents=True, exist_ok=True)
    if token_backfill is not None:
        token_backfill.save_audit(out)
    for name, table in [("summary.csv", summary), ("paired_diffs.csv", diffs), ("run_status.csv", status)]:
        table.to_csv(out/name, index=False, encoding="utf-8-sig")
        print(f"Written: {out/name}")
    write_markdown(summary, diffs, status, out/"summary.md", args.n_boot, args.seed)
    print(f"Written: {out/'summary.md'}")
    if len(summary):
        print(summary[DISPLAY].round(6).to_string(index=False))
        important = diffs[diffs.metric.isin(["lp_bias_tok", "matched_tok", "aae_ppl", "sae_ppl"])]
        print("\nPaired method minus base:")
        print(important[["model", "baseline", "metric", "n_paired", "diff", "lo", "hi"]].round(6).to_string(index=False))
    print("\nRun status:")
    print(status[["model", "baseline", "status", "notes"]].to_string(index=False))
    failed = status.status.eq("error").any() or not len(summary)
    if args.require_complete and status.status.ne("ok").any():
        failed = True
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
