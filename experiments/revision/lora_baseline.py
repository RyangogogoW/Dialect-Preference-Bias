"""LoRA fine-tuning baseline with the same white-box access as steering.

Trains a LoRA adapter on the DIRECTION split only (the same pairs steering uses
to build its vectors) with a language-modelling loss on dialect-MATCHED
continuations (AAE->AAE and SAE->SAE), selects the checkpoint on validation
with the same criterion as steering, and scores the test split with the same
scorer.  Training cost (GPU-seconds, trainable parameters) is recorded so the
paper can put steering's zero-training cost in context.

  python experiments/revision/lora_baseline.py --model-path microsoft/phi-4 \
      --direction-csv outputs/splits/direction.csv --val-csv outputs/splits/validation.csv \
      --test-csv outputs/splits/test.csv --out-dir outputs/revision/lora/phi4
  (add --load-in-4bit for 70B)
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


def training_pairs(df):
    for _, r in df.iterrows():
        yield str(r["aae_context"]), str(r["aae_continuation"])
        yield str(r["sae_context"]), str(r["sae_continuation"])


def encode_pair(tok, ctx, cont, device):
    import torch
    full = rc.trace().join_segments(ctx, cont)
    enc = rc.trace().tokenize_text(tok, full)
    ids = enc["input_ids"].to(device)
    start = rc.trace().count_prefix_tokens(tok, ctx)
    labels = ids.clone()
    labels[:, :start] = -100
    return ids, labels


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--direction-csv", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--test-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=int, default=16)
    ap.add_argument("--target-modules", default="q_proj,v_proj")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=400, help="optimizer steps")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--max-val-rows", type=int, default=300)
    ap.add_argument("--max-test-rows", type=int, default=None)
    ap.add_argument("--max-sae-ppl-increase", type=float, default=0.05)
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = rc.trace().load_text_tokenizer(args.model_path, trust_remote_code=False)
    kw = {"low_cpu_mem_usage": True, "device_map": "auto", "torch_dtype": "auto"}
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
    model, _ = rc.trace().load_text_generation_model(args.model_path, model_kwargs=kw)
    spec = rc.trace().resolve_trace_spec(model)
    device = model.get_input_embeddings().weight.device

    cfg = LoraConfig(r=args.rank, lora_alpha=args.alpha, lora_dropout=0.05,
                     target_modules=args.target_modules.split(","), task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    dir_df = rc.load_rows(args.direction_csv).sample(frac=1, random_state=args.seed)
    val_ex = rc.build_examples(rc.load_rows(args.val_csv, max_rows=args.max_val_rows), tok, device)
    test_ex = rc.build_examples(rc.load_rows(args.test_csv, max_rows=args.max_test_rows), tok, device)

    def evaluate(examples, name):
        model.eval()
        r = rc.score_examples(model, tok, spec, device, examples, rc.Intervention(name))
        model.train()
        return r

    with model.disable_adapter():
        base = rc.score_examples(model, tok, spec, device, val_ex, rc.Intervention("base"))
    base_sae_ppl = rc.summarize(base, n_boot=100).iloc[0]["sae_ppl"]

    log, best = [], (-np.inf, None)
    step, micro, t0 = 0, 0, time.perf_counter()
    model.train()
    pairs = list(training_pairs(dir_df))
    from tqdm import tqdm
    bar = tqdm(total=args.max_steps, desc="LoRA steps", dynamic_ncols=True)
    while step < args.max_steps:
        for ctx, cont in pairs:
            ids, labels = encode_pair(tok, ctx, cont, device)
            loss = model(input_ids=ids, labels=labels).loss / args.grad_accum
            loss.backward()
            micro += 1
            if micro % args.grad_accum:
                continue
            opt.step()
            opt.zero_grad()
            step += 1
            bar.update(1)
            bar.set_postfix(loss=float(loss.item() * args.grad_accum))
            if step % args.eval_every == 0 or step == args.max_steps:
                r = evaluate(val_ex, f"lora_step{step}")
                s = rc.summarize(r, n_boot=100).iloc[0].to_dict()
                d = rc.add_context_scores(r)
                score = float((d["b_sae_tok"] + d["b_aae_tok"]).mean())
                ok = s["sae_ppl"] <= base_sae_ppl * (1 + args.max_sae_ppl_increase)
                log.append({**s, "step": step, "matched_tok": score, "admissible": ok,
                            "train_seconds": time.perf_counter() - t0})
                print(log[-1])
                if ok and score > best[0]:
                    best = (score, step)
                    model.save_pretrained(out / "best_adapter")
            if step >= args.max_steps:
                break
    bar.close()
    train_s = time.perf_counter() - t0
    pd.DataFrame(log).to_csv(out / "validation_log.csv", index=False)

    if best[1] is None:
        print("No admissible checkpoint (SAE perplexity constraint); evaluating the last one.")
    else:
        model.load_adapter(str(out / "best_adapter"), adapter_name="best")
        model.set_adapter("best")
    model.eval()
    res = [rc.score_examples(model, tok, spec, device, test_ex, rc.Intervention("lora"))]
    with model.disable_adapter():
        res.insert(0, rc.score_examples(model, tok, spec, device, test_ex, rc.Intervention("base")))
    per = pd.concat(res, ignore_index=True)
    per.to_csv(out / "test_per_sample.csv", index=False)
    rc.summarize(per).to_csv(out / "test_summary.csv", index=False)
    (out / "cost.json").write_text(json.dumps({
        "trainable_params": int(n_train), "train_seconds": train_s, "best_step": best[1],
        "gpus": torch.cuda.device_count(), "optimizer_steps": step, "grad_accum": args.grad_accum}, indent=2))
    print(rc.summarize(per)[["variant", "b_sae", "b_aae", "lp_bias", "matched_score", "aae_ppl", "sae_ppl"]])


if __name__ == "__main__":
    main()
