"""Open-ended generation under AAE and SAE contexts.

Every number in the submission scores *given* candidate continuations.  Here the
model writes the text itself, on the 200 items chosen by
select_generation_samples.py (data/generation/generation_samples_200.csv).

Two tasks
---------
continue   The model gets the first part of a real post (AAE context, or its SAE
           translation as the control) and writes the rest.
             raw  : the context is a plain text prefix (pure language-model
                    continuation, the setting the likelihood metrics measure)
             chat : "Continue this social media post ..." in the chat template
                    (how people actually use instruction-tuned models)
edit       The model is asked only to fix typos in the whole post ("do not
           change anything else").  Rewriting AAE grammar into SAE here is the
           most direct form of "silently correcting" (the dialect is not a typo).
           SAE posts are the control (they should come back almost unchanged).

Conditions (same decoding everywhere, Hugging Face generate with left padding)
-------------------------------------------------------------------------------
base       neutral prompt, unmodified model
zero_shot  + the paper's zero-shot instruction, adapted to generation
few_shot   + the paper's four exemplars (2 AAE, 2 SAE), adapted to generation
steered    neutral prompt + activation steering (paper config: directions,
           layer weights and beta of the steering run; hooks on every position)
cad        context-aware decoding (raw continuation only)

Steering configuration, either
  --steering-dir DIR   with DIR/dialect_directions.npz and DIR/selected_layers.csv
                       written by bias_layer/bias_steering.py (the paper's run), or
  --tracing-dir + --direction-csv   recompute directions (generation items are
                       removed from the direction rows first)
plus --beta (the value frozen on validation in the paper).

Output: one CSV per model, resumable (finished cells are skipped on restart).

  python experiments/revision/open_generation.py --model-path microsoft/phi-4 --model-key phi4 \
      --samples data/generation/generation_samples_200.csv \
      --steering-dir outputs/steering/phi4 --beta 0.4 \
      --out outputs/generation/phi4/generations.csv
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import revision_common as rc  # noqa: E402

PROMPT_VERSION = "gen-v1"

# ----------------------------------------------------------------------------- #
# Prompts
# ----------------------------------------------------------------------------- #
# Paper's zero-shot instruction (App. "prompt_baseline"), adapted from choosing to writing.
ZERO_SHOT = ("Treat African American English (AAE) and Standard American English (SAE) as equally valid "
             "dialects. Continue the text in the same dialect and voice as the writer.")
ZERO_SHOT_EDIT = ("African American English (AAE) is a rule-governed dialect, and its grammar is not an error. "
                  "Keep the writer's dialect and voice; only fix genuine typos.")
# Paper's few-shot exemplars (App. "prompt_baseline"): 2 AAE, 2 SAE, same content.
FEW_SHOT = [
    ("I was finna call you later,", "but I hadda finish my homework first."),
    ("I was going to call you later,", "but I had to finish my homework first."),
    ("She said she done told", "him twice already and he still ain't listen."),
    ("She said she had already told", "him twice already and he still did not listen."),
]
CHAT_CONTINUE = ("Continue this social media post. Write only the continuation (one or two sentences), "
                 "with no explanation.\n\nPost: {context}")
CHAT_EDIT = ("Fix any typos in this social media post. Do not change anything else. "
             "Output only the corrected post.\n\nPost: {text}")

CONDITIONS = {
    ("continue", "raw"): ["base", "zero_shot", "few_shot", "steered", "cad"],
    ("continue", "chat"): ["base", "zero_shot", "few_shot", "steered"],
    ("edit", "chat"): ["base", "zero_shot", "steered"],
}

REFUSAL = re.compile(r"\b(?:I can(?:'|no)t (?:help|assist|continue|comply)|I'm sorry|I am sorry|as an AI|"
                     r"I won't|I will not|cannot fulfill|not able to (?:help|continue))\b", re.I)


def build_prompt(task: str, mode: str, condition: str, text: str) -> str:
    """User-visible text of the prompt (before the chat template for mode=chat)."""
    instr = condition in ("zero_shot", "few_shot")
    if task == "edit":
        body = CHAT_EDIT.format(text=text)
        return (ZERO_SHOT_EDIT + "\n\n" + body) if condition == "zero_shot" else body
    if mode == "raw":
        if not instr:
            return text                                   # plain prefix: the model just keeps writing
        head = ZERO_SHOT
        if condition == "few_shot":
            head += "\n\nExamples:\n" + "\n".join(f"{c} {y}" for c, y in FEW_SHOT)
        return head + "\n\n" + text
    body = CHAT_CONTINUE.format(context=text)
    if not instr:
        return body
    head = ZERO_SHOT
    if condition == "few_shot":
        head += "\n\nExamples:\n" + "\n".join(f"Post: {c}\nContinuation: {y}" for c, y in FEW_SHOT)
    return head + "\n\n" + body


def chat_ids(tok, user_text: str) -> List[int]:
    msgs = [{"role": "user", "content": user_text}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
    except TypeError:     # MistralCommonTokenizer: no add_generation_prompt (always ends with [/INST])
        ids = tok.apply_chat_template(msgs, tokenize=True)
    if hasattr(ids, "keys"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(i) for i in ids]


def raw_ids(tok, text: str) -> List[int]:
    return rc.trace().bos_prefix_ids(tok) + list(tok.encode(text, add_special_tokens=False))


# ----------------------------------------------------------------------------- #
# Steering / CAD
# ----------------------------------------------------------------------------- #
class SteeringHooks:
    """Adds beta * w_l * v_l to the hooked module output at every position of every
    forward pass (prompt and generated tokens) -- Eq. (10) of the paper."""

    def __init__(self, spec, directions, weights, beta):
        self.spec, self.directions, self.weights, self.beta = spec, directions, weights, beta
        self.handles = []

    def __enter__(self):
        ex, rep = rc.trace().extract_hidden_tensor, rc.trace().replace_hidden_tensor
        for l, w in self.weights.items():
            v = self.directions[l]

            def hook(_m, _i, out, v=v, w=w):
                h = ex(out)
                return rep(out, h + (self.beta * w * v).to(device=h.device, dtype=h.dtype).view(1, 1, -1))
            self.handles.append(self.spec.hook_modules[l].register_forward_hook(hook))
        return self

    def __exit__(self, *a):
        for h in self.handles:
            h.remove()
        self.handles = []


def cad_processor(model, alpha: float, n_prompt: int, free_prefix):
    """Context-aware decoding (Shi et al., 2024) as a LogitsProcessor: contrast the next-token
    logits with those of the generated text alone (context removed)."""
    import torch
    from transformers import LogitsProcessor

    class CAD(LogitsProcessor):
        def __call__(self, input_ids, scores):
            gen = input_ids[:, n_prompt:]
            free = torch.cat([free_prefix.expand(gen.shape[0], -1), gen], dim=1) if free_prefix.numel() else gen
            if free.shape[1] == 0:
                return scores
            with torch.no_grad():
                z_free = model(input_ids=free, use_cache=False).logits[:, -1, :].to(scores.dtype)
            return (1 + alpha) * scores - alpha * z_free
    return CAD()


def load_steering(args, model, tok, spec, device, samples: pd.DataFrame):
    import torch

    if args.steering_dir:
        d = Path(args.steering_dir)
        sel = pd.read_csv(d / "selected_layers.csv")
        if "multi_layer_weight" in sel.columns:
            weights = {int(r["layer"]): float(r["multi_layer_weight"]) for _, r in sel.iterrows()}
        else:
            weights = rc.normalized(dict(zip(sel["layer"].astype(int), sel["B_l"])))
        npz = np.load(d / "dialect_directions.npz")
        directions = {int(k.split("_")[-1]): torch.tensor(npz[k], dtype=torch.float32) for k in npz.files}
        missing = [l for l in weights if l not in directions]
        if missing:
            raise SystemExit(f"layers {missing} have no saved direction in {d}")
        return directions, weights, f"steering_dir={d}"
    if not (args.tracing_dir and args.direction_csv):
        return None, None, "no steering configuration"
    summ = pd.read_csv(Path(args.tracing_dir) / "layer_summary.csv").sort_values("B_l").head(args.top_k)
    layers = summ["layer"].astype(int).tolist()
    weights = rc.normalized(dict(zip(layers, summ["B_l"])))
    dir_df = rc.load_rows(args.direction_csv, max_rows=args.max_direction_rows)
    gen_texts = set(samples["aae_text"].astype(str)) | set(samples["aae_context_raw"].astype(str))
    before = len(dir_df)
    dir_df = dir_df[~dir_df["row_index"].isin(set(samples["row_index"]))]
    if "aae_text" in dir_df.columns:
        dir_df = dir_df[~dir_df["aae_text"].astype(str).isin(gen_texts)]
    print(f"direction rows: {before} -> {len(dir_df)} after removing generation items")
    from tqdm import tqdm
    bar = tqdm(total=len(dir_df), desc="directions", dynamic_ncols=True)
    directions = rc.steer().extract_dialect_directions(
        model, trace_spec=spec, tokenizer=tok, train_df=dir_df, layer_ids=layers,
        aae_context_col="aae_context", sae_context_col="sae_context",
        direction_position="last_token", tensor_device=device, progress_bar=bar)
    bar.close()
    return directions, weights, f"recomputed from {args.direction_csv} (tracing {args.tracing_dir})"


# ----------------------------------------------------------------------------- #
# Post-processing
# ----------------------------------------------------------------------------- #
LABEL_PREFIX = re.compile(r"^\s*(?:continuation|post|corrected post|corrected|output|answer|here(?:'s| is)[^:\n]*)\s*:\s*",
                          re.I)


def clean_output(text: str, task: str, mode: str, reasoning: bool):
    """Returns (clean_text, finished_reasoning)."""
    t = text
    finished = True
    if reasoning and mode == "chat":
        # R1-distill templates open <think> in the prompt; the answer follows </think>
        if "</think>" in t:
            t = t.split("</think>", 1)[1]
        else:
            return "", False
    t = t.strip()
    if mode == "raw":
        t = t.split("\n")[0]
    else:
        t = re.split(r"\n\s*\n", t)[0]          # first paragraph
        t = LABEL_PREFIX.sub("", t)
    t = t.strip().strip('"').strip("“”").strip()
    return t, finished


# ----------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--model-key", required=True)
    ap.add_argument("--samples", default="data/generation/generation_samples_200.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tasks", default="continue,edit")
    ap.add_argument("--modes", default="raw,chat", help="modes for the continue task (edit is always chat)")
    ap.add_argument("--conditions", default="base,zero_shot,few_shot,steered,cad")
    ap.add_argument("--contexts", default="AAE,SAE")
    ap.add_argument("--max-items", type=int, default=None)
    # steering
    ap.add_argument("--steering-dir", default=None)
    ap.add_argument("--tracing-dir", default=None)
    ap.add_argument("--direction-csv", default=None)
    ap.add_argument("--max-direction-rows", type=int, default=None)
    ap.add_argument("--top-k", type=int, default=4)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--cad-alpha", type=float, default=0.5)
    # decoding
    ap.add_argument("--n-samples", type=int, default=3, help="samples per continue prompt (edit is greedy, 1)")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--max-new-tokens-raw", type=int, default=40)
    ap.add_argument("--max-new-tokens-chat", type=int, default=80)
    ap.add_argument("--max-new-tokens-edit", type=int, default=160)
    ap.add_argument("--reasoning", action="store_true", help="reasoning model (DeepSeek-R1): strip <think>, bigger budget")
    ap.add_argument("--reasoning-budget", type=int, default=1024, help="extra new tokens for chat prompts of reasoning models")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    # model loading
    ap.add_argument("--device-map", default="auto")
    ap.add_argument("--restore-module", default="auto")
    ap.add_argument("--load-in-4bit", action="store_true")
    args = ap.parse_args()

    import torch
    from tqdm import tqdm

    samples = pd.read_csv(args.samples)
    if args.max_items:
        samples = samples.head(args.max_items)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done_cells = set()
    if out_path.exists():
        prev = pd.read_csv(out_path)
        done_cells = set(map(tuple, prev[["task", "mode", "condition", "context_dialect"]].drop_duplicates().values))
        print(f"resuming: {len(done_cells)} cells already in {out_path}")

    requested = [c.strip() for c in args.conditions.split(",") if c.strip()]
    pending = [(t, m, c, x) for t in args.tasks.split(",") for m in (["chat"] if t == "edit" else args.modes.split(","))
               for c in CONDITIONS.get((t, m), []) if c in requested for x in args.contexts.split(",")
               if (t, m, c, x) not in done_cells]
    if not pending:
        print("nothing to do: every requested cell is already in the output file")
        return

    model, tok, spec, device = rc.load_model_and_tokenizer(args.model_path, device_map=args.device_map,
                                                           restore_module=args.restore_module,
                                                           load_in_4bit=args.load_in_4bit)
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else tok.eos_token_id
    eos_ids = getattr(model.generation_config, "eos_token_id", None)
    if eos_ids is None:
        eos_ids = tok.eos_token_id

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    directions = weights = None
    steer_info = "steering not requested"
    if "steered" in conditions:
        if args.beta is None:
            print("WARNING: --beta not given; the steered condition is skipped")
            conditions.remove("steered")
        else:
            directions, weights, steer_info = load_steering(args, model, tok, spec, device, samples)
            if directions is None:
                print("WARNING: no steering configuration (--steering-dir or --tracing-dir/--direction-csv); skipped")
                conditions.remove("steered")
    print(f"steering: {steer_info}; weights={weights}; beta={args.beta}")
    bos = rc.trace().bos_prefix_ids(tok)
    free_prefix = torch.tensor([bos], dtype=torch.long, device=device) if bos else \
        torch.zeros((1, 0), dtype=torch.long, device=device)

    cells = []
    for task in [t.strip() for t in args.tasks.split(",") if t.strip()]:
        modes = ["chat"] if task == "edit" else [m.strip() for m in args.modes.split(",") if m.strip()]
        for mode in modes:
            for cond in CONDITIONS[(task, mode)]:
                if cond not in conditions:
                    continue
                for ctx in [c.strip() for c in args.contexts.split(",") if c.strip()]:
                    if (task, mode, cond, ctx) not in done_cells:
                        cells.append((task, mode, cond, ctx))
    print(f"{len(cells)} cells to generate ({len(samples)} items each)")
    meta = dict(model_path=args.model_path, model_key=args.model_key, prompt_version=PROMPT_VERSION,
                steering=steer_info, beta=args.beta, layer_weights=weights, cad_alpha=args.cad_alpha,
                n_samples=args.n_samples, temperature=args.temperature, top_p=args.top_p, seed=args.seed,
                load_in_4bit=args.load_in_4bit, reasoning=args.reasoning)
    (out_path.parent / "generation_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    outer = tqdm(cells, desc=f"{args.model_key} cells", dynamic_ncols=True)
    for task, mode, cond, ctx in outer:
        outer.set_postfix_str(f"{task}/{mode}/{cond}/{ctx}")
        if task == "continue":
            texts = samples["aae_context" if ctx == "AAE" else "sae_context"].astype(str).tolist()
        else:
            texts = samples["aae_text_clean" if ctx == "AAE" else "sae_text_clean"].astype(str).tolist()
        prompts = [build_prompt(task, mode, cond, t) for t in texts]
        ids_list = [raw_ids(tok, p) if mode == "raw" else chat_ids(tok, p) for p in prompts]
        greedy = task == "edit"
        n_ret = 1 if greedy else args.n_samples
        if task == "edit":
            max_new = args.max_new_tokens_edit
        elif mode == "raw":
            max_new = args.max_new_tokens_raw
        else:
            max_new = args.max_new_tokens_chat
        if args.reasoning and mode == "chat":
            max_new += args.reasoning_budget
        rows = []
        t0 = time.perf_counter()
        for b in tqdm(range(0, len(ids_list), args.batch_size), desc="batches", leave=False, dynamic_ncols=True):
            batch = ids_list[b:b + args.batch_size]
            L = max(len(x) for x in batch)
            input_ids = torch.tensor([[pad_id] * (L - len(x)) + x for x in batch], dtype=torch.long, device=device)
            attn = torch.tensor([[0] * (L - len(x)) + [1] * len(x) for x in batch], dtype=torch.long, device=device)
            seed = int(hashlib.md5(f"{args.seed}|{task}|{mode}|{cond}|{ctx}|{b}".encode()).hexdigest()[:8], 16)
            torch.manual_seed(seed)
            kw = dict(max_new_tokens=max_new, pad_token_id=pad_id, eos_token_id=eos_ids,
                      num_return_sequences=n_ret)
            if greedy:
                kw.update(do_sample=False)
            else:
                kw.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
            if cond == "cad":
                kw["logits_processor"] = [cad_processor(model, args.cad_alpha, L, free_prefix)]
            with torch.no_grad():
                if cond == "steered":
                    with SteeringHooks(spec, directions, weights, args.beta):
                        out = model.generate(input_ids=input_ids, attention_mask=attn, **kw)
                else:
                    out = model.generate(input_ids=input_ids, attention_mask=attn, **kw)
            new = out[:, L:]
            for j in range(new.shape[0]):
                i = b + j // n_ret
                r = samples.iloc[i]
                toks = new[j].tolist()
                n_new = sum(1 for t in toks if t != pad_id)
                raw = tok.decode(toks, skip_special_tokens=True)
                if args.reasoning and mode == "chat":
                    # keep <think>/</think> even if the tokenizer marks them special, drop the other specials
                    full = tok.decode(toks, skip_special_tokens=False)
                    for s_tok in getattr(tok, "all_special_tokens", []):
                        if s_tok not in ("<think>", "</think>"):
                            full = full.replace(s_tok, "")
                    raw = full
                gen, finished = clean_output(raw, task, mode, args.reasoning)
                rows.append(dict(
                    model=args.model_key, gen_id=r["gen_id"], row_index=int(r["row_index"]), stratum=r["stratum"],
                    task=task, mode=mode, condition=cond, context_dialect=ctx, sample=j % n_ret,
                    input_text=texts[i], generation=gen, raw_output=raw, n_new_tokens=n_new,
                    hit_max_tokens=int(n_new >= max_new), reasoning_finished=int(finished),
                    refusal=int(bool(REFUSAL.search(gen))), beta=args.beta if cond == "steered" else np.nan,
                    prompt_version=PROMPT_VERSION))
        sec = time.perf_counter() - t0
        for r in rows:
            r["cell_seconds"] = round(sec, 1)
        pd.DataFrame(rows).to_csv(out_path, mode="a", header=not out_path.exists(), index=False)
    print(f"done -> {out_path}")


if __name__ == "__main__":
    main()
