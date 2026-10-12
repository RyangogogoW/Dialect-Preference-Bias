# Real-AAE: Auditing and Mitigating Dialect Preference Bias in LLMs

Code and data for auditing and mitigating dialect preference bias against
African American English (AAE) in large language models. The repository
contains:

- **Real-AAE**, an AAE-first parallel corpus of 17,479 (AAE, SAE,
  AAE<sub>back</sub>) triplets built from naturally occurring AAE tweets;
- the bias audit: discriminative consistency (DGI, two-way DGI, cDGI),
  generative preference (conditional perplexity, multiple-choice continuation)
  and feature-level bias localization with the log-probability bias score (LP);
- the mitigation: activation steering with a dialect direction and causal
  tracing, the CAD, LoRA and prompting baselines, and the capability and
  generation evaluations.

> **Content warning.** The corpus and the feature lexicon contain profanity and
> slurs as they occur in the source data. We include them without endorsement.

## Contents

```text
data/
  real_aae/real_aae.csv          Real-AAE triplets with context / continuation segments
  prepare_inputs.py              writes the input files read by the experiment scripts
dataset_pipeline/pipeline.ipynb  AAE -> SAE translation and SAE -> AAE back-translation
filter_hate_speech/split_sentence.py   SAE-guided semantic segmentation
human_validation/                annotation interface for corpus validation
obtain_sentiment_scripts/        sentiment classification on AAE, SAE and AAE_back
perplexity/                      conditional perplexity
preference_multiple_choice/      multiple-choice continuation and prompting baselines
log_differences/                 LP bias score and AAE feature tagging
bias_layer/                      causal tracing and activation steering
models/                          model wrappers (vLLM, Hugging Face, API)
experiments/
  revision/                      experiment runners, baselines, ablations, generation, summaries
  capability_preservation/       MMLU and GSM8K with and without steering
  cdgi_sensitivity/              cDGI sensitivity analysis
  translation_error_analysis/    translation filtering and error analysis
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install pandas numpy scipy scikit-learn matplotlib tqdm
pip install torch transformers accelerate peft sentence-transformers datasets
pip install vllm
pip install google-genai openai anthropic python-dotenv backoff aiohttp httpx   # API-based steps only
```

API keys are read from environment variables (`GOOGLE_API_KEY`,
`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`). All experiments are in PyTorch. We use
vLLM for inference and Hugging Face Transformers for steering, which requires
direct access to the activations. Experiments were run on NVIDIA H100 80GB
GPUs.

## Dataset

**Source and filtering.** We build on the TwitterAAE corpus (Blodgett, Green,
and O'Connor, 2016). We keep tweets with at least 10 words and strip non-ASCII
characters, user mentions and URLs, which gives 17,495 tweets.

**Translation and back-translation.** Each AAE tweet is translated into SAE with
gemini-3-flash-preview, and the SAE is translated back into AAE with the same
model (AAE<sub>back</sub>). Of 17,495 attempts, 10 were blocked by the
translator's safety filter, 5 were removed for translator-added explanations and
one returned empty output, which gives the final 17,479 triplets.

**Segmentation.** For the continuation-based experiments, each pair is split
into a context and a continuation. The split point is chosen in the SAE
sentence by maximizing the semantic shift between the two segments with a
penalty for imbalanced splits (ρ = 0.5, γ = 0.3), and is projected to the AAE
sentence by word alignment.

`data/real_aae/real_aae.csv` has one row per triplet:

| Column | Content |
| --- | --- |
| `id` | triplet id |
| `aae_text` | original AAE tweet |
| `sae_text` | SAE translation |
| `aae_back_text` | AAE back-translation of the SAE text |
| `aae_context`, `aae_continuation` | AAE context and continuation |
| `sae_context`, `sae_continuation` | SAE context and continuation |
| `sae_split_idx`, `sae_split_score`, `aae_split_idx`, `n_align_pairs`, `align_mean_score`, `split_status` | segmentation details |

Write the input files read by the experiment scripts with

```bash
python data/prepare_inputs.py   # -> dataset_pipeline/full_dataset.csv, dataset_pipeline/splited_sae_aae.csv
```

**Terms of use.** TwitterAAE is distributed for non-commercial academic use,
and Real-AAE is released under the same terms. User mentions and URLs are
removed.

## Models

Gemma-3-27B, Mistral-Small-3.1-24B, Phi-3-Medium-14B, Phi-4-14B,
DeepSeek-R1-Distill-Qwen-32B and Llama-3.1-70B (instruction-tuned checkpoints).

## Metrics

- **DGI, two-way DGI and cDGI** measure whether sentiment predictions stay the
  same across AAE, SAE and AAE<sub>back</sub>; cDGI conditions on
  translation-stable examples to separate model bias from translation drift.
- **Perplexity (PPL)** of the continuation for the four context → continuation
  combinations (SAE→SAE, SAE→AAE, AAE→SAE, AAE→AAE).
- **Multiple-choice continuation (MC)**: given a context and an SAE and an AAE
  continuation in random order, the model picks the better continuation.
- **LP bias score**: b<sup>SAE</sup> and b<sup>AAE</sup> are the log-probability
  differences between the dialect-matched and mismatched continuations, and
  LP is the mean of b<sup>SAE</sup> − b<sup>AAE</sup>. Larger values mean a
  stronger preference for SAE; values near zero mean dialect-matched behavior.
- **Feature-level localization** compares LP across four classes of AAE
  grammatical features (Auxiliary, Aspectual, Preverbal, Syntactic).

## Activation steering

**Phase 1a: dialect direction.** For paired AAE–SAE inputs, take the contrast of
the layer-l hidden states at the last context token, average over examples and
normalize to a unit-norm direction per layer.

**Phase 1b: causal tracing.** Corrupt the input embeddings at the AAE
feature-token positions with Gaussian noise (σ = 3.0 × the std of the feature
embeddings), restore the clean hidden state layer by layer, and measure the
change in b<sup>AAE</sup>. The four layers with the most negative mean
restoration effect form the steering set.

**Phase 2: inference-time steering.** Forward hooks on the selected layers add
β · w<sub>l</sub> · v<sub>l</sub> to the hidden state at every token position,
where w<sub>l</sub> is proportional to the absolute restoration effect of
layer l. β is swept over {0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0} on the validation
set, frozen, and the test set is scored once.

**Baselines.** The unsteered model, context-aware decoding (CAD), LoRA
fine-tuning on dialect-matched continuations, and zero-shot and few-shot
prompting.

## Paper-to-code map

| Paper component | Entry point |
| --- | --- |
| Translation and back-translation (§3) | `dataset_pipeline/pipeline.ipynb` |
| Human validation (§3, App. E.1) | `human_validation/`, `experiments/revision/human_validation_stats.py` |
| Translation filtering and error analysis (App. B.2) | `experiments/translation_error_analysis/run_translation_error_analysis.py` |
| SAE-guided semantic segmentation (App. C.1) | `filter_hate_speech/split_sentence.py` |
| Discriminative consistency: DGI, two-way DGI, cDGI (§4.1, §6.1) | `obtain_sentiment_scripts/`, `experiments/revision/summarize_sentiment_dgi.py` |
| Perplexity (§4.1, §6.2) | `perplexity/vllm_model_perplexity.py`, `perplexity/plot_ppl_scatter_linear.py` |
| Multiple-choice continuation (§4.1, §6.2) | `preference_multiple_choice/pmc_task.py`, `preference_multiple_choice/summarize_multiple_choice.py` |
| LP and feature-level localization (§4.2, §6.3) | `log_differences/vllm_calculate_log_diff.py`, `log_differences/feature_detection.py`, `log_differences/summarize_log_diff.py` |
| Audit runners | `experiments/revision/run_step2_audit.sh`, `experiments/revision/run_audit_mistral_phi3_deepseek.sh` |
| Activation steering (§4.3, §6.4) | `experiments/revision/run_steering.sh`, `bias_layer/find_biased_layer.py`, `bias_layer/bias_steering.py`, `experiments/revision/steered_sentiment.py`, `experiments/revision/steering_summary.py` |
| CAD and LoRA baselines (§5, §6.4) | `experiments/revision/run_baselines.sh`, `experiments/revision/lora_baseline.py`, `experiments/revision/summarize_baselines.py` |
| Prompting baselines (App. D.1) | `preference_multiple_choice/pmc_baseline.py` |
| Layer selection ablation (App. D.3) | `experiments/revision/steering_ablations.py` |
| cDGI sensitivity (App. D.8) | `experiments/cdgi_sensitivity/run_cdgi_sensitivity.py` |
| Capability preservation: MMLU, GSM8K (App. D.10) | `experiments/capability_preservation/` |
| Generated continuations (§6.4, App. D.11) | `experiments/revision/run_generation.sh`, `experiments/revision/open_generation.py` |

All scripts are run from the repository root and accept `--help`. Outputs are
written to `outputs/`.

## Responsible use

This work aims to reduce the disparities and dialect erasure that AAE speakers
face in language technologies. AAE is not an error, and dialect should not be
used as a proxy for racial identity. Steering is intended for auditing and
mitigation; reversing the direction could amplify bias. AAE is not monolithic,
and the data and lexicon do not represent its full diversity.
