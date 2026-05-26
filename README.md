# Anonymous Repository for Dialect Bias in LLMs

This repository is prepared for **anonymous review**. It intentionally avoids author names, affiliations, personal links, and other identifying metadata.

This repository studies **dialect preference bias** in instruction-tuned LLMs: the tendency to prefer **Standard American English (SAE)** over valid **African American English (AAE)** continuations, even when the context is written in AAE. In addition to auditing this behavior, the project explores a **test-time activation steering** method that reduces bias without retraining model weights.

The repository includes:

- an AAE-first parallel dataset pipeline
- sentiment-analysis scripts for invariance-style evaluation
- continuation preference evaluation scripts
- conditional perplexity and log-probability bias analyses
- feature-level analysis for identifying AAE constructions that trigger bias
- model wrappers for OpenAI, Anthropic, Hugging Face, and vLLM backends

## Main Contributions

- **AAE-first dataset construction**: a parallel corpus with AAE, SAE, and back-translated AAE variants
- **Bias auditing**: scripts for sentiment consistency, multiple-choice continuation preference, perplexity, and log-probability bias
- **Feature localization**: analysis of which AAE markers are most associated with preference bias
- **Mitigation**: activation-steering experiments for reducing dialect bias at inference time

## Repository Structure

```text
.
|-- dataset_pipeline/             # dataset construction artifacts and processed triplets
|-- filter_hate_speech/           # hate-speech filtering and continuation split datasets
|-- log_differences/              # log-probability bias computation and feature tagging
|-- models/                       # model interfaces for API, HF, and vLLM models
|-- obtain_sentiment_scripts/     # sentiment labeling scripts for AAE/SAE variants
|-- perplexity/                   # conditional perplexity evaluation
`-- preference_multiple_choice/   # multiple-choice continuation preference evaluation
```

## Data

The data in this repository is centered around paired AAE/SAE text and AAE back-translations.

Key files include:

- `dataset_pipeline/full_dataset.csv`: paired AAE and SAE sentences with back-translated AAE
- `dataset_pipeline/splited_sae_aae.csv`: context/continuation splits used for continuation-based evaluation
- `filter_hate_speech/paired_split_complete_5000.csv`: paired continuation dataset used in downstream preference experiments

Representative columns:

- `aae_text`: original AAE text
- `sae_text`: SAE translation
- `aae_back_text`: back-translated AAE
- `aae_context`, `aae_continuation`
- `sae_context`, `sae_continuation`

## Setup

This codebase is research code and does not currently include a pinned `requirements.txt`. A typical environment will need Python 3.10+ and most or all of the following:

```bash
pip install pandas numpy torch transformers sentence-transformers tqdm scikit-learn matplotlib
pip install openai anthropic python-dotenv backoff aiohttp httpx
pip install vllm gguf banal
```

Depending on which scripts you run, you may also need additional model-specific packages and GPU support.

### API Keys

Some scripts call hosted APIs. Set environment variables as needed:

```bash
export OPENAI_API_KEY=...
export ANTHROPIC_API_KEY=...
```

## Supported Model Backends

Examples of model wrappers already included in [`models/`](models/):

- OpenAI: GPT-4o-mini, GPT-4.1 batch
- Anthropic: Claude Haiku, Claude batch
- vLLM / local models: Phi-4, Phi-3, Gemma-3, Mistral-Small-3.1, DeepSeek-R1, Llama-3.1-70B
- Hugging Face variants for some models

## Typical Workflows

### 1. Build or inspect paired AAE/SAE data

Dataset construction artifacts live in [`dataset_pipeline/`](dataset_pipeline/), including notebooks and intermediate CSVs.

To create aligned context/continuation splits from full paired sentences:

```bash
python filter_hate_speech/split_sentence.py \
  --input_csv dataset_pipeline/full_dataset.csv \
  --output_csv dataset_pipeline/splited_sae_aae.csv \
  --sae_col sae_text \
  --aae_col aae_text
```

### 2. Run sentiment analysis

The sentiment scripts support both API models and local models. Example:

```bash
python obtain_sentiment_scripts/get_aae_sentiment.py \
  --input dataset_pipeline/full_dataset.csv \
  --output outputs/aae_sentiment_phi4.csv \
  --model phi4_vllm \
  --text-column aae_text \
  --batch-size 100
```

Related scripts in [`obtain_sentiment_scripts/`](obtain_sentiment_scripts/) cover:

- AAE sentiment
- SAE sentiment
- back-translated AAE sentiment
- baseline and steered variants
- batch processing utilities

### 3. Run multiple-choice continuation preference evaluation

```bash
python preference_multiple_choice/pmc_task.py \
  --input filter_hate_speech/paired_split_complete_5000.csv \
  --output outputs/pmc_phi4.csv \
  --model phi4_vllm \
  --batch-size 100
```

To summarize the output:

```bash
python preference_multiple_choice/analyze.py \
  --input outputs/pmc_phi4_aae.csv
```

### 4. Run conditional perplexity analysis

Hugging Face version:

```bash
python perplexity/hf_model_perplexity.py \
  --data_file filter_hate_speech/paired_split_complete_5000.csv \
  --model_id microsoft/Phi-3-medium-4k-instruct \
  --output_dir outputs/ppl_phi3
```

vLLM version:

```bash
python perplexity/vllm_model_perplexity.py \
  --data_file filter_hate_speech/paired_split_complete_5000.csv \
  --model phi4_vllm \
  --output_dir outputs/ppl_phi4
```

### 5. Run log-probability bias analysis

```bash
python log_differences/calculate_log_diff.py \
  --input filter_hate_speech/paired_split_complete_5000.csv \
  --output outputs/logdiff_phi4.csv \
  --model phi4_vllm
```

### 6. Tag AAE feature categories and analyze bias triggers

```bash
python log_differences/feature_detection.py \
  --input outputs/logdiff_phi4.csv \
  --output outputs/logdiff_phi4_tagged.csv \
  --has-log-differences
```

This script groups AAE markers into categories such as:

- auxiliary forms
- aspectual markers
- preverbal markers
- syntactic constructions

## Notes on Reproducibility

- This repository was developed as a research codebase, so some scripts assume manual editing of paths, output directories, or model settings.
- Not every script shares the same CLI conventions.
- Some experiments require substantial GPU memory, especially for vLLM-based models.
- Batch API scripts may take time because they submit asynchronous jobs and poll for completion.

## Safety and Data Use

This repository contains social-media text and may include:

- offensive language
- hate speech
- profanity
- identity-related content

Please use the data responsibly. The project is intended for **bias auditing and mitigation research**, not for evaluating or policing dialect speakers.

## Anonymous Release Notes

- No author names, affiliations, emails, lab names, or personal URLs are included in this README.
- If this repository is made public after review, you may want to restore the final paper title, citation, and project-specific acknowledgments.
