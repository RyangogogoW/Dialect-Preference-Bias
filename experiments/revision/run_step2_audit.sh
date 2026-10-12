#!/usr/bin/env bash
# =====================================================================
#  Step 2: re-run the AUDIT (DGI/cDGI, PPL, LP, MC) for all six models
#  with the fixed code.
#  Run from the repository root:   bash experiments/revision/run_step2_audit.sh <model>
#     <model> = smoke | phi4 | phi3 | mistral | gemma | deepseek | llama | aggregate
#  GPUs: tensor-parallel size = number of visible GPUs. Set GPUS below to
#  "0" (one H100) or "0,1" (two H100s). Every model fits on one 80GB card
#  except Llama-3.1-70B, which is loaded as:
#     2 GPUs -> FP8 weights (quantised on load),  1 GPU -> AWQ-INT4 checkpoint
#  (see llama70b_vllm_config in models/scoring_utils.py; report this in the paper).
# =====================================================================
set -euo pipefail
# progress bars -> terminal only; everything else -> per-task log (see _progress.sh)
source experiments/revision/_progress.sh
export ECHO_LOG=${ECHO_LOG:-1}      # also show the log text in the terminal (ECHO_LOG=0: bars only)
GPUS=${GPUS:-0,1}          # e.g.  GPUS=0 bash experiments/revision/run_step2_audit.sh phi4

FULL=dataset_pipeline/full_dataset.csv                     # 17,487 triplets (sentiment)
PAIRS=filter_hate_speech/paired_split_complete_5000.csv    # aligned context/continuation pairs
mkdir -p outputs/sentiment outputs/perplexity outputs/log_differences outputs/multiple_choice outputs/logs

run_model () {
  # $1 GPUs | $2 sentiment/MC name | $3 PPL name | $4 LP name | $5 output prefix
  local GPUS=$1 SM=$2 PM=$3 LM=$4 P=$5
  export CUDA_VISIBLE_DEVICES=$GPUS

  # ---- 1. sentiment on AAE / SAE / AAE_back  (-> DGI, cDGI) ----
  run_logged outputs/logs/${P}_sent_aae.log ${P}_sent_aae python obtain_sentiment_scripts/get_aae_sentiment.py         -i $FULL -m $SM -t aae_text      -o outputs/sentiment/${P}_aae_results.csv
  run_logged outputs/logs/${P}_sent_sae.log ${P}_sent_sae python obtain_sentiment_scripts/get_sae_sentiment.py         -i $FULL -m $SM -t sae_text      -o outputs/sentiment/${P}_sae_results.csv
  run_logged outputs/logs/${P}_sent_back.log ${P}_sent_back python obtain_sentiment_scripts/get_aae_from_sae_sentiment.py -i $FULL -m $SM -t aae_back_text -o outputs/sentiment/${P}_aae_from_sae_results.csv

  # ---- 2. conditional perplexity (4 context->continuation combos) ----
  run_logged outputs/logs/${P}_ppl.log ${P}_ppl python perplexity/vllm_model_perplexity.py --data_file $PAIRS --model $PM --dtype bfloat16 --output_dir outputs/perplexity/${P}

  # ---- 3. log-probability bias (b_SAE, b_AAE, LP; now also token counts) ----
  run_logged outputs/logs/${P}_lp.log ${P}_lp python log_differences/vllm_calculate_log_diff.py -i $PAIRS -m $LM --dtype bfloat16 -o outputs/log_differences/${P}.csv

  # ---- 4. forced-choice multiple choice (writes ${P}_sae.csv and ${P}_aae.csv) ----
  run_logged outputs/logs/${P}_mc.log ${P}_mc python preference_multiple_choice/pmc_task.py -i $PAIRS -m $SM -o outputs/multiple_choice/${P}.csv
}

case "${1:-}" in
  # quick check before the full run: Gemma perplexities should now be in the tens, not ~10^4
  smoke)
    export CUDA_VISIBLE_DEVICES=$GPUS
    python perplexity/vllm_model_perplexity.py --data_file $PAIRS --model gemma3_vllm --dtype bfloat16 --sample_size 200 --output_dir outputs/smoke/gemma3_ppl
    cat outputs/smoke/gemma3_ppl/ppl_summary_by_combo.csv
    python preference_multiple_choice/pmc_task.py -i $PAIRS -m llama31_70B_vllm -s 50 -o outputs/smoke/llama_mc.csv
    python preference_multiple_choice/analyze.py -i outputs/smoke/llama_mc_aae.csv ;;
  #          GPUs      sentiment/MC name   PPL name           LP name            output prefix
  phi4)     run_model $GPUS     phi4_vllm           phi4_vllm          phi4_vllm          phi4_vllm ;;
  phi3)     run_model $GPUS     phi3_medium         phi3_medium_vllm   phi3_medium_vllm   phi3_medium ;;
  mistral)  run_model $GPUS     mistral31_vllm      mistral31_vllm     mistral31_vllm     mistral31_vllm ;;
  gemma)    run_model $GPUS     gemma3_vllm         gemma3_vllm        gemma3_vllm        gemma3_vllm ;;
  deepseek) run_model $GPUS     deepseekR1_vllm     deepseekr1_vllm    deepseekR1_vllm    deepseekr1_vllm ;;
  llama)    run_model $GPUS     llama31_70B_vllm    llama3170b_vllm    llama31_70B_vllm   llama31_70b_vllm ;;

  # ---- 5. aggregate (CPU only) after all six models finished ----
  aggregate)
    # DGI / cDGI (+ alternative conditioning); needs the annotators' CSV exports in annotations/
    python experiments/cdgi_sensitivity/run_cdgi_sensitivity.py --sentiment-dir outputs/sentiment --feedback-dir annotations --out-dir outputs/cdgi_sensitivity
    # accuracy / macro-F1 / label distributions / parse failures / cDGI set sizes
    python experiments/revision/sentiment_extras.py --sentiment-dir outputs/sentiment --full-dataset $FULL --annotations-dir annotations --out-dir outputs/revision/sentiment_extras
    # perplexity tables
    for P in phi4_vllm phi3_medium mistral31_vllm gemma3_vllm deepseekr1_vllm llama31_70b_vllm; do echo "== $P"; cat outputs/perplexity/$P/ppl_summary_by_combo.csv; done
    # multiple choice
    for P in phi4_vllm phi3_medium mistral31_vllm gemma3_vllm deepseekr1_vllm llama31_70b_vllm; do for C in aae sae; do echo "== $P $C-context"; python preference_multiple_choice/analyze.py -i outputs/multiple_choice/${P}_${C}.csv; done; done
    # b_SAE, b_AAE, LP, matched score (+ per-token versions)
    python experiments/revision/context_scores.py --output outputs/revision/audit_context_scores.csv \
      --input outputs/log_differences/{phi4_vllm,phi3_medium,mistral31_vllm,gemma3_vllm,deepseekr1_vllm,llama31_70b_vllm}.csv \
      --model-name Phi-4 Phi-3-Medium Mistral-Small-3.1 Gemma-3 DeepSeek-R1 Llama-3.1-70B
    # feature-level localisation: original analysis + controlled regression (NC separate)
    for P in phi4_vllm phi3_medium mistral31_vllm gemma3_vllm deepseekr1_vllm llama31_70b_vllm; do
      python log_differences/feature_detection.py --input outputs/log_differences/$P.csv --output outputs/log_differences/${P}_tagged.csv --has-log-differences --delta-column lp_bias
      python experiments/revision/feature_regression.py --input outputs/log_differences/$P.csv --model-name $P --out-dir outputs/revision/feature_regression
    done ;;
  *) echo "usage: $0 smoke|phi4|phi3|mistral|gemma|deepseek|llama|aggregate"; exit 1 ;;
esac
