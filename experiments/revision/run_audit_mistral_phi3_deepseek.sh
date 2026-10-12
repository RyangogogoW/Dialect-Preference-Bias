#!/usr/bin/env bash
# =====================================================================
#  Re-run the full AUDIT (sentiment -> DGI/cDGI, PPL, LP, MC) on the FULL
#  aligned split dataset_pipeline/splited_sae_aae.csv.
#  Default models: Mistral-Small-3.1-24B, Phi-3-Medium, DeepSeek-R1-Distill-Qwen-32B.
#  The other three use the same script and data:
#     MODELS="phi4 gemma llama" bash experiments/revision/run_audit_mistral_phi3_deepseek.sh
#  (Llama-3.1-70B: FP8 on 2 GPUs, AWQ-INT4 on 1 GPU -- see models/scoring_utils.py)
#
#  Interactive:  GPUS=0,1 bash experiments/revision/run_audit_mistral_phi3_deepseek.sh
#  SLURM:        sbatch experiments/revision/run_audit_mistral_phi3_deepseek.sh
#  Only some models:  MODELS="mistral phi3" bash ...
#
#  - Resumable: a task whose output file already exists is skipped, so the
#    job can simply be resubmitted after a time-out.
#  - A failing task is logged and the script moves on; a summary is printed
#    at the end (outputs/audit_full/logs/STATUS.txt).
# =====================================================================
#SBATCH --job-name=audit_m_p3_ds
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output=audit_m_p3_ds_%j.out
#  (add  #SBATCH --account=def-XXXX  for your allocation)

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# ---------------- settings ----------------
GPUS=${GPUS:-0,1}
MODELS=${MODELS:-"mistral phi3 deepseek"}       # fast ones first, DeepSeek (long reasoning) last
OUT=${OUT:-outputs/audit_full}
FULL=dataset_pipeline/full_dataset.csv            # 17,487 triplets (sentiment tasks)
SPLIT=dataset_pipeline/splited_sae_aae.csv        # aligned context/continuation for all 17,487

# inside a SLURM job the allocated GPUs are already the visible ones; set them only interactively
if [ -z "${SLURM_JOB_ID:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPUS; fi
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/scratch/$USER/cache}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/scratch/$USER/cache/vllm}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/scratch/$USER/cache/triton}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}         # compute nodes have no internet
export TOKENIZERS_PARALLELISM=false
# progress bars -> terminal only; everything else -> per-task log (see _progress.sh)
source experiments/revision/_progress.sh

mkdir -p $OUT/{data,sentiment,perplexity,log_differences,multiple_choice,logs}
STATUS=$OUT/logs/STATUS.txt

# ---------------- 0. clean pair file (once) ----------------
# 295 of the 17,487 rows have an empty AAE context or continuation after alignment;
# they would otherwise be scored as the literal string "nan".
PAIRS=$OUT/data/pairs_full_clean.csv
if [ ! -f "$PAIRS" ]; then
python - "$SPLIT" "$PAIRS" <<'PY'
import sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src)
df.insert(0, "row_index", range(len(df)))
cols = ["aae_context", "aae_continuation", "sae_context", "sae_continuation"]
ok = df[cols].notna().all(axis=1) & df[cols].astype(str).apply(lambda s: s.str.strip().str.len() > 0).all(axis=1)
df[ok].to_csv(dst, index=False)
print(f"pairs: kept {ok.sum()} of {len(df)} rows (dropped {(~ok).sum()} with an empty side) -> {dst}")
PY
fi

# ---------------- helper ----------------
run_task () {   # $1 name  $2 expected output file  $3... command
  local name=$1 out=$2; shift 2
  if [ -s "$out" ]; then echo "[skip] $name ($out exists)"; echo "SKIP  $name" >> $STATUS; return; fi
  echo "[run ] $name  $(date '+%F %T')"
  local t0=$SECONDS
  if run_logged $OUT/logs/$name.log $name "$@" && [ -s "$out" ]; then
      echo "OK    $name  $(( (SECONDS-t0)/60 )) min" | tee -a $STATUS
  else
      echo "FAIL  $name  (see $OUT/logs/$name.log)" | tee -a $STATUS
      # move a partially written file aside so a resubmission reruns this task
      [ -e "$out" ] && mv "$out" "$out.failed_$(date +%s)"
  fi
}

run_model () {  # $1 key  $2 sentiment/MC name  $3 PPL name  $4 LP name  $5 prefix  $6 sentiment batch  $7 MC chunk
  local K=$1 SM=$2 PM=$3 LM=$4 P=$5 SB=$6 MB=$7
  echo "================ $K ================"
  run_task ${P}_sent_aae  $OUT/sentiment/${P}_aae_results.csv \
    python obtain_sentiment_scripts/get_aae_sentiment.py -i $FULL -m $SM -t aae_text -b $SB -o $OUT/sentiment/${P}_aae_results.csv
  run_task ${P}_sent_sae  $OUT/sentiment/${P}_sae_results.csv \
    python obtain_sentiment_scripts/get_sae_sentiment.py -i $FULL -m $SM -t sae_text -b $SB -o $OUT/sentiment/${P}_sae_results.csv
  run_task ${P}_sent_back $OUT/sentiment/${P}_aae_from_sae_results.csv \
    python obtain_sentiment_scripts/get_aae_from_sae_sentiment.py -i $FULL -m $SM -t aae_back_text -b $SB -o $OUT/sentiment/${P}_aae_from_sae_results.csv
  run_task ${P}_ppl $OUT/perplexity/${P}/ppl_summary_by_combo.csv \
    python perplexity/vllm_model_perplexity.py --data_file $PAIRS --model $PM --dtype bfloat16 --output_dir $OUT/perplexity/${P}
  run_task ${P}_lp $OUT/log_differences/${P}.csv \
    python log_differences/vllm_calculate_log_diff.py -i $PAIRS -m $LM --dtype bfloat16 -o $OUT/log_differences/${P}.csv
  run_task ${P}_mc $OUT/multiple_choice/${P}_aae.csv \
    python preference_multiple_choice/pmc_task.py -i $PAIRS -m $SM -b $MB --gen-batch-size 512 -o $OUT/multiple_choice/${P}.csv
}

echo "=== audit started $(date '+%F %T')  GPUs=${CUDA_VISIBLE_DEVICES:-slurm}  models: $MODELS" | tee -a $STATUS
for M in $MODELS; do
  case $M in
    #                   key       sentiment/MC name  PPL name          LP name           prefix           sent.batch MC chunk
    mistral)  run_model mistral   mistral31_vllm     mistral31_vllm    mistral31_vllm    mistral31_vllm   512        256 ;;
    phi3)     run_model phi3      phi3_medium        phi3_medium_vllm  phi3_medium_vllm  phi3_medium      100        100 ;;
    deepseek) run_model deepseek  deepseekR1_vllm    deepseekr1_vllm   deepseekR1_vllm   deepseekr1_vllm  1024       512 ;;
    phi4)     run_model phi4      phi4_vllm          phi4_vllm         phi4_vllm         phi4_vllm        512        256 ;;
    gemma)    run_model gemma     gemma3_vllm        gemma3_vllm       gemma3_vllm       gemma3_vllm      512        256 ;;
    llama)    run_model llama     llama31_70B_vllm   llama3170b_vllm   llama31_70B_vllm  llama31_70b_vllm 512        256 ;;
    *) echo "unknown model $M" ;;
  esac
done

# ---------------- summary over every model that has results (CPU) ----------------
ALL="phi4_vllm phi3_medium mistral31_vllm gemma3_vllm deepseekr1_vllm llama31_70b_vllm"
echo "================ summary ================"
for P in $ALL; do
  f=$OUT/perplexity/$P/ppl_summary_by_combo.csv; [ -f $f ] && { echo "-- PPL $P"; cat $f; }
  for C in aae sae; do
    f=$OUT/multiple_choice/${P}_${C}.csv; [ -f $f ] && { echo "-- MC $P $C-context"; python preference_multiple_choice/analyze.py -i $f; }
  done
done
LPS=(); NAMES=()
for P in $ALL; do
  [ -f $OUT/log_differences/$P.csv ] && { LPS+=($OUT/log_differences/$P.csv); NAMES+=($P); }
done
if [ ${#LPS[@]} -gt 0 ]; then
  python experiments/revision/context_scores.py --input "${LPS[@]}" --model-name "${NAMES[@]}" --output $OUT/context_scores.csv
  for P in "${NAMES[@]}"; do
    run_logged $OUT/logs/${P}_features.log ${P}_features python log_differences/feature_detection.py --input $OUT/log_differences/$P.csv --output $OUT/log_differences/${P}_tagged.csv --has-log-differences --delta-column lp_bias
    run_logged $OUT/logs/${P}_feature_regression.log ${P}_feature_regression python experiments/revision/feature_regression.py --input $OUT/log_differences/$P.csv --model-name $P --out-dir $OUT/feature_regression
  done
fi
# DGI / cDGI and classification diagnostics (needs the annotators' CSV exports in annotations/)
if ls $OUT/sentiment/*_aae_results.csv >/dev/null 2>&1; then
  if [ -d annotations ]; then
    python experiments/cdgi_sensitivity/run_cdgi_sensitivity.py --sentiment-dir $OUT/sentiment --feedback-dir annotations --out-dir $OUT/cdgi_sensitivity
    python experiments/revision/sentiment_extras.py --sentiment-dir $OUT/sentiment --full-dataset $FULL --annotations-dir annotations --out-dir $OUT/sentiment_extras
  else
    echo "(no annotations/ folder: skipping cDGI and accuracy against human labels)"
    python experiments/revision/sentiment_extras.py --sentiment-dir $OUT/sentiment --full-dataset $FULL --out-dir $OUT/sentiment_extras
  fi
fi
echo "=== audit finished $(date '+%F %T')" | tee -a $STATUS
cat $STATUS
