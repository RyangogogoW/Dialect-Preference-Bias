#!/usr/bin/env bash
# =====================================================================
#  Mitigation baselines:
#    * LoRA fine-tuning  (same white-box access, trained on the direction split)
#    * CAD  (context-aware / contrastive decoding: training-free, white-box)
#  Each run re-scores the unsteered BASE model with the same scorer, so
#  base vs. baseline numbers are directly comparable; every result reports
#  b_SAE, b_AAE, LP, matched score, match rates and AAE/SAE perplexity.
#
#  Interactive:  GPUS=0,1 bash experiments/revision/run_baselines.sh
#  SLURM:        sbatch experiments/revision/run_baselines.sh
#  Subsets:      MODELS="phi4 mistral" BASELINES="cad" bash ...
#
#  Optional -- add the paper's steering config to the same table (one fixed
#  beta, no sweep; needs the existing causal-tracing output of that model):
#     STEER=1 TRACING_ROOT=outputs/causal_tracing BETA_phi4=0.4 BETA_mistral=0.6 ... bash ...
#  (expects $TRACING_ROOT/<model>/layer_summary.csv)
# =====================================================================
#SBATCH --job-name=baselines
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=baselines_%j.out
#  (add  #SBATCH --account=def-XXXX  for your allocation)

set -euo pipefail

# Prefer the directory from which the runner was invoked when it is the repo
# root.  SLURM_SUBMIT_DIR may still be exported in an interactive allocation
# and can point at the parent of this checkout (as opposed to this batch job's
# submit directory), so it must not unconditionally override $PWD.
RUNNER_REL=experiments/revision/run_baselines.sh
if [[ -f "$PWD/$RUNNER_REL" ]]; then
  REPO_ROOT=$PWD
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/$RUNNER_REL" ]]; then
  REPO_ROOT=$SLURM_SUBMIT_DIR
else
  SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
  REPO_ROOT=$(cd -- "$SCRIPT_DIR/../.." && pwd)
fi
cd -- "$REPO_ROOT"

GPUS=${GPUS:-0,1}
MODELS=${MODELS:-"phi3 phi4 mistral gemma deepseek llama"}
BASELINES=${BASELINES:-"cad lora"}
OUT=${OUT:-outputs/baselines}
SPLIT_DIR=${SPLIT_DIR:-outputs/splits}     # direction.csv / validation.csv / test.csv
SPLIT=dataset_pipeline/splited_sae_aae.csv
STEER=${STEER:-0}
TRACING_ROOT=${TRACING_ROOT:-outputs/causal_tracing}
AUTO_DOWNLOAD=${AUTO_DOWNLOAD:-1}

if [ -z "${SLURM_JOB_ID:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPUS; fi
export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/scratch/$USER/cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# progress bars -> terminal only; everything else -> per-task log (see _progress.sh)
source experiments/revision/_progress.sh
export ECHO_LOG=${ECHO_LOG:-1}      # this runner also shows the log text in the terminal (ECHO_LOG=0: bars only)
mkdir -p "$OUT/logs"
STATUS=$OUT/logs/STATUS.txt

# ---------------- 0. splits (created once; reuse if they exist) ----------------
if [ ! -f $SPLIT_DIR/test.csv ]; then
  PAIRS=outputs/audit_full/data/pairs_full_clean.csv
  if [ ! -f $PAIRS ]; then
    if [ ! -f "$SPLIT" ]; then
      echo "ERROR: source split not found at $REPO_ROOT/$SPLIT" >&2
      exit 1
    fi
    mkdir -p $(dirname $PAIRS)
    python - "$SPLIT" "$PAIRS" <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); df.insert(0, "row_index", range(len(df)))
cols = ["aae_context", "aae_continuation", "sae_context", "sae_continuation"]
ok = df[cols].notna().all(axis=1) & df[cols].astype(str).apply(lambda s: s.str.strip().str.len() > 0).all(axis=1)
df[ok].to_csv(sys.argv[2], index=False); print(f"pairs: kept {ok.sum()} of {len(df)}")
PY
  fi
  python experiments/revision/make_splits.py --input $PAIRS --out-dir $SPLIT_DIR \
      --n-tracing 1200 --n-direction 7000 --n-val 1000 --n-test 2000 --seed 13
fi

# ---------------- helper ----------------
run_task () {   # $1 name  $2 expected output  $3... command
  local name=$1 out=$2; shift 2
  if [ -s "$out" ]; then echo "[skip] $name"; echo "SKIP  $name" >> $STATUS; return; fi
  echo "[run ] $name  $(date '+%F %T')"
  local t0=$SECONDS
  # progress bars go to the terminal only; the per-task log gets everything else
  if run_logged "$OUT/logs/$name.log" "$name" "$@" && [ -s "$out" ]; then
      echo "OK    $name  $(( (SECONDS-t0)/60 )) min" | tee -a $STATUS
  else
      echo "FAIL  $name  (see $OUT/logs/$name.log)" | tee -a $STATUS
      [ -e "$out" ] && mv "$out" "$out.failed_$(date +%s)"
  fi
}

run_model () {  # $1 key  $2 HF id  $3 LoRA target modules  $4 extra flags (e.g. --load-in-4bit)
  local K=$1 HF=$2 TGT=$3 EXTRA=${4:-}
  echo "================ $K ($HF) ================"
  # Only preflight models that still have selected work to run. The helper
  # checks locally first and downloads missing Transformers files when enabled.
  local NEED_MODEL=0
  for B in $BASELINES; do
    case $B in
      cad)  [ -s "$OUT/cad/$K/test_summary.csv" ]  || NEED_MODEL=1 ;;
      lora) [ -s "$OUT/lora/$K/test_summary.csv" ] || NEED_MODEL=1 ;;
    esac
  done
  if [ "$NEED_MODEL" = "1" ]; then
    if [ "$AUTO_DOWNLOAD" = "1" ]; then
      python experiments/revision/ensure_model_cache.py "$HF"
    else
      python experiments/revision/ensure_model_cache.py "$HF" --no-download
    fi
  fi
  for B in $BASELINES; do
    case $B in
      cad)
        VARIANTS=cad; STEERARGS=""
        if [ "$STEER" = "1" ]; then
          local bvar="BETA_$K"; local beta=${!bvar:-}
          if [ -n "$beta" ] && [ -f $TRACING_ROOT/$K/layer_summary.csv ]; then
            VARIANTS="cad,traced_causal"
            STEERARGS="--tracing-dir $TRACING_ROOT/$K --direction-csv $SPLIT_DIR/direction.csv --beta-grid $beta --paper-beta $beta"
          else
            echo "   (STEER=1 but no $bvar or $TRACING_ROOT/$K/layer_summary.csv -> CAD only)"
          fi
        fi
        run_task ${K}_cad $OUT/cad/$K/test_summary.csv \
          python experiments/revision/steering_ablations.py --model-path $HF \
            --val-csv $SPLIT_DIR/validation.csv --test-csv $SPLIT_DIR/test.csv \
            --variants $VARIANTS $STEERARGS --cad-alpha-grid 0.1,0.25,0.5,1.0 \
            --max-val-rows 300 --out-dir $OUT/cad/$K $EXTRA ;;
      lora)
        run_task ${K}_lora $OUT/lora/$K/test_summary.csv \
          python experiments/revision/lora_baseline.py --model-path $HF \
            --direction-csv $SPLIT_DIR/direction.csv --val-csv $SPLIT_DIR/validation.csv --test-csv $SPLIT_DIR/test.csv \
            --target-modules $TGT --rank 8 --alpha 16 --lr 1e-4 --grad-accum 16 --max-steps 400 --eval-every 100 \
            --max-val-rows 300 --out-dir $OUT/lora/$K $EXTRA ;;
    esac
  done
}

echo "=== baselines started $(date '+%F %T')  models: $MODELS  baselines: $BASELINES" | tee -a $STATUS
for M in $MODELS; do
  case $M in
    #                  key       HF checkpoint                                   LoRA targets     extra
    phi3)     run_model phi3     microsoft/Phi-3-medium-4k-instruct              qkv_proj ;;
    phi4)     run_model phi4     microsoft/phi-4                                 qkv_proj ;;
    mistral)  run_model mistral  mistralai/Mistral-Small-3.1-24B-Instruct-2503   q_proj,v_proj ;;
    gemma)    run_model gemma    google/gemma-3-27b-it                           q_proj,v_proj ;;
    deepseek) run_model deepseek deepseek-ai/DeepSeek-R1-Distill-Qwen-32B        q_proj,v_proj ;;
    llama)    run_model llama    meta-llama/Llama-3.1-70B-Instruct               q_proj,v_proj "--load-in-4bit" ;;
    *) echo "unknown model $M" ;;
  esac
done

# ---------------- summary (CPU) ----------------
echo "================ summary ================"
FILES=(); NAMES=()
for M in $MODELS; do for B in cad lora; do
  f=$OUT/$B/$M/test_per_sample.csv; [ -f $f ] && { FILES+=($f); NAMES+=($M); }
done; done
[ ${#FILES[@]} -gt 0 ] && python experiments/revision/context_scores.py --input "${FILES[@]}" --model-name "${NAMES[@]}" --output $OUT/baselines_summary.csv
for M in $MODELS; do f=$OUT/lora/$M/cost.json; [ -f $f ] && { echo "-- LoRA cost $M"; cat $f; }; done
for M in $MODELS; do f=$OUT/cad/$M/selection.json; [ -f $f ] && { echo "-- CAD selection $M"; cat $f; }; done
echo "=== baselines finished $(date '+%F %T')" | tee -a $STATUS
cat $STATUS
