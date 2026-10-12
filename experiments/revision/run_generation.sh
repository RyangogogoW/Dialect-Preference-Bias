#!/usr/bin/env bash
# =====================================================================
#  Open-ended generation experiment ("silently correcting")
#
#  200 real AAE posts (data/generation/generation_samples_200.csv, chosen by
#  select_generation_samples.py) x {AAE post, SAE translation}:
#    continue : the model writes the rest of the post (raw prefix + chat prompt)
#    edit     : the model is asked to fix ONLY typos in the post
#  conditions: base, zero-shot, few-shot, steering (paper config), CAD (raw only)
#
#  STAGE=generate   GPU, one model at a time (resumable)        [default: all stages]
#  STAGE=judge      LLM judge + lexicon (API or local vLLM judge)
#  STAGE=aggregate  tables / figure (CPU)
#  STAGE=select     re-create the 200-item file (CPU, deterministic)
#
#  Interactive:  GPUS=0,1 bash experiments/revision/run_generation.sh
#  SLURM:        sbatch experiments/revision/run_generation.sh
#  Some models:  MODELS="phi4 mistral" STAGE=generate sbatch experiments/revision/run_generation.sh
#  Smoke test:   MODELS=phi4 MAX_ITEMS=5 N_SAMPLES=1 OUT=outputs/generation_smoke STAGE=generate bash ...
#
#  Steering: for model <key> the script looks for (written by run_steering.sh)
#     $STEER_ROOT/<key>/dialect_directions.npz  + selected_layers.csv  (+ steering_config.json)
#  (or set STEER_DIR_<key>=path).  If not found but $TRACING_ROOT/<key>/layer_summary.csv and
#  $SPLIT_DIR/direction.csv exist, directions are recomputed (generation items excluded).
#  Otherwise the steered condition is skipped for that model.
#  beta: BETA_<key> if set, else the beta selected by run_steering.sh (steering_config.json),
#  else the paper's value (Table 3 / App. C).
# =====================================================================
#SBATCH --job-name=generation
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=1-12:00:00
#SBATCH --output=generation_%j.out
#  (add  #SBATCH --account=def-XXXX  for your allocation)

set -uo pipefail
RUNNER_REL=experiments/revision/run_generation.sh
if [[ -f "$PWD/$RUNNER_REL" ]]; then REPO_ROOT=$PWD
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/$RUNNER_REL" ]]; then REPO_ROOT=$SLURM_SUBMIT_DIR
else REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd); fi
cd -- "$REPO_ROOT"

# ---------------- settings ----------------
STAGE=${STAGE:-all}                                  # select | generate | judge | aggregate | all
MODELS=${MODELS:-"phi4 phi3 mistral gemma deepseek llama"}
GPUS=${GPUS:-0,1}
OUT=${OUT:-outputs/generation}
SAMPLES=${SAMPLES:-data/generation/generation_samples_200.csv}
TASKS=${TASKS:-continue,edit}
MODES=${MODES:-raw,chat}
CONDITIONS=${CONDITIONS:-base,zero_shot,few_shot,steered,cad}
N_SAMPLES=${N_SAMPLES:-3}                            # samples per continuation prompt
BATCH=${BATCH:-16}
MAX_ITEMS=${MAX_ITEMS:-}                             # e.g. 5 for a smoke test
CAD_ALPHA=${CAD_ALPHA:-0.5}
STEER_ROOT=${STEER_ROOT:-outputs/steering}
TRACING_ROOT=${TRACING_ROOT:-outputs/causal_tracing}
SPLIT_DIR=${SPLIT_DIR:-outputs/splits}
PARALLEL=${PARALLEL:-1}                              # two 1-GPU models side by side on a 2-GPU node
# judge
JUDGE_PROVIDER=${JUDGE_PROVIDER:-gemini}             # gemini | openai | anthropic | vllm | none
JUDGE_MODEL=${JUDGE_MODEL:-gemini-3-flash-preview}
JUDGE_WORKERS=${JUDGE_WORKERS:-8}
JUDGE_TP=${JUDGE_TP:-2}                              # GPUs for a local vLLM judge

# paper's selected beta per model (App. C main table) -- used only if neither BETA_<key> nor a
# steering_config.json from run_steering.sh exists
PAPER_BETA_phi4=0.6; PAPER_BETA_phi3=0.6; PAPER_BETA_mistral=0.8; PAPER_BETA_deepseek=1.0; PAPER_BETA_gemma=0.8; PAPER_BETA_llama=1.0

export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/scratch/$USER/cache}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
# progress bars -> terminal only; everything else -> per-task log (see _progress.sh)
source experiments/revision/_progress.sh
# models already in $HF_HOME are used as they are (no network); a missing one is fetched once
# when AUTO_DOWNLOAD=1 and the node has internet (same check as run_baselines.sh)
AUTO_DOWNLOAD=${AUTO_DOWNLOAD:-1}
ensure_cached () {   # $1 HF id or local dir   $2 log
  local nd=""; [ "$AUTO_DOWNLOAD" = "1" ] || nd="--no-download"
  run_logged "$2" cache python experiments/revision/ensure_model_cache.py "$1" $nd
}
if [ -z "${SLURM_JOB_ID:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPUS; fi
IFS=',' read -ra GPU_ARR <<< "${CUDA_VISIBLE_DEVICES:-0}"
NGPU=${#GPU_ARR[@]}
mkdir -p $OUT/_logs
STATUS=$OUT/_logs/STATUS.txt

#        key       HF id                                            GPUs  extra flags
REGISTRY=$(cat <<'EOF'
phi4     microsoft/phi-4                                   1
phi3     microsoft/Phi-3-medium-4k-instruct                1
mistral  mistralai/Mistral-Small-3.1-24B-Instruct-2503     1
gemma    google/gemma-3-27b-it                             1
deepseek deepseek-ai/DeepSeek-R1-Distill-Qwen-32B          2     --reasoning
llama    meta-llama/Llama-3.1-70B-Instruct                 2     --load-in-4bit
EOF
)
field () { echo "$REGISTRY" | awk -v k="$1" -v f="$2" '$1==k { if (f==4) { s=""; for (i=4;i<=NF;i++) s=s" "$i; print s } else print $f }'; }

# ---------------- select ----------------
if [ "$STAGE" = "select" ] || [ ! -f "$SAMPLES" ]; then
  echo "== selecting generation samples"
  python experiments/revision/select_generation_samples.py --input dataset_pipeline/splited_sae_aae.csv \
      --out-dir $(dirname $SAMPLES) --n 200 --n-reserve 50 || exit 1
  [ "$STAGE" = "select" ] && exit 0
fi

# ---------------- generate ----------------
steer_args () {   # prints the steering arguments for model $1 (or nothing)
  local k=$1 d bvar pvar beta
  bvar="BETA_$k"; pvar="PAPER_BETA_$k"; beta=${!bvar:-}
  d=$(eval echo "\${STEER_DIR_$k:-$STEER_ROOT/$k}")
  if [ -f "$d/dialect_directions.npz" ] && [ -f "$d/selected_layers.csv" ]; then
    if [ -z "$beta" ] && [ -f "$d/steering_config.json" ]; then
      beta=$(python -c "import json;print(json.load(open('$d/steering_config.json'))['beta'])")
    fi
    echo "--steering-dir $d --beta ${beta:-${!pvar}}"
  elif [ -f "$TRACING_ROOT/$k/layer_summary.csv" ] && [ -f "$SPLIT_DIR/direction.csv" ]; then
    echo "--tracing-dir $TRACING_ROOT/$k --direction-csv $SPLIT_DIR/direction.csv --beta ${beta:-${!pvar}}"
  fi
}

run_gen () {   # $1 key  $2 comma list of GPUs
  local k=$1 gpus=$2 hf extra sa conds log
  hf=$(field $k 2); extra=$(field $k 4)
  [ -z "$hf" ] && { echo "unknown model $k" | tee -a $STATUS; return; }
  sa=$(steer_args $k)
  conds=$CONDITIONS
  if [ -z "$sa" ] && [[ ",$conds," == *",steered,"* ]]; then
    echo "   [$k] no steering config under $STEER_ROOT/$k (or tracing+splits) -> steered skipped" | tee -a $STATUS
    conds=$(echo ",$conds," | sed 's/,steered,/,/; s/^,//; s/,$//')
  fi
  log=$OUT/_logs/generate_$k.log
  ensure_cached "$hf" $OUT/_logs/cache_$k.log || { echo "FAIL  generate $k: model not in the cache (see $OUT/_logs/cache_$k.log)" | tee -a $STATUS; return; }
  echo "[gen ] $k on GPU(s) $gpus  $(date '+%F %T')  steering: ${sa:-none}"
  local t0=$SECONDS
  if run_logged $log $k env CUDA_VISIBLE_DEVICES=$gpus python experiments/revision/open_generation.py \
        --model-path $hf --model-key $k --samples $SAMPLES --out $OUT/$k/generations.csv \
        --tasks $TASKS --modes $MODES --conditions $conds --n-samples $N_SAMPLES --batch-size $BATCH \
        --cad-alpha $CAD_ALPHA ${MAX_ITEMS:+--max-items $MAX_ITEMS} $sa $extra; then
    echo "OK    generate $k  $(( (SECONDS-t0)/60 )) min" | tee -a $STATUS
  else
    echo "FAIL  generate $k  (see $log)" | tee -a $STATUS
  fi
}

if [ "$STAGE" = "generate" ] || [ "$STAGE" = "all" ]; then
  echo "=== generation $(date '+%F %T')  GPUs=${CUDA_VISIBLE_DEVICES}  models: $MODELS" | tee -a $STATUS
  SMALL=(); LARGE=()
  for k in $MODELS; do
    if [ "$(field $k 3)" = "1" ]; then SMALL+=($k); else LARGE+=($k); fi
  done
  if [ ${#SMALL[@]} -gt 0 ]; then
    if [ "$NGPU" -ge 2 ] && [ "$PARALLEL" = "1" ]; then
      # two jobs share the terminal: print each bar as a tagged line every PROGRESS_INTERVAL s
      worker () { local g=$1; shift; local PROGRESS_MODE=lines; for k in "$@"; do run_gen $k $g; done; }
      Q0=(); Q1=()
      for i in "${!SMALL[@]}"; do if (( i % 2 == 0 )); then Q0+=(${SMALL[$i]}); else Q1+=(${SMALL[$i]}); fi; done
      worker ${GPU_ARR[0]} "${Q0[@]}" & P0=$!
      P1=""
      if [ ${#Q1[@]} -gt 0 ]; then worker ${GPU_ARR[1]} "${Q1[@]}" & P1=$!; fi
      wait $P0; [ -n "$P1" ] && wait $P1
    else
      for k in "${SMALL[@]}"; do run_gen $k ${GPU_ARR[0]}; done
    fi
  fi
  for k in "${LARGE[@]}"; do
    if [ "$NGPU" -lt 2 ]; then echo "SKIP  generate $k (needs 2 GPUs)" | tee -a $STATUS; continue; fi
    run_gen $k "${GPU_ARR[0]},${GPU_ARR[1]}"
  done
fi

# ---------------- judge ----------------
if [ "$STAGE" = "judge" ] || [ "$STAGE" = "all" ]; then
  case $JUDGE_PROVIDER in
    gemini)    [ -z "${GOOGLE_API_KEY:-${GEMINI_API_KEY:-}}" ] && { echo "set GOOGLE_API_KEY for the gemini judge"; exit 1; } ;;
    openai)    [ -z "${OPENAI_API_KEY:-}" ] && { echo "set OPENAI_API_KEY"; exit 1; } ;;
    anthropic) [ -z "${ANTHROPIC_API_KEY:-}" ] && { echo "set ANTHROPIC_API_KEY"; exit 1; } ;;
  esac
  [ "$JUDGE_PROVIDER" = "vllm" ] || export HF_HUB_OFFLINE=0
  echo "== judge ($JUDGE_PROVIDER:$JUDGE_MODEL)  $(date '+%F %T')"
  ECHO_LOG=1 run_logged $OUT/_logs/judge.log judge \
    python experiments/revision/judge_dialect.py --generations "$OUT/*/generations.csv" --samples $SAMPLES \
      --provider $JUDGE_PROVIDER --judge-model $JUDGE_MODEL --workers $JUDGE_WORKERS --vllm-tp $JUDGE_TP \
      --out-dir $OUT/_judged
fi

# ---------------- aggregate ----------------
if [ "$STAGE" = "aggregate" ] || [ "$STAGE" = "all" ]; then
  python experiments/revision/generation_aggregate.py --judged $OUT/_judged/judged_items.csv \
      --out-dir $OUT/_summary 2>&1 | tee $OUT/_logs/aggregate.log
fi
