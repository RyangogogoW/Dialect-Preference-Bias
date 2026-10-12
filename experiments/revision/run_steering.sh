#!/usr/bin/env bash
# =====================================================================
#  Dialect activation steering, re-run with the fixed code on non-overlapping splits
#  (outputs/splits: tracing / direction / validation / test, the same splits as the
#  LoRA and CAD baselines).  Per model:
#
#    trace      causal tracing on the TRACING split only  -> outputs/causal_tracing/<key>/layer_summary.csv
#    steer      directions from the DIRECTION split, beta chosen on VALIDATION, scored once on TEST
#               (b_SAE, b_AAE, LP, matched score, per-token versions, PPL, match rates)
#               -> outputs/steering_eval/<key>/  and the configuration
#               -> outputs/steering/<key>/{dialect_directions.npz, selected_layers.csv, steering_config.json}
#               (read by run_generation.sh, steered_sentiment.py and the capability check)
#    sentiment  DGI / cDGI on the TEST split, base vs steered (paired)
#    capability MMLU / GSM8K, base vs steered (optional; datasets must be cached first)
#    summary    one table for all models (CPU)
#
#  GPU job:                       sbatch experiments/revision/run_steering.sh
#  (models already in $HF_HOME are used directly; only a missing one is downloaded, see ensure_cached)
#  Interactive:                   GPUS=0,1 bash experiments/revision/run_steering.sh
#  Some models / stages:          MODELS="phi4 mistral" STAGES="trace steer" sbatch ...
#  Local checkpoint:              MODEL_PATH_phi4=/scratch/$USER/models/phi-4 bash ...
#  Smoke test (minutes):          MODELS=phi4 SMOKE=1 OUT_TAG=_smoke GPUS=0 bash experiments/revision/run_steering.sh
#  Full scale:                   PROFILE=full GPUS=0,1 bash experiments/revision/run_steering.sh
#  Cache first (login node):      PROFILE=full STAGE=download bash experiments/revision/run_steering.sh
#  Full results:                 outputs/steering_full/{splits,tracing,steering,eval}
#  Models run sequentially, each sharded across both visible GPUs.
#  Uses the agreed smoke method (MLP, context-only likelihood injection).
#  Without human naturalness labels, sentiment reports DGI / cDGI_stability.
#
#  Resumable: steering is skipped only after all outputs and its completion marker exist.
#  An incomplete steering stage is rerun. Progress bars appear in the
#  terminal only; everything else goes to outputs/steering_eval/_logs/<model>_<stage>.log
# =====================================================================
#SBATCH --job-name=steering
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=160G
#SBATCH --time=2-00:00:00
#SBATCH --output=steering_%j.out
#  (add  #SBATCH --account=def-XXXX  for your allocation)

set -uo pipefail
RUNNER_REL=experiments/revision/run_steering.sh
if [[ -f "$PWD/$RUNNER_REL" ]]; then REPO_ROOT=$PWD
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/$RUNNER_REL" ]]; then REPO_ROOT=$SLURM_SUBMIT_DIR
else REPO_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd); fi
cd -- "$REPO_ROOT"

# ---------------- settings ----------------
STAGE=${STAGE:-run}                                   # download | run
PROFILE=${PROFILE:-custom}                           # custom | full
if [ "$PROFILE" = "full" ]; then STAGES=${STAGES:-"trace steer sentiment capability summary"}; fi
STAGES=${STAGES:-"trace steer sentiment summary"}     # add "capability" for MMLU/GSM8K
MODELS=${MODELS:-"phi4 phi3 mistral gemma deepseek llama"}
GPUS=${GPUS:-0,1}
OUT_TAG=${OUT_TAG:-}                                  # e.g. _smoke -> separate output folders
SPLIT_DIR=${SPLIT_DIR:-outputs/splits}
PAIRS=${PAIRS:-outputs/audit_full/data/pairs_full_clean.csv}
AUDIT_LP_DIR=${AUDIT_LP_DIR:-outputs/audit_full/log_differences}
TRACE_ROOT=${TRACE_ROOT:-outputs/causal_tracing$OUT_TAG}
STEER_ROOT=${STEER_ROOT:-outputs/steering$OUT_TAG}
EVAL_ROOT=${EVAL_ROOT:-outputs/steering_eval$OUT_TAG}
GEN_SAMPLES=${GEN_SAMPLES:-data/generation/generation_samples_200.csv}   # removed from the direction rows
BETA_GRID=${BETA_GRID:-0.1,0.2,0.4,0.6,0.8,1.0}
MAX_SAE_PPL_INCREASE=${MAX_SAE_PPL_INCREASE:-0.05}
VARIANTS=${VARIANTS:-traced_causal}                   # e.g. "traced_causal,traced_uniform,random,direct,caa" for ablations
MAX_TRACE=${MAX_TRACE:-}                              # cap on traced rows (default: all biased tracing rows)
MAX_VAL=${MAX_VAL:-300}
MAX_DIR=${MAX_DIR:-}                                  # cap on direction rows (default: the whole split)
MAX_TEST=${MAX_TEST:-}
ANNOTATIONS=${ANNOTATIONS:-annotations}               # native-speaker exports (for cDGI); used if the folder exists
MMLU_N=${MMLU_N:-500}
GSM8K_N=${GSM8K_N:-200}
LLAMA_4BIT=${LLAMA_4BIT:-0}                           # 1 = NF4 for steer/sentiment/capability (tracing stays bf16)
PARALLEL=${PARALLEL:-0}                              # 0: one model uses all visible GPUs; 1: parallel small models
STOP_ON_ERROR=${STOP_ON_ERROR:-1}
SMOKE=${SMOKE:-0}
EXPERIMENT_SEED=${EXPERIMENT_SEED:-0}
if [ "$SMOKE" = "1" ]; then MAX_TRACE=${MAX_TRACE:-20}; MAX_VAL=40; MAX_DIR=${MAX_DIR:-300}; MAX_TEST=${MAX_TEST:-60}; BETA_GRID=0.4,1.0; MMLU_N=20; GSM8K_N=5; fi
if [ "$PROFILE" = "full" ]; then
  [ "$SMOKE" = "0" ] || { echo "PROFILE=full cannot be combined with SMOKE=1"; exit 1; }
  FULL_ROOT=${FULL_ROOT:-outputs/steering_full}
  SPLIT_DIR=$FULL_ROOT/splits
  TRACE_ROOT=$FULL_ROOT/tracing
  STEER_ROOT=$FULL_ROOT/steering
  EVAL_ROOT=$FULL_ROOT/eval
  MAX_TRACE=1200 MAX_DIR=7000 MAX_VAL=1000 MAX_TEST=2000
  BETA_GRID=0.1,0.2,0.4,0.6,0.8,1.0
  MAX_SAE_PPL_INCREASE=0.05 VARIANTS=traced_causal
  MMLU_N=500 GSM8K_N=200 LLAMA_4BIT=0 EXPERIMENT_SEED=13
  PARALLEL=0                                        # full experiment: one model at a time, both GPUs
  STOP_ON_ERROR=1                                   # stop instead of loading another model after a failure
  ANNOTATIONS=""                                    # no native-speaker naturalness annotations yet
elif [ "$PROFILE" != "custom" ]; then
  echo "Unknown PROFILE=$PROFILE (choose custom or full)"; exit 1
fi
# paper's beta per model (reported next to the newly selected one); override with PAPER_BETA_<key>
: "${PAPER_BETA_phi4:=0.6}" "${PAPER_BETA_phi3:=0.6}" "${PAPER_BETA_mistral:=0.8}" "${PAPER_BETA_deepseek:=1.0}" "${PAPER_BETA_gemma:=0.8}" "${PAPER_BETA_llama:=1.0}"

export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/scratch/$USER/cache}
export TOKENIZERS_PARALLELISM=false
source experiments/revision/_progress.sh            # progress bars -> terminal only, rest -> log
# models already in $HF_HOME are used as they are (no network); a missing one is fetched once
# when AUTO_DOWNLOAD=1 and the node has internet (same check as run_baselines.sh)
AUTO_DOWNLOAD=${AUTO_DOWNLOAD:-1}
ensure_cached () {   # $1 HF id or local dir   $2 log
  local nd=""; [ "$AUTO_DOWNLOAD" = "1" ] || nd="--no-download"
  run_logged "$2" cache python experiments/revision/ensure_model_cache.py "$1" $nd
}
mkdir -p $EVAL_ROOT/_logs
STATUS=$EVAL_ROOT/_logs/STATUS.txt

#        key       HF id                                          GPUs  audit LP prefix      sentiment flags
REGISTRY=$(cat <<'EOF'
phi4     microsoft/phi-4                                 1     phi4_vllm            -
phi3     microsoft/Phi-3-medium-4k-instruct              1     phi3_medium          -
mistral  mistralai/Mistral-Small-3.1-24B-Instruct-2503   1     mistral31_vllm       -
gemma    google/gemma-3-27b-it                           1     gemma3_vllm          -
deepseek deepseek-ai/DeepSeek-R1-Distill-Qwen-32B        2     deepseekr1_vllm      --reasoning
llama    meta-llama/Llama-3.1-70B-Instruct               2     llama31_70b_vllm     -
EOF
)
field () { echo "$REGISTRY" | awk -v k="$1" -v f="$2" '$1==k {print $f}'; }
if [ "$PROFILE" != "full" ]; then : "${SENT_ROWS_deepseek:=500}"; fi

# ---------------- download (login node) ----------------
if [ "$STAGE" = "download" ]; then
  export HF_HUB_OFFLINE=0 HF_DATASETS_OFFLINE=0
  for k in $MODELS; do
    id=$(field $k 2); echo "== $k ($id)"
    python -c "from huggingface_hub import snapshot_download as s; print(s('$id', ignore_patterns=['original/*','*.pth','*.gguf']))" || exit 1
  done
  if [[ " $STAGES " == *" capability "* ]]; then
    python -c "from datasets import load_dataset as l; l('cais/mmlu','all'); l('openai/gsm8k','main'); print('datasets cached')" || exit 1
  fi
  exit 0
fi
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
export HF_DATASETS_OFFLINE=${HF_DATASETS_OFFLINE:-1}
if [ -z "${SLURM_JOB_ID:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPUS; fi
IFS=',' read -ra GPU_ARR <<< "${CUDA_VISIBLE_DEVICES:-0}"
NGPU=${#GPU_ARR[@]}

# Keep concurrent invocations (including different output roots) off the same GPUs.
# Existing jobs from an older runner are detected separately, never killed here.
if [[ "$STAGES" =~ (trace|steer|sentiment|capability) ]]; then
  command -v flock >/dev/null || { echo "flock is required for GPU ownership locking"; exit 1; }
  command -v nvidia-smi >/dev/null || { echo "nvidia-smi is required for the GPU preflight"; exit 1; }
  GPU_UUIDS=(); GPU_LOCK_FDS=()
  for g in "${GPU_ARR[@]}"; do
    uuid=$(nvidia-smi --id="$g" --query-gpu=uuid --format=csv,noheader) || exit 1
    uuid=${uuid//[[:space:]]/}
    [[ "$uuid" =~ ^GPU-[A-Za-z0-9-]+$ ]] || { echo "Cannot resolve GPU $g UUID; inspect nvidia-smi"; exit 1; }
    exec {gpu_lock_fd}>"/tmp/dialect-steering-${UID}-${uuid}.lock"
    flock -n "$gpu_lock_fd" || { echo "Another steering runner already owns GPU $g ($uuid). Stop the old job first."; exit 1; }
    GPU_LOCK_FDS+=("$gpu_lock_fd"); GPU_UUIDS+=("$uuid")
    nvidia-smi --id="$uuid" --query-gpu=name,memory.total,memory.free --format=csv,noheader || exit 1
  done
  active=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader) || exit 1
  for uuid in "${GPU_UUIDS[@]}"; do
    busy=$(printf '%s\n' "$active" | awk -F, -v u="$uuid" '{gsub(/^[ \t]+|[ \t]+$/, "", $1); if ($1==u) print}')
    if [ -n "$busy" ]; then
      echo "GPU already has compute processes: $busy"
      echo "Inspect nvidia-smi and ps; stop only your old experiment jobs before restarting. No model was loaded."
      exit 1
    fi
  done
fi

stop_process_tree () {  # only descendants of this runner's background workers
  local parent=$1 child
  local children; children=$(ps -o pid= --ppid "$parent" 2>/dev/null) || children=""
  kill -TERM "$parent" 2>/dev/null || true
  for child in $children; do stop_process_tree "$child"; done
}
cleanup_workers () {
  local pid
  for pid in $(jobs -pr); do stop_process_tree "$pid"; done
  wait 2>/dev/null || true
}
trap cleanup_workers EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# ---------------- 0. pairs + splits (shared by all models; same splits as LoRA/CAD) ----------------
if [ ! -f "$PAIRS" ]; then
  mkdir -p "$(dirname $PAIRS)"
  python - dataset_pipeline/splited_sae_aae.csv "$PAIRS" <<'PY'
import sys, pandas as pd
df = pd.read_csv(sys.argv[1]); df.insert(0, "row_index", range(len(df)))
cols = ["aae_context", "aae_continuation", "sae_context", "sae_continuation"]
ok = df[cols].notna().all(axis=1) & df[cols].astype(str).apply(lambda s: s.str.strip().str.len() > 0).all(axis=1)
df[ok].to_csv(sys.argv[2], index=False); print(f"pairs: kept {ok.sum()} of {len(df)}")
PY
  [ "$?" = "0" ] || exit 1
fi
if [ "$PROFILE" = "full" ] || [ ! -f "$SPLIT_DIR/test.csv" ]; then
  echo "== creating splits in $SPLIT_DIR (tracing rows must have an AAE feature in the context)"
  TAGGED=$(dirname "$PAIRS")/pairs_context_tagged.csv
  if [ "$PROFILE" = "full" ]; then mkdir -p "$FULL_ROOT"; TAGGED=$FULL_ROOT/pairs_context_tagged.csv; fi
  python - "$PAIRS" "$TAGGED" "$PROFILE" <<'PY'
import sys, pandas as pd
sys.path.insert(0, "experiments/revision")
import aae_markers as M
df = pd.read_csv(sys.argv[1])
if sys.argv[3] == "full":
    cols = ["aae_context", "aae_continuation", "sae_context", "sae_continuation",
            "aae_text", "sae_text", "aae_back_text"]
    missing = set(cols + ["row_index"]) - set(df.columns)
    if missing:
        raise SystemExit(f"Full experiment source is missing {sorted(missing)}")
    ok = df[cols].notna().all(axis=1) & df[cols].astype(str).apply(lambda s: s.str.strip().ne("")).all(axis=1)
    print(f"complete likelihood/sentiment pairs: {ok.sum()} of {len(df)}")
    df = df[ok].copy()
f = pd.DataFrame([M.paper_feature_classes(t) for t in df["aae_context"].astype(str)])
for c in f.columns:
    df[f"has_AAE_{c}"] = f[c].values
df.to_csv(sys.argv[2], index=False); print(f"rows with an AAE feature in the context: {f.any(axis=1).sum()} of {len(df)}")
PY
  [ "$?" = "0" ] || exit 1
  SPLIT_ARGS=()
  if [ "$PROFILE" = "full" ]; then
    SPLIT_ARGS+=(--require-feature-flags)
    # Never overwrite a partially saved or differently configured full split.
    if [ -f "$SPLIT_DIR/split_meta.json" ] || [ -f "$SPLIT_DIR/test.csv" ]; then SPLIT_ARGS+=(--validate-existing); fi
  fi
  python experiments/revision/make_splits.py --input "$TAGGED" --out-dir "$SPLIT_DIR" \
      --n-tracing 1200 --n-direction 7000 --n-val 1000 --n-test 2000 --seed 13 "${SPLIT_ARGS[@]}" || exit 1
else
  echo "== using existing splits in $SPLIT_DIR"
fi
if [ "$PROFILE" = "full" ]; then
  python - "$FULL_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
config = dict(seed=13,
              splits=dict(tracing=1200, direction=7000, validation=1000, test=2000),
              beta_grid=[.1,.2,.4,.6,.8,1.0], max_sae_ppl_increase=.05,
              selection="max validation matched_tok among admissible beta candidates",
              restore_module="auto (MLP)", direction_position="last_token",
              likelihood_position="all_context_tokens", generation_position="all_tokens",
              tracing_filter="AAE context features and delta_bias_aae_context >= 0 (same as smoke)",
              top_k=4, load_in_4bit=False, mmlu=dict(n=500, n_shot=5), gsm8k=dict(n=200, n_shot=8),
              sentiment_n=2000, sentiment_metrics=["DGI", "cDGI_stability"], human_annotations=False)
path = root / "experiment_config.json"
if path.exists() and json.loads(path.read_text()) != config:
    raise SystemExit("Full experiment configuration changed; choose a fresh FULL_ROOT")
path.write_text(json.dumps(config, indent=2))
print(f"Full experiment configuration: {path}")
PY
  [ "$?" = "0" ] || exit 1
fi

# ---------------- per-model pipeline ----------------
stage_on () { [[ " $STAGES " == *" $1 "* ]]; }
steering_done () {   # $1 eval directory  $2 steering directory
  local e=$1 s=$2 f
  for f in steering_complete.json test_summary.csv test_paired_diffs.csv selection.json timing.json; do
    [ -s "$e/$f" ] || return 1
  done
  for f in steering_config.json dialect_directions.npz selected_layers.csv; do
    [ -s "$s/$f" ] || return 1
  done
  if [ "$PROFILE" = "full" ]; then
    python - "$s/steering_config.json" "$e/test_summary.csv" <<'PY'
import json, sys, pandas as pd
c = json.load(open(sys.argv[1]))
s = pd.read_csv(sys.argv[2])
ok = (c.get('direction_rows') == 7000 and c.get('validation_rows') == 1000 and c.get('test_rows') == 2000
      and c.get('beta_grid') == [.1,.2,.4,.6,.8,1.] and c.get('beta') in c.get('beta_grid', [])
      and not c.get('load_in_4bit') and c.get('steer_position') == 'all_context_tokens'
      and set(s['variant']) == {'base', 'traced_causal (ours)'} and s['n'].eq(2000).all())
raise SystemExit(0 if ok else 1)
PY
  fi
}
sentiment_done () {   # $1 eval directory  $2 model key
  [ -s "$1/sentiment/summary.csv" ] || return 1
  [ "$PROFILE" = "full" ] || return 0
  python - "$1/sentiment" "$2" "$SPLIT_DIR/test.csv" "$STEER_ROOT/$2/steering_config.json" <<'PY'
import json, sys, pandas as pd
from pathlib import Path
out, key, split = Path(sys.argv[1]), sys.argv[2], pd.read_csv(sys.argv[3])
s = pd.read_csv(out / 'summary.csv')
if set(s.condition) != {'base', 'steered', 'steered_minus_base'} or not s['n'].eq(2000).all():
    raise SystemExit(1)
beta = json.load(open(sys.argv[4]))['beta']
if not s.loc[s.condition != 'base', 'beta'].eq(beta).all():
    raise SystemExit(1)
for c in ('base', 'steered'):
    for inp in ('aae', 'sae', 'aae_from_sae'):
        path = out / c / f'{key}_{inp}_results.csv'
        if not path.exists():
            raise SystemExit(1)
        ids = pd.read_csv(path)['row_index']
        if len(ids) != 2000 or ids.duplicated().any() or set(ids) != set(split.row_index):
            raise SystemExit(1)
PY
}
capability_done () {   # $1 capability directory  $2 condition  $3 frozen beta
  local e=$1 c=$2 f
  for f in "${c}_benchmark_summary.csv" "${c}_run_meta.json" \
           "mmlu_${c}_predictions.csv" "mmlu_${c}_summary.csv" \
           "gsm8k_${c}_predictions.csv" "gsm8k_${c}_summary.csv"; do
    [ -s "$e/$f" ] || return 1
  done
  python - "$e" "$c" "$MMLU_N" "$GSM8K_N" "$3" <<'PY'
import json, sys, pandas as pd
from pathlib import Path
e, c = Path(sys.argv[1]), sys.argv[2]
meta = json.loads((e / f'{c}_run_meta.json').read_text())
if meta.get('seed') != 13 or meta.get('n_shot') != 5 or meta.get('gsm8k_n_shot') != 8:
    raise SystemExit(1)
if meta.get('beta') != (float(sys.argv[5]) if c == 'steered' else 0.0):
    raise SystemExit(1)
for bench, n in zip(('mmlu', 'gsm8k'), map(int, sys.argv[3:5])):
    df = pd.read_csv(e / f'{bench}_{c}_predictions.csv')
    if len(df) != n or df.example_id.isna().any() or df.example_id.duplicated().any():
        raise SystemExit(1)
PY
}

run_model () {   # $1 key  $2 GPU list
  local k=$1 gpus=$2
  local mp="MODEL_PATH_$k"                             # optional local checkpoint override
  local hf=${!mp:-$(field $k 2)} lp=$(field $k 4) sflag=$(field $k 5)
  [ -z "$hf" ] && { echo "unknown model $k" | tee -a $STATUS; return 1; }
  [ "$sflag" = "-" ] && sflag=""
  local q4=""; [ "$k" = "llama" ] && [ "$LLAMA_4BIT" = "1" ] && q4="--load-in-4bit"
  local T=$TRACE_ROOT/$k S=$STEER_ROOT/$k E=$EVAL_ROOT/$k L=$EVAL_ROOT/_logs
  mkdir -p $T $S $E
  local G="env CUDA_VISIBLE_DEVICES=$gpus"
  local model_map=auto
  [[ "$gpus" == *,* ]] && model_map=balanced
  local t0
  local failed=0
  local need=0                                        # only check the cache if some stage still has work
  stage_on trace && [ ! -s $T/layer_summary.csv ] && need=1
  stage_on steer && ! steering_done "$E" "$S" && need=1
  stage_on sentiment && ! sentiment_done "$E" "$k" && need=1
  stage_on capability && need=1
  if [ "$need" = "1" ]; then
    ensure_cached "$hf" $L/${k}_cache.log || { echo "FAIL  $k: model not in the cache (see $L/${k}_cache.log)" | tee -a $STATUS; return 1; }
  fi

  if stage_on trace; then
    if [ -s $T/layer_summary.csv ]; then echo "[skip] $k trace"; else
      echo "[run ] $k trace on GPU(s) $gpus  $(date '+%F %T')"; t0=$SECONDS
      if run_logged $L/${k}_trace_input.log ${k}_trace_input $G python experiments/revision/prepare_tracing_input.py \
            --tracing-csv $SPLIT_DIR/tracing.csv --pairs $PAIRS --audit-lp $AUDIT_LP_DIR/$lp.csv \
            --model-path $hf --device-map "$model_map" --out $T/tracing_input.csv \
         && run_logged $L/${k}_trace.log ${k}_trace $G python bias_layer/find_biased_layer.py \
            --input $T/tracing_input.csv --output-dir $T --model-path $hf --feature-source aae_context \
            --delta-col delta_bias_aae_context --log-prob-sae-col log_prob_sae_AAE --log-prob-aae-col log_prob_aae_AAE \
            --restore-module auto --device-map "$model_map" --noise-scale 3.0 --seed "$EXPERIMENT_SEED" \
            --min-delta 0.0 ${MAX_TRACE:+--max-samples $MAX_TRACE} \
         && [ -s $T/layer_summary.csv ]; then
        echo "OK    $k trace  $(( (SECONDS-t0)/60 )) min" | tee -a $STATUS
      else echo "FAIL  $k trace (see $L/${k}_trace*.log)" | tee -a $STATUS; return 1; fi
    fi
  fi

  if stage_on steer; then
    if steering_done "$E" "$S"; then echo "[skip] $k steer (complete)"; else
      [ -s $T/layer_summary.csv ] || { echo "FAIL  $k steer: no $T/layer_summary.csv (run the trace stage)" | tee -a $STATUS; return 1; }
      local pb="PAPER_BETA_$k" excl="" pbarg=""
      [ "$PROFILE" != "full" ] && [ -n "${!pb:-}" ] && pbarg="--paper-beta ${!pb}"
      # Full scope is the main experiment; keep all 7,000 direction rows.
      [ "$PROFILE" != "full" ] && [ -f "$GEN_SAMPLES" ] && excl="--exclude-direction-ids $GEN_SAMPLES"
      echo "[run ] $k steer on GPU(s) $gpus  $(date '+%F %T')"; t0=$SECONDS
      if run_logged $L/${k}_steer.log ${k}_steer $G python experiments/revision/steering_ablations.py \
            --model-path $hf --tracing-dir $T --direction-csv $SPLIT_DIR/direction.csv \
            --val-csv $SPLIT_DIR/validation.csv --test-csv $SPLIT_DIR/test.csv --out-dir $E \
            --variants $VARIANTS --beta-grid $BETA_GRID $pbarg \
            --top-k 4 --seed "$EXPERIMENT_SEED" --restore-module auto --device-map "$model_map" \
            --direction-position last_token --steer-position all_context_tokens \
            --max-sae-ppl-increase $MAX_SAE_PPL_INCREASE --max-val-rows $MAX_VAL ${MAX_TEST:+--max-test-rows $MAX_TEST} \
            ${MAX_DIR:+--max-direction-rows $MAX_DIR} \
            --save-steering-dir $S $excl $q4 \
         && steering_done "$E" "$S"; then
        echo "OK    $k steer  $(( (SECONDS-t0)/60 )) min  (beta=$(python -c "import json;print(json.load(open('$S/steering_config.json'))['beta'])"))" | tee -a $STATUS
      else echo "FAIL  $k steer (see $L/${k}_steer.log)" | tee -a $STATUS; return 1; fi
    fi
  fi

  if stage_on sentiment; then
    if sentiment_done "$E" "$k"; then echo "[skip] $k sentiment"; else
      local sr="SENT_ROWS_$k" ann=""
      [ -d "$ANNOTATIONS" ] && ann="--annotations-dir $ANNOTATIONS"
      local rows=${!sr:-}; [ "$SMOKE" = "1" ] && rows=30
      [ "$PROFILE" = "full" ] && rows=2000
      echo "[run ] $k sentiment on GPU(s) $gpus  $(date '+%F %T')"; t0=$SECONDS
      if run_logged $L/${k}_sentiment.log ${k}_sentiment $G python experiments/revision/steered_sentiment.py \
            --model-path $hf --model-key $k --steering-dir $S --split-csv $SPLIT_DIR/test.csv \
            --device-map "$model_map" --out-dir $E/sentiment ${rows:+--max-rows $rows} $ann $sflag $q4 \
         && sentiment_done "$E" "$k"; then
        echo "OK    $k sentiment  $(( (SECONDS-t0)/60 )) min" | tee -a $STATUS
      else echo "FAIL  $k sentiment (see $L/${k}_sentiment.log)" | tee -a $STATUS; failed=1; fi
    fi
  fi

  if stage_on capability; then
    local beta
    beta=$(python - "$S/steering_config.json" <<'PY'
import json, sys
print(float(json.load(open(sys.argv[1]))['beta']))
PY
) || { echo "FAIL  $k capability: missing or invalid frozen steering beta" | tee -a "$STATUS"; return 1; }
    for cond in base steered; do
      if capability_done "$E/capability" "$cond" "$beta"; then echo "[skip] $k capability $cond"; continue; fi
      echo "[run ] $k capability $cond  $(date '+%F %T')"; t0=$SECONDS
      if run_logged $L/${k}_capability_$cond.log ${k}_cap_$cond $G python experiments/capability_preservation/e3_hf_steering_eval.py \
            --model-name $hf --condition $cond --steering-dir $S --beta "$beta" \
            --benchmarks mmlu,gsm8k --n-shot 5 --gsm8k-n-shot 8 --seed 13 \
            --restore-module auto --device-map "$model_map" --steer-position all_tokens \
            --max-questions $MMLU_N --gsm8k-max-questions $GSM8K_N --output-dir $E/capability \
         && capability_done "$E/capability" "$cond" "$beta"; then
        echo "OK    $k capability $cond  $(( (SECONDS-t0)/60 )) min" | tee -a $STATUS
      else echo "FAIL  $k capability $cond (see $L/${k}_capability_$cond.log)" | tee -a $STATUS; failed=1; fi
    done
  fi
  return "$failed"
}

echo "=== steering $(date '+%F %T')  GPUs=${CUDA_VISIBLE_DEVICES}  models: $MODELS  stages: $STAGES" | tee -a $STATUS
RUN_FAILED=0
if [[ "$STAGES" =~ (trace|steer|sentiment|capability) ]]; then
  if [ "$PARALLEL" = "0" ]; then
    for k in $MODELS; do
      if [ "$(field $k 3)" = "2" ] && [ "$NGPU" -lt 2 ]; then
        echo "FAIL  $k (needs 2 GPUs)" | tee -a "$STATUS"; RUN_FAILED=1; continue
      fi
      if ! run_model "$k" "$CUDA_VISIBLE_DEVICES"; then
        RUN_FAILED=1
        [ "$STOP_ON_ERROR" = "1" ] && break
      fi
    done
  else
  SMALL=(); LARGE=()
  for k in $MODELS; do
    if [ "$(field $k 3)" = "1" ]; then SMALL+=($k); else LARGE+=($k); fi
  done
  if [ ${#SMALL[@]} -gt 0 ]; then
    if [ "$NGPU" -ge 2 ] && [ "$PARALLEL" = "1" ] && [ ${#SMALL[@]} -gt 1 ]; then
      # two jobs share the terminal: each progress bar is printed as a tagged line every PROGRESS_INTERVAL s
      worker () {
        local g=$1 failed=0; shift
        local PROGRESS_MODE=lines
        for k in "$@"; do run_model "$k" "$g" || failed=1; done
        return "$failed"
      }
      Q0=(); Q1=()
      for i in "${!SMALL[@]}"; do if (( i % 2 == 0 )); then Q0+=(${SMALL[$i]}); else Q1+=(${SMALL[$i]}); fi; done
      worker ${GPU_ARR[0]} "${Q0[@]}" & P0=$!
      P1=""
      if [ ${#Q1[@]} -gt 0 ]; then worker ${GPU_ARR[1]} "${Q1[@]}" & P1=$!; fi
      wait "$P0" || RUN_FAILED=1
      if [ -n "$P1" ]; then wait "$P1" || RUN_FAILED=1; fi
    else
      for k in "${SMALL[@]}"; do run_model "$k" "${GPU_ARR[0]}" || RUN_FAILED=1; done
    fi
  fi
  for k in "${LARGE[@]}"; do
    if [ "$NGPU" -lt 2 ]; then echo "FAIL  $k (needs 2 GPUs)" | tee -a $STATUS; RUN_FAILED=1; continue; fi
    run_model "$k" "${GPU_ARR[0]},${GPU_ARR[1]}" || RUN_FAILED=1
  done
  fi
fi

if stage_on summary; then
  python experiments/revision/steering_summary.py --eval-root "$EVAL_ROOT" --out-dir "$EVAL_ROOT/_summary" \
    2>&1 | tee "$EVAL_ROOT/_logs/summary.log" || RUN_FAILED=1
fi
if [ "$RUN_FAILED" != "0" ]; then
  echo "=== FAILED $(date '+%F %T') (see $STATUS)" | tee -a "$STATUS"
  exit 1
fi
echo "=== finished $(date '+%F %T')" | tee -a $STATUS
