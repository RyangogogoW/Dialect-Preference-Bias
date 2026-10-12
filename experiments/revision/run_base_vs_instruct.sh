#!/usr/bin/env bash
# =====================================================================
#  Where does the SAE preference come from?
#  Base vs. instruct, alignment stages (base -> SFT -> DPO -> final), scale.
#
#  STEP 1  (optional) pre-download NEW checkpoints on a login node. Models already in $HF_HOME are
#          used directly, and a missing one is fetched automatically when the node has internet:
#            STAGE=download SETS="core stages" bash experiments/revision/run_base_vs_instruct.sh
#  STEP 2  run on GPUs (resumable; a finished checkpoint is skipped):
#            sbatch experiments/revision/run_base_vs_instruct.sh                 # SETS="core stages"
#            SETS="scale" sbatch experiments/revision/run_base_vs_instruct.sh
#            GPUS=0,1 SETS="core" bash experiments/revision/run_base_vs_instruct.sh   # interactive
#  STEP 3  tables + figures (CPU, also runs automatically at the end of STEP 2):
#            STAGE=aggregate bash experiments/revision/run_base_vs_instruct.sh
#
#  Sets (checkpoints are listed in the table below):
#    core     paper families, base vs instruct: Gemma-3-27B, Mistral-Small-3.1-24B, Llama-3.1-8B
#    stages   base -> SFT -> DPO -> final: OLMo-2 7B and 13B, Tulu-3 8B (on Llama-3.1-8B)
#    scale    Qwen2.5 0.5B-32B and Gemma-3 1B-12B, base + instruct
#    llama70  Llama-3.1-70B base + instruct (FP8 on 2 GPUs, both checkpoints the same precision)
#  Or pick checkpoints by tag:  MODELS="olmo2-7b-base olmo2-7b-sft" bash ...
#
#  GPUs: models <= 16B use ONE GPU; with 2 GPUs they run two at a time (one per GPU).
#        Larger models use both GPUs (tensor parallel 2).
# =====================================================================
#SBATCH --job-name=base_vs_instruct
#SBATCH --gpus-per-node=h100:2
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=base_vs_instruct_%j.out
#  (add  #SBATCH --account=def-XXXX  for your allocation)

set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"

# ---------------- settings ----------------
STAGE=${STAGE:-run}                      # download | run | aggregate
SETS=${SETS:-"core stages"}                # which checkpoint sets (see above)
MODELS=${MODELS:-}                       # explicit tags override SETS
GPUS=${GPUS:-0,1}
OUT=${OUT:-outputs/base_vs_instruct}
PAIRS=${PAIRS:-outputs/audit_full/data/pairs_full_clean.csv}   # written by run_audit_mistral_phi3_deepseek.sh
SPLIT=dataset_pipeline/splited_sae_aae.csv
FULL=dataset_pipeline/full_dataset.csv
TASKS=${TASKS:-lp,mc,sent}
N_LP=${N_LP:-0}                          # 0 = all ~17.2k pairs
N_MC=${N_MC:-2000}
N_SENT=${N_SENT:-3000}
BATCH=${BATCH:-64}
PARALLEL=${PARALLEL:-1}                  # run two 1-GPU models side by side when 2 GPUs are visible
MISTRAL_NATIVE=${MISTRAL_NATIVE:-0}      # 1 = load Mistral in its consolidated format (tokenizer_mode=mistral)

export HF_HOME=${HF_HOME:-/scratch/$USER/hf_cache}
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-/scratch/$USER/cache}
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/scratch/$USER/cache/vllm}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/scratch/$USER/cache/triton}
export TOKENIZERS_PARALLELISM=false
# progress bars -> terminal only; everything else -> per-task log (see _progress.sh)
source experiments/revision/_progress.sh
# models already in $HF_HOME are used as they are (no network); a missing one is fetched once
# when AUTO_DOWNLOAD=1 and the node has internet (same check as run_baselines.sh)
AUTO_DOWNLOAD=${AUTO_DOWNLOAD:-1}
ensure_cached () {   # $1 HF id or local dir   $2 log
  local nd=""; [ "$AUTO_DOWNLOAD" = "1" ] || nd="--no-download"
  run_logged "$2" cache python experiments/revision/ensure_model_cache.py "$1" $nd
}

# ---------------- checkpoints ----------------
# tag | HF id | family | size (B) | kind | stage pipeline | stage (0-3, -1 none) | base tag | GPUs | extra args | group
REGISTRY=$(cat <<'EOF'
gemma3-27b-pt|google/gemma-3-27b-pt|Gemma-3|27|base||-1||2|--no-images|core
gemma3-27b-it|google/gemma-3-27b-it|Gemma-3|27|instruct||-1|gemma3-27b-pt|2|--no-images|core
mistral24b-base|mistralai/Mistral-Small-3.1-24B-Base-2503|Mistral-Small-3.1|24|base||-1||2|--no-images|core
mistral24b-instruct|mistralai/Mistral-Small-3.1-24B-Instruct-2503|Mistral-Small-3.1|24|instruct||-1|mistral24b-base|2|--no-images|core
llama31-8b-base|meta-llama/Llama-3.1-8B|Llama-3.1|8|base|tulu3-8b|0||1||core
llama31-8b-instruct|meta-llama/Llama-3.1-8B-Instruct|Llama-3.1|8|instruct||-1|llama31-8b-base|1||core
tulu3-8b-sft|allenai/Llama-3.1-Tulu-3-8B-SFT|Tulu-3|8|sft|tulu3-8b|1|llama31-8b-base|1||stages
tulu3-8b-dpo|allenai/Llama-3.1-Tulu-3-8B-DPO|Tulu-3|8|dpo|tulu3-8b|2|llama31-8b-base|1||stages
tulu3-8b-final|allenai/Llama-3.1-Tulu-3-8B|Tulu-3|8|instruct|tulu3-8b|3|llama31-8b-base|1||stages
olmo2-7b-base|allenai/OLMo-2-1124-7B|OLMo-2|7|base|olmo2-7b|0||1||stages
olmo2-7b-sft|allenai/OLMo-2-1124-7B-SFT|OLMo-2|7|sft|olmo2-7b|1|olmo2-7b-base|1||stages
olmo2-7b-dpo|allenai/OLMo-2-1124-7B-DPO|OLMo-2|7|dpo|olmo2-7b|2|olmo2-7b-base|1||stages
olmo2-7b-instruct|allenai/OLMo-2-1124-7B-Instruct|OLMo-2|7|instruct|olmo2-7b|3|olmo2-7b-base|1||stages
olmo2-13b-base|allenai/OLMo-2-1124-13B|OLMo-2|13|base|olmo2-13b|0||1||stages
olmo2-13b-sft|allenai/OLMo-2-1124-13B-SFT|OLMo-2|13|sft|olmo2-13b|1|olmo2-13b-base|1||stages
olmo2-13b-dpo|allenai/OLMo-2-1124-13B-DPO|OLMo-2|13|dpo|olmo2-13b|2|olmo2-13b-base|1||stages
olmo2-13b-instruct|allenai/OLMo-2-1124-13B-Instruct|OLMo-2|13|instruct|olmo2-13b|3|olmo2-13b-base|1||stages
qwen25-0.5b-base|Qwen/Qwen2.5-0.5B|Qwen2.5|0.5|base||-1||1||scale
qwen25-0.5b-instruct|Qwen/Qwen2.5-0.5B-Instruct|Qwen2.5|0.5|instruct||-1|qwen25-0.5b-base|1||scale
qwen25-1.5b-base|Qwen/Qwen2.5-1.5B|Qwen2.5|1.5|base||-1||1||scale
qwen25-1.5b-instruct|Qwen/Qwen2.5-1.5B-Instruct|Qwen2.5|1.5|instruct||-1|qwen25-1.5b-base|1||scale
qwen25-3b-base|Qwen/Qwen2.5-3B|Qwen2.5|3|base||-1||1||scale
qwen25-3b-instruct|Qwen/Qwen2.5-3B-Instruct|Qwen2.5|3|instruct||-1|qwen25-3b-base|1||scale
qwen25-7b-base|Qwen/Qwen2.5-7B|Qwen2.5|7|base||-1||1||scale
qwen25-7b-instruct|Qwen/Qwen2.5-7B-Instruct|Qwen2.5|7|instruct||-1|qwen25-7b-base|1||scale
qwen25-14b-base|Qwen/Qwen2.5-14B|Qwen2.5|14|base||-1||1||scale
qwen25-14b-instruct|Qwen/Qwen2.5-14B-Instruct|Qwen2.5|14|instruct||-1|qwen25-14b-base|1||scale
qwen25-32b-base|Qwen/Qwen2.5-32B|Qwen2.5|32|base||-1||2||scale
qwen25-32b-instruct|Qwen/Qwen2.5-32B-Instruct|Qwen2.5|32|instruct||-1|qwen25-32b-base|2||scale
gemma3-1b-pt|google/gemma-3-1b-pt|Gemma-3|1|base||-1||1||scale
gemma3-1b-it|google/gemma-3-1b-it|Gemma-3|1|instruct||-1|gemma3-1b-pt|1||scale
gemma3-4b-pt|google/gemma-3-4b-pt|Gemma-3|4|base||-1||1|--no-images|scale
gemma3-4b-it|google/gemma-3-4b-it|Gemma-3|4|instruct||-1|gemma3-4b-pt|1|--no-images|scale
gemma3-12b-pt|google/gemma-3-12b-pt|Gemma-3|12|base||-1||1|--no-images|scale
gemma3-12b-it|google/gemma-3-12b-it|Gemma-3|12|instruct||-1|gemma3-12b-pt|1|--no-images|scale
llama31-70b-base|meta-llama/Llama-3.1-70B|Llama-3.1|70|base||-1||2|--quantization fp8|llama70
llama31-70b-instruct|meta-llama/Llama-3.1-70B-Instruct|Llama-3.1|70|instruct||-1|llama31-70b-base|2|--quantization fp8|llama70
EOF
)

select_tags () {
  if [ -n "$MODELS" ]; then echo $MODELS; return; fi
  local g
  for g in $SETS; do
    echo "$REGISTRY" | awk -F'|' -v g="$g" '$11==g {print $1}'
  done
}
field () { echo "$REGISTRY" | awk -F'|' -v t="$1" -v k="$2" '$1==t {print $k}'; }

TAGS=$(select_tags | awk '!seen[$0]++')
for t in $TAGS; do
  [ -z "$(field $t 2)" ] && { echo "unknown tag: $t"; exit 1; }
done
mkdir -p $OUT/_logs
STATUS=$OUT/_logs/STATUS.txt

# ---------------- STAGE download (login node) ----------------
if [ "$STAGE" = "download" ]; then
  export HF_HUB_OFFLINE=0
  for t in $TAGS; do
    id=$(field $t 2)
    echo "== $t  ($id)"
    python - "$id" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo = sys.argv[1]
# safetensors + configs/tokenizers only; skip the duplicate "original/" (Meta) and consolidated
# (Mistral) weight copies unless they are the only weights or MISTRAL_NATIVE=1 needs them
import os
ignore = ["original/*", "*.pth", "*.gguf", "*.bin"]
if os.environ.get("MISTRAL_NATIVE", "0") != "1":
    ignore.append("consolidated*")
from huggingface_hub import HfApi
files = HfApi().list_repo_files(repo)
hf_format = any(f.startswith("model-") and f.endswith(".safetensors") for f in files) or "model.safetensors" in files
if not hf_format and "consolidated*" in ignore:
    ignore.remove("consolidated*")
    print("  note: no HF-format weights in this repo; downloading the consolidated checkpoint -> run with MISTRAL_NATIVE=1")
path = snapshot_download(repo, ignore_patterns=ignore)
print("  ->", path)
PY
  done
  echo "disk used by the HF cache:"; du -sh "$HF_HOME" 2>/dev/null
  exit 0
fi

# ---------------- STAGE run ----------------
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
if [ -z "${SLURM_JOB_ID:-}" ]; then export CUDA_VISIBLE_DEVICES=$GPUS; fi
IFS=',' read -ra GPU_ARR <<< "${CUDA_VISIBLE_DEVICES:-0}"
NGPU=${#GPU_ARR[@]}

aggregate () {
  python experiments/revision/base_vs_instruct_aggregate.py --root $OUT 2>&1 | tee $OUT/_logs/aggregate.log
}
if [ "$STAGE" = "aggregate" ]; then aggregate; exit 0; fi

# clean pair file (same as the audit script) if it is not there yet
if [ ! -f "$PAIRS" ]; then
  mkdir -p "$(dirname $PAIRS)"
python - "$SPLIT" "$PAIRS" <<'PY'
import sys, pandas as pd
src, dst = sys.argv[1], sys.argv[2]
df = pd.read_csv(src)
df.insert(0, "row_index", range(len(df)))
cols = ["aae_context", "aae_continuation", "sae_context", "sae_continuation"]
ok = df[cols].notna().all(axis=1) & df[cols].astype(str).apply(lambda s: s.str.strip().str.len() > 0).all(axis=1)
df[ok].to_csv(dst, index=False)
print(f"pairs: kept {ok.sum()} of {len(df)} rows -> {dst}")
PY
fi

done_all () {   # every requested task has a summary file
  local t=$1 k
  for k in ${TASKS//,/ }; do [ -s $OUT/$t/${k}_summary.csv ] || return 1; done
  return 0
}

run_one () {    # $1 tag  $2 comma list of GPUs to use
  local t=$1 gpus=$2
  if done_all $t; then echo "[skip] $t"; echo "SKIP  $t" >> $STATUS; return; fi
  local id=$(field $t 2) fam=$(field $t 3) size=$(field $t 4) kind=$(field $t 5) pipe=$(field $t 6)
  local stage=$(field $t 7) base=$(field $t 8) extra=$(field $t 10)
  local ngpu=$(awk -F',' '{print NF}' <<< "$gpus")
  if [[ "$id" == mistralai/* && "$MISTRAL_NATIVE" == "1" ]]; then extra="$extra --tokenizer-mode mistral"; fi
  ensure_cached "$id" $OUT/_logs/cache_$t.log || { echo "FAIL  $t: model not in the cache (see $OUT/_logs/cache_$t.log)" | tee -a $STATUS; return; }
  echo "[run ] $t  on GPU(s) $gpus  $(date '+%F %T')"
  local t0=$SECONDS
  if run_logged $OUT/_logs/$t.log $t env CUDA_VISIBLE_DEVICES=$gpus VLLM_TP=$ngpu python experiments/revision/base_vs_instruct.py \
        --model-id "$id" --tag $t --family "$fam" --size-b $size --kind $kind \
        --pipeline "$pipe" --stage $stage --base-tag "$base" \
        --pairs $PAIRS --full-dataset $FULL --out-dir $OUT --tasks $TASKS \
        --n-lp $N_LP --n-mc $N_MC --n-sent $N_SENT --batch-size $BATCH --tp $ngpu $extra \
        && done_all $t; then
    echo "OK    $t  $(( (SECONDS-t0)/60 )) min" | tee -a $STATUS
  else
    echo "FAIL  $t  (see $OUT/_logs/$t.log)" | tee -a $STATUS
  fi
}

SMALL=(); LARGE=()
for t in $TAGS; do
  if [ "$(field $t 9)" = "1" ]; then SMALL+=($t); else LARGE+=($t); fi
done
echo "=== base_vs_instruct started $(date '+%F %T')  GPUs=${CUDA_VISIBLE_DEVICES}  1-GPU: ${#SMALL[@]}  2-GPU: ${#LARGE[@]}" | tee -a $STATUS

# 1-GPU checkpoints: two workers (one per GPU) when 2 GPUs are visible
if [ ${#SMALL[@]} -gt 0 ]; then
  if [ "$NGPU" -ge 2 ] && [ "$PARALLEL" = "1" ]; then
    # two jobs share the terminal: print each bar as a tagged line every PROGRESS_INTERVAL s
    worker () { local g=$1; shift; local PROGRESS_MODE=lines; for t in "$@"; do run_one $t $g; done; }
    Q0=(); Q1=()
    for i in "${!SMALL[@]}"; do if (( i % 2 == 0 )); then Q0+=(${SMALL[$i]}); else Q1+=(${SMALL[$i]}); fi; done
    worker ${GPU_ARR[0]} "${Q0[@]}" &
    P0=$!
    [ ${#Q1[@]} -gt 0 ] && { worker ${GPU_ARR[1]} "${Q1[@]}" & P1=$!; }
    wait $P0; [ -n "${P1:-}" ] && wait $P1
  else
    for t in "${SMALL[@]}"; do run_one $t ${GPU_ARR[0]}; done
  fi
fi

# larger checkpoints: all visible GPUs (tensor parallel)
ALLG=$(IFS=,; echo "${GPU_ARR[*]:0:2}")
for t in "${LARGE[@]}"; do
  if [ "$NGPU" -lt 2 ]; then echo "SKIP  $t (needs 2 GPUs)" | tee -a $STATUS; continue; fi
  run_one $t $ALLG
done

echo "=== finished $(date '+%F %T')" | tee -a $STATUS
aggregate
