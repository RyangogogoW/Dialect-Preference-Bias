# Sourced by the run_*.sh scripts.
#
#   run_logged LOGFILE TAG COMMAND [ARGS...]
#
# Runs COMMAND with its stdout+stderr piped through progress_split.py:
#   * progress bars (tqdm / vLLM / HF loading)  -> terminal only (never written to LOGFILE)
#   * everything else                           -> LOGFILE only (errors are also shown in the terminal)
# Returns COMMAND's exit code; supervises its subprocess group on interruption.
#
# Environment knobs:
#   PROGRESS_MODE=auto|live|lines   auto: live redraw when stderr is a terminal, else one line
#                                   per bar every PROGRESS_INTERVAL seconds (SLURM .out files)
#   PROGRESS_INTERVAL=30            seconds between printed lines in "lines" mode
#   ECHO_LOG=1                      also show the non-progress output in the terminal
export PYTHONUNBUFFERED=1
if [ -z "${COLUMNS:-}" ]; then
  COLUMNS=$(tput cols 2>/dev/null || echo 120)
fi
export COLUMNS
_PROGRESS_SPLIT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/progress_split.py"

run_logged () {
  local log=$1 tag=$2
  shift 2
  local mode=${PROGRESS_MODE:-auto}
  if [ "$mode" = "auto" ]; then
    if [ -t 2 ]; then mode=live; else mode=lines; fi
  fi
  mkdir -p "$(dirname -- "$log")"
  : > "$log"
  local echo_flag=""
  [ "${ECHO_LOG:-0}" = "1" ] && echo_flag="--echo"
  # The wrapper owns the model subprocess/session, including signal cleanup.
  python -u "$_PROGRESS_SPLIT" --log "$log" --tag "$tag" --mode "$mode" \
      --interval "${PROGRESS_INTERVAL:-30}" $echo_flag --command "$@" &
  local progress_pid=$!
  # A shell builtin wait lets the runner's INT/TERM trap run immediately.
  wait "$progress_pid"
}
