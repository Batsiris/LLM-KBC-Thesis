#!/bin/bash
#SBATCH --job-name=kbc-rag
#SBATCH --partition=ampere
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:55:00
#SBATCH --signal=INT@120
#SBATCH --open-mode=append

# Use this file's submit mode so Slurm opens logs outside /home.
# --output/--error are submission options: shell variables in #SBATCH do not expand.
# This is a separate frozen-context pipeline; baseline scripts remain unchanged.
# RAG_EMPTY_EVIDENCE=1 opts into the Qwen-only matched empty-evidence ablation.
set -Eeuo pipefail
trap 'rc=$?; printf "ERROR file=%s line=%s exit=%s command=%q\n" "${BASH_SOURCE[0]}" "$LINENO" "$rc" "$BASH_COMMAND" >&2; exit "$rc"' ERR
# Submit mode resolves log paths before sbatch opens them; #SBATCH cannot expand shell variables.
if [[ "${1:-}" = submit ]]; then
  shift
  [[ $# -eq 2 ]] || { echo "Expected MODEL RUN_ID" >&2; exit 2; }
  case "$1" in
    array) tasks='0-3%1' ;;
    qwen|ministral|granite|gemma) tasks=0 ;;
    *) echo "Choose qwen, ministral, granite, gemma or array" >&2; exit 2 ;;
  esac
  [[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo "Invalid run ID" >&2; exit 2; }
  : "${BENCH_SCRATCH_ROOT:?Set existing scratch root}"
  export BENCH_LOG_DIR="${BENCH_LOG_DIR:-$BENCH_SCRATCH_ROOT/logs/slurm}"
  home_path=$(realpath -e -- "${HOME:?}")
  for name in BENCH_SCRATCH_ROOT BENCH_LOG_DIR; do
    [[ "${!name}" = /* ]] || { echo "$name must be absolute" >&2; exit 2; }
    resolved=$(realpath -m -- "${!name}")
    [[ "$resolved" != "$home_path" && "$resolved" != "$home_path/"* ]] || { echo "$name must be outside HOME" >&2; exit 2; }
    printf -v "$name" '%s' "$resolved"
  done
  export BENCH_SCRATCH_ROOT
  [[ -d "$BENCH_SCRATCH_ROOT" ]] || { echo "Missing scratch root" >&2; exit 2; }
  mkdir -p -- "$BENCH_LOG_DIR"
  sbatch --export=ALL --open-mode=append --array="$tasks" \
    --output="$BENCH_LOG_DIR/rag-%A_%a.out" --error="$BENCH_LOG_DIR/rag-%A_%a.err" \
    "${BASH_SOURCE[0]}" "$@"
  exit $?
fi
trap 'rc=$?; printf "EXIT job=%s task=%s host=%s cwd=%q exit=%s\n" "${SLURM_JOB_ID:-unknown}" "${SLURM_ARRAY_TASK_ID:-unknown}" "${HOSTNAME:-unknown}" "$PWD" "$rc" >&2' EXIT
printf 'START job=%s task=%s host=%s submit_dir=%q\n' "${SLURM_JOB_ID:-unknown}" "${SLURM_ARRAY_TASK_ID:-unknown}" "${HOSTNAME:-unknown}" "${SLURM_SUBMIT_DIR:-unset}"
[[ $# -eq 2 ]] || { echo "Usage: bash $0 submit qwen|ministral|granite|gemma|array RUN_ID" >&2; exit 2; }
: "${BENCH_SCRATCH_ROOT:?Set BENCH_SCRATCH_ROOT to an existing writable scratch directory}"
: "${BENCH_PYTHON:?Set BENCH_PYTHON to the isolated benchmark-modern Python executable}"
[[ "$BENCH_PYTHON" = /* && -x "$BENCH_PYTHON" ]] || { echo "BENCH_PYTHON must be an absolute executable path" >&2; exit 2; }

# Resolve symlinks before checking home-quota safety. The repository may remain in
# home, but all new writable artifacts/caches and the interpreter must be outside it.
home_path=$(realpath -e -- "${HOME:?HOME must identify the home directory}")
outside_home() {
  local name="$1" resolved
  [[ "${!name}" = /* ]] || { echo "$name must be an absolute path" >&2; return 2; }
  resolved=$(realpath -m -- "${!name}")
  [[ "$resolved" != "$home_path" && "$resolved" != "$home_path/"* ]] || {
    echo "$name resolves inside HOME; refusing a home-quota write/fallback" >&2; return 2;
  }
  printf -v "$name" '%s' "$resolved"
}
outside_home BENCH_SCRATCH_ROOT
[[ -d "$BENCH_SCRATCH_ROOT" && -w "$BENCH_SCRATCH_ROOT" ]] || { echo "Scratch root must already exist and be writable" >&2; exit 2; }
# Validate both parent and target, but retain the venv executable's original path:
# resolving its python symlink to /usr/bin/python would bypass the environment.
interpreter_dir=$(dirname -- "$BENCH_PYTHON")
outside_home interpreter_dir
interpreter_target="$BENCH_PYTHON"
outside_home interpreter_target
export HF_HOME="${HF_HOME:-$BENCH_SCRATCH_ROOT/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${BENCH_CACHE_DIR:-$HF_HOME/hub}}"
export BENCH_CACHE_DIR="${BENCH_CACHE_DIR:-$HF_HUB_CACHE}"
export BENCH_OUTPUT_ROOT="${BENCH_OUTPUT_ROOT:-$BENCH_SCRATCH_ROOT/results/standard_rag}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$BENCH_SCRATCH_ROOT/cache}"
export HF_XET_CACHE="${HF_XET_CACHE:-$HF_HOME/xet}"
export HF_ASSETS_CACHE="${HF_ASSETS_CACHE:-$HF_HOME/assets}"
export HF_MODULES_CACHE="${HF_MODULES_CACHE:-$HF_HOME/modules}"
export TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}"
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$XDG_CACHE_HOME/pip}"
export TMPDIR="${TMPDIR:-$BENCH_SCRATCH_ROOT/tmp}"
export TMP="${TMP:-$TMPDIR}" TEMP="${TEMP:-$TMPDIR}"
export PYTHONPYCACHEPREFIX="${PYTHONPYCACHEPREFIX:-$XDG_CACHE_HOME/pycache}"
storage=(HF_HOME HF_HUB_CACHE BENCH_CACHE_DIR BENCH_OUTPUT_ROOT XDG_CACHE_HOME
         HF_XET_CACHE HF_ASSETS_CACHE HF_MODULES_CACHE TORCH_HOME TRITON_CACHE_DIR
         CUDA_CACHE_PATH PIP_CACHE_DIR TMPDIR TMP TEMP PYTHONPYCACHEPREFIX)
for name in "${storage[@]}"; do outside_home "$name"; done
[[ "$BENCH_CACHE_DIR" = "$HF_HUB_CACHE" ]] || { echo "BENCH_CACHE_DIR and HF_HUB_CACHE must resolve to the same model cache" >&2; exit 2; }
# Older library overrides can defeat the explicit cache settings; fail rather than ignore them.
for name in TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE; do
  if [[ -n "${!name:-}" ]]; then
    outside_home "$name"
    [[ "${!name}" = "$HF_HUB_CACHE" ]] || { echo "$name conflicts with HF_HUB_CACHE; unset it or use the same directory" >&2; exit 2; }
  fi
done
for name in "${storage[@]}"; do
  mkdir -p -- "${!name}"
  probe=$(mktemp "${!name}/.benchmark-write-check.XXXXXXXX")
  # Remove only the empty probe just created here; never clean existing artifacts.
  unlink -- "$probe"
  printf 'STORAGE %s=%q\n' "$name" "${!name}"
done
df -h -- "$BENCH_SCRATCH_ROOT" "$HOME"
df -i -- "$BENCH_SCRATCH_ROOT" "$HOME"
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from the repository root}}"
models=('Qwen/Qwen3.5-9B' 'mistralai/Ministral-3-14B-Instruct-2512' 'ibm-granite/granite-4.1-8b' 'google/gemma-4-31B-it')
case "$1" in
  array)
    task="${SLURM_ARRAY_TASK_ID:?Supply --array=0-3%1}"
    [[ "$task" =~ ^[0-3]$ ]] || { echo "Invalid model array index" >&2; exit 2; }
    model="${models[$task]}" ;;
  qwen|ministral|granite|gemma)
    [[ "${SLURM_ARRAY_TASK_ID:-0}" = 0 ]] || { echo "Single-model execution requires only array task 0" >&2; exit 2; }
    case "$1" in qwen) model="${models[0]}";; ministral) model="${models[1]}";; granite) model="${models[2]}";; gemma) model="${models[3]}";; esac ;;
  *) echo "Choose qwen, ministral, granite, gemma or array" >&2; exit 2 ;;
esac
[[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo "Invalid run ID" >&2; exit 2; }
: "${RAG_CONTEXTS:?Set verified contexts JSONL}"
: "${RAG_RETRIEVAL:?Set retrieval JSONL}"
: "${RAG_ASSEMBLY:?Set assembly directory}"
: "${RAG_DISCOVERY:?Set discovery JSONL}"
: "${RAG_DISCOVERY_CACHE:?Set discovery cache}"
: "${RAG_ARTICLE_STORE:?Set article store}"
: "${RAG_REVISION_CACHE:?Set revision cache}"
: "${RAG_PACKING_ID:?Set independently verified packing SHA256}"
[[ "$RAG_PACKING_ID" =~ ^[0-9a-f]{64}$ ]] || { echo "Invalid packing identity" >&2; exit 2; }
for path in "$RAG_CONTEXTS" "$RAG_RETRIEVAL" "$RAG_DISCOVERY"; do
  [[ -f "$path" ]] || { echo "Missing artifact: $path" >&2; exit 2; }
done
for path in "$RAG_ASSEMBLY" "$RAG_DISCOVERY_CACHE" "$RAG_ARTICLE_STORE" "$RAG_REVISION_CACHE"; do
  [[ -d "$path" ]] || { echo "Missing upstream directory: $path" >&2; exit 2; }
done
extra=()
case "${RAG_EMPTY_EVIDENCE:-0}" in
  0) ;;
  1)
    [[ "$model" = 'Qwen/Qwen3.5-9B' ]] || { echo "Empty evidence requires qwen" >&2; exit 2; }
    extra+=(--empty-evidence) ;;
  *) echo "RAG_EMPTY_EVIDENCE must be 0 or 1" >&2; exit 2 ;;
esac
if [[ -n "${RAG_EXPECTED_RECORDS:-}" ]]; then
  [[ "$RAG_EXPECTED_RECORDS" =~ ^[1-9][0-9]*$ ]] || { echo "Invalid expected record count" >&2; exit 2; }
  extra+=(--expected-records "$RAG_EXPECTED_RECORDS")
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 GIT_OPTIONAL_LOCKS=0
srun --ntasks=1 "$BENCH_PYTHON" -B -m llm_kbc.rag_inference run \
  --contexts "$RAG_CONTEXTS" --config "${RAG_CONFIG:-configs/rag_context_v1.json}" \
  --retrieval "$RAG_RETRIEVAL" --assembly "$RAG_ASSEMBLY" --discovery "$RAG_DISCOVERY" \
  --discovery-cache-dir "$RAG_DISCOVERY_CACHE" --store-dir "$RAG_ARTICLE_STORE" \
  --revision-cache-dir "$RAG_REVISION_CACHE" --expected-packing-identity "$RAG_PACKING_ID" \
  --cache-dir "$HF_HUB_CACHE" --model "$model" --output-root "$BENCH_OUTPUT_ROOT" \
  --run-id "$2" "${extra[@]}"
