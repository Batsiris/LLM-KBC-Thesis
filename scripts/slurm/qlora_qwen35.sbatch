#!/bin/bash
#SBATCH --job-name=kbc-qlora35
#SBATCH --partition=ampere
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=05:55:00
#SBATCH --signal=INT@120
#SBATCH --open-mode=append

# Always use submit mode: Slurm opens logs before shell variables can expand.
# No GPU is requested for native CPU preflight. Other modes request one GPU.
set -Eeuo pipefail
trap 'rc=$?; printf "ERROR line=%s exit=%s command=%q\n" "$LINENO" "$rc" "$BASH_COMMAND" >&2; exit "$rc"' ERR
if [[ "${1:-}" = submit ]]; then
  shift
  [[ $# -eq 2 ]] || { echo "Usage: bash $0 submit preflight|smoke|train|inference RUN_ID" >&2; exit 2; }
  case "$1" in preflight) gpu=();; smoke|train|inference) gpu=(--gpus=1);; *) echo "Invalid mode" >&2; exit 2;; esac
  [[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo "Invalid run ID" >&2; exit 2; }
  : "${BENCH_SCRATCH_ROOT:?Set an existing scratch root}"
  log_dir="${QLORA_LOG_DIR:-$BENCH_SCRATCH_ROOT/logs/qlora}"
  resolved=$(realpath -m -- "$log_dir")
  home_path=$(realpath -e -- "$HOME")
  [[ "$log_dir" = /* && "$resolved" != "$home_path" && "$resolved" != "$home_path/"* ]] || { echo "Logs must be outside HOME" >&2; exit 2; }
  mkdir -p -- "$resolved"
  sbatch --export=ALL "${gpu[@]}" --output="$resolved/qlora-%j.out" --error="$resolved/qlora-%j.err" "${BASH_SOURCE[0]}" "$@"
  exit $?
fi
[[ -n "${SLURM_JOB_ID:-}" && $# -eq 2 ]] || { echo "Use submit mode" >&2; exit 2; }
[[ "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,79}$ ]] || { echo "Invalid run ID" >&2; exit 2; }
case "$1" in preflight|smoke|train|inference) ;; *) echo "Invalid mode" >&2; exit 2;; esac
: "${BENCH_SCRATCH_ROOT:?Set existing scratch root}"
: "${QLORA_PYTHON:?Set isolated qlora-qwen35 Python executable}"
: "${QLORA_DATA_DIR:?Set directory containing frozen train.jsonl and val.jsonl}"
[[ "$QLORA_PYTHON" = /* && -x "$QLORA_PYTHON" ]] || { echo "Invalid Python path" >&2; exit 2; }
home_path=$(realpath -e -- "$HOME")
outside_home() {
  local name="$1" resolved
  [[ "${!name}" = /* ]] || { echo "$name must be absolute" >&2; return 2; }
  resolved=$(realpath -m -- "${!name}")
  [[ "$resolved" != "$home_path" && "$resolved" != "$home_path/"* ]] || { echo "$name falls inside HOME" >&2; return 2; }
  printf -v "$name" '%s' "$resolved"
}
outside_home BENCH_SCRATCH_ROOT
[[ -d "$BENCH_SCRATCH_ROOT" && -w "$BENCH_SCRATCH_ROOT" ]] || { echo "Scratch root missing/unwritable" >&2; exit 2; }
python_parent=$(dirname -- "$QLORA_PYTHON"); outside_home python_parent
python_target="$QLORA_PYTHON"; outside_home python_target
export HF_HOME="${HF_HOME:-$BENCH_SCRATCH_ROOT/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export QLORA_OUTPUT_ROOT="${QLORA_OUTPUT_ROOT:-$BENCH_SCRATCH_ROOT/results/qlora35}"
export QLORA_CHECKPOINT_ROOT="${QLORA_CHECKPOINT_ROOT:-$BENCH_SCRATCH_ROOT/checkpoints/qlora35}"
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
for name in HF_HOME HF_HUB_CACHE QLORA_OUTPUT_ROOT QLORA_CHECKPOINT_ROOT XDG_CACHE_HOME HF_XET_CACHE HF_ASSETS_CACHE HF_MODULES_CACHE TORCH_HOME TRITON_CACHE_DIR CUDA_CACHE_PATH PIP_CACHE_DIR TMPDIR TMP TEMP PYTHONPYCACHEPREFIX; do
  outside_home "$name"
  mkdir -p -- "${!name}"
  printf 'STORAGE %s=%q\n' "$name" "${!name}"
done
for name in TRANSFORMERS_CACHE PYTORCH_TRANSFORMERS_CACHE PYTORCH_PRETRAINED_BERT_CACHE; do
  [[ -z "${!name:-}" ]] || { echo "Unset legacy override $name" >&2; exit 2; }
done
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
cd "${REPO_ROOT:-${SLURM_SUBMIT_DIR:?Submit from repository root}}"
printf 'SOURCE %s\n' "$(git rev-parse HEAD)"
git status --short
sha256sum -- "$QLORA_DATA_DIR/train.jsonl"
output="$QLORA_OUTPUT_ROOT/$1-$2"
[[ ! -e "$output" && ! -L "$output" ]] || { echo "Refusing existing output $output" >&2; exit 2; }
if [[ "$1" = inference ]]; then
  : "${QLORA_ADAPTER_DIR:?Set full-training completed adapter directory}"
  "$QLORA_PYTHON" -m llm_kbc.qlora_inference --profile qwen35 \
    --dataset "$QLORA_DATA_DIR/val.jsonl" --adapter-dir "$QLORA_ADAPTER_DIR" \
    --cache-dir "$HF_HUB_CACHE" --output "$output/predictions.jsonl"
else
  options=()
  case "$1" in preflight) options=(--preflight-only);; smoke) options=(--smoke);; esac
  "$QLORA_PYTHON" -m llm_kbc.qlora_train --profile qwen35 \
    --data-dir "$QLORA_DATA_DIR" --output-dir "$output" \
    --checkpoint-dir "$QLORA_CHECKPOINT_ROOT/$1-$2" --cache-dir "$HF_HUB_CACHE" \
    --tmp-dir "$TMPDIR" --expected-train-sha256 ad37cd30d1ff4b9f1ef2579b25e64093b202c40da11e8c412e13386f1e5d332e \
    "${options[@]}"
fi
