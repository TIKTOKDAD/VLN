#!/usr/bin/env bash
set -euo pipefail

# One-click launcher for JanusVLN OpenAI gateway with auto-shard.
# It auto-builds --devices and --max_memory for selected GPUs.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODEL_PATH="${MODEL_PATH:-}"
MODEL_NAME="${MODEL_NAME:-janusvln}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-12367}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
BATCH_WAIT_MS="${BATCH_WAIT_MS:-8}"
MAX_QUEUE_SIZE="${MAX_QUEUE_SIZE:-2048}"
REQUEST_TIMEOUT_S="${REQUEST_TIMEOUT_S:-600}"
MEM_PER_GPU="${MEM_PER_GPU:-14GiB}"

# Optional: provide GPU indices, e.g. GPU_IDS="0,1,2,3,4,5,6"
GPU_IDS="${GPU_IDS:-}"

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/path/to/JanusVLN_Extra bash scripts/start_gateway_autoshard.sh

Optional env vars:
  MODEL_NAME=janusvln
  HOST=0.0.0.0
  PORT=12367
  MAX_BATCH_SIZE=8
  BATCH_WAIT_MS=8
  MAX_QUEUE_SIZE=2048
  REQUEST_TIMEOUT_S=600
  MEM_PER_GPU=14GiB
  GPU_IDS=0,1,2,3,4,5,6

Examples:
  MODEL_PATH=/data/JanusVLN_Extra GPU_IDS=0,1,2,3 MEM_PER_GPU=14GiB bash scripts/start_gateway_autoshard.sh
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "${MODEL_PATH}" ]]; then
  echo "[ERROR] MODEL_PATH is required."
  usage
  exit 1
fi

if [[ -z "${GPU_IDS}" ]]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[ERROR] nvidia-smi not found and GPU_IDS is empty."
    echo "        Set GPU_IDS manually, e.g. GPU_IDS=0,1,2,3"
    exit 1
  fi
  GPU_IDS="$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd, -)"
fi

if [[ -z "${GPU_IDS}" ]]; then
  echo "[ERROR] No GPUs detected."
  exit 1
fi

IFS=',' read -r -a GPU_ARRAY <<< "${GPU_IDS}"
DEVICES=""
MAX_MEMORY=""

for gpu in "${GPU_ARRAY[@]}"; do
  gpu="${gpu// /}"
  [[ -z "${gpu}" ]] && continue

  dev="cuda:${gpu}"
  if [[ -z "${DEVICES}" ]]; then
    DEVICES="${dev}"
  else
    DEVICES="${DEVICES},${dev}"
  fi

  mem_item="${gpu}=${MEM_PER_GPU}"
  if [[ -z "${MAX_MEMORY}" ]]; then
    MAX_MEMORY="${mem_item}"
  else
    MAX_MEMORY="${MAX_MEMORY},${mem_item}"
  fi
done

if [[ -z "${DEVICES}" ]]; then
  echo "[ERROR] Parsed empty device list from GPU_IDS=${GPU_IDS}"
  exit 1
fi

echo "[INFO] MODEL_PATH=${MODEL_PATH}"
echo "[INFO] MODEL_NAME=${MODEL_NAME}"
echo "[INFO] DEVICES=${DEVICES}"
echo "[INFO] MAX_MEMORY=${MAX_MEMORY}"
echo "[INFO] HOST=${HOST} PORT=${PORT}"

python src/serve_openai.py \
  --model_path "${MODEL_PATH}" \
  --model_name "${MODEL_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --max_batch_size "${MAX_BATCH_SIZE}" \
  --batch_wait_ms "${BATCH_WAIT_MS}" \
  --max_queue_size "${MAX_QUEUE_SIZE}" \
  --request_timeout_s "${REQUEST_TIMEOUT_S}" \
  --devices "${DEVICES}" \
  --auto_shard \
  --max_memory "${MAX_MEMORY}"
