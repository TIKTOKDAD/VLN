#!/usr/bin/env bash
set -euo pipefail

# Linux one-click A/B comparison:
# compare offline inference output vs gateway output on the same samples.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODEL_PATH="${MODEL_PATH:-}"
DEVICE="${DEVICE:-cuda:0}"
GATEWAY_BASE="${GATEWAY_BASE:-http://127.0.0.1:8000}"
MODEL_NAME="${MODEL_NAME:-janusvln}"
INPUT_JSONL="${INPUT_JSONL:-scripts/gateway_samples.example.jsonl}"
OUTPUT_JSONL="${OUTPUT_JSONL:-ab_compare_result.jsonl}"
TIMEOUT="${TIMEOUT:-120}"
SHOW_MISMATCH_EXAMPLES="${SHOW_MISMATCH_EXAMPLES:-10}"

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/path/to/JanusVLN_Extra bash scripts/run_ab_compare.sh

Optional env vars:
  DEVICE=cuda:0
  GATEWAY_BASE=http://127.0.0.1:8000
  MODEL_NAME=janusvln
  INPUT_JSONL=scripts/gateway_samples.example.jsonl
  OUTPUT_JSONL=ab_compare_result.jsonl
  TIMEOUT=120
  SHOW_MISMATCH_EXAMPLES=10

Example:
  MODEL_PATH=/data/JanusVLN_Extra \
  DEVICE=cuda:0 \
  GATEWAY_BASE=http://127.0.0.1:8000 \
  INPUT_JSONL=scripts/gateway_samples.example.jsonl \
  OUTPUT_JSONL=ab_compare_result.jsonl \
  bash scripts/run_ab_compare.sh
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

if [[ ! -f "${INPUT_JSONL}" ]]; then
  echo "[ERROR] INPUT_JSONL not found: ${INPUT_JSONL}"
  exit 1
fi

echo "[INFO] Checking gateway health: ${GATEWAY_BASE}/healthz"
if ! curl -fsS "${GATEWAY_BASE}/healthz" >/dev/null; then
  echo "[ERROR] Gateway is not reachable. Please start gateway first."
  exit 1
fi

echo "[INFO] Running A/B compare..."
python scripts/ab_compare_gateway.py \
  --model_path "${MODEL_PATH}" \
  --device "${DEVICE}" \
  --gateway_base "${GATEWAY_BASE}" \
  --model_name "${MODEL_NAME}" \
  --input_jsonl "${INPUT_JSONL}" \
  --output_jsonl "${OUTPUT_JSONL}" \
  --timeout "${TIMEOUT}" \
  --strict_single_turn \
  --show_mismatch_examples "${SHOW_MISMATCH_EXAMPLES}"

echo "[INFO] A/B compare done. Result file: ${OUTPUT_JSONL}"
