#!/usr/bin/env bash
set -euo pipefail

# Force-restart gateway, send one real inference request, then inspect health/logs.
# This script is Linux-oriented and intentionally avoids opening the frontend.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

MODEL_PATH="${MODEL_PATH:-}"
MODEL_NAME="${MODEL_NAME:-janusvln}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-12367}"
GPU_IDS="${GPU_IDS:-}"
MEM_PER_GPU="${MEM_PER_GPU:-14GiB}"
MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-8}"
BATCH_WAIT_MS="${BATCH_WAIT_MS:-8}"
MAX_QUEUE_SIZE="${MAX_QUEUE_SIZE:-2048}"
REQUEST_TIMEOUT_S="${REQUEST_TIMEOUT_S:-600}"
PROMPT_TEXT="${PROMPT_TEXT:-请基于当前观察，给出下一步导航动作。}"
# Default to an inline data URL so probe does not depend on external network.
IMAGE_URL="${IMAGE_URL:-data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO7Z0e0AAAAASUVORK5CYII=}"
STARTUP_WAIT_S="${STARTUP_WAIT_S:-300}"
HEALTH_RETRY_INTERVAL_S="${HEALTH_RETRY_INTERVAL_S:-2}"
PROBE_CURL_CONNECT_TIMEOUT_S="${PROBE_CURL_CONNECT_TIMEOUT_S:-10}"
PROBE_CURL_MAX_TIME_S="${PROBE_CURL_MAX_TIME_S:-180}"

LOG_DIR="${LOG_DIR:-${REPO_ROOT}/logs}"
GATEWAY_LOG="${LOG_DIR}/gateway_restart_probe.log"
PROBE_REQUEST_ID="probe-$(date +%s)"
PROBE_REQ_JSON="${LOG_DIR}/probe_request_${PROBE_REQUEST_ID}.json"
PROBE_RESP_JSON="${LOG_DIR}/probe_response_${PROBE_REQUEST_ID}.json"
HEALTH_JSON="${LOG_DIR}/healthz_${PROBE_REQUEST_ID}.json"
LIVE_LOG_JSON="${LOG_DIR}/live_logs_${PROBE_REQUEST_ID}.json"

usage() {
  cat <<'EOF'
Usage:
  MODEL_PATH=/path/to/JanusVLN_Extra bash scripts/restart_probe_gateway.sh

Optional env vars:
  MODEL_NAME=janusvln
  HOST=0.0.0.0
  PORT=12367
  GPU_IDS=0,1,2,3,4,5,6
  MEM_PER_GPU=14GiB
  MAX_BATCH_SIZE=8
  BATCH_WAIT_MS=8
  MAX_QUEUE_SIZE=2048
  REQUEST_TIMEOUT_S=600
  PROMPT_TEXT='请基于当前观察，给出下一步导航动作。'
  IMAGE_URL='data:image/png;base64,...'
  STARTUP_WAIT_S=300
  HEALTH_RETRY_INTERVAL_S=2
  PROBE_CURL_CONNECT_TIMEOUT_S=10
  PROBE_CURL_MAX_TIME_S=180
  LOG_DIR=/tmp/janusvln_logs

Outputs:
  logs/gateway_restart_probe.log
  logs/probe_request_<request_id>.json
  logs/probe_response_<request_id>.json
  logs/healthz_<request_id>.json
  logs/live_logs_<request_id>.json
EOF
}

if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
  usage
  exit 0
fi

if [[ -z "${MODEL_PATH}" ]]; then
  echo "[ERROR] MODEL_PATH is required"
  usage
  exit 1
fi

mkdir -p "${LOG_DIR}"

if ! command -v curl >/dev/null 2>&1; then
  echo "[ERROR] curl is required but not found"
  exit 1
fi

if [[ -z "${GPU_IDS}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_IDS="$(nvidia-smi --query-gpu=index --format=csv,noheader | tr -d ' ' | paste -sd, -)"
  fi
fi

if [[ -z "${GPU_IDS}" ]]; then
  echo "[ERROR] GPU_IDS is empty and auto-detection failed"
  exit 1
fi

echo "[1/5] Force-kill old gateway processes ..."
# Try graceful kill first.
pkill -f "serve_openai.py" >/dev/null 2>&1 || true
pkill -f "uvicorn.*serve_openai" >/dev/null 2>&1 || true
pkill -f "start_gateway_autoshard.sh" >/dev/null 2>&1 || true
sleep 2

# Escalate to SIGKILL if still alive.
leftover="$(pgrep -af "serve_openai.py|uvicorn.*serve_openai|start_gateway_autoshard.sh" || true)"
if [[ -n "${leftover}" ]]; then
  echo "[WARN] Old processes still alive, force-killing ..."
  while read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%% *}"
    kill -9 "${pid}" >/dev/null 2>&1 || true
  done <<< "${leftover}"
fi

sleep 1
if pgrep -af "serve_openai.py|uvicorn.*serve_openai|start_gateway_autoshard.sh" >/dev/null 2>&1; then
  echo "[ERROR] Unable to clean old gateway processes"
  pgrep -af "serve_openai.py|uvicorn.*serve_openai|start_gateway_autoshard.sh" || true
  exit 1
fi

echo "[2/5] Start fresh gateway in background ..."
# Reuse the existing launcher to stay aligned with repository defaults.
nohup env \
  MODEL_PATH="${MODEL_PATH}" \
  MODEL_NAME="${MODEL_NAME}" \
  HOST="${HOST}" \
  PORT="${PORT}" \
  GPU_IDS="${GPU_IDS}" \
  MEM_PER_GPU="${MEM_PER_GPU}" \
  MAX_BATCH_SIZE="${MAX_BATCH_SIZE}" \
  BATCH_WAIT_MS="${BATCH_WAIT_MS}" \
  MAX_QUEUE_SIZE="${MAX_QUEUE_SIZE}" \
  REQUEST_TIMEOUT_S="${REQUEST_TIMEOUT_S}" \
  bash scripts/start_gateway_autoshard.sh > "${GATEWAY_LOG}" 2>&1 &
GATEWAY_SHELL_PID=$!
echo "[INFO] Launcher PID: ${GATEWAY_SHELL_PID}"
echo "[INFO] Log file: ${GATEWAY_LOG}"

echo "[3/5] Wait until gateway HTTP is reachable ..."
start_ts="$(date +%s)"
while true; do
  if curl -sS "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1; then
    break
  fi
  now_ts="$(date +%s)"
  elapsed="$((now_ts - start_ts))"
  if (( elapsed >= STARTUP_WAIT_S )); then
    echo "[ERROR] Gateway startup timeout after ${STARTUP_WAIT_S}s"
    echo "[INFO] Last 120 log lines:"
    tail -n 120 "${GATEWAY_LOG}" || true
    exit 1
  fi
  sleep "${HEALTH_RETRY_INTERVAL_S}"
done

echo "[4/5] Send one real inference request (no frontend) ..."
echo "[INFO] Probe request_id: ${PROBE_REQUEST_ID}"
echo "[INFO] Probe curl timeout: connect=${PROBE_CURL_CONNECT_TIMEOUT_S}s total=${PROBE_CURL_MAX_TIME_S}s"
cat > "${PROBE_REQ_JSON}" <<EOF
{
  "model": "${MODEL_NAME}",
  "strict_single_turn": true,
  "debug_timing": true,
  "client_request_id": "${PROBE_REQUEST_ID}",
  "messages": [
    {
      "role": "user",
      "content": [
        {"type": "text", "text": "${PROMPT_TEXT}"},
        {"type": "image_url", "image_url": {"url": "${IMAGE_URL}"}}
      ]
    }
  ]
}
EOF

set +e
http_code="$(curl -sS -o "${PROBE_RESP_JSON}" -w "%{http_code}" \
  --connect-timeout "${PROBE_CURL_CONNECT_TIMEOUT_S}" \
  --max-time "${PROBE_CURL_MAX_TIME_S}" \
  "http://127.0.0.1:${PORT}/v1/chat/completions" \
  -H "Content-Type: application/json" \
  -d @"${PROBE_REQ_JSON}")"
curl_rc=$?
set -e

if [[ ${curl_rc} -ne 0 ]]; then
  echo "[WARN] Probe curl exited with code ${curl_rc}"
  http_code="curl_error_${curl_rc}"
fi

echo "[INFO] Probe HTTP code: ${http_code}"
if [[ "${http_code}" != "200" ]]; then
  echo "[WARN] Probe request failed. Response body:"
  cat "${PROBE_RESP_JSON}" || true
fi

echo "[5/5] Query health and live logs ..."
curl -sS "http://127.0.0.1:${PORT}/healthz" > "${HEALTH_JSON}" || true
curl -sS "http://127.0.0.1:${PORT}/v1/debug/logs/${PROBE_REQUEST_ID}" > "${LIVE_LOG_JSON}" || true

echo
echo "========== SUMMARY =========="
echo "gateway_log: ${GATEWAY_LOG}"
echo "probe_request_json: ${PROBE_REQ_JSON}"
echo "probe_response_json: ${PROBE_RESP_JSON}"
echo "healthz_json: ${HEALTH_JSON}"
echo "live_logs_json: ${LIVE_LOG_JSON}"
echo "request_id: ${PROBE_REQUEST_ID}"
echo "probe_http_code: ${http_code}"
echo "============================="

echo "[INFO] healthz snapshot:"
cat "${HEALTH_JSON}" || true

echo
echo "[INFO] tail gateway log (last 80 lines):"
tail -n 80 "${GATEWAY_LOG}" || true
