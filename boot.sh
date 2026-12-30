#!/usr/bin/env bash
# Private AI worker boot (T-0609). The image's CMD. The weights are baked into the public image under
# /opt/model (workers/private_ai/image/), so nothing is downloaded. Starts vLLM on 127.0.0.1 only
# (never exposed), then the Runpod handler. No secrets, no network volume.
#
# Privacy: no request logging (vLLM's default; --enable-log-requests is never set), no uvicorn
# access log, Runpod SDK logging at ERROR, Hugging Face offline. Images arrive inline and are
# decoded in memory.
#
# To use a network volume later instead of baked weights: set PRIVATE_AI_MODEL_DIR to the volume
# path (e.g. /runpod-volume/qwen3.8-27b-fp8), see README.md.
set -u
export PRIVATE_AI_BOOT_T0="$(date +%s.%N)"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
       VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 RUNPOD_DEBUG_LEVEL="${RUNPOD_DEBUG_LEVEL:-ERROR}"
MODEL_DIR="${PRIVATE_AI_MODEL_DIR:-/opt/model}"
MAX_LEN="${PRIVATE_AI_MAX_LEN:-32768}"
GPU_UTIL="${PRIVATE_AI_GPU_UTIL:-0.92}"
rm -f /tmp/private-ai-FAILED

H=/private_ai_handler.py
if [ -n "${PRIVATE_AI_HANDLER_B64:-}" ]; then
  echo "$PRIVATE_AI_HANDLER_B64" | base64 -d > /tmp/private_ai_handler.py && H=/tmp/private_ai_handler.py
fi

if [ ! -f "$MODEL_DIR/config.json" ]; then
  echo '{"private_ai": "weights_missing"}'; touch /tmp/private-ai-FAILED
else
  (
    vllm serve "$MODEL_DIR" --served-model-name "${PRIVATE_AI_SERVED_NAME:-private}" \
      --host 127.0.0.1 --port 8000 --max-model-len "$MAX_LEN" --gpu-memory-utilization "$GPU_UTIL" \
      --max-num-seqs 4 --limit-mm-per-prompt '{"image": 6, "video": 0}' \
      --disable-uvicorn-access-log --uvicorn-log-level warning \
      || touch /tmp/private-ai-FAILED
  ) &
fi

cd / && exec python3 -u "$H"
