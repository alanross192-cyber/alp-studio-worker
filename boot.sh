#!/usr/bin/env bash
# Photo Studio worker boot (T-0603). The image's CMD. Every weight is baked into the public image
# (workers/photo_studio/image/), so nothing is downloaded: mark the weights ready and start the
# handler, which starts ComfyUI. No secrets, no network volume.
# Optional hotfix: a template env STUDIO_HANDLER_B64 (open code) replaces the baked handler.
set -u
export STUDIO_BOOT_T0="$(date +%s.%N)"
export PYTHONUNBUFFERED=1 HF_HOME="${HF_HOME:-/opt/hf}" HF_HUB_OFFLINE=1
R=/tmp/studio-ready
mkdir -p "$R"
TCMALLOC="$(ldconfig -p | grep -Po "libtcmalloc.so.\d" | head -n 1)"; export LD_PRELOAD="${TCMALLOC}"

H=/studio_handler.py
if [ -n "${STUDIO_HANDLER_B64:-}" ]; then
  echo "$STUDIO_HANDLER_B64" | base64 -d > /tmp/studio_handler.py && H=/tmp/studio_handler.py
fi

if ls /opt/studio-weights/*.part01-of-*.safetensors >/dev/null 2>&1; then
  touch "$R/comfy_weights" "$R/fashn"
else
  echo "studio: baked weights missing" && touch "$R/FAILED"
fi

cd / && exec python -u "$H"
