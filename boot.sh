#!/usr/bin/env bash
# Photo Studio video worker boot (T-0650). The image's CMD. Every weight is baked into the public image
# (workers/studio_video/image/), so nothing is downloaded: mark the weights ready and start the
# handler, which starts ComfyUI. No secrets, no network volume.
# Optional hotfix: a template env VIDEO_HANDLER_B64 (open code) replaces the baked handler.
set -u
export STUDIO_BOOT_T0="$(date +%s.%N)"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
R=/tmp/video-ready
mkdir -p "$R"
TCMALLOC="$(ldconfig -p | grep -Po "libtcmalloc.so.\d" | head -n 1)"; export LD_PRELOAD="${TCMALLOC}"

H=/video_handler.py
if [ -n "${VIDEO_HANDLER_B64:-}" ]; then
  echo "$VIDEO_HANDLER_B64" | base64 -d > /tmp/video_handler.py && H=/tmp/video_handler.py
fi

if ls /opt/studio-weights/wan2.2_i2v_high_noise_14B_fp8_scaled.part01-of-*.safetensors >/dev/null 2>&1 \
   && ls /opt/studio-weights/wan2.2_i2v_low_noise_14B_fp8_scaled.part01-of-*.safetensors >/dev/null 2>&1; then
  touch "$R/weights"
else
  echo "video: baked weights missing" && touch "$R/FAILED"
fi

cd / && exec python -u "$H"
