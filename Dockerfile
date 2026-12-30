# Photo Studio worker image (T-0603): the open weights baked in, so a cold start downloads nothing.
# Public image, open code and open weights only, NO secrets. Built by the image's GitHub Actions
# workflow (build.yml). The two big models (Qwen-Image-Edit-2511 and its text encoder) are added
# afterwards by `crane append` as <= 4 GB shard layers (shard_layers.py), because the registry
# limits layer size; this Dockerfile adds placeholders that studio_shards resolves.
ARG BASE=runpod/worker-comfyui:5.10.0-base
FROM ${BASE}

ENV HF_HOME=/opt/hf PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=0

# Try-on package (pinned) and its deps; torch etc. come from the base image.
RUN uv pip install --python /opt/venv/bin/python \
      "git+https://github.com/fashn-AI/fashn-vton-1.5.git@194a30deb69ebf9acc445a13a8695a0d85aa16ea" \
 && rm -rf /root/.cache/uv

# Small weights (each well under the layer limit) + the human parser's own cache.
RUN set -eux; \
    mkdir -p /comfyui/models/vae /comfyui/models/upscale_models /opt/fashn/weights/dwpose; \
    python - <<'PY'
import os, shutil
from huggingface_hub import hf_hub_download
for repo, name, dest in [
    ("Comfy-Org/Qwen-Image_ComfyUI", "split_files/vae/qwen_image_vae.safetensors", "/comfyui/models/vae"),
    ("fashn-ai/fashn-vton-1.5", "model.safetensors", "/opt/fashn/weights"),
    ("fashn-ai/DWPose", "yolox_l.onnx", "/opt/fashn/weights/dwpose"),
    ("fashn-ai/DWPose", "dw-ll_ucoco_384.onnx", "/opt/fashn/weights/dwpose"),
]:
    p = hf_hub_download(repo_id=repo, filename=name, local_dir="/tmp/hf")
    shutil.move(p, os.path.join(dest, os.path.basename(name)))
shutil.rmtree("/tmp/hf", ignore_errors=True)
from fashn_human_parser import FashnHumanParser
FashnHumanParser(device="cpu")
PY
RUN wget -q -O /comfyui/models/upscale_models/RealESRGAN_x4plus.pth \
      https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth

# Placeholders for the sharded models (studio_shards loads /opt/studio-weights/<name>.partNN-of-MM).
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders /opt/studio-weights \
 && printf '{"studio_shards": true}' > /comfyui/models/diffusion_models/qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_comfyui_4steps_v1.0.safetensors \
 && printf '{"studio_shards": true}' > /comfyui/models/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors

COPY studio_shards /comfyui/custom_nodes/studio_shards
COPY handler.py /studio_handler.py
COPY boot.sh /studio_boot.sh
ENV STUDIO_BAKED=1
CMD ["bash", "/studio_boot.sh"]
