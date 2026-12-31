# Photo Studio video worker image (T-0650): Wan 2.2 image-to-video A14B (Apache-2.0), ComfyUI fp8 build,
# with the lightx2v 4-step LoRAs, all baked in so a cold start downloads nothing.
# Public image, open code and open weights only, NO secrets. Built by the image's GitHub Actions
# workflow (build-video.yml). The three big files (the two 14B experts and the UMT5 text encoder) are
# added afterwards by `crane append` as <= 4 GB shard layers (shard_layers.py), because the registry
# limits layer size; this Dockerfile adds placeholders that studio_shards resolves.
ARG BASE=runpod/worker-comfyui:5.10.0-base
FROM ${BASE}

ENV PYTHONUNBUFFERED=1 HF_HUB_DISABLE_TELEMETRY=1

# Small weights, one layer each (each well under the layer limit).
RUN mkdir -p /comfyui/models/vae /comfyui/models/loras \
 && wget -q -O /comfyui/models/vae/wan_2.1_vae.safetensors \
      https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors
RUN wget -q -O /comfyui/models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors \
      https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors
RUN wget -q -O /comfyui/models/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors \
      https://huggingface.co/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors

# Placeholders for the sharded models (studio_shards loads /opt/studio-weights/<name>.partNN-of-MM).
RUN mkdir -p /comfyui/models/diffusion_models /comfyui/models/text_encoders /opt/studio-weights \
 && for f in diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled \
             text_encoders/umt5_xxl_fp8_e4m3fn_scaled; do \
      printf '{"studio_shards": true}' > "/comfyui/models/$f.safetensors"; done

COPY studio_shards /comfyui/custom_nodes/studio_shards
COPY handler.py /video_handler.py
COPY boot.sh /video_boot.sh
ENV STUDIO_VIDEO_BAKED=1
CMD ["bash", "/video_boot.sh"]
