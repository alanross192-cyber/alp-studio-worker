# Private AI worker image (T-0609): vLLM + the Runpod handler. Public image, open code, NO secrets.
# The open model weights (Qwen3.8-27B FP8, Apache-2.0) are added afterwards by `crane append` as
# <= 3.8 GB layers under /opt/model (weight_layers.py), because the registry limits layer size.
# Built by .github/workflows/build-private-ai.yml in the public mirror repo.
ARG BASE=vllm/vllm-openai:v0.36.0
FROM ${BASE}

ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
    PRIVATE_AI_MODEL=Qwen/Qwen3.8-27B-FP8 PRIVATE_AI_MODEL_DIR=/opt/model
RUN python3 -m pip install --no-cache-dir "runpod==1.8.*" && mkdir -p /opt/model
COPY handler.py /private_ai_handler.py
COPY boot.sh /private_ai_boot.sh
ENTRYPOINT []
CMD ["bash", "/private_ai_boot.sh"]
