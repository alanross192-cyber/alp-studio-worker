# ALP Photo Studio worker image

Public Runpod Serverless image for ALP's Photo Studio: `ghcr.io/alanross192-cyber/alp-studio-worker`.

- Built on the public `runpod/worker-comfyui:5.10.0-base` image.
- **Weights baked in** (all open licences): Qwen-Image-Edit-2511 fp8 4-step Lightning (ComfyUI build),
  Qwen2.5-VL 7B fp8 text encoder, Qwen-Image VAE, Real-ESRGAN x4plus, FASHN VTON v1.5 with DWPose
  and the FASHN human parser. A cold start downloads nothing.
- The two big models are stored as several `.safetensors` shards (`/opt/studio-weights/`), each in
  its own image layer of at most 4 GB, because the registry limits layer size. `studio_shards` is a
  tiny ComfyUI custom node that joins the shards when ComfyUI loads the model. It adds no nodes.
- No secrets, no credentials, no user data. Inputs arrive in each request and results go back in
  the response; nothing is stored.

This repository is a mirror. The source lives in the private ALP repository
(`workers/photo_studio/`) and is synced by `workers/photo_studio/image/publish.sh`. Pushing branch
`build` runs `.github/workflows/build.yml`, which tags `<date>-<sha>` and `latest`.
