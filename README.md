# Photo Studio video worker (T-0650)

Runpod Serverless worker for every Photo Studio clip: Animate (including loops and "End on photo 2")
and Body shape's "Also make a before-to-after clip". Alan, 31 Dec 2026: Photo Studio always uses
private AI, for every photo. No hosted or outside video model (Seedance, hosted Wan, Veo and the like)
is used any more.

- **Model:** Wan 2.2 image-to-video A14B (Apache-2.0), the ComfyUI fp8 build
  (`Comfy-Org/Wan_2.2_ComfyUI_Repackaged`), with the lightx2v 4-step distillation LoRAs, the UMT5-XXL
  fp8 text encoder and the Wan 2.1 VAE. It uses two experts: 2 steps on the high-noise one, then 2 on
  the low-noise one, at cfg 1.
  - Photo to clip uses ComfyUI's `WanImageToVideo` node.
  - First frame plus last frame uses `WanFirstLastFrameToVideo`, with the same weights. This gives
    loops, end-on-photo-2 and before-to-after.
- **Why this model:**
  - It is the strongest open image-to-video model with a real first+last-frame mode that fits one
    48 GB GPU.
  - Wan 2.2 TI2V 5B is cheaper, but its quality is lower and it has no last-frame input.
  - Bigger open models need 80 GB cards or several GPUs.
- **What it makes:** 5 s at 16 fps (81 frames), at 480p (832×480 pixel area) or 720p (1280×720), in the
  photo's own shape between 9:16 and 16:9.
  - The model has no 1080p, so the page doesn't offer it.
  - Clips longer than about 5 s drift, so only 5 s is offered. The handler accepts up to 121 frames
    (7.5 s), so a longer length is one line in `photo_studio.VIDEO_MODELS`.
  - Camera and motion are written into the prompt (the model has no camera controls).
- **Clothing rule:** ALP checks bare skin on core before a clip. If skin covers at least 35% of the
  person below the head, or the check can't run, ALP first dresses a copy in plain fitted sportswear on
  the image endpoint (face kept), then animates that copy. The video prompt also says sportswear, and the
  negative prompt lists nudity. The original photo is not changed.
- **Image:** `ghcr.io/alanross192-cyber/alp-studio-worker:video-<date>-<sha>` (`:video-latest`), the
  Photo Studio worker's public package under its own tags. It is built on `runpod/worker-comfyui:5.10.0-base`
  with every weight baked in (about 37 GB of weights).
  - The two 14B experts and the text encoder are <= 4 GB `.safetensors` shard layers
    (`photo_studio/image/shard_layers.py`), joined at load time by the `studio_shards` ComfyUI node.
  - A cold start downloads nothing.
  - Built by `image/publish.sh`, which pushes branch `build-video` of
    `alanross192-cyber/alp-studio-worker`; GitHub Actions then builds the image.
- **Endpoint:** `alp-studio-video`.
  - 48 GB tier (A6000/A40 first, L40S only when those are out of stock).
  - Workers min 0 / max 1, idle timeout 120 s, FlashBoot on.
  - The same EU Secure Cloud data centres as the private AI endpoint.
  - 25 min execution limit, **no network volume** (no standing charges).

## Privacy

- ALP sends the photo inline (base64 JPEG, re-encoded on core, so no photo metadata such as place or
  camera leaves) inside the request.
- The clip comes back base64 in the response and is stored only on core. Nothing is kept on Runpod:
  the handler deletes ComfyUI's input and output files after each clip, and the container disk goes
  when the worker stops.
- ComfyUI runs with `--disable-metadata`.
- No content in logs: the handler prints only an exception type on failure. Errors return
  `{"error": "failed"}`, never text that could quote the input.

## Cost and speed (estimates, to be measured on the first live run)

| What | GPU time | Cost at $0.00034/s |
|---|---|---|
| One 5 s clip, 480p (warm) | about 110 s | about $0.04 |
| One 5 s clip, 720p (warm) | about 330 s | about $0.11 |
| Waking from asleep: start-up and model load (about 150 s) plus the 120 s idle tail | about 270 s | about $0.09, once per wake-up |

ALP shows these figures before a clip is made, including the start-up when the video studio is
asleep. It writes the real cost of each clip (the endpoint's execution and delay time) to
`ai_ledger`. If the measured times differ, change `est_s` and `VIDEO_COLD_S` in
`api/services/photo_studio.py`.

The page warms the video endpoint when the Animate sheet opens, or when "Also make a before-to-after
clip" is ticked. While it starts, the progress line says "Warming up the video studio (about N min)",
then "Animating" and "Saving the clip".

## Build and create (Grok)

```bash
workers/studio_video/image/publish.sh            # pushes build-video; wait for the Actions build (about 1-2 h)
set -a; . ~/.runpod/env; set +a                  # RUNPOD_API_KEY, never printed
python3 workers/studio_video/deploy_endpoint.py --image ghcr.io/alanross192-cyber/alp-studio-worker:video-<tag>
# -> {"template_id": ..., "endpoint": {"id": ...}}; put the id in core's api env:
#    PHOTO_STUDIO_VIDEO_ENDPOINT_ID=<id>   (deploy/core/docker-compose.yml reads it), then recreate the api
```

Update later: re-run `publish.sh`, then `deploy_endpoint.py --image ...:video-<new tag> --template-id ID
--endpoint-id ID`. To try a handler change before the image is rebuilt, add `--handler-override`.
