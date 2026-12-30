# Private AI worker (T-0609)

Runpod Serverless worker for ALP's and Life Hive's **private** AI provider: our own endpoint, our own
open model, Secure Cloud only. Used for data that must not go to an outside AI company (Life Hive
coach, and next the progress photos). There is **no fallback** to Claude or any other outside AI:
if the endpoint is cold the caller waits; if it is down the caller fails with a clear message.

- **Model:** `Qwen/Qwen3.8-27B-FP8` (Apache-2.0, revision `c3a462cc`), a native vision-language
  model (text + images, video off), 262k context (we serve 32k), thinking mode switchable per
  request, JSON-schema output through vLLM structured output. 30.9 GB of weights.
- **Why this model:** it is the strongest open VLM that fits one 48 GB GPU. The next step up in the
  same family (Qwen3.8-Flash-Next, 186 GB FP8) needs several 80 GB GPUs at $6-14/hr with minutes of
  cold start. Gemma 4 31B is the closest alternative but needs 62 GB in BF16 (80 GB tier, $2.99/hr,
  2.5x the price) for no clear gain on vision or Thai. 48 GB A6000/A40 is $1.22/hr ($0.00034/s).
- **Swappable:** the model is three values: `MODEL`/`MODEL_REV` in the build workflow and
  `PRIVATE_AI_MODEL` in the Dockerfile. Any vLLM-supported chat model works with the same handler
  and the same ALP/Life Hive code (they only see `private`). Rebuild, then `deploy_endpoint.py --image`.
- **Image:** `ghcr.io/alanross192-cyber/alp-studio-worker:private-ai-<date>-<sha>` (the Photo Studio
  worker's public package, own `private-ai-*` tags). vLLM `v0.36.0` + `runpod` + this handler; the
  weights are baked into `/opt/model` as <= 3.8 GB layers (`image/weight_layers.py`), so a cold
  start downloads nothing from Hugging Face. Built by `image/publish.sh` -> branch `build-private-ai`
  of `alanross192-cyber/alp-studio-worker` -> GitHub Actions.
- **Endpoint:** `alp-private-ai`, 48 GB tier, min 0 / max 1 workers, idle timeout 300 s, FlashBoot,
  Secure Cloud EU data centres only, **no network volume** (Alan, 30 Dec 2026: no standing charges).

## Privacy

- Requests go over HTTPS to `api.runpod.ai` and are run on our worker only. Images travel inline
  as base64 `data:` URLs and are decoded in memory; the handler refuses image URLs (nothing is
  fetched) and writes nothing to disk.
- No content in logs: vLLM request logging is off (never `--enable-log-requests`), uvicorn access
  log off, Runpod SDK at ERROR, and the handler prints only status words and numbers. Errors return
  only an exception type, never text that could quote the input.
- ALP and Life Hive call `/runsync` (results returned in the response, kept by Runpod only for its
  short result window) and never store prompts on Runpod.

## Switching to a network volume later

Cold start with baked weights = image pull (only on a new host, unbilled) + vLLM loading 31 GB.
If that becomes too slow: create a network volume in the endpoint's data centre, copy the model to
`/runpod-volume/qwen3.8-27b-fp8`, set `PRIVATE_AI_MODEL_DIR` to that path in the template env, and
pass `--volume-id` to `deploy_endpoint.py`. The image can then drop the weight layers. (A 40 GB
volume costs about $2.80/month.)

## Update / recreate

```bash
workers/private_ai/image/publish.sh        # only when handler.py, boot.sh or image/ changed; wait for the build
set -a; . ~/.runpod/env; set +a            # RUNPOD_API_KEY, never printed
python3 workers/private_ai/deploy_endpoint.py --image ghcr.io/alanross192-cyber/alp-studio-worker:private-ai-<tag> \
    [--template-id ID --endpoint-id ID]
python3 workers/private_ai/smoke.py --endpoint-id ID     # cold + warm timings, JSON schema, one image
```
