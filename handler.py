"""Photo Studio video worker (T-0650): Runpod Serverless handler for ALP's private video clips.

Every Photo Studio clip (Animate, loops, end-on-photo-2 and Body shape's before-to-after) runs here, on
our own endpoint, never on a hosted video API. Model: Wan 2.2 image-to-video A14B (Apache-2.0), the
ComfyUI fp8 build with the lightx2v 4-step distillation LoRAs, all baked into the public image
(workers/studio_video/image/). First+last frame uses ComfyUI's WanFirstLastFrameToVideo node with the
same weights. Nothing is written anywhere except the container's own disk (inputs and outputs are
deleted after each clip; the disk goes when the worker scales to zero). No image data or prompt text
is logged.

Input (job["input"]):
    {"op": "warm", "preload": true}      wait until ComfyUI is up (and load both experts), return timings
    {"op": "video", "image": b64, "last_image": b64 | null, "prompt": "...", "negative": "...",
     "width": 832, "height": 480, "frames": 81, "fps": 16, "seed": 42}
        frames is 4n+1 (17..121); width/height multiples of 16 (256..1280)
Progress (runpod progress_update, JSON text): {"stage": "loading" | "moving" | "decoding" | "saving", "pct": 0-100}
Output: {"video": b64 MP4 (H.264), "width", "height", "frames", "fps", "timings": {...}, "boot_s"}
        or {"error": "bad_request" | "failed"}
"""
from __future__ import annotations

import base64
import io
import json
import os
import subprocess
import threading
import time
import urllib.request
import uuid

try:
    import runpod
except ImportError:  # unit tests import the pure graph helpers without the runtime
    runpod = None

COMFY = "127.0.0.1:8188"
COMFY_DIR = os.environ.get("COMFY_DIR", "/comfyui")
READY_DIR = "/tmp/video-ready"
BOOT_T0 = float(os.environ.get("STUDIO_BOOT_T0") or time.time())
HIGH = "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors"
LOW = "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors"
LORA_HIGH = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
LORA_LOW = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
TEXT_ENCODER = "umt5_xxl_fp8_e4m3fn_scaled.safetensors"
VAE = "wan_2.1_vae.safetensors"
STEPS, SPLIT, SHIFT = 4, 2, 5.0           # lightx2v: 2 steps on the high-noise expert, 2 on the low-noise one
MAX_SIDE, MIN_SIDE = 1280, 256
MAX_FRAMES = 121
MAX_MP4 = 9 * 1024 * 1024                 # re-encode smaller above this, so the result fits Runpod's response
NEGATIVE = ("nudity, naked, nsfw, exposed body, static frame, blurry, low quality, jpeg artefacts, distorted face, "
            "deformed hands, extra fingers, extra limbs, morphing, flicker, cuts, scene change, text, watermark")
# node ids the progress mapping relies on
N_HIGH, N_LOW, N_DECODE, N_SAVE = "30", "31", "40", "42"

_comfy_proc = None


def _ready(name: str) -> bool:
    return os.path.exists(os.path.join(READY_DIR, name))


def _progress(job, stage: str, pct: int) -> None:
    if job and runpod:
        runpod.serverless.progress_update(job, json.dumps({"stage": stage, "pct": int(max(0, min(100, pct)))}))


def _wait_for(names: list[str], job=None, timeout: float = 900) -> None:
    t0 = time.time()
    last = 0.0
    while not all(_ready(n) for n in names):
        if os.path.exists(os.path.join(READY_DIR, "FAILED")):
            raise RuntimeError("Worker set-up failed")
        if time.time() - t0 > timeout:
            raise RuntimeError("Worker set-up timed out")
        if job and time.time() - last > 3:
            _progress(job, "loading", 0)
            last = time.time()
        time.sleep(0.5)


def _start_comfy() -> None:
    global _comfy_proc
    _wait_for(["weights"], timeout=1800)
    _comfy_proc = subprocess.Popen(
        ["python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch",
         "--disable-metadata"],
        cwd=COMFY_DIR, stdout=open("/tmp/comfy.log", "ab"), stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            urllib.request.urlopen(f"http://{COMFY}/system_stats", timeout=2)
            open(os.path.join(READY_DIR, "comfy_up"), "w").close()
            return
        except Exception:
            time.sleep(0.5)
    open(os.path.join(READY_DIR, "FAILED"), "w").close()


def _post(path: str, data: dict) -> dict:
    req = urllib.request.Request(f"http://{COMFY}{path}", json.dumps(data).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def _get(path: str) -> dict:
    return json.load(urllib.request.urlopen(f"http://{COMFY}{path}", timeout=30))


# --- pure helpers (unit-tested without a GPU) --------------------------------------------------

def clean_size(width, height) -> tuple[int, int]:
    """Width and height as the model needs them: multiples of 16, each side 256..1280."""
    def one(v):
        try:
            v = int(v)
        except (TypeError, ValueError):
            v = 480
        return max(MIN_SIDE, min(MAX_SIDE, v)) // 16 * 16
    return one(width), one(height)


def clean_frames(frames) -> int:
    """Frame count as the model needs it: 4n+1, 17..121 (81 = 5 s at 16 fps)."""
    try:
        f = int(frames)
    except (TypeError, ValueError):
        f = 81
    f = max(17, min(MAX_FRAMES, f))
    return (f - 1) // 4 * 4 + 1


def video_graph(start: str, end: str | None, prompt: str, negative: str, width: int, height: int,
                frames: int, fps: float, seed: int, steps: int = STEPS, split: int = SPLIT) -> dict:
    """The ComfyUI graph: Wan 2.2 I2V (or first+last frame when `end` is given), two experts, 4 steps."""
    g: dict = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": HIGH, "weight_dtype": "default"}},
        "2": {"class_type": "UNETLoader", "inputs": {"unet_name": LOW, "weight_dtype": "default"}},
        "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "wan", "device": "default"}},
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "5": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["1", 0], "lora_name": LORA_HIGH, "strength_model": 1.0}},
        "6": {"class_type": "LoraLoaderModelOnly", "inputs": {"model": ["2", 0], "lora_name": LORA_LOW, "strength_model": 1.0}},
        "7": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["5", 0], "shift": SHIFT}},
        "8": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["6", 0], "shift": SHIFT}},
        "10": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["3", 0]}},
        "11": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["3", 0]}},
        "12": {"class_type": "LoadImage", "inputs": {"image": start}},
        "13": {"class_type": "ImageScale", "inputs": {"image": ["12", 0], "upscale_method": "lanczos",
                                                      "width": width, "height": height, "crop": "center"}},
    }
    cond = {"positive": ["10", 0], "negative": ["11", 0], "vae": ["4", 0], "width": width, "height": height,
            "length": frames, "batch_size": 1, "start_image": ["13", 0]}
    if end:
        g["14"] = {"class_type": "LoadImage", "inputs": {"image": end}}
        g["15"] = {"class_type": "ImageScale", "inputs": {"image": ["14", 0], "upscale_method": "lanczos",
                                                          "width": width, "height": height, "crop": "center"}}
        g["20"] = {"class_type": "WanFirstLastFrameToVideo", "inputs": dict(cond, end_image=["15", 0])}
    else:
        g["20"] = {"class_type": "WanImageToVideo", "inputs": cond}
    sampler = {"cfg": 1.0, "sampler_name": "euler", "scheduler": "simple", "noise_seed": int(seed), "steps": steps,
               "positive": ["20", 0], "negative": ["20", 1]}
    g[N_HIGH] = {"class_type": "KSamplerAdvanced", "inputs": dict(sampler, model=["7", 0], add_noise="enable",
                                                                  latent_image=["20", 2], start_at_step=0,
                                                                  end_at_step=split, return_with_leftover_noise="enable")}
    g[N_LOW] = {"class_type": "KSamplerAdvanced", "inputs": dict(sampler, model=["8", 0], add_noise="disable",
                                                                 latent_image=[N_HIGH, 0], start_at_step=split,
                                                                 end_at_step=10000, return_with_leftover_noise="disable")}
    g[N_DECODE] = {"class_type": "VAEDecode", "inputs": {"samples": [N_LOW, 0], "vae": ["4", 0]}}
    g["41"] = {"class_type": "CreateVideo", "inputs": {"images": [N_DECODE, 0], "fps": float(fps)}}
    g[N_SAVE] = {"class_type": "SaveVideo", "inputs": {"video": ["41", 0], "filename_prefix": "video/studio",
                                                       "format": "mp4", "codec": "h264"}}
    return g


def stage_for(node: str | None, value: int = 0, maximum: int = 1) -> tuple[str, int]:
    """ComfyUI's "executing"/"progress" messages -> (stage word, percent of the whole clip)."""
    frac = value / max(1, maximum)
    if node == N_HIGH:
        return "moving", 8 + int(42 * frac)
    if node == N_LOW:
        return "moving", 50 + int(38 * frac)
    if node == N_DECODE:
        return "decoding", 90
    if node in ("41", N_SAVE):
        return "saving", 96
    return "loading", 4


# --- running a graph ---------------------------------------------------------------------------

def _decode(b64: str):
    from PIL import Image, ImageOps

    if "," in b64[:80]:
        b64 = b64.split(",", 1)[1]
    im = Image.open(io.BytesIO(base64.b64decode(b64)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > 2048:
        im.thumbnail((2048, 2048))
    return im


def _to_input(im) -> str:
    name = f"video_{uuid.uuid4().hex}.png"
    im.save(os.path.join(COMFY_DIR, "input", name))
    return name


def _rm(path: str) -> None:
    try:
        os.remove(path)
    except OSError:
        pass


def _run(graph: dict, job=None, timeout: float = 1500) -> str:
    """Queue the graph, report progress, return the saved video's path."""
    client = uuid.uuid4().hex
    ws = None
    try:
        import websocket  # websocket-client, in the worker-comfyui base image

        ws = websocket.create_connection(f"ws://{COMFY}/ws?clientId={client}", timeout=5)
    except Exception:
        ws = None
    pid = _post("/prompt", {"prompt": graph, "client_id": client})["prompt_id"]
    t0 = time.time()
    node, last = None, 0.0
    while True:
        if time.time() - t0 > timeout:
            try:
                _post("/interrupt", {})
            except Exception:
                pass
            raise RuntimeError("Clip timed out")
        if ws is not None:
            try:
                raw = ws.recv()
            except Exception:       # a quiet socket times out every 5 s; check the history then
                raw = None
            if isinstance(raw, str):
                msg = json.loads(raw)
                data = msg.get("data") or {}
                if data.get("prompt_id") not in (None, pid):
                    continue
                if msg.get("type") == "executing":
                    node = data.get("node")
                    _progress(job, *stage_for(node))
                elif msg.get("type") == "progress" and time.time() - last > 1.5:
                    _progress(job, *stage_for(data.get("node") or node, int(data.get("value") or 0), int(data.get("max") or 1)))
                    last = time.time()
                if not (msg.get("type") == "executing" and data.get("node") is None) and msg.get("type") != "execution_error":
                    continue
        else:
            time.sleep(1.0)
        hist = _get("/history/" + pid)
        if pid in hist:
            break
    if ws is not None:
        try:
            ws.close()
        except Exception:
            pass
    entry = hist[pid]
    if (entry.get("status") or {}).get("status_str") != "success":
        raise RuntimeError("Clip failed")
    for out in entry.get("outputs", {}).values():
        for items in out.values():
            for it in items if isinstance(items, list) else []:
                if isinstance(it, dict) and str(it.get("filename", "")).endswith(".mp4"):
                    return os.path.join(COMFY_DIR, "output", it.get("subfolder") or "", it["filename"])
    raise RuntimeError("Clip produced no video")


def _shrink(path: str, crf: int = 26) -> bytes:
    """Re-encode a too-big clip (H.264, yuv420p, fast start) with PyAV (a ComfyUI dependency)."""
    import av

    out_path = path[:-4] + "_s.mp4"
    with av.open(path) as src, av.open(out_path, "w", options={"movflags": "faststart"}) as dst:
        vin = src.streams.video[0]
        vout = dst.add_stream("libx264", rate=vin.average_rate or 16)
        vout.width, vout.height, vout.pix_fmt = vin.codec_context.width, vin.codec_context.height, "yuv420p"
        vout.options = {"crf": str(crf), "preset": "medium"}
        for frame in src.decode(vin):
            for pkt in vout.encode(frame.reformat(format="yuv420p")):
                dst.mux(pkt)
        for pkt in vout.encode():
            dst.mux(pkt)
    with open(out_path, "rb") as fh:
        data = fh.read()
    _rm(out_path)
    return data


_preloaded = False


def _preload() -> float | None:
    """Load both experts and the text encoder with one tiny clip, so the first real clip is warm-fast."""
    global _preloaded
    if _preloaded:
        return 0.0
    from PIL import Image

    t0 = time.time()
    name = _to_input(Image.new("RGB", (256, 256), (128, 128, 128)))
    try:
        path = _run(video_graph(name, None, "A grey square.", NEGATIVE, 256, 256, 5, 16, 1))
        _rm(path)
        _preloaded = True
    except Exception:
        return None
    finally:
        _rm(os.path.join(COMFY_DIR, "input", name))
    return round(time.time() - t0, 1)


def handler(job):
    inp = job.get("input") or {}
    op = inp.get("op") or "video"
    t_job = time.time()
    if op == "warm":
        _wait_for(["weights", "comfy_up"], job)
        up_s = round(time.time() - BOOT_T0, 1)
        preload_s = _preload() if inp.get("preload") else None
        return {"ready": True, "boot_s": round(time.time() - BOOT_T0, 1), "comfy_up_s": up_s, "preload_s": preload_s}
    if op != "video" or not inp.get("image"):
        return {"error": "bad_request"}
    try:
        first = _decode(inp["image"])
        last = _decode(inp["last_image"]) if inp.get("last_image") else None
    except Exception:
        return {"error": "bad_request"}
    width, height = clean_size(inp.get("width"), inp.get("height"))
    frames = clean_frames(inp.get("frames"))
    fps = max(8.0, min(30.0, float(inp.get("fps") or 16)))
    seed = int(inp.get("seed") or 42) % (2 ** 31)
    prompt = str(inp.get("prompt") or "")[:2000]
    negative = str(inp.get("negative") or NEGATIVE)[:1000]
    _wait_for(["weights", "comfy_up"], job)
    t_ready = time.time()
    names = [_to_input(first)] + ([_to_input(last)] if last is not None else [])
    path = None
    try:
        _progress(job, "loading", 4)
        path = _run(video_graph(names[0], names[1] if last is not None else None, prompt, negative, width, height,
                                frames, fps, seed), job)
        _progress(job, "saving", 98)
        with open(path, "rb") as fh:
            data = fh.read()
        if len(data) > MAX_MP4:
            data = _shrink(path)
            if len(data) > MAX_MP4:
                data = _shrink(path, 32)
    except Exception as exc:  # the type only: never text that could quote the input
        print("video: clip failed:", type(exc).__name__)
        return {"error": "failed"}
    finally:
        for n in names:
            _rm(os.path.join(COMFY_DIR, "input", n))
        if path:
            _rm(path)
    global _preloaded
    _preloaded = True
    return {"video": base64.b64encode(data).decode(), "width": width, "height": height, "frames": frames, "fps": fps,
            "timings": {"wait_s": round(t_ready - t_job, 1), "clip_s": round(time.time() - t_ready, 1)},
            "boot_s": round(time.time() - BOOT_T0, 1)}


if __name__ == "__main__":
    os.makedirs(READY_DIR, exist_ok=True)
    threading.Thread(target=_start_comfy, daemon=True).start()
    runpod.serverless.start({"handler": handler})
