"""Photo Studio worker (T-0600): Runpod Serverless handler for ALP's Photo Studio.

Runs in the public Photo Studio image (workers/photo_studio/image/: runpod/worker-comfyui plus the
open weights baked in, nothing private), started by boot.sh; this handler starts ComfyUI. Nothing is written anywhere except the container's own disk,
which goes when the worker scales to zero. No image data is logged.

Input (job["input"]):
    {"op": "warm", "preload": true}                 wait until ready (and load the edit model), return timings
    {"op": "edit", "images": [b64, ...], "steps": [step, ...], "seed": 42, "megapixels": 1.0}
step:
    {"kind": "qwen", "prompt": "...", "refs": ["prev" | 0 | 1 | 2, ...], "denoise": 1.0}   Qwen-Image-Edit-2511
    {"kind": "tryon", "person": "prev" | 0, "garment": 1, "category": "tops" | "bottoms" | "one-pieces"}
    {"kind": "upscale", "ref": "prev" | 0}                                   2x Real-ESRGAN
    {"kind": "body", "ref": "prev" | 0, "deltas": {"chest": 1, "waist": -1, ...}, "k": 0.04}
        segmentation-guided horizontal reshape (face and head rows never move); deltas are size
        steps per area (chest/bust, waist, hips, thighs), clamped to -2..+3
"prev" is the previous step's result (or the first photo for the first step).
Output: {"image": b64 JPEG, "width", "height", "timings": [...], "boot_s"}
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
except ImportError:  # unit tests import the pure warp helpers without the runtime
    runpod = None

COMFY = "http://127.0.0.1:8188"
COMFY_DIR = os.environ.get("COMFY_DIR", "/comfyui")
READY_DIR = "/tmp/studio-ready"
BOOT_T0 = float(os.environ.get("STUDIO_BOOT_T0") or time.time())
UNET = "qwen_image_edit_2511_fp8_e4m3fn_scaled_lightning_comfyui_4steps_v1.0.safetensors"
TEXT_ENCODER = "qwen_2.5_vl_7b_fp8_scaled.safetensors"
VAE = "qwen_image_vae.safetensors"
UPSCALER = "RealESRGAN_x4plus.pth"
FASHN_WEIGHTS = "/opt/fashn/weights"
MAX_SIDE = 4096

_fashn = None
_fashn_lock = threading.Lock()
_comfy_proc = None


def _ready(name: str) -> bool:
    return os.path.exists(os.path.join(READY_DIR, name))


def _wait_for(names: list[str], job=None, label: str = "Getting the studio ready", timeout: float = 900) -> None:
    t0 = time.time()
    last = 0.0
    while not all(_ready(n) for n in names):
        if os.path.exists(os.path.join(READY_DIR, "FAILED")):
            raise RuntimeError("Worker set-up failed")
        if time.time() - t0 > timeout:
            raise RuntimeError("Worker set-up timed out")
        if job and time.time() - last > 3:
            done = sum(_ready(n) for n in names)
            runpod.serverless.progress_update(job, json.dumps({"stage": "warming", "label": label,
                                                               "done": done, "of": len(names)}))
            last = time.time()
        time.sleep(0.5)


def _start_comfy() -> None:
    global _comfy_proc
    _wait_for(["comfy_weights"], timeout=1800)
    _comfy_proc = subprocess.Popen(
        ["python", "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188", "--disable-auto-launch",
         "--disable-metadata"],
        cwd=COMFY_DIR, stdout=open("/tmp/comfy.log", "ab"), stderr=subprocess.STDOUT)
    for _ in range(600):
        try:
            urllib.request.urlopen(COMFY + "/system_stats", timeout=2)
            open(os.path.join(READY_DIR, "comfy_up"), "w").close()
            return
        except Exception:
            time.sleep(0.5)
    open(os.path.join(READY_DIR, "FAILED"), "w").close()


def _post(path: str, data: dict) -> dict:
    req = urllib.request.Request(COMFY + path, json.dumps(data).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=30))


def _get(path: str) -> dict:
    return json.load(urllib.request.urlopen(COMFY + path, timeout=30))


def _decode(b64: str):
    from PIL import Image, ImageOps

    if "," in b64[:80]:
        b64 = b64.split(",", 1)[1]
    im = Image.open(io.BytesIO(base64.b64decode(b64)))
    im = ImageOps.exif_transpose(im).convert("RGB")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    return im


def _to_input(im) -> str:
    name = f"studio_{uuid.uuid4().hex}.png"
    im.save(os.path.join(COMFY_DIR, "input", name))
    return name


def _qwen_graph(inputs: list[str], prompt: str, seed: int, mp: float, denoise: float = 1.0) -> dict:
    g = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": TEXT_ENCODER, "type": "qwen_image", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": VAE}},
        "5": {"class_type": "ModelSamplingAuraFlow", "inputs": {"model": ["1", 0], "shift": 3.1}},
        "6": {"class_type": "CFGNorm", "inputs": {"model": ["5", 0], "strength": 1.0}},
    }
    enc = {"clip": ["2", 0], "vae": ["3", 0]}
    for i, name in enumerate(inputs[:3]):
        g[f"1{i}"] = {"class_type": "LoadImage", "inputs": {"image": name}}
        g[f"2{i}"] = {"class_type": "ImageScaleToTotalPixels",
                      "inputs": {"image": [f"1{i}", 0], "upscale_method": "lanczos", "megapixels": mp, "resolution_steps": 8}}
        enc[f"image{i + 1}"] = [f"2{i}", 0]
    g["30"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": dict(enc, prompt=prompt)}
    g["31"] = {"class_type": "TextEncodeQwenImageEditPlus", "inputs": dict(enc, prompt="")}
    g["32"] = {"class_type": "FluxKontextMultiReferenceLatentMethod",
               "inputs": {"conditioning": ["30", 0], "reference_latents_method": "index_timestep_zero"}}
    g["33"] = {"class_type": "FluxKontextMultiReferenceLatentMethod",
               "inputs": {"conditioning": ["31", 0], "reference_latents_method": "index_timestep_zero"}}
    g["40"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["3", 0]}}
    g["41"] = {"class_type": "KSampler", "inputs": {"model": ["6", 0], "seed": seed, "steps": 4, "cfg": 1.0,
                                                    "sampler_name": "euler", "scheduler": "simple", "positive": ["32", 0],
                                                    "negative": ["33", 0], "latent_image": ["40", 0], "denoise": denoise}}
    g["42"] = {"class_type": "VAEDecode", "inputs": {"samples": ["41", 0], "vae": ["3", 0]}}
    g["43"] = {"class_type": "SaveImage", "inputs": {"images": ["42", 0], "filename_prefix": "studio"}}
    return g


def _upscale_graph(name: str) -> dict:
    return {
        "1": {"class_type": "LoadImage", "inputs": {"image": name}},
        "2": {"class_type": "UpscaleModelLoader", "inputs": {"model_name": UPSCALER}},
        "3": {"class_type": "ImageUpscaleWithModel", "inputs": {"upscale_model": ["2", 0], "image": ["1", 0]}},
        "4": {"class_type": "ImageScaleBy", "inputs": {"image": ["3", 0], "upscale_method": "lanczos", "scale_by": 0.5}},
        "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0], "filename_prefix": "studio"}},
    }


def _run_graph(graph: dict):
    from PIL import Image

    pid = _post("/prompt", {"prompt": graph})["prompt_id"]
    t0 = time.time()
    while True:
        hist = _get("/history/" + pid)
        if pid in hist:
            break
        if time.time() - t0 > 600:
            raise RuntimeError("Edit timed out")
        time.sleep(0.25)
    entry = hist[pid]
    if (entry.get("status") or {}).get("status_str") != "success":
        raise RuntimeError("Edit failed")
    for node in entry["outputs"].values():
        for im in node.get("images", []):
            path = os.path.join(COMFY_DIR, "output", im.get("subfolder") or "", im["filename"])
            out = Image.open(path).convert("RGB")
            os.remove(path)
            return out
    raise RuntimeError("Edit produced no image")


def _tryon(person, garment, category: str):
    global _fashn
    with _fashn_lock:
        if _fashn is None:
            from fashn_vton import TryOnPipeline

            _fashn = TryOnPipeline(weights_dir=FASHN_WEIGHTS)
        cat = category if category in ("tops", "bottoms", "one-pieces") else "tops"
        return _fashn(person_image=person, garment_image=garment, category=cat).images[0]


_preloaded = False


def _preload() -> float | None:
    """Load the edit model into the GPU with one tiny edit, so Alan's first real edit is warm-fast."""
    global _preloaded
    if _preloaded:
        return 0.0
    from PIL import Image

    t0 = time.time()
    name = _to_input(Image.new("RGB", (256, 256), (128, 128, 128)))
    try:
        _run_graph(_qwen_graph([name], "Keep the image unchanged.", 1, 0.06))
        _preloaded = True
    except Exception:
        return None
    finally:
        try:
            os.remove(os.path.join(COMFY_DIR, "input", name))
        except OSError:
            pass
    return round(time.time() - t0, 1)


# --- body shape (T-0603) ------------------------------------------------------------------------
# A human-parser-guided horizontal reshape: each image row is widened or narrowed about the body's
# centre line, by an amount that follows smooth bands at chest, waist, hips and thighs. The face and
# head rows never move; the background beside the body follows smoothly and is tidied by the Qwen
# pass that follows. Pure numpy (+ OpenCV remap), so it is unit-tested without a GPU.

BODY_MIN, BODY_MAX = -2, 3
_BODY_LABELS = (3, 4, 5, 6, 7, 10, 14, 16)        # top dress skirt pants belt scarf legs torso
_HEAD_LABELS = (1, 2, 9, 11)                       # face hair hat glasses
# band centre below the chin, in head heights, and width (sigma) in head heights
_BANDS = {"chest": (0.75, 0.45), "waist": (1.75, 0.4), "hips": (2.35, 0.4), "thighs": (3.1, 0.55)}
_BANDS["bust"] = _BANDS["chest"]
_parser = None


def body_profile(seg, deltas: dict, k: float = 0.04):
    """Per-row scale factor (len H) from a label map and size-step deltas. Head rows stay 1.0."""
    import numpy as np

    h = seg.shape[0]
    face_rows = np.where((seg == 1).any(axis=1))[0]
    head_rows = np.where(np.isin(seg, _HEAD_LABELS).any(axis=1))[0]
    body_rows = np.where(np.isin(seg, _BODY_LABELS).any(axis=1))[0]
    if len(body_rows) == 0:
        return np.ones(h)
    if len(face_rows):
        chin = int(face_rows.max())
        head_h = max(8.0, (chin - (head_rows.min() if len(head_rows) else face_rows.min())) * 0.95)
    else:  # no face in shot: treat the top of the body as the chin, head height from body height
        chin = int(body_rows.min())
        head_h = max(8.0, (body_rows.max() - body_rows.min()) / 6.5)
    y = np.arange(h, dtype=float)
    amount = np.zeros(h)
    for area, steps in (deltas or {}).items():
        if area not in _BANDS:
            continue
        steps = max(BODY_MIN, min(BODY_MAX, float(steps)))
        mu, sig = _BANDS[area]
        amount += steps * np.exp(-0.5 * ((y - (chin + mu * head_h)) / (sig * head_h)) ** 2)
    amount = np.clip(amount, BODY_MIN, BODY_MAX)
    neck = np.clip((y - chin) / (0.35 * head_h), 0, 1)      # 0 at the chin, 1 just below the neck
    return 1.0 + k * amount * neck


def body_map(seg, scale):
    """OpenCV remap grids (map_x, map_y) for a per-row scale about the body's centre line."""
    import numpy as np

    h, w = seg.shape
    body = np.isin(seg, _BODY_LABELS)
    cx = np.full(h, np.nan)
    half = np.full(h, np.nan)
    for r in np.where(body.any(axis=1))[0]:
        xs = np.where(body[r])[0]
        cx[r], half[r] = (xs[0] + xs[-1]) / 2.0, max(4.0, (xs[-1] - xs[0]) / 2.0)
    ok = ~np.isnan(cx)
    rows = np.arange(h)
    if ok.sum() == 0:
        cx[:], half[:] = w / 2, w / 4
    else:
        cx = np.interp(rows, rows[ok], cx[ok])
        half = np.interp(rows, rows[ok], half[ok])
    win = max(3, h // 40) | 1
    kern = np.ones(win) / win
    cx = np.convolve(np.pad(cx, win // 2, mode="edge"), kern, mode="valid")
    half = np.convolve(np.pad(half, win // 2, mode="edge"), kern, mode="valid")
    s = np.asarray(scale, dtype=float)[:, None]
    hw = half[:, None]
    margin = 0.9 * hw
    xo = np.arange(w, dtype=float)[None, :]
    e = np.abs(xo - cx[:, None])
    sign = np.sign(xo - cx[:, None])
    inner = e <= s * hw
    a = (s - 1.0) * hw / margin                        # < 1 by construction (|s-1| <= 0.2)
    taper = (e - (s - 1.0) * hw * (1.0 + hw / margin)) / (1.0 - a)
    d = np.where(inner, e / s, np.where(e <= hw + margin, taper, e))
    map_x = (cx[:, None] + sign * d).astype(np.float32)
    map_y = np.repeat(np.arange(h, dtype=np.float32)[:, None], w, axis=1)
    return map_x, map_y


def _body_reshape(img, deltas: dict, k: float):
    import cv2
    import numpy as np
    from PIL import Image

    global _parser
    with _fashn_lock:
        if _parser is None:
            from fashn_human_parser import FashnHumanParser

            _parser = FashnHumanParser()
        seg = _parser.predict(img)
    arr = np.asarray(img)
    map_x, map_y = body_map(seg, body_profile(seg, deltas, k))
    out = cv2.remap(arr, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return Image.fromarray(out)


def _pick(ref, photos: list, prev):
    if ref == "prev" or ref is None:
        return prev
    return photos[int(ref)]


def handler(job):
    inp = job.get("input") or {}
    op = inp.get("op") or "edit"
    t_job = time.time()
    if op == "warm":
        _wait_for(["comfy_weights", "comfy_up"], job)
        up_s = round(time.time() - BOOT_T0, 1)
        preload_s = _preload() if inp.get("preload") else None
        return {"ready": True, "boot_s": round(time.time() - BOOT_T0, 1), "comfy_up_s": up_s,
                "preload_s": preload_s, "tryon_ready": _ready("fashn")}

    photos = [_decode(b) for b in (inp.get("images") or [])][:6]
    steps = inp.get("steps") or []
    if not photos or not steps or len(steps) > 6:
        return {"error": "bad_request"}
    seed = int(inp.get("seed") or 42)
    mp = min(max(float(inp.get("megapixels") or 1.0), 0.3), 2.0)
    prev = photos[0]
    timings = []
    for i, step in enumerate(steps):
        kind = step.get("kind")
        need = ["fashn"] if kind in ("tryon", "body") else ["comfy_weights", "comfy_up"]
        _wait_for(need, job)
        runpod.serverless.progress_update(job, json.dumps({"stage": "step", "step": i + 1, "of": len(steps), "kind": kind}))
        t0 = time.time()
        if kind == "qwen":
            refs = step.get("refs") or ["prev"]
            names = [_to_input(_pick(r, photos, prev)) for r in refs[:3]]
            den = min(max(float(step.get("denoise") or 1.0), 0.2), 1.0)  # < 1: a light touch-up that keeps the layout
            prev = _run_graph(_qwen_graph(names, str(step.get("prompt") or "")[:2000], seed + i, mp, den))
            for n in names:
                try:
                    os.remove(os.path.join(COMFY_DIR, "input", n))
                except OSError:
                    pass
        elif kind == "tryon":
            prev = _tryon(_pick(step.get("person", "prev"), photos, prev), _pick(step.get("garment", 1), photos, prev),
                          str(step.get("category") or "tops"))
        elif kind == "body":
            k = min(max(float(step.get("k") or 0.04), 0.02), 0.06)
            prev = _body_reshape(_pick(step.get("ref", "prev"), photos, prev), step.get("deltas") or {}, k)
        elif kind == "upscale":
            name = _to_input(_pick(step.get("ref", "prev"), photos, prev))
            prev = _run_graph(_upscale_graph(name))
            os.remove(os.path.join(COMFY_DIR, "input", name))
        else:
            return {"error": "bad_step"}
        timings.append({"kind": kind, "s": round(time.time() - t0, 1)})
    buf = io.BytesIO()
    prev.save(buf, "JPEG", quality=92)
    return {"image": base64.b64encode(buf.getvalue()).decode(), "width": prev.size[0], "height": prev.size[1],
            "timings": timings, "job_s": round(time.time() - t_job, 1), "boot_s": round(time.time() - BOOT_T0, 1)}


if __name__ == "__main__":
    os.makedirs(READY_DIR, exist_ok=True)
    threading.Thread(target=_start_comfy, daemon=True).start()
    runpod.serverless.start({"handler": handler})
