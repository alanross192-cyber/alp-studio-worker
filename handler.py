"""Private AI worker (T-0609): Runpod Serverless handler for ALP's and Life Hive's own model.

Runs in the public private-AI image (workers/private_ai/image/: vLLM plus the open Qwen3.8-27B FP8
weights baked in, nothing private), started by boot.sh, which starts vLLM on 127.0.0.1 only.

PRIVACY (Alan, 30 Dec 2026: progress photos are nude or near nude, "privacy trumps cost"):
  * Prompts, images and answers are held in memory only. Images arrive as base64 data: URLs inside
    the request and vLLM decodes them in memory; nothing is written to disk on the worker.
  * Nothing about the content is logged: this handler prints only status words and timings, vLLM runs
    without request logging and without the uvicorn access log (boot.sh), and no exception text that
    could contain content is returned or printed (only its type name).
  * No network volume: the container disk goes when the worker scales to zero.

Input (job["input"]):
    {"op": "warm"}                         wait until the model is loaded; returns timings
    {"op": "chat", "messages": [...],      OpenAI chat messages; image parts as
                                           {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,..."}}
     "max_tokens": 1024, "temperature": 0.3,
     "json_schema": {...} | null,          constrain the answer to this JSON schema (vLLM structured output)
     "schema_name": "answer",
     "json_object": false,                 any JSON object (when there is no schema)
     "thinking": false}                    Qwen thinking mode (slower, better on hard reasoning)
Output: {"text", "finish_reason", "usage": {...}, "model", "timings": {...}, "boot_s"}
Errors: {"error": "<short reason, never content>"}
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

try:
    import runpod
except ImportError:  # unit tests import the pure helpers without the runtime
    runpod = None

VLLM = "http://127.0.0.1:8000"
SERVED_NAME = os.environ.get("PRIVATE_AI_SERVED_NAME", "private")
BOOT_T0 = float(os.environ.get("PRIVATE_AI_BOOT_T0") or time.time())
MAX_TOKENS_CAP = 8192
MAX_MESSAGES = 64
MAX_IMAGES = 6
_ready_at: float | None = None


def _status(word: str, **timings: float) -> None:
    """The only thing this worker prints: a status word and numbers. Never content."""
    print(json.dumps({"private_ai": word, **{k: round(v, 2) for k, v in timings.items()}}), flush=True)


def wait_ready(timeout: float = 900) -> float:
    """Block until vLLM answers /health. Returns seconds since the container started."""
    global _ready_at
    if _ready_at is not None:
        return _ready_at - BOOT_T0
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists("/tmp/private-ai-FAILED"):
            raise RuntimeError("model server failed to start")
        try:
            with urllib.request.urlopen(VLLM + "/health", timeout=3) as r:
                if r.status == 200:
                    _ready_at = time.time()
                    _status("ready", boot_s=_ready_at - BOOT_T0)
                    return _ready_at - BOOT_T0
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("model server did not start in time")


def count_images(messages: list) -> int:
    n = 0
    for m in messages:
        content = m.get("content") if isinstance(m, dict) else None
        if isinstance(content, list):
            n += sum(1 for p in content if isinstance(p, dict) and p.get("type") == "image_url")
    return n


def validate(inp: dict) -> str | None:
    """A short reason when the request is not acceptable, else None. Checks shape only, never content."""
    msgs = inp.get("messages")
    if not isinstance(msgs, list) or not msgs or len(msgs) > MAX_MESSAGES:
        return "messages must be a non-empty list"
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
            return "bad message"
        content = m.get("content")
        if isinstance(content, list):
            for p in content:
                if not isinstance(p, dict) or p.get("type") not in ("text", "image_url"):
                    return "bad content part"
                if p.get("type") == "image_url":
                    url = str((p.get("image_url") or {}).get("url") or "")
                    if not url.startswith("data:image/"):
                        return "images must be inline data: URLs (nothing is fetched)"
        elif not isinstance(content, str):
            return "bad content"
    if count_images(msgs) > MAX_IMAGES:
        return f"at most {MAX_IMAGES} images"
    return None


def build_body(inp: dict) -> dict:
    body = {
        "model": SERVED_NAME,
        "messages": inp["messages"],
        "max_tokens": max(1, min(int(inp.get("max_tokens") or 1024), MAX_TOKENS_CAP)),
        "temperature": float(inp.get("temperature") if inp.get("temperature") is not None else 0.3),
        "chat_template_kwargs": {"enable_thinking": bool(inp.get("thinking"))},
    }
    schema = inp.get("json_schema")
    if isinstance(schema, dict):
        body["response_format"] = {"type": "json_schema", "json_schema": {
            "name": str(inp.get("schema_name") or "answer")[:64], "schema": schema, "strict": True}}
    elif inp.get("json_object"):
        body["response_format"] = {"type": "json_object"}
    return body


def chat(inp: dict) -> dict:
    reason = validate(inp)
    if reason:
        return {"error": reason}
    wait_ready()
    t0 = time.time()
    req = urllib.request.Request(VLLM + "/v1/chat/completions", json.dumps(build_body(inp)).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            data = json.load(r)
    except urllib.error.HTTPError as exc:
        _status("model_error", status=exc.code)
        return {"error": f"model server HTTP {exc.code}"}
    except Exception as exc:  # the type only: a message could quote the request
        _status("model_error")
        return {"error": f"model server failed ({type(exc).__name__})"}
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    gen_s = time.time() - t0
    usage = data.get("usage") or {}
    _status("done", gen_s=gen_s, prompt_tokens=float(usage.get("prompt_tokens") or 0),
            completion_tokens=float(usage.get("completion_tokens") or 0))
    return {"text": str(msg.get("content") or ""), "finish_reason": choice.get("finish_reason"),
            "usage": {"prompt_tokens": int(usage.get("prompt_tokens") or 0),
                      "completion_tokens": int(usage.get("completion_tokens") or 0)},
            "model": os.environ.get("PRIVATE_AI_MODEL", ""), "timings": {"generate_s": round(gen_s, 2)},
            "boot_s": round((_ready_at or time.time()) - BOOT_T0, 2)}


def handler(job: dict) -> dict:
    inp = job.get("input") or {}
    op = inp.get("op") or "chat"
    try:
        if op == "warm":
            boot = wait_ready()
            return {"ok": True, "boot_s": round(boot, 2), "model": os.environ.get("PRIVATE_AI_MODEL", "")}
        if op == "chat":
            return chat(inp)
        return {"error": "unknown op"}
    except Exception as exc:
        _status("failed")
        return {"error": f"worker failed ({type(exc).__name__})"}


if __name__ == "__main__" and runpod is not None:
    runpod.serverless.start({"handler": handler})
