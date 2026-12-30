"""studio_shards: lets ComfyUI load a model that the Photo Studio image stores as several shards.

GitHub's container registry limits each image layer, so the big weights are baked in as shards
(/opt/studio-weights/<name>.partNN-of-MM.safetensors, written by shard_layers.py). The model folder
keeps a tiny placeholder under the real file name, so ComfyUI's loaders still list it. When ComfyUI
loads a placeholder, this wraps comfy.utils.load_torch_file to load every shard and merge them.
No nodes are added.
"""
from __future__ import annotations

import glob
import os
import sys

SHARD_DIR = os.environ.get("STUDIO_SHARD_DIR", "/opt/studio-weights")
MARK = b'{"studio_shards"'
NODE_CLASS_MAPPINGS: dict = {}
NODE_DISPLAY_NAME_MAPPINGS: dict = {}


def shards_for(path: str) -> list[str]:
    """Shard files for a placeholder, or [] for a normal model file."""
    try:
        if os.path.getsize(path) > 4096:
            return []
        with open(path, "rb") as fh:
            if not fh.read(len(MARK)) == MARK:
                return []
    except OSError:
        return []
    name = os.path.basename(path)[: -len(".safetensors")]
    return sorted(glob.glob(os.path.join(SHARD_DIR, glob.escape(name) + ".part*-of-*.safetensors")))


def wrap(orig):
    def load_torch_file(ckpt, *args, **kwargs):
        parts = shards_for(str(ckpt))
        if not parts:
            return orig(ckpt, *args, **kwargs)
        sd, meta, tuple_out = {}, None, False
        for p in parts:
            out = orig(p, *args, **kwargs)
            if isinstance(out, tuple):
                tuple_out = True
                part_sd, part_meta = out
                meta = meta if meta is not None else part_meta
            else:
                part_sd = out
            sd.update(part_sd)
        return (sd, meta) if tuple_out else sd

    load_torch_file._studio_shards = True
    return load_torch_file


def install() -> None:
    try:
        import comfy.utils
    except Exception:
        return
    orig = comfy.utils.load_torch_file
    if getattr(orig, "_studio_shards", False):
        return
    new = wrap(orig)
    comfy.utils.load_torch_file = new
    for mod in list(sys.modules.values()):  # modules that did "from comfy.utils import load_torch_file"
        try:
            if getattr(mod, "load_torch_file", None) is orig:
                mod.load_torch_file = new
        except Exception:
            pass


install()
