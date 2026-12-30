#!/usr/bin/env python3
"""Pack a Hugging Face model snapshot into image-layer tars of at most --max-gb each (T-0609).

    python3 weight_layers.py <snapshot_dir> <out_dir> [--prefix opt/model] [--max-gb 3.8]

GitHub's registry limits a layer's size, so the weights go into the image as several layers.
A .safetensors file bigger than the limit (Qwen3.8-27B-FP8's outside.safetensors is 6 GB) is
re-split into smaller .safetensors files and model.safetensors.index.json is rewritten to match,
so vLLM loads them as normal shards. Files are then grouped into tars (largest first) that stay
under the limit. Output: out_dir/layer-NN.tar, in order.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import tarfile


def resplit(path: pathlib.Path, max_bytes: int, index: dict) -> list[pathlib.Path]:
    from safetensors import safe_open
    from safetensors.torch import save_file

    parts: list[dict] = [{}]
    sizes = [0]
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata()
        for name in f.keys():
            t = f.get_tensor(name)
            n = t.numel() * t.element_size()
            if sizes[-1] and sizes[-1] + n > max_bytes:
                parts.append({})
                sizes.append(0)
            parts[-1][name] = t.contiguous()
            sizes[-1] += n
    out = []
    for i, tensors in enumerate(parts, 1):
        new = path.with_name(f"{path.stem}-split{i:02d}.safetensors")
        save_file(tensors, str(new), metadata=meta)
        for name in tensors:
            index["weight_map"][name] = new.name
        out.append(new)
    path.unlink()
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot")
    ap.add_argument("out")
    ap.add_argument("--prefix", default="opt/model")
    ap.add_argument("--max-gb", type=float, default=3.8)
    a = ap.parse_args()
    snap, out = pathlib.Path(a.snapshot), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    max_bytes = int(a.max_gb * 1e9)
    idx_path = snap / "model.safetensors.index.json"
    index = json.loads(idx_path.read_text()) if idx_path.exists() else None
    for p in sorted(snap.glob("*.safetensors")):
        if p.stat().st_size > max_bytes:
            if index is None:
                raise SystemExit(f"{p.name} is too big and there is no index to rewrite")
            resplit(p, int(max_bytes * 0.95), index)
    if index is not None:
        idx_path.write_text(json.dumps(index, indent=2))
    files = sorted((p for p in snap.rglob("*") if p.is_file() and ".cache" not in p.parts),
                   key=lambda p: -p.stat().st_size)
    bins: list[list[pathlib.Path]] = []
    used: list[int] = []
    for p in files:  # first-fit decreasing
        size = p.stat().st_size
        for i in range(len(bins)):
            if used[i] + size <= max_bytes:
                bins[i].append(p)
                used[i] += size
                break
        else:
            bins.append([p])
            used.append(size)
    for i, group in enumerate(bins, 1):
        with tarfile.open(out / f"layer-{i:02d}.tar", "w") as tar:
            for p in group:
                tar.add(str(p), arcname=os.path.join(a.prefix, str(p.relative_to(snap))))
        for p in group:
            p.unlink()
        print(f"layer-{i:02d}.tar {used[i - 1] / 1e9:.2f} GB, {len(group)} files")


if __name__ == "__main__":
    main()
