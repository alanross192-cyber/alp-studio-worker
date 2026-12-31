#!/usr/bin/env python3
"""Split big .safetensors weights into image layers small enough for GitHub's container registry.

    shard_layers.py SRC.safetensors OUT_DIR [--max-gb 4]

Writes OUT_DIR/<name>.partNN.tar, each an image layer holding one valid .safetensors shard at
/opt/studio-weights/<name>.partNN-of-MM.safetensors (a subset of the tensors, same __metadata__).
The shards are streamed straight from SRC into the tar, so peak disk is SRC plus one layer.
studio_shards (a tiny ComfyUI custom node) joins the shards back when ComfyUI loads the model.
No third-party packages needed.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import tarfile

DEST = "opt/studio-weights"


def read_header(path: str) -> tuple[dict, int]:
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        return json.loads(fh.read(n)), 8 + n


def plan(header: dict, max_bytes: int) -> list[list[str]]:
    names = sorted((k for k in header if k != "__metadata__"), key=lambda k: header[k]["data_offsets"][0])
    groups, cur, size = [], [], 0
    for k in names:
        b, e = header[k]["data_offsets"]
        if cur and size + (e - b) > max_bytes:
            groups.append(cur)
            cur, size = [], 0
        cur.append(k)
        size += e - b
    if cur:
        groups.append(cur)
    return groups


def shard_header(header: dict, keys: list[str]) -> tuple[bytes, list[tuple[int, int]]]:
    out, ranges, off = {}, [], 0
    if "__metadata__" in header:
        out["__metadata__"] = header["__metadata__"]
    for k in keys:
        b, e = header[k]["data_offsets"]
        out[k] = dict(header[k], data_offsets=[off, off + (e - b)])
        ranges.append((b, e))
        off += e - b
    raw = json.dumps(out, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    return struct.pack("<Q", len(raw)) + raw, ranges


class _Stream:
    """header bytes, then byte ranges of the source file, read sequentially (for tarfile.addfile)."""

    def __init__(self, head: bytes, src, base: int, ranges: list[tuple[int, int]]):
        self.parts = [("b", head)] + [("r", (base + b, base + e)) for b, e in ranges]
        self.src = src
        self.i, self.pos = 0, 0

    def read(self, n: int = -1) -> bytes:
        out = bytearray()
        while self.i < len(self.parts) and (n < 0 or len(out) < n):
            kind, val = self.parts[self.i]
            want = (n - len(out)) if n >= 0 else 1 << 26
            if kind == "b":
                chunk = val[self.pos:self.pos + want]
                total = len(val)
            else:
                start, end = val
                total = end - start
                self.src.seek(start + self.pos)
                chunk = self.src.read(min(want, total - self.pos))
            out += chunk
            self.pos += len(chunk)
            if self.pos >= total:
                self.i, self.pos = self.i + 1, 0
        return bytes(out)


def write_layers(src: str, out_dir: str, max_bytes: int) -> list[str]:
    header, base = read_header(src)
    groups = plan(header, max_bytes)
    name = os.path.basename(src)[: -len(".safetensors")]
    os.makedirs(out_dir, exist_ok=True)
    made = []
    with open(src, "rb") as fh:
        for i, keys in enumerate(groups, 1):
            head, ranges = shard_header(header, keys)
            size = len(head) + sum(e - b for b, e in ranges)
            member = f"{DEST}/{name}.part{i:02d}-of-{len(groups):02d}.safetensors"
            tar_path = os.path.join(out_dir, f"{name}.part{i:02d}.tar")
            with tarfile.open(tar_path, "w", format=tarfile.PAX_FORMAT) as tar:
                for d in ("opt", DEST):
                    ti = tarfile.TarInfo(d)
                    ti.type, ti.mode = tarfile.DIRTYPE, 0o755
                    tar.addfile(ti)
                ti = tarfile.TarInfo(member)
                ti.size, ti.mode = size, 0o644
                tar.addfile(ti, _Stream(head, fh, base, ranges))
            made.append(tar_path)
    return made


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out_dir")
    ap.add_argument("--max-gb", type=float, default=4.0)
    a = ap.parse_args()
    for p in write_layers(a.src, a.out_dir, int(a.max_gb * 1e9)):
        print(p)


if __name__ == "__main__":
    main()
