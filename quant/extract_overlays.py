#!/usr/bin/env python3
"""Download and pack compact overlay assets for q4x without downloading full 113 GB BF16 models.

Produces:
  1. styletune-lm-head.q4x      (~540 MB) — Q8_0 `lm_head.weight` extracted via HTTP Range
                                            from Gryphe/Qwen4-35B-A3B-StyleTune
  2. Qwen4-35B-A3B-Uncensored-LoRA.gguf (~107 MB) — AtomicChat rank-1 writer-projection LoRA
  3. openuncensored-edit.safetensors    (~1.3 MB) — Gryphe/OpenUncensored rank-2 writer edit

Usage:
  python3 quant/extract_overlays.py --out-dir /home/lxe/ai/qwen4/overlays
"""

import argparse
import json
import os
import struct
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

GRYPHE_REPO = "Gryphe/Qwen4-35B-A3B-StyleTune"
ATOMIC_REPO = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"


def http_get_bytes(url: str, start: int | None = None, end: int | None = None, chunk_mb: int = 16) -> bytes:
    headers = {"User-Agent": "q4x-extract-overlays/1.0"}
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=60) as resp:
        total = resp.headers.get("Content-Length")
        total_n = int(total) if total is not None else None
        out = bytearray()
        t0 = time.time()
        last_log = t0
        while True:
            buf = resp.read(chunk_mb * 1024 * 1024)
            if not buf:
                break
            out.extend(buf)
            now = time.time()
            if total_n and total_n > 20 * 1024 * 1024 and now - last_log >= 2.0:
                pct = 100.0 * len(out) / total_n
                mbps = len(out) / (1024 * 1024) / max(1e-6, now - t0)
                print(f"  {len(out)/(1024*1024):.1f}/{total_n/(1024*1024):.1f} MiB ({pct:.1f}%, {mbps:.1f} MiB/s)", flush=True)
                last_log = now
        return bytes(out)


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    return (raw_u16.astype(np.uint32) << 16).view(np.float32)


def quantize_q8_0_rows(w_f32: np.ndarray) -> bytes:
    """Quantize [rows, cols] f32 matrix to standard GGML/q4x Q8_0 (34 bytes per 32-elem block)."""
    rows, cols = w_f32.shape
    assert cols % 32 == 0, f"cols={cols} must be divisible by 32"
    nb = cols // 32
    blocks = w_f32.reshape(rows, nb, 32)
    amax = np.max(np.abs(blocks), axis=2)  # [rows, nb]
    d = (amax / 127.0).astype(np.float32)
    d_f16 = d.astype(np.float16)
    d_rec = d_f16.astype(np.float32)
    inv_d = np.where(d_rec > 0.0, 1.0 / d_rec, 0.0)
    q = np.rint(blocks * inv_d[:, :, None]).clip(-127, 127).astype(np.int8)

    out = np.empty((rows, nb, 34), dtype=np.uint8)
    out[:, :, 0:2] = d_f16.view(np.uint8).reshape(rows, nb, 2)
    out[:, :, 2:34] = q.view(np.uint8)
    return out.tobytes()


def write_q4x_single_tensor(path: Path, name: str, dtype: str, shape: list[int], payload: bytes, metadata: dict) -> None:
    header = {
        "format": "q4x",
        "version": 1,
        "arch": "qwen4_overlay",
        "profile": "lm_head_q8_0",
        "metadata": metadata,
        "tensors": {
            name: {
                "dtype": dtype,
                "shape": shape,
                "offset": 0,
                "nbytes": len(payload),
            }
        },
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    raw_prefix_len = 16 + len(hdr_bytes)
    pad = (64 - (raw_prefix_len % 64)) % 64
    tmp = path.with_suffix(".q4x.tmp")
    with open(tmp, "wb") as f:
        f.write(b"Q4X\x00")
        f.write(struct.pack("<I", 1))
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        if pad:
            f.write(b"\x00" * pad)
        f.write(payload)
    os.replace(tmp, path)


def extract_styletune_lm_head(out_dir: Path, force: bool) -> Path:
    out_path = out_dir / "styletune-lm-head.q4x"
    if out_path.exists() and not force:
        print(f"[styletune] already exists: {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MiB)")
        return out_path

    print(f"[styletune] locating lm_head.weight in {GRYPHE_REPO}...", flush=True)
    idx_bytes = http_get_bytes(f"https://huggingface.co/{GRYPHE_REPO}/raw/main/model.safetensors.index.json")
    idx = json.loads(idx_bytes.decode("utf-8"))
    shard = idx["weight_map"]["lm_head.weight"]
    shard_url = f"https://huggingface.co/{GRYPHE_REPO}/resolve/main/{shard}"

    hlen = struct.unpack("<Q", http_get_bytes(shard_url, 0, 7))[0]
    hdr = json.loads(http_get_bytes(shard_url, 8, 8 + hlen - 1).decode("utf-8"))
    info = hdr["lm_head.weight"]
    assert info["dtype"] == "BF16", f"unexpected dtype: {info['dtype']}"
    rows, cols = info["shape"]
    s, e = info["data_offsets"]
    data_base = 8 + hlen
    print(f"[styletune] downloading ONLY lm_head.weight ({rows}x{cols} BF16, {(e-s)/(1024*1024):.1f} MiB) from {shard}...", flush=True)
    t0 = time.time()
    raw = http_get_bytes(shard_url, data_base + s, data_base + e - 1)
    assert len(raw) == e - s, f"short read: {len(raw)} != {e-s}"
    print(f"[styletune] downloaded in {time.time()-t0:.1f}s; quantizing to Q8_0...", flush=True)

    t1 = time.time()
    # Chunked quantization to keep peak RAM small
    chunk_rows = 16384
    q8_chunks = []
    u16_all = np.frombuffer(raw, dtype=np.uint16).reshape(rows, cols)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        w_f32 = bf16_to_f32(u16_all[r0:r1])
        q8_chunks.append(quantize_q8_0_rows(w_f32))
    q8_payload = b"".join(q8_chunks)
    write_q4x_single_tensor(
        out_path,
        "lm_head.weight",
        "Q8_0",
        [rows, cols],
        q8_payload,
        {
            "source_repo": GRYPHE_REPO,
            "source_shard": shard,
            "overlay_kind": "lm_head",
        },
    )
    print(f"[styletune] wrote {out_path} ({len(q8_payload)/(1024*1024):.1f} MiB Q8_0 in {time.time()-t1:.1f}s)", flush=True)
    return out_path


def download_file(url: str, dst: Path, label: str, force: bool) -> Path:
    if dst.exists() and not force:
        print(f"[{label}] already exists: {dst} ({dst.stat().st_size / (1024*1024):.2f} MiB)")
        return dst
    print(f"[{label}] downloading {url} -> {dst}...", flush=True)
    t0 = time.time()
    data = http_get_bytes(url)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, dst)
    print(f"[{label}] saved {dst} ({len(data)/(1024*1024):.2f} MiB in {time.time()-t0:.1f}s)", flush=True)
    return dst


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract compact q4x overlay assets")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    extract_styletune_lm_head(args.out_dir, args.force)
    download_file(
        f"https://huggingface.co/{ATOMIC_REPO}/resolve/main/Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        args.out_dir / "Qwen4-35B-A3B-Uncensored-LoRA.gguf",
        "atomicchat",
        args.force,
    )
    download_file(
        f"https://huggingface.co/{GRYPHE_REPO}/resolve/main/edit.safetensors",
        args.out_dir / "openuncensored-edit.safetensors",
        "openuncensored",
        args.force,
    )
    print("[done] all 3 overlay assets ready in", args.out_dir)


if __name__ == "__main__":
    main()
