#!/usr/bin/env python3
"""Extract ONLY the updated Dec-7 (1207) Qwen4-35B-A3B MTP layer via HTTP Range requests
and pack standalone `.q4x` MTP override files (`Q8_0` and `INT4_G128` routed experts).

Downloads only the 31 `mtp.*` tensors (~1.63 GiB) from `Qwen/Qwen4-35B-A3B@e45bb9529f`
without downloading the 113 GiB backbone.

Usage:
  python3 quant/extract_mtp.py --out-dir /home/lxe/ai/qwen4/quants
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

from q4x_io import (
    StreamingQ4xWriter,
    TensorSpec,
    pack_int4_g128,
    quantize_q8_0,
    tensor_nbytes,
)

REPO = "Qwen/Qwen4-35B-A3B"
REV = "e45bb9529f"  # "Update MTP weights (1207)"


def get_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if tok:
        return tok.strip()
    for p in (Path.home() / ".cache/huggingface/token", Path.home() / ".huggingface/token"):
        if p.exists():
            val = p.read_text().strip()
            if val:
                return val
    return None


def http_get_bytes(url: str, start: int | None = None, end: int | None = None) -> bytes:
    headers = {"User-Agent": "q4x-extract-mtp/1.0"}
    tok = get_hf_token()
    if tok:
        headers["Authorization"] = f"Bearer {tok}"
    if start is not None and end is not None:
        headers["Range"] = f"bytes={start}-{end}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        total = resp.headers.get("Content-Length")
        total_n = int(total) if total else None
        out = bytearray()
        t0 = time.time()
        last_log = t0
        while True:
            chunk = resp.read(16 * 1024 * 1024)
            if not chunk:
                break
            out.extend(chunk)
            now = time.time()
            if total_n and total_n > 50 * 1024 * 1024 and now - last_log >= 2.0:
                pct = 100.0 * len(out) / total_n
                mbps = len(out) / (1024 * 1024) / max(1e-6, now - t0)
                print(
                    f"    {len(out)/(1024*1024):.1f}/{total_n/(1024*1024):.1f} MiB ({pct:.1f}%, {mbps:.1f} MiB/s)",
                    flush=True,
                )
                last_log = now
        return bytes(out)


def fetch_mtp_bf16(repo: str, rev: str) -> dict[str, tuple[list[int], bytes]]:
    print(f"[mtp] reading index from {repo}@{rev}...", flush=True)
    idx = json.loads(
        http_get_bytes(f"https://huggingface.co/{repo}/raw/{rev}/model.safetensors.index.json").decode("utf-8")
    )["weight_map"]
    mtp_keys = sorted(k for k in idx if k.startswith("mtp."))
    by_shard: dict[str, list[str]] = {}
    for k in mtp_keys:
        by_shard.setdefault(idx[k], []).append(k)

    raw_tensors: dict[str, tuple[list[int], bytes]] = {}
    for shard, keys in sorted(by_shard.items()):
        shard_url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
        hlen = struct.unpack("<Q", http_get_bytes(shard_url, 0, 7))[0]
        hdr = json.loads(http_get_bytes(shard_url, 8, 8 + hlen - 1).decode("utf-8"))
        base = 8 + hlen
        print(f"[mtp] fetching {len(keys)} tensors from {shard}...", flush=True)
        for k in keys:
            info = hdr[k]
            assert info["dtype"] == "BF16", f"expected BF16 for {k}, got {info['dtype']}"
            s, e = info["data_offsets"]
            t0 = time.time()
            raw = http_get_bytes(shard_url, base + s, base + e - 1)
            assert len(raw) == e - s, f"short read for {k}: {len(raw)} != {e-s}"
            mb = len(raw) / (1024 * 1024)
            if mb >= 8.0:
                print(f"  {k}: {info['shape']} ({mb:.1f} MiB in {time.time()-t0:.1f}s)", flush=True)
            raw_tensors[k] = (list(info["shape"]), raw)
    return raw_tensors


def quantize_int4_g128_sym_3d(w_bf16: torch.Tensor) -> bytes:
    """Symmetric group-128 INT4 for [E, N, K] experts matching q4x_core INT4_G128 layout."""
    e, n, k = w_bf16.shape
    assert k % 128 == 0
    chunks: list[bytes] = []
    for i in range(e):
        w = w_bf16[i].to(torch.float32)  # [N, K]
        g = w.reshape(n, k // 128, 128)
        amax = g.abs().amax(dim=2).clamp(min=1e-8)  # [N, K/128]
        sc_f16 = (amax / 7.0).to(torch.float16)
        sc_f32 = sc_f16.to(torch.float32).clamp(min=1e-8)
        q = torch.round(g / sc_f32.unsqueeze(2)).clamp(-8, 7).to(torch.int8) + 8  # [0, 15]
        chunks.append(pack_int4_g128(q.reshape(n, k), sc_f16))
    return b"".join(chunks)


def pack_mtp_q4x(
    out_path: Path,
    raw_tensors: dict[str, tuple[list[int], bytes]],
    expert_mode: str,
    rev: str,
    q8_dense: bool = False,
) -> None:
    q8_dense_suffixes = (
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.shared_expert.gate_proj.weight",
        ".mlp.shared_expert.up_proj.weight",
        ".mlp.shared_expert.down_proj.weight",
    )
    specs: list[TensorSpec] = []
    for name in sorted(raw_tensors.keys()):
        shape, _ = raw_tensors[name]
        if ".mlp.experts." in name:
            if expert_mode == "q8":
                dt, meta = "Q8_0", None
            elif expert_mode == "int4":
                dt, meta = "INT4_G128", {"group_size": 128, "symmetric": True, "hadamard": False}
            else:
                raise ValueError(f"unknown expert_mode: {expert_mode}")
        elif q8_dense and name.endswith(q8_dense_suffixes) and len(shape) == 2 and shape[-1] % 32 == 0:
            dt, meta = "Q8_0", None
        else:
            dt, meta = "BF16", None
        specs.append(TensorSpec(name=name, dtype=dt, shape=shape, nbytes=tensor_nbytes(dt, shape, meta), meta=meta))

    t0 = time.time()
    writer = StreamingQ4xWriter(
        out_path=str(out_path),
        arch="qwen4_mtp",
        profile=f"mtp_1207_{expert_mode}{'_q8d' if q8_dense else ''}",
        specs=specs,
        metadata={
            "source_repo": REPO,
            "source_revision": rev,
            "mtp_expert_mode": expert_mode,
            "mtp_dense_mode": "q8_0" if q8_dense else "bf16",
        },
    )
    try:
        for spec in specs:
            shape, raw = raw_tensors[spec.name]
            if spec.dtype == "BF16":
                payload = raw
            else:
                t_bf16 = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(shape)
                if spec.dtype == "Q8_0":
                    payload = quantize_q8_0(t_bf16)
                elif spec.dtype == "INT4_G128":
                    payload = quantize_int4_g128_sym_3d(t_bf16)
                else:
                    raise ValueError(spec.dtype)
            writer.write_tensor(spec.name, payload)
        writer.commit()
    except Exception:
        writer.abort()
        raise
    print(
        f"[mtp] wrote {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MiB in {time.time()-t0:.1f}s)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract and pack updated Qwen4-35B-A3B 1207 MTP weights")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--rev", type=str, default=REV)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    q8_path = args.out_dir / "qwen4-mtp-1207-q8.q4x"
    i4_path = args.out_dir / "qwen4-mtp-1207-int4.q4x"
    i4_q8d_path = args.out_dir / "qwen4-mtp-1207-int4-q8d.q4x"
    if q8_path.exists() and i4_path.exists() and i4_q8d_path.exists() and not args.force:
        print(f"[mtp] already exist: {q8_path}, {i4_path}, {i4_q8d_path}")
        return

    raw_tensors = fetch_mtp_bf16(REPO, args.rev)
    if args.force or not q8_path.exists():
        pack_mtp_q4x(q8_path, raw_tensors, "q8", args.rev, q8_dense=False)
    if args.force or not i4_path.exists():
        pack_mtp_q4x(i4_path, raw_tensors, "int4", args.rev, q8_dense=False)
    if args.force or not i4_q8d_path.exists():
        pack_mtp_q4x(i4_q8d_path, raw_tensors, "int4", args.rev, q8_dense=True)


if __name__ == "__main__":
    main()
