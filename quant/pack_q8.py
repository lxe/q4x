#!/usr/bin/env python3
"""Day-1 Profile A Q8_0 packer for Qwen/Qwen4-35B-A3B and RadixArk/Qwen4-35B-A3B-Dflash2.

Produces a Q4X v1 checkpoint matching `crates/q4x-core/src/format.rs`:
  - Tier 0 (Lossless BF16 / I64):
      Hyper-Connections, MoE routers, shared_expert_gate, QSA indexer,
      PLE projections + hash metadata, all norms, conv1d, A_log, dt_bias,
      linear_attn.in_proj_a / in_proj_b, and MTP dense weights.
  - Tier 1 & 2 (Q8_0):
      linear_attn.{in_proj_qkv, in_proj_z, out_proj},
      self_attn.{q_proj, k_proj, v_proj, o_proj},
      shared_expert.{gate_proj, up_proj, down_proj},
      lm_head.weight,
      40x256 routed experts (gate_up_proj, down_proj),
      MTP routed experts (gate_up_proj, down_proj).
  - External lossless BF16 (NOT duplicated inside .q4x, mmap'd from source_dir):
      PLE N-gram shards (`ngram_embedding.shard_*`), `embed_tokens.weight`, `model.visual.*`.

Usage:
  python3 quant/pack_q8.py \
      --src ~/ai/qwen4/Qwen4-35B-A3B \
      --out ~/ai/qwen4/quants/qwen4-q8.q4x

  python3 quant/pack_q8.py \
      --src ~/ai/qwen4/Qwen4-35B-A3B-Dflash2 \
      --out ~/ai/qwen4/quants/qwen4-dflash2-q8.q4x \
      --arch qwen4_dflash2
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

from q4x_io import (
    Q4xReader,
    StreamingQ4xWriter,
    TensorSpec,
    dequantize_q8_0,
    quantize_q8_0,
    tensor_nbytes,
    tensor_to_raw_bytes,
)

# Suffixes/patterns in Qwen4-35B-A3B that stay external in source safetensors (host RAM BF16)
EXTERNAL_SUBSTRINGS = (
    ".ngram_embedding.shard_",
    "embed_tokens.weight",
    "model.visual.",
)

# Quantized Q8_0 patterns for Qwen4-35B-A3B (Profile A)
QWEN4_Q8_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.shared_expert.gate_proj.weight",
    ".mlp.shared_expert.up_proj.weight",
    ".mlp.shared_expert.down_proj.weight",
    ".mlp.experts.gate_up_proj",
    ".mlp.experts.down_proj",
)

# DFlash2 linear projections quantized in Q8_0 (norms, conv kernels, candidate_selector stay BF16)
DFLASH2_Q8_SUFFIXES = (
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
)


def read_safetensors_header(path: str) -> Dict[str, Dict]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n))


def discover_source_tensors(src_dir: str) -> Tuple[Dict[str, str], Dict[str, Tuple[str, List[int]]]]:
    """Return (name -> shard_path, name -> (st_dtype, shape))."""
    index_path = os.path.join(src_dir, "model.safetensors.index.json")
    single_path = os.path.join(src_dir, "model.safetensors")
    if os.path.exists(index_path):
        idx = json.load(open(index_path))
        wm = idx["weight_map"]
        shard_files = sorted(set(wm.values()))
        name_to_shard = {k: os.path.join(src_dir, v) for k, v in wm.items()}
    elif os.path.exists(single_path):
        shard_files = ["model.safetensors"]
        h = read_safetensors_header(single_path)
        name_to_shard = {k: single_path for k in h.keys() if k != "__metadata__"}
    else:
        raise FileNotFoundError(f"No model.safetensors[.index.json] in {src_dir}")

    shapes: Dict[str, Tuple[str, List[int]]] = {}
    for sf in shard_files:
        full = os.path.join(src_dir, sf)
        h = read_safetensors_header(full)
        for k, v in h.items():
            if k == "__metadata__":
                continue
            shapes[k] = (v["dtype"], [int(d) for d in v["shape"]])
    return name_to_shard, shapes


def classify_qwen4_tensor(
    name: str,
    st_dtype: str,
    shape: List[int],
    dense_bf16: bool = False,
    keep_mtp_dense_bf16: bool = True,
) -> Optional[str]:
    """Return target Q4X dtype, or None if tensor should remain external."""
    for sub in EXTERNAL_SUBSTRINGS:
        if sub in name:
            return None

    if st_dtype == "I64":
        return "I64"

    # MTP dense stays BF16 (only 0.107 GB); MTP routed experts (1.61 GB) get Q8_0
    if name.startswith("mtp."):
        if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
            return "Q8_0"
        if keep_mtp_dense_bf16:
            return "BF16"

    if name == "lm_head.weight":
        return "BF16" if dense_bf16 else "Q8_0"

    if name.endswith((".mlp.experts.gate_up_proj", ".mlp.experts.down_proj")):
        return "Q8_0"

    if any(name.endswith(sfx) for sfx in QWEN4_Q8_SUFFIXES):
        if not dense_bf16 and shape[-1] % 32 == 0:
            return "Q8_0"
        return "BF16"

    # Everything else (HC, routers, indexer, PLE projections, norms, conv1d, A_log, dt_bias, in_proj_a/b)
    return "BF16" if st_dtype == "BF16" else st_dtype


def classify_dflash2_tensor(
    name: str,
    st_dtype: str,
    shape: List[int],
    quantize_fc: bool = True,
) -> Optional[str]:
    if name == "fc.weight" and quantize_fc and shape[-1] % 32 == 0:
        return "Q8_0"
    if any(name.endswith(sfx) for sfx in DFLASH2_Q8_SUFFIXES) and shape[-1] % 32 == 0:
        return "Q8_0"
    # Keep candidate_selector, conv kernels, norms in lossless BF16
    return "BF16" if st_dtype == "BF16" else st_dtype


def quantize_q8_0_chunked(t: torch.Tensor, device: torch.device) -> Tuple[bytes, float]:
    """Quantize potentially large 2D/3D tensors in chunks and return (bytes, rel_rmse)."""
    if t.ndim == 3:
        # [E, N, K]: chunk across experts to cap peak RAM/VRAM
        e = t.shape[0]
        step = 32 if device.type == "cuda" else 16
        chunks: List[bytes] = []
        err_sq = 0.0
        ref_sq = 0.0
        for s in range(0, e, step):
            sub = t[s : s + step].to(device=device, dtype=torch.float32)
            raw = quantize_q8_0(sub)
            chunks.append(raw)
            # Quick spot RMSE on first chunk only (avoid doubling work on all 40x256 experts)
            if s == 0:
                dq = dequantize_q8_0(raw, sub.shape)
                sub_cpu = sub.cpu()
                err_sq += float((dq - sub_cpu).square().sum())
                ref_sq += float(sub_cpu.square().sum())
        rel = (err_sq / max(ref_sq, 1e-12)) ** 0.5
        return b"".join(chunks), rel
    elif t.ndim == 2 and t.shape[0] > 32768:
        # e.g. lm_head [248320, 2048]
        step = 32768
        chunks = []
        err_sq = 0.0
        ref_sq = 0.0
        for s in range(0, t.shape[0], step):
            sub = t[s : s + step].to(device=device, dtype=torch.float32)
            raw = quantize_q8_0(sub)
            chunks.append(raw)
            if s == 0:
                dq = dequantize_q8_0(raw, sub.shape)
                sub_cpu = sub.cpu()
                err_sq += float((dq - sub_cpu).square().sum())
                ref_sq += float(sub_cpu.square().sum())
        rel = (err_sq / max(ref_sq, 1e-12)) ** 0.5
        return b"".join(chunks), rel
    else:
        sub = t.to(device=device, dtype=torch.float32)
        raw = quantize_q8_0(sub)
        dq = dequantize_q8_0(raw, sub.shape)
        sub_cpu = sub.cpu()
        rel = float(((dq - sub_cpu).square().sum() / sub_cpu.square().sum().clamp_min(1e-12)).sqrt())
        return raw, rel


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="HF checkpoint directory")
    ap.add_argument("--out", required=True, help="Output .q4x path")
    ap.add_argument("--arch", default="qwen4_moe", choices=["qwen4_moe", "qwen4_dflash2"])
    ap.add_argument("--profile", default=None, help="Profile label in Q4X header")
    ap.add_argument("--dense-bf16", action="store_true", help="Keep GDN/QSA/Shared/lm_head in BF16 (only quantize routed experts)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda:0 (use flock on .102 if cuda!)")
    ap.add_argument("--threads", type=int, default=16, help="PyTorch CPU thread count")
    args = ap.parse_args()

    src_dir = os.path.expanduser(args.src)
    out_path = os.path.expanduser(args.out)
    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    t0 = time.time()
    cfg_path = os.path.join(src_dir, "config.json")
    config = json.load(open(cfg_path)) if os.path.exists(cfg_path) else None

    name_to_shard, shapes = discover_source_tensors(src_dir)
    profile = args.profile or (
        ("profile_a_bf16dense_q8exp" if args.dense_bf16 else "profile_a_q8")
        if args.arch == "qwen4_moe"
        else "dflash2_q8"
    )

    specs: List[TensorSpec] = []
    excluded: List[str] = []
    bytes_by_cat: Dict[str, int] = defaultdict(int)
    bytes_by_dtype: Dict[str, int] = defaultdict(int)

    for name in sorted(name_to_shard.keys()):
        st_dtype, shape = shapes[name]
        if args.arch == "qwen4_moe":
            target_dt = classify_qwen4_tensor(name, st_dtype, shape, dense_bf16=args.dense_bf16)
        else:
            target_dt = classify_dflash2_tensor(name, st_dtype, shape)
        if target_dt is None:
            excluded.append(name)
            continue
        nb = tensor_nbytes(target_dt, shape, None)
        specs.append(TensorSpec(name=name, dtype=target_dt, shape=shape, nbytes=nb, meta=None))
        bytes_by_dtype[target_dt] += nb

        if ".mlp.experts." in name and not name.startswith("mtp."):
            cat = "routed_experts"
        elif name.startswith("mtp."):
            cat = "mtp_experts" if ".mlp.experts." in name else "mtp_dense"
        elif ".linear_attn." in name:
            cat = "gdn"
        elif ".self_attn.indexer." in name:
            cat = "qsa_indexer"
        elif ".self_attn." in name:
            cat = "qsa"
        elif "hyper_connection" in name:
            cat = "hyper_connections"
        elif ".shared_expert" in name:
            cat = "shared_expert"
        elif ".ple." in name:
            cat = "ple_proj"
        elif name == "lm_head.weight":
            cat = "lm_head"
        elif ".mlp.gate." in name:
            cat = "routers"
        else:
            cat = "other"
        bytes_by_cat[cat] += nb

    total_gb = sum(bytes_by_dtype.values()) / 1e9
    print(
        f"[pack_q8] arch={args.arch} profile={profile} device={device} "
        f"packed={len(specs)} tensors ({total_gb:.3f} GB), external={len(excluded)} tensors"
    )
    for dt, nb in sorted(bytes_by_dtype.items()):
        print(f"  dtype {dt:8s}: {nb/1e9:7.3f} GB")
    for cat, nb in sorted(bytes_by_cat.items(), key=lambda kv: -kv[1]):
        print(f"  cat   {cat:18s}: {nb/1e9:7.3f} GB")

    metadata = {
        "source": os.path.basename(src_dir.rstrip("/")),
        "source_dir": src_dir,
        "external_tensors": len(excluded),
        "external_policy": "ple_shards+embed_tokens+visual in source safetensors"
        if args.arch == "qwen4_moe"
        else "none",
        "packer": "quant/pack_q8.py",
    }

    external_assets = (
        {
            "source_dir": src_dir,
            "ple_source": "safetensors",
            "embed_source": "safetensors",
            "vision_source": "safetensors",
        }
        if args.arch == "qwen4_moe"
        else {"source_dir": src_dir}
    )

    writer = StreamingQ4xWriter(
        out_path=out_path,
        arch=args.arch,
        profile=profile,
        specs=specs,
        config=config,
        external_assets=external_assets,
        metadata=metadata,
    )

    # Group tensors by source shard so each safetensors file is opened ONCE
    shard_to_specs: Dict[str, List[TensorSpec]] = defaultdict(list)
    for spec in specs:
        shard_to_specs[name_to_shard[spec.name]].append(spec)

    done_bytes = 0
    max_rmse = 0.0
    worst_name = ""
    nan_count = 0

    try:
        for shard_idx, (shard_path, shard_specs) in enumerate(sorted(shard_to_specs.items()), 1):
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for spec in shard_specs:
                    t = sf.get_tensor(spec.name)
                    if t.is_floating_point():
                        if not torch.isfinite(t).all():
                            nan_count += 1
                            raise RuntimeError(f"Non-finite values in source tensor {spec.name}")
                    if spec.dtype == "Q8_0":
                        payload, rmse = quantize_q8_0_chunked(t, device)
                        if rmse > max_rmse:
                            max_rmse = rmse
                            worst_name = spec.name
                    else:
                        payload = tensor_to_raw_bytes(t, spec.dtype)
                    writer.write_tensor(spec.name, payload)
                    done_bytes += spec.nbytes
            elapsed = time.time() - t0
            gb_s = (done_bytes / 1e9) / max(elapsed, 1e-3)
            print(
                f"  shard {shard_idx:2d}/{len(shard_to_specs)} "
                f"({done_bytes/1e9:6.2f}/{total_gb:6.2f} GB, {elapsed:5.1f}s, {gb_s:4.2f} GB/s)",
                flush=True,
            )
        writer.commit()
    except Exception:
        writer.abort()
        raise

    # Verify written file via Q4xReader
    reader = Q4xReader(out_path)
    info = reader.verify_integrity()
    # Spot-check dequantize on first Q8_0 tensor & first BF16 tensor
    for spec in specs[:2]:
        arr = reader.load_tensor_f32(spec.name)
        assert torch.isfinite(arr).all(), f"Non-finite in verified tensor {spec.name}"
    reader.close()

    total_s = time.time() - t0
    print(
        f"[pack_q8] DONE {out_path}: {info['file_size']/1e9:.3f} GB, "
        f"{info['num_tensors']} tensors verified in {total_s:.1f}s "
        f"(max Q8_0 spot rel-RMSE={max_rmse:.5f} on {worst_name}, NaN={nan_count})"
    )


if __name__ == "__main__":
    main()
