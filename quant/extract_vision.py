#!/usr/bin/env python3
"""Extract and pack the Qwen4-35B-A3B `model.visual.*` BF16 vision tower
into a standalone `.q4x` (Q4X v1) file (~820 MiB) for zero-quantization-loss cuBLAS BF16 inference.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict

import torch
from safetensors import safe_open

from q4x_io import StreamingQ4xWriter, TensorSpec, tensor_nbytes, tensor_to_raw_bytes


def pack_vision_tower(src_dir: str, out_path: str) -> None:
    t0 = time.time()
    cfg_raw = json.load(open(os.path.join(src_dir, "config.json")))
    vcfg = cfg_raw["vision_config"]
    wm: Dict[str, str] = json.load(
        open(os.path.join(src_dir, "model.safetensors.index.json"))
    )["weight_map"]

    vis_keys = sorted(k for k in wm if k.startswith("model.visual."))
    assert len(vis_keys) > 0, f"No model.visual.* tensors found in {src_dir}"

    by_shard: Dict[str, list[str]] = {}
    for k in vis_keys:
        by_shard.setdefault(wm[k], []).append(k)

    tensors: Dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        with safe_open(os.path.join(src_dir, shard), framework="pt", device="cpu") as sf:
            for k in keys:
                t = sf.get_tensor(k)
                # Flatten Conv3d patch_embed [1152, 3, 2, 16, 16] -> [1152, 1536] for direct cuBLAS BF16 GEMM!
                if k == "model.visual.patch_embed.proj.weight":
                    t = t.reshape(t.shape[0], -1).contiguous()
                tensors[k] = t

    specs = []
    for k in vis_keys:
        t = tensors[k]
        sh = list(t.shape)
        specs.append(
            TensorSpec(
                name=k,
                dtype="BF16",
                shape=sh,
                nbytes=tensor_nbytes("BF16", sh),
            )
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    wr = StreamingQ4xWriter(
        out_path=out_path,
        specs=specs,
        arch="qwen4_vision",
        profile="bf16",
        config=vcfg,
        metadata={
            "source": src_dir,
            "image_token_id": cfg_raw.get("image_token_id", 248056),
            "vision_start_token_id": cfg_raw.get("vision_start_token_id", 248053),
            "vision_end_token_id": cfg_raw.get("vision_end_token_id", 248054),
        },
    )
    try:
        for k in vis_keys:
            wr.write_tensor(k, tensor_to_raw_bytes(tensors[k], "BF16"))
        wr.commit()
    except Exception:
        wr.abort()
        raise

    sz_mb = os.path.getsize(out_path) / (1024**2)
    print(f"[vision] Packed {len(vis_keys)} BF16 tensors -> {out_path} ({sz_mb:.1f} MiB) in {time.time()-t0:.1f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    pack_vision_tower(args.src, args.out)


if __name__ == "__main__":
    main()
