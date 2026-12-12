#!/usr/bin/env python3
"""Extract a standalone Q8_0 dense-attention overlay `.q4x` from a Qwen4-35B-A3B fine-tune
(such as `ukisai/Swift-Qwen4-35B-A3B`) whose routed MoE experts are identical to base Qwen4.

Packs all 130 dense attention projection matrices:
  - 30 GDN layers: `linear_attn.{in_proj_qkv,in_proj_z,out_proj}.weight` (90 tensors)
  - 10 QSA layers: `self_attn.{q_proj,k_proj,v_proj,o_proj}.weight`     (40 tensors)
into a 64B-aligned Q4X v1 `Q8_0` container (~1.36 GB) loaded via `--attn-overlay <name>=<path>`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from typing import Dict, List

import torch
from safetensors import safe_open

from pack_q8 import discover_source_tensors, quantize_q8_0_chunked
from q4x_io import Q4xReader, StreamingQ4xWriter, TensorSpec, tensor_nbytes

ATTN_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.out_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="HF BF16 safetensors directory (e.g. ~/ai/qwen4/Swift-Qwen4-35B-A3B)")
    ap.add_argument("--out", required=True, help="Output Q4X overlay path (e.g. ~/ai/qwen4/overlays/swift-attn-overlay.q4x)")
    ap.add_argument("--source-repo", default="ukisai/Swift-Qwen4-35B-A3B")
    args = ap.parse_args()

    t0 = time.time()
    src_dir = os.path.expanduser(args.src)
    out_path = os.path.expanduser(args.out)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    config = json.load(open(os.path.join(src_dir, "config.json")))
    name_to_shard, shapes = discover_source_tensors(src_dir)

    specs: List[TensorSpec] = []
    for name in sorted(name_to_shard.keys()):
        if not name.startswith("model.language_model.layers."):
            continue
        if not any(name.endswith(sfx) for sfx in ATTN_SUFFIXES):
            continue
        _, shape = shapes[name]
        assert shape[-1] % 32 == 0, f"expected K%32==0 for {name}: {shape}"
        nb = tensor_nbytes("Q8_0", shape, None)
        specs.append(TensorSpec(name=name, dtype="Q8_0", shape=shape, nbytes=nb, meta=None))

    assert len(specs) == 130, f"expected 130 GDN+QSA attention tensors, found {len(specs)}"
    total_gb = sum(s.nbytes for s in specs) / 1e9
    print(f"[attn_overlay] Packing {len(specs)} Q8_0 tensors ({total_gb:.3f} GB) -> {out_path}", flush=True)

    writer = StreamingQ4xWriter(
        out_path=out_path,
        arch="qwen4_moe",
        profile="attn_overlay_q8_0",
        specs=specs,
        config=config,
        external_assets={},
        metadata={
            "overlay_type": "attn_q8_0",
            "source": args.source_repo,
            "packer": "quant/extract_attn_overlay.py",
        },
    )

    shard_to_specs: Dict[str, List[TensorSpec]] = defaultdict(list)
    for spec in specs:
        shard_to_specs[name_to_shard[spec.name]].append(spec)

    cpu_dev = torch.device("cpu")
    torch.set_num_threads(14)
    try:
        for shard_path, shard_specs in sorted(shard_to_specs.items()):
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for spec in shard_specs:
                    t = sf.get_tensor(spec.name)
                    payload, _ = quantize_q8_0_chunked(t, cpu_dev)
                    writer.write_tensor(spec.name, payload)
        writer.commit()
    except Exception:
        writer.abort()
        raise

    reader = Q4xReader(out_path)
    info = reader.verify_integrity()
    reader.close()
    print(
        f"[attn_overlay] DONE {out_path}: {info['file_size']/1e9:.3f} GB, "
        f"{info['num_tensors']} tensors verified in {time.time()-t0:.1f}s!",
        flush=True,
    )


if __name__ == "__main__":
    main()
