#!/usr/bin/env python3
"""Pack a standalone Q8_0-quantized Layer-1 PLE N-gram table (+ lossless BF16 embed_tokens + tokenizer).

Produces `qwen4-ple-q8.q4x` (~22.8 GB vs 42.0 GB BF16, cutting host-RAM footprint by ~19.2 GB so
64 GB RAM machines can keep the entire PLE table hot in OS page cache with near-lossless fidelity).
Can be used directly via `--ple qwen4-ple-q8.q4x` with modular `qwen4-best.q4x`, OR fed into
`quant/pack_amalgam.py --ple-q4x qwen4-ple-q8.q4x` to build `qwen4-35b-a3b-amalgam-pleq8.q4x` (~48.7 GB).
"""

from __future__ import annotations

import argparse
import base64
import gzip
import json
import os
import time
from collections import defaultdict
from typing import Any, Dict, List

import torch
from safetensors import safe_open

from pack_q8 import discover_source_tensors
from q4x_io import (
    Q4xReader,
    StreamingQ4xWriter,
    TensorSpec,
    quantize_q8_0,
    tensor_nbytes,
    tensor_to_raw_bytes,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-dir", default="~/ai/qwen4/Qwen4-35B-A3B", help="HF BF16 source dir")
    ap.add_argument("--out", required=True, help="Output standalone Q8_0 PLE .q4x path")
    ap.add_argument("--threads", type=int, default=12, help="CPU torch threads for Q8_0 quantization")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    torch.set_num_threads(max(1, args.threads))
    src_dir = os.path.expanduser(args.source_dir)
    out_path = os.path.expanduser(args.out)

    t0 = time.time()
    name_to_shard, shapes = discover_source_tensors(src_dir)

    specs: List[TensorSpec] = []
    sources: Dict[str, str] = {}
    ple_bytes = 0
    embed_bytes = 0

    for name in sorted(name_to_shard.keys()):
        is_ngram = "ngram_embedding.shard_" in name
        is_ple_meta = ".ple.ple_embedding." in name and not is_ngram
        is_embed = name == "model.language_model.embed_tokens.weight"
        if not (is_ngram or is_ple_meta or is_embed):
            continue

        st_dtype, shape = shapes[name]
        if is_ngram:
            dt = "Q8_0"
            nb = tensor_nbytes("Q8_0", shape, None)
            ple_bytes += nb
        elif is_embed:
            dt = "BF16"
            nb = tensor_nbytes("BF16", shape, None)
            embed_bytes += nb
        else:
            dt = st_dtype
            nb = tensor_nbytes(dt, shape, None)

        specs.append(TensorSpec(name=name, dtype=dt, shape=shape, nbytes=nb, meta=None))
        sources[name] = name_to_shard[name]

    embedded: Dict[str, Any] = {}
    for fn, key in (
        ("tokenizer_config.json", "tokenizer_config"),
        ("generation_config.json", "generation_config"),
    ):
        fp = os.path.join(src_dir, fn)
        if os.path.exists(fp):
            embedded[key] = json.load(open(fp))
    tk_path = os.path.join(src_dir, "tiktoken.model")
    if os.path.exists(tk_path):
        gz = gzip.compress(open(tk_path, "rb").read(), compresslevel=6)
        embedded["tiktoken_model_gz_b64"] = base64.b64encode(gz).decode("ascii")

    cfg_path = os.path.join(src_dir, "config.json")
    cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else None

    tot_gb = (ple_bytes + embed_bytes) / 1e9
    print(
        f"[pack_ple_q8] target={out_path} ({len(specs)} tensors, {tot_gb:.3f} GB total: "
        f"ple_q8={ple_bytes/1e9:.3f} GB, embed_bf16={embed_bytes/1e9:.3f} GB)"
    )
    if args.dry_run:
        return

    writer = StreamingQ4xWriter(
        out_path=out_path,
        arch="qwen4_ple",
        profile="ple_q8_0",
        specs=specs,
        config=cfg,
        external_assets={"ple_dtype": "Q8_0", "embed_dtype": "BF16"},
        metadata={
            "source": "Qwen/Qwen4-35B-A3B",
            "ple_dtype": "Q8_0",
            "embedded": embedded,
            "packer": "quant/pack_ple_q8.py",
        },
    )

    try:
        by_shard: Dict[str, List[TensorSpec]] = defaultdict(list)
        for spec in specs:
            by_shard[sources[spec.name]].append(spec)

        done_shards = 0
        for shard_path, shard_specs in sorted(by_shard.items()):
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for spec in shard_specs:
                    t = sf.get_tensor(spec.name)
                    if spec.dtype == "Q8_0":
                        raw = quantize_q8_0(t)
                        done_shards += 1
                        if done_shards % 16 == 0 or done_shards == 128:
                            print(
                                f"  quantized {done_shards:3d}/128 PLE shards to Q8_0 ({time.time()-t0:.1f}s)",
                                flush=True,
                            )
                    else:
                        raw = tensor_to_raw_bytes(t, spec.dtype)
                    writer.write_tensor(spec.name, raw)

        writer.commit()
    except Exception:
        writer.abort()
        raise

    chk = Q4xReader(out_path)
    info = chk.verify_integrity()
    chk.close()
    print(
        f"[pack_ple_q8] DONE {out_path}: {info['file_size']/1e9:.3f} GB, "
        f"{info['num_tensors']} tensors verified in {time.time()-t0:.1f}s!"
    )


if __name__ == "__main__":
    main()
