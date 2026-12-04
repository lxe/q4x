#!/usr/bin/env python3
"""Single-file amalgam packager for Q4X v1 (`#14`) checkpoints.

Bundles ALL assets needed for zero-dependency standalone `q4x serve` into ONE
64-byte-aligned Q4X v1 container (100% compatible with existing `Q4xFile::open`):
  1. All quantized backbone + MTP tensors copied verbatim from `--model` (e.g. `qwen4-best.q4x`).
  2. External lossless BF16 host-RAM tensors from `--source-dir`:
       - 128 PLE N-gram shards (`model.language_model.layers.1.ple...shard_0..127.weight`, 40.96 GB)
       - `model.language_model.embed_tokens.weight` (1.02 GB)
       - Optional (`--include-vision`, default True): `model.visual.*` (0.89 GB)
  3. All DFlash2 speculative drafter tensors copied verbatim from `--dflash2` under prefix `dflash2.`.
  4. Companion JSON & tokenizer assets embedded in `metadata.embedded`:
       - `expert_rank` (`layers` + `counts` `[40][256]`)
       - `draft_vocab_ids` (40,960 calibrated token IDs)
       - `dflash2_config`, `tokenizer_config`, `generation_config`
       - `tiktoken_model_b64` (gzip + base64 of `tiktoken.model`, ~2.1 MB)

NOTE: Use `--dry-run` to inspect the exact amalgam layout & size without writing the ~66 GB file.
Do NOT publish or assemble the final amalgam until optimization & verification are complete!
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

from safetensors import safe_open

from pack_q8 import EXTERNAL_SUBSTRINGS, discover_source_tensors
from q4x_io import Q4xReader, StreamingQ4xWriter, TensorSpec, tensor_nbytes, tensor_to_raw_bytes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Quantized Q4X backbone (e.g. qwen4-best.q4x)")
    ap.add_argument("--source-dir", default="~/ai/qwen4/Qwen4-35B-A3B", help="HF BF16 source dir (for PLE/embed/vision/tokenizer)")
    ap.add_argument("--dflash2", default=None, help="Quantized DFlash2 Q4X file (optional)")
    ap.add_argument("--ple-q4x", default=None, help="Pre-packed Q8_0/BF16 PLE Q4X file (overrides HF PLE/embed tensors)")
    ap.add_argument("--draft-vocab", default=None, help="draft_vocab_ids.json (optional)")
    ap.add_argument("--expert-rank", default=None, help="expert-rank.json (optional)")
    ap.add_argument("--include-vision", action="store_true", default=True)
    ap.add_argument("--no-vision", dest="include_vision", action="store_false")
    ap.add_argument("--out", required=True, help="Output single-file amalgam .q4x path")
    ap.add_argument("--dry-run", action="store_true", help="Plan and report exact layout/size without writing")
    args = ap.parse_args()

    model_path = os.path.expanduser(args.model)
    src_dir = os.path.expanduser(args.source_dir)
    dflash2_path = os.path.expanduser(args.dflash2) if args.dflash2 else None
    ple_q4x_path = os.path.expanduser(args.ple_q4x) if args.ple_q4x else None
    draft_vocab_path = os.path.expanduser(args.draft_vocab) if args.draft_vocab else None
    expert_rank_path = os.path.expanduser(args.expert_rank) if args.expert_rank else None
    out_path = os.path.expanduser(args.out)

    t0 = time.time()
    base_reader = Q4xReader(model_path)
    df2_reader = Q4xReader(dflash2_path) if dflash2_path else None
    ple_reader = Q4xReader(ple_q4x_path) if ple_q4x_path else None

    specs: List[TensorSpec] = []
    sources: Dict[str, tuple] = {}
    bytes_by_section: Dict[str, int] = defaultdict(int)

    # 1. Backbone + MTP tensors from base Q4X
    for name, info in base_reader.tensors.items():
        spec = TensorSpec(
            name=name,
            dtype=info["dtype"],
            shape=list(info["shape"]),
            nbytes=int(info["nbytes"]),
            meta=info.get("meta"),
        )
        specs.append(spec)
        sources[name] = ("base", name)
        bytes_by_section["backbone_quant"] += spec.nbytes

    # 2a. Optional pre-packed PLE/embed Q4X (e.g. qwen4-ple-q8.q4x for Q8_0 PLE)
    if ple_reader is not None:
        for name, info in ple_reader.tensors.items():
            if name in sources:
                continue
            spec = TensorSpec(
                name=name,
                dtype=info["dtype"],
                shape=list(info["shape"]),
                nbytes=int(info["nbytes"]),
                meta=info.get("meta"),
            )
            specs.append(spec)
            sources[name] = ("ple_q4x", name)
            if "ngram_embedding" in name:
                bytes_by_section[f"ple_{spec.dtype.lower()}_ram"] += spec.nbytes
            elif "embed_tokens" in name:
                bytes_by_section["embed_bf16_ram"] += spec.nbytes
            else:
                bytes_by_section["ple_meta"] += spec.nbytes

    # 2b. Remaining external BF16 tensors from HF safetensors (e.g. lazy vision, or BF16 PLE if no --ple-q4x)
    name_to_shard, shapes = discover_source_tensors(src_dir)
    for name in sorted(name_to_shard.keys()):
        if not any(sub in name for sub in EXTERNAL_SUBSTRINGS):
            continue
        if "model.visual." in name and not args.include_vision:
            continue
        if name in sources:
            continue
        st_dtype, shape = shapes[name]
        dt = "BF16" if st_dtype == "BF16" else st_dtype
        nb = tensor_nbytes(dt, shape, None)
        specs.append(TensorSpec(name=name, dtype=dt, shape=shape, nbytes=nb, meta=None))
        sources[name] = ("hf", name_to_shard[name], name)
        if "ngram_embedding" in name:
            bytes_by_section["ple_bf16_ram"] += nb
        elif "embed_tokens" in name:
            bytes_by_section["embed_bf16_ram"] += nb
        else:
            bytes_by_section["vision_bf16_lazy"] += nb

    # 3. DFlash2 tensors prefixed with `dflash2.`
    if df2_reader is not None:
        for name, info in df2_reader.tensors.items():
            aname = f"dflash2.{name}"
            spec = TensorSpec(
                name=aname,
                dtype=info["dtype"],
                shape=list(info["shape"]),
                nbytes=int(info["nbytes"]),
                meta=info.get("meta"),
            )
            specs.append(spec)
            sources[aname] = ("dflash2", name)
            bytes_by_section["dflash2_drafter"] += spec.nbytes

    # 4. Companion JSON & tokenizer assets in header metadata
    embedded: Dict[str, Any] = {}
    if draft_vocab_path:
        embedded["draft_vocab_ids"] = json.load(open(draft_vocab_path))
    if expert_rank_path:
        er = json.load(open(expert_rank_path))
        embedded["expert_rank"] = {"layers": er["layers"], "counts": er["counts"]}
    if df2_reader is not None and "config" in df2_reader.header:
        embedded["dflash2_config"] = df2_reader.header["config"]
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

    total_gb = sum(bytes_by_section.values()) / 1e9
    print(f"[pack_amalgam] target={out_path} ({len(specs)} tensors, {total_gb:.3f} GB total):")
    for sec, nb in sorted(bytes_by_section.items(), key=lambda kv: -kv[1]):
        print(f"  {sec:20s}: {nb/1e9:7.3f} GB")
    print(f"  embedded metadata   : {sorted(embedded.keys())}")

    if args.dry_run:
        base_reader.close()
        if df2_reader:
            df2_reader.close()
        if ple_reader:
            ple_reader.close()
        print("[pack_amalgam] --dry-run complete (no file written).")
        return

    ple_tag = "_pleq8" if ple_reader is not None and ple_reader.header.get("profile") == "ple_q8_0" else ""
    metadata = {
        "source": "Qwen/Qwen4-35B-A3B",
        "amalgam": True,
        "ple_dtype": "Q8_0" if ple_tag else "BF16",
        "base_profile": base_reader.header.get("profile"),
        "base_metadata": base_reader.header.get("metadata", {}),
        "embedded": embedded,
        "packer": "quant/pack_amalgam.py",
    }
    writer = StreamingQ4xWriter(
        out_path=out_path,
        arch="qwen4_moe",
        profile=f"amalgam_{base_reader.header.get('profile', 'custom')}{ple_tag}",
        specs=specs,
        config=base_reader.header.get("config"),
        external_assets={"self_contained": True},
        metadata=metadata,
    )

    try:
        # Copy verbatim from base Q4X, optional PLE Q4X, & DFlash2 Q4X
        for spec in specs:
            src = sources[spec.name]
            if src[0] == "base":
                writer.write_tensor(spec.name, base_reader.raw_bytes(src[1]))
            elif src[0] == "ple_q4x":
                assert ple_reader is not None
                writer.write_tensor(spec.name, ple_reader.raw_bytes(src[1]))
            elif src[0] == "dflash2":
                assert df2_reader is not None
                writer.write_tensor(spec.name, df2_reader.raw_bytes(src[1]))

        # Stream external HF tensors grouped by shard
        by_shard: Dict[str, List[TensorSpec]] = defaultdict(list)
        for spec in specs:
            src = sources[spec.name]
            if src[0] == "hf":
                by_shard[src[1]].append(spec)
        for shard_path, shard_specs in sorted(by_shard.items()):
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for spec in shard_specs:
                    t = sf.get_tensor(spec.name)
                    writer.write_tensor(spec.name, tensor_to_raw_bytes(t, spec.dtype))

        writer.commit()
    except Exception:
        writer.abort()
        raise
    finally:
        base_reader.close()
        if df2_reader:
            df2_reader.close()
        if ple_reader:
            ple_reader.close()

    chk = Q4xReader(out_path)
    info = chk.verify_integrity()
    chk.close()
    print(f"[pack_amalgam] DONE {out_path}: {info['file_size']/1e9:.3f} GB, {info['num_tensors']} tensors verified in {time.time()-t0:.1f}s!")


if __name__ == "__main__":
    main()
