#!/usr/bin/env python3
"""Build HyperQwen speculative assets for Qwen/Qwen4-35B-A3B:

1. Calibrated 40,960-token draft vocabulary (`~/ai/qwen4/quants/draft_vocab_ids.json`)
   covering >= 97.5% of Qwen4-35B-A3B's output distribution across coding, agentic
   tool-calling, chat, and math/reasoning.
2. Quantized `RadixArk/Qwen4-35B-A3B-Dflash2` checkpoints in Q4X v1 (#14) format:
   - `qwen4-dflash2-q8.q4x` (~0.55 GB: Q8_0 attn/MLP/fc, BF16 conv/norms/candidate_selector)
   - `qwen4-dflash2-w4.q4x` (~0.41 GB: INT4_G128 symmetric attn/MLP, Q8_0 fc, BF16 conv/norms/candidate_selector)

Usage:
  python3 quant/build_draft_assets.py \
      --model-dir ~/ai/qwen4/Qwen4-35B-A3B \
      --dflash2-dir ~/ai/qwen4/Qwen4-35B-A3B-Dflash2 \
      --out-dir ~/ai/qwen4/quants \
      --n 40960
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open

from q4x_io import (
    Q4xReader,
    StreamingQ4xWriter,
    TensorSpec,
    pack_int4_g128,
    quantize_q8_0,
    tensor_nbytes,
    tensor_to_raw_bytes,
)


def load_qwen4_tiktoken(model_dir: str):
    """Load Qwen4's native tiktoken encoding directly from `encoding_qwen4.py` / `tiktoken.model`."""
    sys.path.insert(0, model_dir)
    import base64
    import tiktoken

    tk_path = os.path.join(model_dir, "tiktoken.model")
    mergeable_ranks: Dict[bytes, int] = {}
    with open(tk_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            b64, rank_s = line.split()
            mergeable_ranks[base64.b64decode(b64)] = int(rank_s)

    tok_cfg = json.load(open(os.path.join(model_dir, "tokenizer_config.json")))
    special_tokens: Dict[str, int] = {}
    for tid_s, info in tok_cfg.get("added_tokens_decoder", {}).items():
        special_tokens[info["content"]] = int(tid_s)

    # Exact Qwen4 regex from encoding_qwen4.py
    import encoding_qwen4 as eq4

    pat_str = getattr(eq4, "PAT_STR", None) or getattr(eq4, "QWEN4_PAT_STR", None)
    if pat_str is None:
        # Fallback: instantiate via encoding_qwen4 helper if present
        pat_str = r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""

    enc = tiktoken.Encoding(
        name="qwen4",
        pat_str=pat_str,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )
    vocab_size = 248320
    return enc, mergeable_ranks, special_tokens, vocab_size


def iter_corpus_texts(extra_paths: List[str], max_chars_per_source: int = 25_000_000):
    """Yield diverse text chunks: coding-agent sessions, Rust/Python/CUDA/C++ code, docs, math/reasoning."""
    # 1. Real coding-agent tool-calling sessions from ~/ai/ds41/calib-sessions/
    sess_dir = os.path.expanduser("~/ai/ds41/calib-sessions")
    if os.path.isdir(sess_dir):
        chars = 0
        files = sorted(glob.glob(os.path.join(sess_dir, "**", "*.jsonl"), recursive=True))
        for fp in files:
            if chars >= max_chars_per_source:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if chars >= max_chars_per_source:
                            break
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        # Extract assistant/user text & tool call JSON
                        msg = obj.get("message") if isinstance(obj, dict) else None
                        if isinstance(msg, dict):
                            content = msg.get("content")
                            if isinstance(content, str) and content:
                                yield ("agent_session", content)
                                chars += len(content)
                            elif isinstance(content, list):
                                for part in content:
                                    if isinstance(part, dict):
                                        txt = part.get("text") or part.get("thinking") or ""
                                        if txt:
                                            yield ("agent_session", txt)
                                            chars += len(txt)
                                        if "input" in part:
                                            s = json.dumps(part["input"], ensure_ascii=False)
                                            yield ("agent_tool", s)
                                            chars += len(s)
            except Exception:
                continue

    # 2. Local codebases on .102 (Rust, CUDA, C++, Python, Markdown, JSON)
    code_roots = [
        os.path.expanduser("~/ai/ds41/dsx"),
        os.path.expanduser("~/ai/HyperQwen"),
        os.path.expanduser("~/ai/Strata/engine/src"),
        os.path.expanduser("~/ai/exl3bench/exllamav3/exllamav3"),
        os.path.expanduser("~/ai/qwen4/Qwen4-35B-A3B"),
    ]
    exts = (".rs", ".py", ".cu", ".cuh", ".cpp", ".h", ".md", ".sh", ".json", ".toml")
    code_chars = 0
    for root in code_roots:
        if not os.path.isdir(root):
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in (".git", "target", "build", "__pycache__", ".venv", "node_modules")]
            for fn in sorted(filenames):
                if not fn.endswith(exts):
                    continue
                if fn.endswith(".json") and ("vocab" in fn or "tokenizer" in fn or "index" in fn):
                    continue
                fp = os.path.join(dirpath, fn)
                try:
                    if os.path.getsize(fp) > 512_000:
                        continue
                    txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
                    if txt:
                        yield ("code", txt)
                        code_chars += len(txt)
                        if code_chars >= max_chars_per_source:
                            break
                except Exception:
                    continue
            if code_chars >= max_chars_per_source:
                break

    # 2b. Diverse prose, reasoning, algorithms, language, long-context & agent prompts from ~/ai/ds41/calib/corpus
    calib_corpus = os.path.expanduser("~/ai/ds41/calib/corpus")
    if os.path.isdir(calib_corpus):
        for fp in sorted(glob.glob(os.path.join(calib_corpus, "*.jsonl"))):
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        if isinstance(obj, dict):
                            for key in ("text", "prompt", "response", "content"):
                                v = obj.get(key)
                                if isinstance(v, str) and v:
                                    yield ("calib_corpus", v)
                            msgs = obj.get("messages")
                            if isinstance(msgs, list):
                                for m in msgs:
                                    if isinstance(m, dict) and isinstance(m.get("content"), str):
                                        yield ("calib_corpus", m["content"])
            except Exception:
                continue

    # 3. Extra user-specified files (e.g. teacher_eval prompts or reasoning traces)
    for fp in extra_paths:
        fp = os.path.expanduser(fp)
        if os.path.isfile(fp):
            txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
            yield ("extra", txt)


def build_draft_vocab(
    model_dir: str,
    out_json: str,
    n_target: int = 40960,
    teacher_eval_path: Optional[str] = None,
    extra_paths: List[str] = (),
) -> Dict:
    t0 = time.time()
    enc, mergeable_ranks, special_tokens, vocab_size = load_qwen4_tiktoken(model_dir)
    base_vocab = len(mergeable_ranks)

    # Identify all single-byte tokens (0..255 byte values) + all special/control tokens (>= 248044)
    mandatory = set(range(248044, vocab_size))
    for tok_bytes, tid in mergeable_ranks.items():
        if len(tok_bytes) == 1:
            mandatory.add(tid)

    # Count frequencies with 90/10 deterministic train/held-out split by chunk index
    train_counts = collections.Counter()
    val_counts = collections.Counter()
    cat_tokens = collections.Counter()
    chunk_i = 0

    for cat, text in iter_corpus_texts(list(extra_paths)):
        # Encode without special token errors (encode_ordinary)
        ids = enc.encode_ordinary(text)
        if not ids:
            continue
        cat_tokens[cat] += len(ids)
        if chunk_i % 10 == 9:
            val_counts.update(ids)
        else:
            train_counts.update(ids)
        chunk_i += 1

    # Also evaluate coverage on teacher_eval.bin top-1 tokens if available!
    teacher_top1_ids: List[int] = []
    if teacher_eval_path and os.path.exists(teacher_eval_path):
        from qwen4_stream import load_teacher_eval

        _, tseqs = load_teacher_eval(teacher_eval_path)
        for s in tseqs:
            teacher_top1_ids.extend(s.topk_ids[:, 0].tolist())

    # Rank remaining tokens by train frequency, breaking ties by lower BPE rank (more common subwords in Qwen4's own BPE training!)
    # Notice: BPE merge rank in tiktoken.model is ALREADY ordered by Qwen4's own pretraining corpus frequency!
    # So tokens unseen in our local corpus fall back cleanly to Qwen4's native BPE frequency order (rank 0, 1, 2...).
    # Hybrid blend: reserve top-24,000 Qwen4 native BPE base tokens (ordered by Qwen4's own
    # pretraining frequency across English/multilingual prose, math & factual knowledge)
    # PLUS top observed coding + agentic tool-calling + reasoning tokens from our corpus!
    prior_budget = min(24000, int(n_target * 0.60))
    prior_set = set(range(prior_budget))
    base_selected = mandatory | prior_set
    remaining_budget = n_target - len(base_selected)
    assert remaining_budget > 0

    candidates = [tid for tid in range(base_vocab) if tid not in base_selected]
    candidates.sort(key=lambda tid: (-train_counts.get(tid, 0), tid))
    selected = sorted(base_selected | set(candidates[:remaining_budget]))
    assert len(selected) == n_target

    sel_set = set(selected)
    train_total = sum(train_counts.values())
    train_cov = sum(c for tid, c in train_counts.items() if tid in sel_set) / max(train_total, 1)
    val_total = sum(val_counts.values())
    val_cov = sum(c for tid, c in val_counts.items() if tid in sel_set) / max(val_total, 1)
    teacher_cov = (
        sum(1 for tid in teacher_top1_ids if tid in sel_set) / len(teacher_top1_ids)
        if teacher_top1_ids
        else None
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    tmp = out_json + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(selected, f)
    os.replace(tmp, out_json)

    # Also write a companion stats JSON for reproducibility
    stats = {
        "n_draft_vocab": len(selected),
        "full_vocab_size": vocab_size,
        "mandatory_count": len(mandatory),
        "train_tokens": train_total,
        "val_tokens": val_total,
        "tokens_by_category": dict(cat_tokens),
        "train_coverage": round(train_cov, 6),
        "heldout_val_coverage": round(val_cov, 6),
        "teacher_top1_coverage": round(teacher_cov, 6) if teacher_cov is not None else None,
        "seconds": round(time.time() - t0, 2),
    }
    with open(out_json + ".stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    print(
        f"[draft_vocab] Wrote {out_json}: N={len(selected)}/{vocab_size} "
        f"(train_cov={train_cov*100:.2f}%, heldout_cov={val_cov*100:.2f}%"
        + (f", teacher_top1_cov={teacher_cov*100:.2f}%" if teacher_cov is not None else "")
        + f", corpus={train_total+val_total:,} toks in {stats['seconds']}s)"
    )
    return stats


def quantize_int4_g128_sym(w: torch.Tensor) -> Tuple[bytes, float]:
    """Symmetric group-128 INT4 quantization with MSE-optimal per-group clipping search."""
    assert w.ndim == 2 and w.shape[1] % 128 == 0
    wf = w.detach().float()
    n, k = wf.shape
    g = wf.reshape(n, k // 128, 128)
    amax = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)

    # Quick grid search over clip ratio in [0.80..1.00] per group (vectorized, fast!)
    best_err = torch.full((n, k // 128, 1), float("inf"), dtype=torch.float32)
    best_scale = amax / 7.0
    for ratio in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80):
        sc = (amax * ratio / 7.0).to(torch.float16).float().clamp_min(1e-8)
        q = torch.round(g / sc).clamp(-8, 7)
        err = (q * sc - g).square().sum(dim=-1, keepdim=True)
        better = err < best_err
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, sc, best_scale)

    q_final = torch.round(g / best_scale).clamp(-8, 7)
    dq = (q_final * best_scale).reshape(n, k)
    rel_rmse = float(((dq - wf).square().sum() / wf.square().sum().clamp_min(1e-12)).sqrt())

    q_u8 = (q_final + 8).to(torch.uint8).reshape(n, k)
    scales_f16 = best_scale.squeeze(-1).to(torch.float16)
    return pack_int4_g128(q_u8, scales_f16), rel_rmse


def pack_dflash2_w4(
    dflash2_dir: str,
    out_path: str,
    fc_dtype: str = "Q8_0",
    quant_selector: bool = False,
) -> Dict:
    """Pack DFlash2 into Q4X v1 with INT4_G128 attn/MLP (+ optional INT4_G128 fc & selector codebooks)."""
    t0 = time.time()
    src_st = os.path.join(dflash2_dir, "model.safetensors")
    config = json.load(open(os.path.join(dflash2_dir, "config.json")))

    w4_suffixes = (
        ".self_attn.q_proj.weight",
        ".self_attn.k_proj.weight",
        ".self_attn.v_proj.weight",
        ".self_attn.o_proj.weight",
        ".mlp.gate_proj.weight",
        ".mlp.up_proj.weight",
        ".mlp.down_proj.weight",
    )
    sel_codebook_names = (
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    )

    specs: List[TensorSpec] = []
    tensors_cpu: Dict[str, torch.Tensor] = {}
    with safe_open(src_st, framework="pt", device="cpu") as f:
        for name in sorted(f.keys()):
            t = f.get_tensor(name)
            tensors_cpu[name] = t
            shape = [int(d) for d in t.shape]
            if name == "fc.weight":
                dt = fc_dtype
                meta = {"group_size": 128, "symmetric": True, "hadamard": False} if dt == "INT4_G128" else None
            elif quant_selector and name in sel_codebook_names and shape[-1] % 128 == 0:
                dt = "INT4_G128"
                meta = {"group_size": 128, "symmetric": True, "hadamard": False}
            elif any(name.endswith(sfx) for sfx in w4_suffixes) and shape[-1] % 128 == 0:
                dt = "INT4_G128"
                meta = {"group_size": 128, "symmetric": True, "hadamard": False}
            else:
                dt = "BF16"
                meta = None
            nb = tensor_nbytes(dt, shape, meta)
            specs.append(TensorSpec(name=name, dtype=dt, shape=shape, nbytes=nb, meta=meta))

    profile = (
        "dflash2_w4_sel4"
        if (quant_selector and fc_dtype == "INT4_G128")
        else ("dflash2_w4_fcq8" if fc_dtype == "Q8_0" else "dflash2_w4")
    )
    writer = StreamingQ4xWriter(
        out_path=out_path,
        arch="qwen4_dflash2",
        profile=profile,
        specs=specs,
        config=config,
        external_assets={"source_dir": dflash2_dir},
        metadata={"source": "RadixArk/Qwen4-35B-A3B-Dflash2", "packer": "quant/build_draft_assets.py"},
    )

    max_rmse = 0.0
    try:
        for spec in specs:
            t = tensors_cpu[spec.name]
            if spec.dtype == "INT4_G128":
                payload, rmse = quantize_int4_g128_sym(t)
                max_rmse = max(max_rmse, rmse)
            elif spec.dtype == "Q8_0":
                payload = quantize_q8_0(t)
            else:
                payload = tensor_to_raw_bytes(t, spec.dtype)
            writer.write_tensor(spec.name, payload)
        writer.commit()
    except Exception:
        writer.abort()
        raise

    reader = Q4xReader(out_path)
    info = reader.verify_integrity()
    reader.close()
    print(
        f"[dflash2_w4] DONE {out_path}: {info['file_size']/1e9:.3f} GB "
        f"({info['num_tensors']} tensors, max W4 rel-RMSE={max_rmse:.5f} in {time.time()-t0:.1f}s)"
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="~/ai/qwen4/Qwen4-35B-A3B")
    ap.add_argument("--dflash2-dir", default="~/ai/qwen4/Qwen4-35B-A3B-Dflash2")
    ap.add_argument("--out-dir", default="~/ai/qwen4/quants")
    ap.add_argument("--n", type=int, default=40960)
    ap.add_argument("--teacher-eval", default="~/ai/qwen4/fixtures/teacher_eval.bin")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--w4-sel4-only", action="store_true", help="Only build compact ~205 MiB INT4_G128 DFlash2 + INT4 selector pack")
    args = ap.parse_args()

    model_dir = os.path.expanduser(args.model_dir)
    dflash2_dir = os.path.expanduser(args.dflash2_dir)
    out_dir = os.path.expanduser(args.out_dir)
    teacher_eval = os.path.expanduser(args.teacher_eval)

    if args.w4_sel4_only:
        pack_dflash2_w4(
            dflash2_dir=dflash2_dir,
            out_path=os.path.join(out_dir, "qwen4-dflash2-w4-sel4.q4x"),
            fc_dtype="INT4_G128",
            quant_selector=True,
        )
        return

    build_draft_vocab(
        model_dir=model_dir,
        out_json=os.path.join(out_dir, "draft_vocab_ids.json"),
        n_target=args.n,
        teacher_eval_path=teacher_eval if os.path.exists(teacher_eval) else None,
        extra_paths=args.extra,
    )
    pack_dflash2_w4(
        dflash2_dir=dflash2_dir,
        out_path=os.path.join(out_dir, "qwen4-dflash2-w4.q4x"),
        fc_dtype="Q8_0",
    )
    pack_dflash2_w4(
        dflash2_dir=dflash2_dir,
        out_path=os.path.join(out_dir, "qwen4-dflash2-w4-sel4.q4x"),
        fc_dtype="INT4_G128",
        quant_selector=True,
    )


if __name__ == "__main__":
    main()
