#!/usr/bin/env python3
"""Verify all Phase 0 teacher & tokenizer fixtures on 192.168.0.102."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


FIXTURES_DIR = Path(os.environ.get("QWEN4_FIXTURES_DIR", os.path.expanduser("~/ai/qwen4/fixtures")))


def verify_tok_vectors(path: Path) -> None:
    assert path.is_file(), f"Missing {path}"
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    assert d["vocab_size"] == 248320
    assert len(d["raw_segment_cases"]) >= 7
    assert len(d["chat_cases"]) >= 15
    assert len(d["parse_cases"]) >= 8
    im_start = d["special_tokens"]["<|im_start|>"]
    for c in d["chat_cases"]:
        assert len(c["token_ids"]) > 0
        assert all(0 <= tid < 248320 for tid in c["token_ids"])
        if "injection" in c["name"]:
            n_tok = c["token_ids"].count(im_start)
            n_seg = sum(s["text"].count("<|im_start|>") for s in c["segments"] if s["allow_special"])
            assert n_tok == n_seg, f"Injection leaked control token in {c['name']}"
    print(
        f"[PASS] {path.name}: {path.stat().st_size/1024:.1f} KB, "
        f"{len(d['raw_segment_cases'])} raw, {len(d['chat_cases'])} chat, {len(d['parse_cases'])} parse"
    )


def verify_golden_layers(path: Path) -> None:
    assert path.is_file(), f"Missing {path}"
    required = [
        "input_ids",
        "embed_out",
        "layer0_out",
        "layer1_ple_lookup",
        "layer1_ple_out",
        "layer1_out",
        "layer3_qsa_out",
        "layer3_out",
        "final_mixed",
        "logits",
    ]
    with safe_open(str(path), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        for k in required:
            assert k in keys, f"Missing required tensor {k}"
        for k in sorted(keys):
            t = f.get_tensor(k)
            if t.is_floating_point():
                tf = t.float()
                assert not torch.isnan(tf).any(), f"NaN in {k}"
                assert not torch.isinf(tf).any(), f"Inf in {k}"
                assert tf.abs().max().item() > 0.0, f"All-zero tensor {k}"
    print(f"[PASS] {path.name}: {path.stat().st_size/1e6:.2f} MB, {len(keys)} tensors, 0 NaN/Inf")


def verify_teacher_eval(path: Path) -> None:
    assert path.is_file(), f"Missing {path}"
    raw = path.read_bytes()
    magic, version, num_seqs, topk, vocab_size, flags, reserved = struct.unpack_from("<8sIIIIII", raw, 0)
    assert magic == b"Q4XTEVAL", f"Bad magic: {magic!r}"
    assert version == 1
    assert num_seqs >= 4
    assert topk == 256
    assert vocab_size == 248320
    assert flags == 0

    total_scored = 0
    for i in range(num_seqs):
        name_b, seq_len, _, tok_off, data_off = struct.unpack_from("<16sIIQQ", raw, 32 + i * 40)
        name = name_b.rstrip(b"\x00").decode("utf-8")
        assert seq_len >= 512, f"Seq {name} too short: {seq_len}"
        assert tok_off % 8 == 0 and data_off % 8 == 0
        toks = np.frombuffer(raw, dtype="<u4", count=seq_len, offset=tok_off)
        assert int(toks.max()) < vocab_size
        scored = seq_len - 1
        tk_ids = np.frombuffer(raw, dtype="<u4", count=scored * topk, offset=data_off).reshape(scored, topk)
        tk_lps = np.frombuffer(raw, dtype="<f4", count=scored * topk, offset=data_off + scored * topk * 4).reshape(
            scored, topk
        )
        assert int(tk_ids.max()) < vocab_size
        assert not np.isnan(tk_lps).any() and not np.isinf(tk_lps).any()
        assert (tk_lps <= 1e-4).all(), f"Positive log-prob in {name}: {tk_lps.max()}"
        # Verify descending sort order
        assert (tk_lps[:, :-1] >= tk_lps[:, 1:] - 1e-6).all(), f"Non-monotonic top-k in {name}"
        mass = float(np.exp(tk_lps).sum(axis=-1).mean())
        assert 0.85 <= mass <= 1.001, f"Weird top-{topk} mass {mass} in {name}"
        total_scored += scored
        print(f"  seq[{i}] {name:16s}: len={seq_len:4d}, scored={scored:4d}, top-{topk} mass={mass:.5f}")

    print(
        f"[PASS] {path.name}: {path.stat().st_size/1e6:.2f} MB, "
        f"{num_seqs} seqs, {total_scored} scored positions, 0 NaN/Inf"
    )


def main() -> None:
    verify_tok_vectors(FIXTURES_DIR / "tok_vectors.json")
    verify_golden_layers(FIXTURES_DIR / "golden_layers.safetensors")
    verify_teacher_eval(FIXTURES_DIR / "teacher_eval.bin")


if __name__ == "__main__":
    main()
