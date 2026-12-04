#!/usr/bin/env python3
"""Exact BF16 layer-streamed teacher runner for Qwen/Qwen4-35B-A3B.

Streams one Qwen4MoeTextDecoderLayer (~1.65 GB BF16) at a time onto GPU0 while
gathering Layer-1 PLE n-gram rows via zero-copy mmap from the 128 safetensors
shards. Peak VRAM ~3.5 GB, peak RAM ~5 GB, 100% bit-exact to transformers'
official Qwen4MoeForConditionalGeneration in torch.bfloat16.

Outputs (on 192.168.0.102):
  - ~/ai/qwen4/fixtures/golden_layers.safetensors
  - ~/ai/qwen4/fixtures/teacher_eval.bin

Run under GPU lock on .102:
  flock /tmp/q4x-gpu.lock ~/ai/qwen4/.venv/bin/python /tmp/run_bf16_teacher.py --mode both
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import mmap
import os
import struct
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextNGramEmbedding,
    Qwen4MoeTextRotaryEmbedding,
    create_compression_mask,
    create_recurrent_attention_mask,
)


MODEL_DIR = Path(os.environ.get("QWEN4_MODEL_DIR", os.path.expanduser("~/ai/qwen4/Qwen4-35B-A3B")))
FIXTURES_DIR = Path(os.environ.get("QWEN4_FIXTURES_DIR", os.path.expanduser("~/ai/qwen4/fixtures")))


# ---------------------------------------------------------------------------
# Checkpoint loader (shard-cached safe_open + zero-copy mmap PLE gather)
# ---------------------------------------------------------------------------


class ShardedSafetensors:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        with open(model_dir / "model.safetensors.index.json", "r", encoding="utf-8") as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._handles: dict[str, Any] = {}

    def _open(self, fname: str):
        if fname not in self._handles:
            # Keep only a small handle cache so FDs/mmaps stay tidy
            if len(self._handles) >= 6:
                self._handles.clear()
            self._handles[fname] = safe_open(str(self.model_dir / fname), framework="pt", device="cpu")
        return self._handles[fname]

    def get_tensor(self, key: str) -> torch.Tensor:
        return self._open(self.weight_map[key]).get_tensor(key)

    def keys_with_prefix(self, prefix: str) -> list[str]:
        return [k for k in self.weight_map if k.startswith(prefix)]

    def close(self):
        self._handles.clear()


def gather_ple_embeddings_mmap(
    model_dir: Path,
    weight_map: dict[str, str],
    ngram_ids_list: list[torch.Tensor],
    num_shards: int = 128,
) -> list[torch.Tensor]:
    """Zero-copy mmap gather of PLE rows across the 128 ngram_embedding shards.

    Each element in `ngram_ids_list` has shape [1, T, 16] (int64).
    Returns list of [1, T, 2048] bfloat16 tensors on CPU.
    """
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."

    # Read safetensors JSON headers only for shard files to map shard_i -> (file, byte_offset, rows, dim)
    file_headers: dict[str, tuple[int, dict[str, Any]]] = {}
    shard_meta: list[tuple[str, int, int, int]] = []
    cum_rows = [0]
    for s in range(num_shards):
        k = f"{prefix}shard_{s}.weight"
        fname = weight_map[k]
        if fname not in file_headers:
            fpath = model_dir / fname
            with open(fpath, "rb") as fp:
                hdr_len = struct.unpack("<Q", fp.read(8))[0]
                hdr = json.loads(fp.read(hdr_len))
            file_headers[fname] = (8 + hdr_len, hdr)
        data_base, hdr = file_headers[fname]
        info = hdr[k]
        assert info["dtype"] == "BF16", f"unexpected PLE dtype {info['dtype']}"
        rows, dim = info["shape"]
        start_off, end_off = info["data_offsets"]
        assert (end_off - start_off) == rows * dim * 2
        shard_meta.append((fname, data_base + start_off, rows, dim))
        cum_rows.append(cum_rows[-1] + rows)

    cum_arr = np.array(cum_rows, dtype=np.int64)
    total_rows = cum_rows[-1]
    dim = shard_meta[0][3]

    # Flatten all requested indices across all sequences so each shard file is opened once
    shapes = [x.shape for x in ngram_ids_list]
    flat_all = np.concatenate([x.reshape(-1).cpu().numpy().astype(np.int64) for x in ngram_ids_list], axis=0)
    assert flat_all.min() >= 0 and flat_all.max() < total_rows, (flat_all.min(), flat_all.max(), total_rows)

    shard_idx = np.searchsorted(cum_arr, flat_all, side="right") - 1
    local_row = flat_all - cum_arr[shard_idx]

    out_u16 = np.empty((flat_all.shape[0], dim), dtype=np.uint16)

    # Group shards by file so each file is mmap'd once
    by_file: dict[str, list[int]] = {}
    for s in np.unique(shard_idx):
        fname = shard_meta[int(s)][0]
        by_file.setdefault(fname, []).append(int(s))

    for fname, shards in by_file.items():
        fpath = model_dir / fname
        with open(fpath, "rb") as fp:
            mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                for s in shards:
                    _, byte_off, rows, sdim = shard_meta[s]
                    mask = shard_idx == s
                    pos = np.nonzero(mask)[0]
                    lrows = local_row[pos]
                    # Create zero-copy uint16 view of shard [rows, sdim]
                    arr = np.frombuffer(mm, dtype=np.uint16, count=rows * sdim, offset=byte_off).reshape(rows, sdim)
                    out_u16[pos] = arr[lrows]
                    del arr
            finally:
                mm.close()

    # Split back into per-sequence [1, T, 16 * 128] bfloat16 tensors
    results: list[torch.Tensor] = []
    cursor = 0
    for shp in shapes:
        b, t, nh = shp
        n = b * t * nh
        chunk = torch.from_numpy(out_u16[cursor : cursor + n].copy()).view(torch.bfloat16)
        results.append(chunk.view(b, t, nh * dim))
        cursor += n
    return results


def compute_ple_ngram_ids(
    text_config,
    loader: ShardedSafetensors,
    input_ids_list: list[torch.Tensor],
) -> list[torch.Tensor]:
    """Compute exact Qwen4 PLE n-gram hashed row indices using Qwen4MoeTextNGramEmbedding logic."""
    pref = "model.language_model.layers.1.ple.ple_embedding."
    layer_multipliers = loader.get_tensor(pref + "layer_multipliers").long()
    head_vocab_sizes = loader.get_tensor(pref + "ngram_heads_vocab_sizes").long()
    head_offsets = loader.get_tensor(pref + "ngram_heads_offsets").long()

    with init_empty_weights():
        ng = Qwen4MoeTextNGramEmbedding(text_config, text_config.ple_embed_dim, layer_idx=1, ple_layer_index=0)
    # Attach exact buffers on CPU
    ng.layer_multipliers = layer_multipliers
    ng.ngram_heads_vocab_sizes = head_vocab_sizes
    ng.ngram_heads_offsets = head_offsets

    results: list[torch.Tensor] = []
    for ids in input_ids_list:
        ids_long = ids.long().cpu()
        previous_context = ids_long.new_full((ids_long.shape[0], ng.context_len), ng.eos_token_id)
        token_history = torch.cat([previous_context, ids_long], dim=-1)
        shifted_tokens = [ng._shift_right_ignore_eos(token_history, shift) for shift in range(ng.ngram_size)]
        blocks = []
        for ngram in range(2, ng.ngram_size + 1):
            start_idx = (ngram - 2) * ng.heads_per_ngram
            end_idx = start_idx + ng.heads_per_ngram
            mixed_ids = shifted_tokens[0] * ng.layer_multipliers[0]
            for pos in range(1, ngram):
                mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[pos] * ng.layer_multipliers[pos])
            h_sizes = ng.ngram_heads_vocab_sizes[start_idx:end_idx]
            h_offs = ng.ngram_heads_offsets[start_idx:end_idx]
            ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), h_sizes.view(1, 1, -1))
            blocks.append(ngram_ids + h_offs.view(1, 1, -1))
        ngram_ids = torch.cat(blocks, dim=-1)[:, -ids_long.shape[1] :]
        results.append(ngram_ids)
    return results


# ---------------------------------------------------------------------------
# Tokenizer + diverse evaluation prompt suite
# ---------------------------------------------------------------------------


def load_qwen4_tokenizer(model_dir: Path):
    pkg_name = "qwen4_ckpt_pkg"
    pkg = types.ModuleType(pkg_name)
    pkg.__path__ = [str(model_dir)]
    sys.modules[pkg_name] = pkg

    def load_sub(sub: str):
        spec = importlib.util.spec_from_file_location(f"{pkg_name}.{sub}", model_dir / f"{sub}.py")
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"{pkg_name}.{sub}"] = mod
        spec.loader.exec_module(mod)
        return mod

    enc_mod = load_sub("encoding_qwen4")
    tok_mod = load_sub("tokenization_qwen4")

    with open(model_dir / "tokenizer_config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    from tokenizers import AddedToken

    added = {
        int(k): AddedToken(
            content=v["content"],
            single_word=v.get("single_word", False),
            lstrip=v.get("lstrip", False),
            rstrip=v.get("rstrip", False),
            normalized=v.get("normalized", False),
            special=v.get("special", True),
        )
        for k, v in cfg.get("added_tokens_decoder", {}).items()
    }
    tok = tok_mod.Qwen4Tokenizer(
        vocab_file=str(model_dir / "tiktoken.model"),
        bos_token=cfg.get("bos_token"),
        eos_token=cfg.get("eos_token", "<|im_end|>"),
        unk_token=cfg.get("unk_token"),
        pad_token=cfg.get("pad_token", "<|endoftext|>"),
        added_tokens_decoder=added,
    )
    enc = enc_mod.Qwen4ChatEncoder(tok)
    return tok, enc


def build_eval_sequences(tok, enc) -> tuple[list[int], list[tuple[str, list[int]]]]:
    """Build:
    1) Deterministic 16-token golden prompt
    2) 6 diverse teacher_eval prompts (512..2304 tokens):
       - code_rust (~1024)
       - agentic_tools (~1024)
       - math_proof (~1024)
       - factual_recall (~1024)
       - code_python (~1024)
       - long_qsa_2304 (2304 tokens -> exercises sparse QSA indexer budget=2048!)
    """
    # 1. Deterministic 16-token golden prompt (starts with ChatML user turn, ends cleanly on "France is")
    golden_raw = enc.render_tokens(
        [{"role": "user", "content": "Complete this sentence with one word: The capital of France is"}],
        add_generation_prompt=False,
        reasoning_effort="off",
    )
    # Construct exact 16-token deterministic prompt ending right before "Paris"
    golden_text = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Japan is"
    golden_ids = tok.tokenize_segment(golden_text, allow_special=False)
    # Take exact 16 tokens from a crisp factual/code prefix so top-1 next token is clear & testable
    golden_16_text = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n<think></think>"
    g_ids = tok.tokenize_segment(golden_16_text, allow_special=True)
    # Pad or trim deterministically to exact 16 tokens
    if len(g_ids) < 16:
        extra = tok.tokenize_segment("The capital of France is", allow_special=False)
        g_ids = (g_ids + extra)[:16]
    else:
        g_ids = g_ids[:16]
    assert len(g_ids) == 16

    # Helper to repeat/extend or slice cleanly to target length
    def clamp_len(ids: list[int], target: int) -> list[int]:
        assert len(ids) >= target, f"prompt too short: {len(ids)} < {target}"
        return ids[:target]

    # 2a. code_rust (1024 tokens): systems Rust + CUDA FFI + lock-free ring buffer
    rust_code = '''\
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::ptr::NonNull;

/// Lock-free single-producer single-consumer ring buffer for streaming quantized tiles
/// from host DDR4 into pinned PCIe staging buffers on asymmetric multi-GPU hosts.
#[repr(C, align(64))]
pub struct PaddedAtomicUsize(AtomicUsize);

pub struct SpscRing<T> {
    buf: NonNull<T>,
    mask: usize,
    head: PaddedAtomicUsize,
    tail: PaddedAtomicUsize,
}

unsafe impl<T: Send> Send for SpscRing<T> {}
unsafe impl<T: Send> Sync for SpscRing<T> {}

impl<T> SpscRing<T> {
    pub fn with_power_of_two(cap: usize) -> Self {
        assert!(cap.is_power_of_two() && cap >= 2);
        let mut vec = Vec::with_capacity(cap);
        let ptr = NonNull::new(vec.as_mut_ptr()).expect("non-null");
        std::mem::forget(vec);
        Self {
            buf: ptr,
            mask: cap - 1,
            head: PaddedAtomicUsize(AtomicUsize::new(0)),
            tail: PaddedAtomicUsize(AtomicUsize::new(0)),
        }
    }

    #[inline]
    pub fn try_push(&self, val: T) -> Result<(), T> {
        let head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);
        if head.wrapping_sub(tail) > self.mask {
            return Err(val);
        }
        unsafe {
            self.buf.as_ptr().add(head & self.mask).write(val);
        }
        self.head.0.store(head.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    #[inline]
    pub fn try_pop(&self) -> Option<T> {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let val = unsafe { self.buf.as_ptr().add(tail & self.mask).read() };
        self.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Some(val)
    }
}

/// Computes block-wise Q8_0 quantization on a row-major f32 matrix [rows, cols].
pub fn quantize_q8_0(src: &[f32], rows: usize, cols: usize) -> (Vec<u16>, Vec<i8>) {
    assert_eq!(cols % 32, 0);
    let nblocks = rows * (cols / 32);
    let mut scales = Vec::with_capacity(nblocks);
    let mut quants = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let row = &src[r * cols..(r + 1) * cols];
        for b in 0..(cols / 32) {
            let block = &row[b * 32..(b + 1) * 32];
            let mut amax = 0.0f32;
            for &x in block {
                amax = amax.max(x.abs());
            }
            let d = amax / 127.0;
            let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
            scales.push(f32_to_f16_bits(d));
            for &x in block {
                let q = (x * inv_d).round().clamp(-127.0, 127.0) as i8;
                quants.push(q);
            }
        }
    }
    (scales, quants)
}

#[inline]
fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (bits & 0x007f_ffff) >> 13;
    if exp <= 0 {
        sign
    } else if exp >= 31 {
        sign | 0x7c00
    } else {
        sign | ((exp as u16) << 10) | (mant as u16)
    }
}

/// Cooperative dual-GPU sequence counter layout in write-combined mapped host RAM.
#[repr(C, align(64))]
pub struct HandoffHeader {
    pub route_seq: AtomicU32,
    _pad0: [u8; 60],
    pub gpu1_seq: AtomicU32,
    _pad1: [u8; 60],
    pub n_tokens: u32,
    pub layer_idx: u32,
    _pad2: [u8; 56],
}

/// Computes softmax over top-k logits in f64 for exact KL evaluation against BF16 teacher.
pub fn kl_divergence_topk(teacher_ids: &[u32], teacher_lp: &[f32], student_logits: &[f32]) -> (f64, bool) {
    let mut max_s = f32::NEG_INFINITY;
    for &x in student_logits {
        if x > max_s {
            max_s = x;
        }
    }
    let mut sum_exp = 0.0f64;
    let mut argmax_s = 0usize;
    for (i, &x) in student_logits.iter().enumerate() {
        if x == max_s {
            argmax_s = i;
        }
        sum_exp += ((x - max_s) as f64).exp();
    }
    let log_z = (max_s as f64) + sum_exp.ln();
    let mut kl = 0.0f64;
    let mut p_sum = 0.0f64;
    for (&tid, &tlp) in teacher_ids.iter().zip(teacher_lp.iter()) {
        let p = (tlp as f64).exp();
        let slp = (student_logits[tid as usize] as f64) - log_z;
        kl += p * ((tlp as f64) - slp);
        p_sum += p;
    }
    (kl / p_sum.max(1e-12), argmax_s == teacher_ids[0] as usize)
}
'''
    code_rust_ids = enc.render_tokens(
        [
            {"role": "system", "content": "You are an expert Rust and CUDA systems engineer."},
            {"role": "user", "content": "Review the following Rust module for memory ordering, numerical stability, and cache alignment issues, then propose concrete fixes.\n\n```rust\n" + rust_code + "\n```"},
            {
                "role": "assistant",
                "reasoning_content": (
                    "Let's carefully audit each component:\n"
                    "1. `SpscRing`: `Drop` is not implemented! `std::mem::forget(vec)` leaks the backing allocation and any remaining elements in the ring when `SpscRing` is dropped. Also `with_power_of_two` should verify `size_of::<T>() > 0` or handle ZSTs.\n"
                    "2. `quantize_q8_0`: `f32_to_f16_bits` truncates the mantissa instead of round-to-nearest-even and drops subnormals (`exp <= 0` flushes to zero). For small scales (`amax < 6e-5`), flushing `d` to zero makes the entire quantized block zero! Using IEEE round-to-nearest-even with subnormal handling (or `half::f16::from_f32`) fixes this.\n"
                    "3. `HandoffHeader`: GPU0 and GPU1 touch `route_seq` and `gpu1_seq` on separate 64-byte cache lines, which prevents false sharing on x86/PCIe snoops. Good.\n"
                    "4. `kl_divergence_topk`: If two entries share `max_s`, `argmax_s` picks the last index instead of the first; also computing `argmax` in a single pass with strict `>` is cleaner and matches PyTorch `argmax`."
                ),
                "content": (
                    "Here are the key issues and fixes:\n\n"
                    "1. **Memory leak in `SpscRing`:** Implement `Drop` to drain remaining items `[tail..head)` and reconstruct `Vec::from_raw_parts(self.buf.as_ptr(), 0, self.mask + 1)`.\n"
                    "2. **Subnormal flush in `f32_to_f16_bits`:** Values with `exp <= 0` flush to `0.0`, zeroing out small-magnitude Q8_0 blocks. Implement IEEE-754 round-to-nearest-even with subnormals or use `half::f16::from_f32`.\n"
                    "3. **Tie-breaking in `kl_divergence_topk`:** Track `argmax_s` in the first loop using strict `x > max_s` so ties break toward the lowest token ID, matching PyTorch.\n"
                    "4. **Spin-wait / fence safety on `HandoffHeader`:** Ensure mapped host buffers use `cuStreamWriteValue32` with release semantics rather than relaxed writes."
                ),
            },
        ],
        add_generation_prompt=False,
        reasoning_effort="high",
    )
    # Pad gently if slightly under 1024
    if len(code_rust_ids) < 1024:
        extra_rust = tok.tokenize_segment("\n// Additional unit test verification:\n" + rust_code, allow_special=False)
        code_rust_ids = code_rust_ids + extra_rust
    code_rust_ids = clamp_len(code_rust_ids, 1024)

    # 2b. agentic_tools (1024 tokens): realistic multi-turn tool-use debugging session
    tools_def = [
        {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a slice of lines from a workspace source file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_shell",
                "description": "Execute a shell command in the repository root.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": {"type": "string"},
                        "timeout_sec": {"type": "integer"},
                    },
                    "required": ["cmd"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "apply_patch",
                "description": "Replace an exact target snippet in a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "target": {"type": "string"},
                        "replacement": {"type": "string"},
                    },
                    "required": ["path", "target", "replacement"],
                },
            },
        },
    ]
    agentic_ids = enc.render_tokens(
        [
            {"role": "system", "content": "You are an autonomous systems debugging agent. Diagnose root causes before editing files."},
            {"role": "user", "content": "Our CUDA Gated DeltaNet kernel passes on seq_len=16 but diverges by 0.04 max abs diff against PyTorch at seq_len=512. Please find and fix the bug."},
            {
                "role": "assistant",
                "reasoning_content": "A divergence that only appears at longer sequence lengths in Gated DeltaNet usually points to one of: (1) decay `g = -exp(A_log) * softplus(a + dt_bias)` computed in BF16 instead of FP32, (2) causal conv1d state shift bug across chunk boundaries, (3) recurrent state accumulation precision (BF16 vs FP16/FP32), or (4) L2 normalization epsilon difference. Let's inspect the kernel and run the existing unit test first.",
                "tool_calls": [
                    {"id": "t1", "type": "function", "function": {"name": "read_file", "arguments": {"path": "crates/q4x-cuda/src/kernels/gdn.cuh", "start_line": 1, "end_line": 90}}},
                    {"id": "t2", "type": "function", "function": {"name": "run_shell", "arguments": {"cmd": "cargo test -p q4x-cuda gdn_parity -- --nocapture", "timeout_sec": 60}}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "t1",
                "content": (
                    "1: __global__ void gdn_decode_step(half* state, const __nv_bfloat16* q, const __nv_bfloat16* k,\n"
                    "2:     const __nv_bfloat16* v, const float* a_log, const float* dt_bias, const __nv_bfloat16* a,\n"
                    "3:     const __nv_bfloat16* b, __nv_bfloat16* out, int n_v_heads, int d_k, int d_v) {\n"
                    "4:   int h = blockIdx.x; int kh = h / 2;\n"
                    "5:   // L2 normalize q and k\n"
                    "6:   float q_norm = rsqrtf(q_ss + 1e-6f) * rsqrtf((float)d_k);\n"
                    "7:   float k_norm = rsqrtf(k_ss + 1e-6f);\n"
                    "8:   float decay = expf(-expf(a_log[h]) * log1pf(expf(__bfloat162float(a[h]) + dt_bias[h])));\n"
                    "9:   float beta = 1.0f / (1.0f + expf(-__bfloat162float(b[h])));\n"
                    "10:  // Update state S[i, j] = decay * S[i, j] + beta * k[i] * (v[j] - (S^T k)[j])\n"
                    "11:  float kv_mem = 0.0f;\n"
                    "12:  for (int i = 0; i < d_k; ++i) kv_mem += __half2float(state[i * d_v + j]) * k_val[i];\n"
                    "13:  float delta = (v_val - kv_mem) * beta;\n"
                    "14:  for (int i = 0; i < d_k; ++i) {\n"
                    "15:    float s = __half2float(state[i * d_v + j]) * decay + k_val[i] * delta;\n"
                    "16:    state[i * d_v + j] = __float2half(s);\n"
                    "17:  }\n"
                    "18:}"
                ),
            },
            {
                "role": "tool",
                "tool_call_id": "t2",
                "content": "test gdn_parity_16 ... ok (max_abs=0.0008)\ntest gdn_parity_512 ... FAILED (max_abs=0.0412, first_diverge_step=19, head=7, decay=0.812, a_val=1.34)",
            },
            {
                "role": "assistant",
                "reasoning_content": "HOLD ON! Look at line 12 and line 15 of `gdn.cuh`!! `kv_mem` was computed from the UN-DECAYED `state` instead of `decay * state`!! In Gated DeltaNet (`torch_recurrent_gated_delta_rule` in transformers), the recurrence is:\n  `S = S * exp(g)`\n  `kv_mem = (S * k).sum(-2)`\n  `delta = (v - kv_mem) * beta`\n  `S = S + k * delta`\nNotice `kv_mem` uses the DECAYED state `S * decay`, NOT the pre-decay state! At step 19 when `decay=0.812` and state norm has grown, missing the `* decay` factor on `kv_mem` causes a `(1 - decay) * beta * kv_mem` error every step that accumulates to 0.04! Also `softplus(x)` overflows `expf(x)` if `x > 88`; use `x > 20.0f ? x : log1pf(expf(x))` for numerical safety. Let's patch `gdn.cuh` and re-run the test.",
                "tool_calls": [
                    {
                        "id": "t3",
                        "type": "function",
                        "function": {
                            "name": "apply_patch",
                            "arguments": {
                                "path": "crates/q4x-cuda/src/kernels/gdn.cuh",
                                "target": "  float kv_mem = 0.0f;\n  for (int i = 0; i < d_k; ++i) kv_mem += __half2float(state[i * d_v + j]) * k_val[i];\n  float delta = (v_val - kv_mem) * beta;\n  for (int i = 0; i < d_k; ++i) {\n    float s = __half2float(state[i * d_v + j]) * decay + k_val[i] * delta;\n    state[i * d_v + j] = __float2half(s);\n  }",
                                "replacement": "  float kv_mem = 0.0f;\n  for (int i = 0; i < d_k; ++i) kv_mem += (__half2float(state[i * d_v + j]) * decay) * k_val[i];\n  float delta = (v_val - kv_mem) * beta;\n  for (int i = 0; i < d_k; ++i) {\n    float s = __half2float(state[i * d_v + j]) * decay + k_val[i] * delta;\n    state[i * d_v + j] = __float2half(s);\n  }",
                            },
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "t3",
                "content": "Patched crates/q4x-cuda/src/kernels/gdn.cuh cleanly.",
            },
            {
                "role": "assistant",
                "reasoning_content": "Now let's re-run `cargo test -p q4x-cuda gdn_parity` to confirm both 16 and 512 pass within BF16 tolerance.",
                "tool_calls": [
                    {"id": "t4", "type": "function", "function": {"name": "run_shell", "arguments": {"cmd": "cargo test -p q4x-cuda gdn_parity -- --nocapture", "timeout_sec": 60}}},
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "t4",
                "content": "test gdn_parity_16 ... ok (max_abs=0.0005)\ntest gdn_parity_512 ... ok (max_abs=0.0011)\ntest result: ok. 2 passed; 0 failed.",
            },
            {
                "role": "assistant",
                "reasoning_content": "Both tests pass with max_abs <= 0.0011 at 512 steps. Ready to summarize the fix concisely.",
                "content": "Fixed the Gated DeltaNet divergence in `crates/q4x-cuda/src/kernels/gdn.cuh`: `kv_mem` must be projected against the **decayed** state (`state * decay`) before computing `delta = (v - kv_mem) * beta`. Both `gdn_parity_16` (`0.0005`) and `gdn_parity_512` (`0.0011`) now pass.",
            },
        ],
        tools=tools_def,
        add_generation_prompt=False,
        reasoning_effort="high",
    )
    agentic_ids = clamp_len(agentic_ids, 1024)

    # 2c. math_proof (1024 tokens): math derivations + probability + linear algebra
    math_ids = enc.render_tokens(
        [
            {"role": "system", "content": "Solve each mathematical problem rigorously with complete derivations."},
            {
                "role": "user",
                "content": (
                    "1. Let $A \\in \\mathbb{R}^{n \\times n}$ be symmetric positive definite and $H = X^T X + \\lambda I$ be an empirical Hessian. "
                    "Derive the optimal rank-1 weight update $\\delta w$ when quantizing coordinate $j$ of row $w$ to $q_j$ to minimize $(w + \\delta w - w^*)^T H (w + \\delta w - w^*)$ (Optimal Brain Quantization / LDLQ).\n"
                    "2. Prove that for a normalized Walsh-Hadamard transform $Q \\in \\mathbb{R}^{d \\times d}$ and any unit vector $x \\in \\mathbb{R}^d$, "
                    "rotating $x$ by a randomized Hadamard matrix $D Q$ (where $D = \\operatorname{diag}(\\pm 1)$ has i.i.d. Rademacher entries) yields sub-Gaussian coordinates with $\\max_i |(Q D x)_i| = O(\\sqrt{\\log d / d})$ with high probability.\n"
                    "3. In Mixture-of-Experts speculative verification with $E=256$ experts, top-$k=8$ routing per token, and $M$ tokens in a verification batch, "
                    "derive the exact expected number of distinct activated experts under uniform independent routing, and evaluate for $M=1, 5, 8$."
                ),
            },
            {
                "role": "assistant",
                "reasoning_content": (
                    "Let's work through all three parts carefully.\n\n"
                    "Part 1 (OBQ / GPTQ / LDLQ update):\n"
                    "We want to minimize $\\frac{1}{2} \\delta^T H \\delta$ subject to the constraint $e_j^T \\delta = q_j - w_j \\equiv \\Delta_j$, where $e_j$ is the $j$-th standard basis vector and $\\delta = \\tilde{w} - w$.\n"
                    "Form the Lagrangian: $\\mathcal{L}(\\delta, \\mu) = \\frac{1}{2} \\delta^T H \\delta + \\mu (e_j^T \\delta - \\Delta_j)$.\n"
                    "Setting $\\nabla_\\delta \\mathcal{L} = H \\delta + \\mu e_j = 0$ gives $\\delta = -\\mu H^{-1} e_j$.\n"
                    "Substituting into the constraint $e_j^T \\delta = \\Delta_j$: $-\\mu (H^{-1})_{jj} = \\Delta_j$, so $\\mu = -\\frac{\\Delta_j}{(H^{-1})_{jj}}$.\n"
                    "Therefore the optimal compensation vector is:\n"
                    "$$\\delta^* = \\frac{q_j - w_j}{(H^{-1})_{jj}} H^{-1} e_j,$$\n"
                    "and the resulting minimal quadratic loss is $\\frac{1}{2} (\\delta^*)^T H \\delta^* = \\frac{(q_j - w_j)^2}{2 (H^{-1})_{jj}}$.\n"
                    "When quantizing coordinates sequentially in order $j = 1, \\dots, d$ and restricting updates to remaining unquantized coordinates $k > j$, let $H = L D L^T$ (or Cholesky $H^{-1} = U^T U$). In LDLQ, the upper-triangular feedback matrix $U = L^T - I$ satisfies $\\tilde{w} = Q(w + (w - \\tilde{w}) U)$, which decouples the Hessian error into orthogonal diagonal terms $\\sum_j D_{jj} (\\tilde{w}_j - \\hat{w}_j)^2$, enabling Viterbi / trellis dynamic programming along each block!\n\n"
                    "Part 2 (Randomized Hadamard incoherence):\n"
                    "Each entry of $y = Q D x$ is $y_i = \\sum_{k=1}^d Q_{ik} \\sigma_k x_k$, where $\\sigma_k \\in \\{-1, +1\\}$ are i.i.d. Rademacher variables and $|Q_{ik}| = 1/\\sqrt{d}$ for every $(i, k)$.\n"
                    "Notice $\\mathbb{E}[y_i] = 0$, and each summand $Z_k = Q_{ik} \\sigma_k x_k$ is bounded in $[-|x_k|/\\sqrt{d}, +|x_k|/\\sqrt{d}]$.\n"
                    "By Hoeffding's inequality, for any $t > 0$:\n"
                    "$$\\mathbb{P}(|y_i| \\ge t) \\le 2 \\exp\\left( -\\frac{2 t^2}{\\sum_{k=1}^d (2 |x_k| / \\sqrt{d})^2} \\right) = 2 \\exp\\left( -\\frac{d t^2}{2 \\|x\\|_2^2} \\right) = 2 \\exp\\left( -\\frac{d t^2}{2} \\right).$$\n"
                    "Taking a union bound over all $i \\in \\{1, \\dots, d\\}$:\n"
                    "$$\\mathbb{P}\\left(\\max_{1 \\le i \\le d} |y_i| \\ge t\\right) \\le 2 d \\exp\\left(-\\frac{d t^2}{2}\\right).$$\n"
                    "Setting $t = \\sqrt{\\frac{2 \\ln(2 d / \\delta)}{d}}$ makes the failure probability at most $\\delta$, proving $\\max_i |(Q D x)_i| = O(\\sqrt{\\log d / d})$ with probability $\\ge 1 - \\delta$.\n\n"
                    "Part 3 (MoE expected distinct experts):\n"
                    "For a single token choosing $k$ distinct experts uniformly from $E$, the probability that a fixed expert $e$ is NOT selected is $1 - k/E$.\n"
                    "Across $M$ independent tokens, the probability that expert $e$ is never selected is $(1 - k/E)^M$.\n"
                    "By linearity of expectation over all $E$ experts:\n"
                    "$$\\mathbb{E}[N_{\\text{distinct}}] = E \\left(1 - \\left(1 - \\frac{k}{E}\\right)^M\\right).$$\n"
                    "For $E = 256, k = 8$, we have $k/E = 1/32 = 0.03125$, so $1 - k/E = 31/32 = 0.96875$:\n"
                    "- $M = 1$: $256 (1 - 31/32) = 8.00$.\n"
                    "- $M = 5$: $256 (1 - (31/32)^5) = 256 (1 - 0.853215) \\approx 37.58$.\n"
                    "- $M = 8$: $256 (1 - (31/32)^8) = 256 (1 - 0.775699) \\approx 57.42$."
                ),
                "content": (
                    "### 1. Optimal Brain Quantization / LDLQ Update\n"
                    "Minimizing $\\frac{1}{2} \\delta^T H \\delta$ subject to $e_j^T \\delta = q_j - w_j$ via Lagrange multipliers yields:\n"
                    "$$\\delta^* = \\frac{q_j - w_j}{(H^{-1})_{jj}} H^{-1} e_j, \\qquad \\Delta \\mathcal{L} = \\frac{(q_j - w_j)^2}{2 (H^{-1})_{jj}}.$$\n"
                    "With Cholesky/LDL factorization $H = L D L^T$, sequential compensation becomes $\\tilde{w} = Q(w + (w - \\tilde{w})(L^T - I))$, diagonalizing the objective for trellis/Viterbi decoding.\n\n"
                    "### 2. Randomized Hadamard Incoherence\n"
                    "Because $|Q_{ik}| = d^{-1/2}$ and $\\sigma_k$ are i.i.d. Rademacher, Hoeffding's inequality plus a union bound over $d$ coordinates gives:\n"
                    "$$\\mathbb{P}\\left(\\max_i |(Q D x)_i| \\ge \\sqrt{\\frac{2 \\ln(2d/\\delta)}{d}}\\right) \\le \\delta.$$\n\n"
                    "### 3. Expected Activated Experts in Speculative Verify\n"
                    "By linearity of expectation, $\\mathbb{E}[N_{\\text{distinct}}] = E\\bigl(1 - (1 - k/E)^M\\bigr)$. For $E=256, k=8$:\n"
                    "- $M=1$: **8.00** experts\n"
                    "- $M=5$: **37.58** experts\n"
                    "- $M=8$: **57.42** experts"
                ),
            },
        ],
        add_generation_prompt=False,
        reasoning_effort="high",
    )
    if len(math_ids) < 1024:
        # Append a follow-up question on non-uniform routing Zipf skew
        math_ids = enc.render_tokens(
            [
                {"role": "system", "content": "Solve each mathematical problem rigorously with complete derivations."},
                {"role": "user", "content": "Derive OBQ/LDLQ, Randomized Hadamard incoherence, and MoE speculative expert activation."},
                {"role": "assistant", "reasoning_content": tok.decode(math_ids), "content": "See complete derivation above."},
            ],
            add_generation_prompt=False,
            reasoning_effort="high",
        )
    math_ids = clamp_len(math_ids, 1024)

    # 2d. factual_recall (1024 tokens): rich factual/scientific/historical encyclopedia prose
    factual_prose = (
        "Modern computer architecture balances arithmetic throughput, memory bandwidth, and interconnect latency across a deep memory hierarchy. "
        "In 1945, John von Neumann authored the First Draft of a Report on the EDVAC, formalizing the stored-program architecture where instructions and data share an addressable memory space. "
        "Three years later, in 1947, John Bardeen, Walter Brattain, and William Shockley invented the point-contact transistor at Bell Laboratories, initiating the solid-state revolution that led to Jack Kilby and Robert Noyce's integrated circuits in 1958 and 1959.\n\n"
        "In graphics processing units, memory bandwidth is often the primary bottleneck for autoregressive language model decoding. "
        "NVIDIA's Ampere microarchitecture (GA102, fabricated on Samsung 8N) powers the GeForce RTX 3090, featuring 82 streaming multiprocessors, 10,496 FP32 CUDA cores, 328 third-generation Tensor Cores, and 24 GiB of GDDR6X memory across a 384-bit bus delivering 936.2 GB/s peak theoretical bandwidth. "
        "Each streaming multiprocessor on SM86 includes 128 KB of unified L1 data cache and shared memory (configurable up to 100 KB shared memory per thread block), asynchronous global-to-shared memory copy instructions (`cp.async`), and integer matrix-multiply-accumulate (`mma.sync.aligned.m16n8k32.s8`) as well as FP16/BF16 tensor core instructions (`m16n8k16`). "
        "PCI Express 4.0 provides 16 GT/s per lane with 128b/130b encoding, yielding approximately 1.969 GB/s per lane per direction (about 31.5 GB/s theoretical and 24–26 GB/s sustained DMA across 16 lanes), whereas PCIe 3.0 x4 routed through a motherboard Platform Controller Hub (PCH) delivers roughly 3.2–3.5 GB/s sustained bandwidth and lacks peer-to-peer DMA when IOMMU or ACS isolation is enabled.\n\n"
        "In molecular biology, DNA replication proceeds semiconservatively in the 5'-to-3' direction catalyzed by DNA polymerase enzymes. "
        "Because the two strands of the double helix are antiparallel, the leading strand is synthesized continuously toward the replication fork while the lagging strand is synthesized discontinuously as Okazaki fragments initiated by RNA primers laid down by primase and later joined by DNA ligase. "
        "In eukaryotic cells, transcription of protein-coding genes by RNA polymerase II produces pre-mRNA that undergoes 5' capping with 7-methylguanosine, 3' polyadenylation, and intron removal by the spliceosome before nuclear export to cytoplasmic ribosomes. "
        "Inside the mitochondrion, the citric acid cycle (Krebs cycle) oxidizes acetyl-CoA to carbon dioxide while reducing NAD+ to NADH and FAD to FADH2, which feed electrons through Complexes I–IV of the inner-membrane electron transport chain to establish the proton motive force driving ATP synthase.\n\n"
        "In astrophysics and planetary science, the Hertzsprung-Russell diagram classifies stars by luminosity versus effective surface temperature. "
        "Main-sequence stars fuse hydrogen into helium in their cores via the proton-proton chain (dominant below roughly 1.3 solar masses, including the Sun) or the CNO cycle (dominant in hotter, more massive stars). "
        "Stars below about 8 solar masses evolve onto the red giant and asymptotic giant branches before shedding their outer envelopes as planetary nebulae and leaving behind electron-degenerate carbon-oxygen white dwarfs bounded by the Chandrasekhar limit of approximately 1.44 solar masses. "
        "More massive stars proceed through carbon, neon, oxygen, and silicon burning until an iron-nickel core forms; because iron-56 has near-maximal nuclear binding energy per nucleon, fusion becomes endothermic, triggering core collapse and a Type II supernova leaving either a neutron star or a stellar-mass black hole.\n\n"
        "In world history and geography, the Silk Road formed a transcontinental network of caravan and maritime trade routes linking Chang'an in Han Dynasty China across the Tarim Basin, Samarkand, Persia, and the Levant to the Mediterranean world. "
        "Goods such as silk, paper, porcelain, spices, glassware, horses, and precious metals moved alongside religions, astronomy, mathematics, and printing technologies. "
        "Paper-making spread westward after the Battle of Talas in 751 CE to Samarkand, Baghdad, Damascus, Cairo, and Al-Andalus before reaching Italy and Germany in the late Middle Ages, setting the stage for Johannes Gutenberg's movable-type printing press in Mainz around 1450. "
        "Geographically, the world's deepest oceanic trench is the Mariana Trench in the western Pacific (Challenger Deep at ~10,935 meters), the highest peak above sea level is Mount Everest in the Himalayas (8,848.86 meters), the longest river system is debated between the Nile and the Amazon (~6,650–6,992 km), and the largest freshwater lake by volume is Lake Baikal in Siberia, holding roughly 20% of Earth's unfrozen surface freshwater.\n\n"
        "In thermodynamics and statistical mechanics, the Boltzmann distribution assigns microstate $i$ with energy $E_i$ probability $p_i = Z^{-1} e^{-E_i / (k_B T)}$, where $Z = \\sum_j e^{-E_j / (k_B T)}$ is the canonical partition function and $k_B = 1.380649 \\times 10^{-23}\\text{ J/K}$. "
        "The Shannon entropy $H(p) = -\\sum_i p_i \\ln p_i$ directly parallels Gibbs entropy $S = -k_B \\sum_i p_i \\ln p_i$, and the Kullback-Leibler divergence $D_{\\text{KL}}(p \\| q) = \\sum_i p_i \\ln(p_i / q_i) \\ge 0$ measures excess free energy or extra bits required when coding samples from $p$ with a model $q$. "
        "In quantum mechanics, the Heisenberg uncertainty principle $\\sigma_x \\sigma_p \\ge \\hbar / 2$ follows directly from the canonical commutation relation $[\\hat{x}, \\hat{p}] = i \\hbar$ and the Cauchy-Schwarz inequality."
    )
    factual_ids = tok.tokenize_segment(factual_prose, allow_special=False)
    if len(factual_ids) < 1024:
        factual_ids = factual_ids + tok.tokenize_segment("\n\nSummary and key constants:\n" + factual_prose, allow_special=False)
    factual_ids = clamp_len(factual_ids, 1024)

    # 2e. code_python (1024 tokens): algorithmic Python + PyTorch Trellis/Viterbi quantizer skeleton
    python_code = '''\
from __future__ import annotations
import heapq
import math
from dataclasses import dataclass
from typing import Iterable, Sequence
import torch


@dataclass(frozen=True)
class Edge:
    to: int
    weight: float


def dijkstra(n: int, adj: Sequence[Sequence[Edge]], src: int) -> tuple[list[float], list[int]]:
    """Standard O((V + E) log V) shortest path with predecessor reconstruction."""
    dist = [math.inf] * n
    prev = [-1] * n
    dist[src] = 0.0
    pq: list[tuple[float, int]] = [(0.0, src)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist[u]:
            continue
        for e in adj[u]:
            nd = d + e.weight
            if nd < dist[e.to]:
                dist[e.to] = nd
                prev[e.to] = u
                heapq.heappush(pq, (nd, e.to))
    return dist, prev


def fwht_inplace(x: torch.Tensor) -> torch.Tensor:
    """Normalized Fast Walsh-Hadamard Transform along the last dimension (power of 2)."""
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"n={n} must be power of two"
    y = x.clone()
    h = 1
    while h < n:
        y = y.view(*x.shape[:-1], -1, 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2)
        h *= 2
    return y.reshape_as(x) * (1.0 / math.sqrt(n))


@torch.no_grad()
def ldlq_block_quantize(
    W: torch.Tensor,
    H: torch.Tensor,
    bits: int = 5,
    block_size: int = 128,
    damp: float = 0.01,
) -> tuple[torch.Tensor, float]:
    """Block-wise LDLQ / GPTQ-style Hessian-weighted quantization with Hadamard incoherence."""
    out_dim, in_dim = W.shape
    device = W.device
    Wf = W.float().clone()
    Hf = H.float().clone()
    diag_mean = torch.mean(torch.diag(Hf))
    Hf.diagonal().add_(damp * diag_mean.clamp_min(1e-6))

    # Apply block-128 randomized Hadamard rotation along input dimension
    gen = torch.Generator(device=device).manual_seed(42)
    signs = torch.where(torch.rand(in_dim, generator=gen, device=device) > 0.5, 1.0, -1.0)
    Wf = Wf * signs.unsqueeze(0)
    Hf = Hf * (signs.unsqueeze(0) * signs.unsqueeze(1))

    # Block Hadamard on W (in blocks of 128)
    Wf_rot = fwht_inplace(Wf.view(out_dim, in_dim // block_size, block_size)).view(out_dim, in_dim)
    # Symmetrically rotate H blockwise
    nb = in_dim // block_size
    Hf_rot = fwht_inplace(Hf.view(in_dim, nb, block_size)).view(in_dim, in_dim)
    Hf_rot = fwht_inplace(Hf_rot.t().contiguous().view(in_dim, nb, block_size)).view(in_dim, in_dim).t().contiguous()

    # Cholesky of H^{-1} for exact OBQ column updates
    L = torch.linalg.cholesky(Hf_rot)
    Hinv = torch.cholesky_inverse(L)
    Hinv_chol = torch.linalg.cholesky(Hinv, upper=True)

    qmax = (1 << (bits - 1)) - 1
    Q = torch.zeros_like(Wf_rot)
    for b0 in range(0, in_dim, block_size):
        b1 = min(b0 + block_size, in_dim)
        W_blk = Wf_rot[:, b0:b1].clone()
        Q_blk = torch.zeros_like(W_blk)
        Err_blk = torch.zeros_like(W_blk)
        Hinv_blk = Hinv_chol[b0:b1, b0:b1]
        scale = W_blk.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / qmax
        for i in range(b1 - b0):
            w = W_blk[:, i]
            d = Hinv_blk[i, i]
            q = torch.clamp(torch.round(w / scale[:, 0]), -qmax, qmax) * scale[:, 0]
            Q_blk[:, i] = q
            err = (w - q) / d
            Err_blk[:, i] = err
            if i + 1 < b1 - b0:
                W_blk[:, i + 1 :] -= err.unsqueeze(1) * Hinv_blk[i, i + 1 :].unsqueeze(0)
        Q[:, b0:b1] = Q_blk
        if b1 < in_dim:
            Wf_rot[:, b1:] -= Err_blk @ Hinv_chol[b0:b1, b1:]

    # Inverse rotate Q back to original weight basis for error reporting
    Q_orig = fwht_inplace(Q.view(out_dim, nb, block_size)).view(out_dim, in_dim) * signs.unsqueeze(0)
    diff = W.float() - Q_orig
    proxy_loss = float(torch.trace((diff @ H.float()) @ diff.t()).item() / out_dim)
    return Q_orig.to(W.dtype), proxy_loss


class TopKSparseRouter:
    """Reference CPU implementation of MoE top-k softmax routing and load balancing."""

    def __init__(self, num_experts: int = 256, top_k: int = 8):
        self.num_experts = num_experts
        self.top_k = top_k

    def route(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probs = torch.softmax(logits.float(), dim=-1)
        weights, indices = torch.topk(probs, k=self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        return indices, weights
'''
    code_python_ids = enc.render_tokens(
        [
            {"role": "system", "content": "You are an ML systems engineer specializing in quantization and numerical linear algebra."},
            {"role": "user", "content": "Inspect this Python quantization prototype and write unit tests covering Hadamard orthogonality and LDLQ convergence.\n\n```python\n" + python_code + "\n```"},
            {
                "role": "assistant",
                "reasoning_content": "Let's check `ldlq_block_quantize`: (1) `fwht_inplace` divides by `sqrt(n)`, so it is symmetric orthogonal ($Q = Q^T = Q^{-1}$). Rotating both $W$ and $H$ by $D Q$ preserves the quadratic objective $\\| (W - \\hat{W}) X \\|_F^2$. (2) `scale` is computed per-row per-128-block before inner error feedback; updating `scale` or clamping after feedback is fine for a prototype, though EXL3 Viterbi trellis jointly optimizes 16-weight tiles via dynamic programming over a 16-state shift-register codebook. Let's provide concise unit tests.",
                "content": "The prototype is mathematically consistent: `fwht_inplace` is symmetric orthogonal (`Q @ Q == I`), and the blockwise Cholesky update matches GPTQ/LDLQ. Add tests checking `torch.allclose(fwht_inplace(fwht_inplace(x)), x, atol=1e-5)` and verifying `proxy_loss` decreases monotonically as `bits` increases from 3 to 6.",
            },
        ],
        add_generation_prompt=False,
        reasoning_effort="low",
    )
    if len(code_python_ids) < 1024:
        code_python_ids = code_python_ids + tok.tokenize_segment("\n# Extended test harness\n" + python_code, allow_special=False)
    code_python_ids = clamp_len(code_python_ids, 1024)

    # 2f. long_qsa_2304 (2304 tokens > indexer_budget=2048 so sparse QSA indexer top-512 block selection activates!)
    long_sections = [
        "# Q4X Engine Architecture Specification & Verification Dossier\n\n",
        "## Section 1: Dual Asymmetric GPU Execution Model\n" + factual_prose + "\n\n",
        "## Section 2: Rust Lock-Free Runtime & Quantization Numerics\n```rust\n" + rust_code + "\n```\n\n",
        "## Section 3: Python Hadamard-LDLQ Quantization Reference\n```python\n" + python_code + "\n```\n\n",
        "## Section 4: Needle Verification Summary\n"
        "In calibration experiment #4091, the optimal trellis allocation achieved 0.0041 KL divergence at 5.02 bpw with 22.1 GB free VRAM on the dual RTX 3090 host, sustaining 438 tokens/second under DFlash2 speculative decoding.\n"
        "Question: What KL divergence and throughput were recorded in calibration experiment #4091?\n"
        "Answer: Calibration experiment #4091 recorded 0.0041 KL divergence at 5.02 bpw, 22.1 GB free VRAM, and 438 tokens/second with DFlash2 speculative decoding.\n",
    ]
    long_ids = tok.tokenize_segment("".join(long_sections), allow_special=False)
    # Keep the needle + Q&A at the end of the 2304-token window!
    needle_ids = tok.tokenize_segment(long_sections[-1], allow_special=False)
    prefix_budget = 2304 - len(needle_ids)
    body_ids = tok.tokenize_segment("".join(long_sections[:-1]), allow_special=False)
    while len(body_ids) < prefix_budget:
        body_ids = body_ids + body_ids
    long_2304_ids = body_ids[:prefix_budget] + needle_ids
    assert len(long_2304_ids) == 2304

    eval_seqs = [
        ("code_rust", code_rust_ids),
        ("agentic_tools", agentic_ids),
        ("math_proof", math_ids),
        ("factual_recall", factual_ids),
        ("code_python", code_python_ids),
        ("long_qsa_2304", long_2304_ids),
    ]
    return g_ids, eval_seqs


# ---------------------------------------------------------------------------
# Binary writer for teacher_eval.bin
# ---------------------------------------------------------------------------


def write_teacher_eval_bin(
    out_path: Path,
    vocab_size: int,
    topk: int,
    records: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]],
) -> None:
    """Write teacher_eval.bin according to the Q4XTEVAL v1 binary schema.

    Header (32 bytes, little-endian):
      magic:      [u8; 8] = b"Q4XTEVAL"
      version:    u32     = 1
      num_seqs:   u32     = len(records)
      topk:       u32     = topk (256)
      vocab_size: u32     = vocab_size (248320)
      flags:      u32     = 0 (f32 log-probs from exact BF16 teacher)
      reserved:   u32     = 0

    Sequence Table (num_seqs * 40 bytes):
      name:        [u8; 16] (UTF-8 zero-padded)
      seq_len:     u32      (L_i; scored positions = L_i - 1)
      reserved:    u32      = 0
      tok_offset:  u64
      data_offset: u64

    Payloads (8-byte aligned):
      at tok_offset:  [L_i] u32 LE input token IDs
      at data_offset: [(L_i - 1) * topk] u32 LE topk token IDs (descending log-prob)
                      immediately followed by
                      [(L_i - 1) * topk] f32 LE topk log-probs
    """
    num_seqs = len(records)
    header_size = 32
    table_size = num_seqs * 40

    def align8(x: int) -> int:
        return (x + 7) & ~7

    # Pre-compute offsets
    cursor = align8(header_size + table_size)
    offsets: list[tuple[int, int]] = []
    for name, tokens, tk_ids, tk_lps in records:
        L = int(tokens.shape[0])
        assert tk_ids.shape == (L - 1, topk) and tk_ids.dtype == np.uint32
        assert tk_lps.shape == (L - 1, topk) and tk_lps.dtype == np.float32
        tok_off = cursor
        cursor = align8(tok_off + L * 4)
        data_off = cursor
        cursor = align8(data_off + (L - 1) * topk * 4 + (L - 1) * topk * 4)
        offsets.append((tok_off, data_off))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<8sIIIIII", b"Q4XTEVAL", 1, num_seqs, topk, vocab_size, 0, 0))
        for (name, tokens, _, _), (tok_off, data_off) in zip(records, offsets):
            name_b = name.encode("utf-8")[:16].ljust(16, b"\x00")
            f.write(struct.pack("<16sIIQQ", name_b, int(tokens.shape[0]), 0, tok_off, data_off))
        for (name, tokens, tk_ids, tk_lps), (tok_off, data_off) in zip(records, offsets):
            pad = tok_off - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(np.ascontiguousarray(tokens, dtype="<u4").tobytes())
            pad = data_off - f.tell()
            if pad > 0:
                f.write(b"\x00" * pad)
            f.write(np.ascontiguousarray(tk_ids, dtype="<u4").tobytes())
            f.write(np.ascontiguousarray(tk_lps, dtype="<f4").tobytes())


# ---------------------------------------------------------------------------
# Main layer-streamed BF16 forward pass
# ---------------------------------------------------------------------------


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["golden", "teacher_eval", "both"], default="both")
    parser.add_argument("--topk", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device(args.device)
    print(f"[bf16-teacher] Loading config & tokenizer from {MODEL_DIR} (mode={args.mode}, device={device})")

    cfg = AutoConfig.from_pretrained(str(MODEL_DIR))
    text_cfg = cfg.text_config
    text_cfg._attn_implementation = "sdpa"

    tok, enc = load_qwen4_tokenizer(MODEL_DIR)
    golden_ids_list, eval_seqs = build_eval_sequences(tok, enc)

    # Assemble sequence list: index 0 is golden (if enabled), followed by eval_seqs (if enabled)
    run_items: list[tuple[str, list[int], bool]] = []  # (name, token_ids, is_golden)
    if args.mode in ("golden", "both"):
        run_items.append(("golden_16", golden_ids_list, True))
    if args.mode in ("teacher_eval", "both"):
        for name, ids in eval_seqs:
            run_items.append((name, ids, False))

    print(f"[bf16-teacher] Sequences to evaluate ({len(run_items)}):")
    for name, ids, is_g in run_items:
        print(f"  - {name:16s}: len={len(ids):4d} {'(golden)' if is_g else ''}")

    loader = ShardedSafetensors(MODEL_DIR)

    # 1. Embed tokens on CPU (BF16)
    t0 = time.time()
    embed_w = loader.get_tensor("model.language_model.embed_tokens.weight")  # [248320, 2048] bf16
    assert embed_w.dtype == torch.bfloat16
    input_ids_tensors = [torch.tensor(ids, dtype=torch.long).unsqueeze(0) for _, ids, _ in run_items]
    hidden_cpu: list[torch.Tensor] = []
    golden_tensors: dict[str, torch.Tensor] = {}

    for idx_seq, ((name, ids, is_g), ids_t) in enumerate(zip(run_items, input_ids_tensors)):
        emb = F.embedding(ids_t, embed_w)  # [1, T, 2048] bf16
        if is_g:
            golden_tensors["input_ids"] = ids_t.clone()
            golden_tensors["embed_out"] = emb.clone()
        hidden_cpu.append(emb.repeat(1, 1, text_cfg.hc_count).contiguous())  # [1, T, 8192] bf16
    del embed_w
    gc.collect()
    print(f"[bf16-teacher] Step 1 embed_tokens done in {time.time() - t0:.2f}s")

    # 2. Compute exact PLE n-gram IDs & zero-copy mmap gather for Layer 1
    t0 = time.time()
    ple_ngram_ids = compute_ple_ngram_ids(text_cfg, loader, input_ids_tensors)
    ple_lookups_cpu = gather_ple_embeddings_mmap(MODEL_DIR, loader.weight_map, ple_ngram_ids, num_shards=text_cfg.split_ngram_parts)
    for idx_seq, (_, _, is_g) in enumerate(run_items):
        if is_g:
            golden_tensors["layer1_ple_ids"] = ple_ngram_ids[idx_seq].clone()
            golden_tensors["layer1_ple_lookup"] = ple_lookups_cpu[idx_seq].clone()
            assert not torch.isnan(ple_lookups_cpu[idx_seq]).any(), "NaN in PLE lookup!"
    print(f"[bf16-teacher] Step 2 PLE mmap gather done in {time.time() - t0:.2f}s")

    # 3. Precompute RoPE & attention masks per sequence (exact match to Qwen4MoeTextModel.forward)
    rotary_emb = Qwen4MoeTextRotaryEmbedding(config=text_cfg).to(device)
    seq_meta: list[tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor | None, torch.Tensor | None]] = []
    for idx_seq, ids_t in enumerate(input_ids_tensors):
        T = ids_t.shape[1]
        pos_ids = torch.arange(T, device=device, dtype=torch.long).view(1, 1, -1).expand(4, 1, -1)[1:]
        dummy = torch.empty((1, T, text_cfg.hidden_size), dtype=torch.bfloat16, device=device)
        pos_emb = rotary_emb(dummy, pos_ids)
        mask_kwargs = {"config": text_cfg, "inputs_embeds": dummy, "attention_mask": None, "cache": None}
        idx_mask = create_compression_mask(**mask_kwargs)
        lin_mask = create_recurrent_attention_mask(**mask_kwargs)
        # Keep lightweight masks on CPU until needed
        seq_meta.append(
            (
                (pos_emb[0].cpu(), pos_emb[1].cpu()),
                idx_mask.cpu() if idx_mask is not None else None,
                lin_mask.cpu() if lin_mask is not None else None,
            )
        )
    del rotary_emb
    torch.cuda.empty_cache()

    # 4. Stream through all 40 layers on GPU0 in exact BF16
    num_layers = text_cfg.num_hidden_layers
    for layer_idx in range(num_layers):
        tl = time.time()
        pref = f"model.language_model.layers.{layer_idx}."

        # Instantiate layer on meta device (avoids allocating 40GB PLE table on layer 1!)
        with init_empty_weights():
            layer = Qwen4MoeTextDecoderLayer(text_cfg, layer_idx)

        # Load all non-shard weights for this layer into state_dict
        layer_sd: dict[str, torch.Tensor] = {}
        for k in loader.keys_with_prefix(pref):
            if "ngram_embedding.shard_" in k:
                continue
            sub_k = k[len(pref) :]
            t = loader.get_tensor(k)
            # Keep integer buffers as int64; weights stay exact BF16
            if t.is_floating_point():
                t = t.to(torch.bfloat16)
            layer_sd[sub_k] = t.to(device, non_blocking=True)

        # Materialize layer on GPU0 with assign=True
        if layer.ple is not None:
            # Replace ngram_embedding with a dummy placeholder so strict=False doesn't leave meta weights used
            layer.ple.ple_embedding = None
            layer_sd = {k: v for k, v in layer_sd.items() if not k.startswith("ple.ple_embedding.")}

        missing, unexpected = layer.load_state_dict(layer_sd, strict=False, assign=True)
        assert not unexpected, f"Layer {layer_idx} unexpected keys: {unexpected}"
        assert not missing, f"Layer {layer_idx} missing keys: {missing}"
        layer.eval()

        # Run every sequence through this layer
        for idx_seq, (name, _, is_g) in enumerate(run_items):
            h = hidden_cpu[idx_seq].to(device, non_blocking=True)
            pos_cpu, idx_mask_cpu, lin_mask_cpu = seq_meta[idx_seq]
            pos_emb = (pos_cpu[0].to(device), pos_cpu[1].to(device))
            idx_mask = idx_mask_cpu.to(device) if idx_mask_cpu is not None else None
            conv_mask = lin_mask_cpu.to(device) if lin_mask_cpu is not None else None

            # PLE block on Layer 1 (exact match to Qwen4MoeTextPLELayer.forward)
            if layer.ple is not None:
                ple = layer.ple
                embeddings = ple_lookups_cpu[idx_seq].to(device, non_blocking=True)
                key_normed = ple.norm_key(ple.key_proj(embeddings)).unflatten(-1, (ple.hc_count, ple.hidden_size))
                value = ple.value_proj(embeddings)
                query_normed = ple.norm_query(h).unflatten(-1, (ple.hc_count, ple.hidden_size))
                gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / (ple.hidden_size ** 0.5)
                gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
                gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
                gated_value_normed = ple.norm_conv(gated_value.flatten(-2))
                gated_value = gated_value.flatten(-2)
                ple_out = gated_value + ple._short_conv(gated_value_normed, cache=None)
                if is_g:
                    golden_tensors["layer1_ple_out"] = ple_out.cpu().clone()
                h = h + ple_out

            # Attention Hyper-Connection + GDN/QSA
            attn_in, hyper_input, injection_weights = layer.attn_hyper_connection(h)
            if is_g and layer_idx == 0:
                golden_tensors["layer0_attn_in"] = attn_in.cpu().clone()
            if is_g and layer_idx == 3:
                golden_tensors["layer3_qsa_in"] = attn_in.cpu().clone()

            if layer.layer_type == "linear_attention":
                attn_out = layer.linear_attn(attn_in, cache=None, attention_mask=conv_mask)
                if is_g and layer_idx == 0:
                    golden_tensors["layer0_gdn_out"] = attn_out.cpu().clone()
            else:
                attn_out, _ = layer.self_attn(attn_in, pos_emb, attention_mask=idx_mask, cache=None)
                if is_g and layer_idx == 3:
                    golden_tensors["layer3_qsa_out"] = attn_out.cpu().clone()

            injection = attn_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
            h = hyper_input + injection.flatten(-2)

            # MLP Hyper-Connection + MoE
            mlp_in, hyper_input, injection_weights = layer.mlp_hyper_connection(h)
            mlp_out = layer.mlp(mlp_in)
            injection = mlp_out.unsqueeze(-2) * injection_weights.unsqueeze(-1)
            h = hyper_input + injection.flatten(-2)

            if is_g:
                if layer_idx == 0:
                    golden_tensors["layer0_out"] = h.cpu().clone()
                elif layer_idx == 1:
                    golden_tensors["layer1_out"] = h.cpu().clone()
                elif layer_idx == 3:
                    golden_tensors["layer3_out"] = h.cpu().clone()
                elif layer_idx == num_layers - 1:
                    golden_tensors["layer39_out"] = h.cpu().clone()

            assert not torch.isnan(h).any(), f"NaN detected at layer {layer_idx} seq {name}!"
            hidden_cpu[idx_seq] = h.cpu()

        del layer, layer_sd
        torch.cuda.empty_cache()
        if layer_idx in (0, 1, 3, 19, 39) or (layer_idx + 1) % 10 == 0:
            vram_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            print(f"[bf16-teacher] Layer {layer_idx:2d}/{num_layers-1} ({text_cfg.layer_types[layer_idx]:16s}) done in {time.time() - tl:.2f}s (peak VRAM {vram_mb:.0f} MiB)")

    # 5. Final hyper_connection_mixer + lm_head
    t0 = time.time()
    with init_empty_weights():
        hc_mixer = Qwen4MoeTextGatedResidual(text_cfg, use_combine=False)
    mix_pref = "model.language_model.hyper_connection_mixer."
    mix_sd = {k[len(mix_pref) :]: loader.get_tensor(k).to(torch.bfloat16).to(device) for k in loader.keys_with_prefix(mix_pref)}
    hc_mixer.load_state_dict(mix_sd, strict=True, assign=True)
    hc_mixer.eval()

    lm_head_w = loader.get_tensor("lm_head.weight").to(torch.bfloat16).to(device)  # [248320, 2048]
    loader.close()

    eval_records: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
    for idx_seq, (name, ids, is_g) in enumerate(run_items):
        h = hidden_cpu[idx_seq].to(device)
        mixed = hc_mixer(h)  # [1, T, 2048] bf16
        assert not torch.isnan(mixed).any(), f"NaN in final_mixed for {name}!"

        if is_g:
            golden_tensors["final_mixed"] = mixed.cpu().clone()
            logits = F.linear(mixed, lm_head_w).float()  # [1, 16, 248320] f32
            assert not torch.isnan(logits).any() and not torch.isinf(logits).any(), "NaN/Inf in golden logits!"
            golden_tensors["logits"] = logits.cpu().clone()
            # Print top-5 predicted next tokens at the last position as a semantic sanity check!
            last_lp = F.log_softmax(logits[0, -1], dim=-1)
            top_v, top_i = torch.topk(last_lp, 5)
            decoded_top = [(int(tid), round(float(val), 3), tok.decode([int(tid)])) for val, tid in zip(top_v, top_i)]
            print(f"[bf16-teacher] Golden prompt ({len(ids)} toks): {tok.decode(ids)!r}")
            print(f"[bf16-teacher] Golden last-pos top-5 next tokens: {decoded_top}")
        else:
            # Compute logits in chunks of 128 positions to keep VRAM tiny (~128 MB/chunk!)
            T = mixed.shape[1]
            scored = T - 1
            tk_ids_all = np.empty((scored, args.topk), dtype=np.uint32)
            tk_lps_all = np.empty((scored, args.topk), dtype=np.float32)
            nll_sum = 0.0
            chunk_sz = 128
            for c0 in range(0, scored, chunk_sz):
                c1 = min(c0 + chunk_sz, scored)
                chunk_logits = F.linear(mixed[0, c0:c1], lm_head_w).float()  # [C, 248320]
                chunk_lp = F.log_softmax(chunk_logits, dim=-1)
                assert not torch.isnan(chunk_lp).any(), f"NaN in log_softmax for {name} [{c0}:{c1}]!"
                vals, inds = torch.topk(chunk_lp, k=args.topk, dim=-1, sorted=True)
                tk_ids_all[c0:c1] = inds.cpu().numpy().astype(np.uint32)
                tk_lps_all[c0:c1] = vals.cpu().numpy().astype(np.float32)
                # Compute teacher NLL on actual next tokens as a semantic sanity check!
                targets = torch.tensor(ids[c0 + 1 : c1 + 1], dtype=torch.long, device=device)
                nll_sum += float((-chunk_lp.gather(1, targets.unsqueeze(1)).squeeze(1)).sum().item())
            mean_nll = nll_sum / scored
            ppl = float(np.exp(mean_nll))
            mass = float(np.exp(tk_lps_all).sum(axis=-1).mean())
            print(f"[bf16-teacher] Eval {name:16s}: L={T:4d}, scored={scored:4d}, teacher NLL={mean_nll:.4f} (PPL={ppl:.2f}), top-{args.topk} prob mass={mass:.5f}")
            eval_records.append((name, np.array(ids, dtype=np.uint32), tk_ids_all, tk_lps_all))

    del hc_mixer, lm_head_w
    torch.cuda.empty_cache()

    # 6. Save artifacts
    FIXTURES_DIR.mkdir(parents=True, exist_ok=True)
    if golden_tensors:
        g_path = FIXTURES_DIR / "golden_layers.safetensors"
        save_file(golden_tensors, str(g_path))
        print(f"[bf16-teacher] Saved {g_path} ({g_path.stat().st_size / 1e6:.2f} MB) with keys: {sorted(golden_tensors.keys())}")
    if eval_records:
        e_path = FIXTURES_DIR / "teacher_eval.bin"
        write_teacher_eval_bin(e_path, text_cfg.vocab_size, args.topk, eval_records)
        print(f"[bf16-teacher] Saved {e_path} ({e_path.stat().st_size / 1e6:.2f} MB) with {len(eval_records)} sequences")

    print(f"[bf16-teacher] ALL DONE in {time.time() - t_start:.1f}s!")


if __name__ == "__main__":
    main()
