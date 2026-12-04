"""Layer-streamed exact BF16 / quantized forward engine for Qwen/Qwen4-35B-A3B.

Runs all 40 layers of Qwen4-35B-A3B on a single RTX 3090 (< 6 GB VRAM, < 12 GB RAM)
by streaming one Qwen4MoeTextDecoderLayer (~1.7 GB BF16) at a time from sharded
safetensors and performing zero-copy mmap PLE N-gram gathers on CPU.

Also includes the exact binary reader for `@probe-teacher`'s `teacher_eval.bin`
(`magic = b"Q4XTEVAL"`) and exact KL / NLL / top-1 agreement computation.
"""

from __future__ import annotations

import gc
import json
import math
import os
import struct
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeConfig, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextGatedResidual,
    Qwen4MoeTextRotaryEmbedding,
    create_compression_mask,
    create_recurrent_attention_mask,
)


@dataclass
class TeacherSeq:
    name: str
    input_ids: np.ndarray        # [L] int64
    topk_ids: np.ndarray         # [L-1, K] int64
    topk_logprobs: np.ndarray    # [L-1, K] float32


def load_teacher_eval(path: str) -> Tuple[Dict[str, Any], List[TeacherSeq]]:
    """Read `~/ai/qwen4/fixtures/teacher_eval.bin` matching #17 schema."""
    with open(path, "rb") as f:
        hdr = f.read(32)
        magic = hdr[:8]
        if magic != b"Q4XTEVAL":
            raise ValueError(f"Bad teacher_eval magic: {magic!r}")
        version, num_seqs, topk, vocab_size, flags, _ = struct.unpack("<6I", hdr[8:32])
        if version != 1:
            raise ValueError(f"Unsupported teacher_eval version: {version}")

        entries = []
        for _ in range(num_seqs):
            raw = f.read(40)
            name = raw[:16].split(b"\x00", 1)[0].decode("utf-8", errors="replace")
            seq_len, _, tok_off, data_off = struct.unpack("<IIQQ", raw[16:40])
            entries.append((name, seq_len, tok_off, data_off))

        seqs: List[TeacherSeq] = []
        for name, seq_len, tok_off, data_off in entries:
            f.seek(tok_off)
            toks = np.frombuffer(f.read(seq_len * 4), dtype=np.uint32).astype(np.int64)
            n_pos = seq_len - 1
            f.seek(data_off)
            tk_ids = np.frombuffer(f.read(n_pos * topk * 4), dtype=np.uint32).astype(np.int64).reshape(n_pos, topk)
            tk_lp = np.frombuffer(f.read(n_pos * topk * 4), dtype=np.float32).copy().reshape(n_pos, topk)
            seqs.append(TeacherSeq(name=name, input_ids=toks, topk_ids=tk_ids, topk_logprobs=tk_lp))

    meta = {"version": version, "num_seqs": num_seqs, "topk": topk, "vocab_size": vocab_size, "flags": flags}
    return meta, seqs


def compute_kl_and_top1(
    student_logits: torch.Tensor,
    topk_ids: np.ndarray,
    topk_logprobs: np.ndarray,
) -> Dict[str, float]:
    """Compute exact truncated top-K KL(teacher || student), top-1 match, and teacher-top1 NLL.

    student_logits: [L-1, V] float32/bfloat16 on GPU or CPU.
    """
    dev = student_logits.device
    n_pos = student_logits.shape[0]
    tk_ids = torch.from_numpy(topk_ids).to(device=dev, dtype=torch.long)
    tk_lp = torch.from_numpy(topk_logprobs).to(device=dev, dtype=torch.float32)

    # Chunk across positions to keep peak VRAM small (248320 vocab * 4B = 1 MB/pos)
    kl_sum = 0.0
    p_mass_sum = 0.0
    top1_hits = 0
    nll_sum = 0.0
    chunk = 128
    for s in range(0, n_pos, chunk):
        e = min(s + chunk, n_pos)
        log_q = F.log_softmax(student_logits[s:e].float(), dim=-1)  # [C, V]
        q_at_tk = log_q.gather(dim=-1, index=tk_ids[s:e])           # [C, K]
        p_t = tk_lp[s:e].exp()                                      # [C, K]
        # KL(P || Q) = sum_k p_k * (log p_k - log q_k) / sum_k p_k (normalized for top-256 truncation, ~0.9999 mass)
        kl_pos = (p_t * (tk_lp[s:e] - q_at_tk)).sum(dim=-1)
        mass_pos = p_t.sum(dim=-1)
        kl_sum += float((kl_pos / mass_pos.clamp_min(1e-8)).sum().item())
        p_mass_sum += float(mass_pos.sum().item())

        pred_top1 = log_q.argmax(dim=-1)
        top1_hits += int((pred_top1 == tk_ids[s:e, 0]).sum().item())
        nll_sum += float((-q_at_tk[:, 0]).sum().item())

    return {
        "kl": kl_sum / n_pos,
        "top1": top1_hits / n_pos,
        "nll_top1": nll_sum / n_pos,
        "teacher_topk_mass": p_mass_sum / n_pos,
        "positions": n_pos,
    }


class ShardedSafetensorsStore:
    """Fast shard-indexed loader for Qwen4-35B-A3B safetensors."""

    def __init__(self, src_dir: str) -> None:
        self.src_dir = os.path.expanduser(src_dir)
        idx = json.load(open(os.path.join(self.src_dir, "model.safetensors.index.json")))
        self.weight_map: Dict[str, str] = idx["weight_map"]
        self.config_dict = json.load(open(os.path.join(self.src_dir, "config.json")))
        self.full_config = AutoConfig.from_pretrained(self.src_dir)
        self.text_config: Qwen4MoeTextConfig = self.full_config.text_config
        self.text_config._attn_implementation = "sdpa"

    def load_tensor(self, name: str, device: str = "cpu") -> torch.Tensor:
        shard_path = os.path.join(self.src_dir, self.weight_map[name])
        with safe_open(shard_path, framework="pt", device=device) as f:
            return f.get_tensor(name)

    def load_prefix(self, prefix: str, exclude_substrings: Tuple[str, ...] = ()) -> Dict[str, torch.Tensor]:
        """Load all tensors matching prefix (stripping prefix from returned keys)."""
        by_shard: Dict[str, List[str]] = defaultdict(list)
        for k, shard in self.weight_map.items():
            if not k.startswith(prefix):
                continue
            if any(ex in k for ex in exclude_substrings):
                continue
            by_shard[shard].append(k)
        out: Dict[str, torch.Tensor] = {}
        for shard, keys in by_shard.items():
            shard_path = os.path.join(self.src_dir, shard)
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                for k in keys:
                    out[k[len(prefix) :]] = f.get_tensor(k)
        return out

    def gather_ple_embeddings(self, seqs_ids: List[torch.Tensor], layer_idx: int = 1) -> List[torch.Tensor]:
        """Exact bit-identical Layer-1 PLE N-gram embedding gather via mmap shard slices.

        Returns list of `[1, seq_len, 2048]` BF16 CPU tensors — uses < 100 MB RAM!
        """
        prefix = f"model.language_model.layers.{layer_idx}.ple.ple_embedding."
        layer_multipliers = self.load_tensor(prefix + "layer_multipliers").long()           # [3]
        ngram_heads_offsets = self.load_tensor(prefix + "ngram_heads_offsets").long()       # [16]
        ngram_heads_vocab_sizes = self.load_tensor(prefix + "ngram_heads_vocab_sizes").long()  # [16]

        cfg = self.text_config
        eos_id = cfg.eos_token_id[0] if isinstance(cfg.eos_token_id, list) else int(cfg.eos_token_id)
        ngram_size = int(cfg.ngram_size)         # 3
        heads_per_ngram = int(cfg.heads_per_ngram)  # 8
        context_len = ngram_size - 1             # 2

        # Determine exact shard row size from shard_0
        s0_name = prefix + "ngram_embedding.shard_0.weight"
        with safe_open(os.path.join(self.src_dir, self.weight_map[s0_name]), framework="pt", device="cpu") as f:
            s0_shape = f.get_slice(s0_name).get_shape()
        shard_rows, head_dim = int(s0_shape[0]), int(s0_shape[1])

        def shift_right_ignore_eos(token_ids: torch.Tensor, shift: int) -> torch.Tensor:
            if shift == 0:
                return token_ids
            bsz, slen = token_ids.shape
            positions = torch.arange(slen, dtype=torch.long)
            eos_pos = torch.where(token_ids == eos_id, positions, -1)
            prev_eos_incl = torch.cummax(eos_pos, dim=1).values
            prev_eos = torch.cat([eos_pos.new_full((bsz, 1), -1), prev_eos_incl[:, :-1]], dim=1)
            seg_start = prev_eos + 1
            pos_in_seg = positions.unsqueeze(0) - seg_start
            src_pos = positions - shift
            gather_pos = src_pos.clamp_min(0).unsqueeze(0).expand(bsz, -1)
            shifted = token_ids.gather(dim=1, index=gather_pos)
            valid = (pos_in_seg >= shift) & (src_pos.unsqueeze(0) >= 0)
            return torch.where(valid, shifted, token_ids.new_full((), eos_id))

        # Compute global ngram_ids [1, S, 16] for every sequence
        all_ngram_ids: List[torch.Tensor] = []
        unique_rows_per_shard: Dict[int, set] = defaultdict(set)

        for ids_1d in seqs_ids:
            inp = ids_1d.long().view(1, -1)
            prev = inp.new_full((1, context_len), eos_id)
            hist = torch.cat([prev, inp], dim=-1)
            shifted = [shift_right_ignore_eos(hist, sh) for sh in range(ngram_size)]
            blocks = []
            for ng in range(2, ngram_size + 1):
                s_idx = (ng - 2) * heads_per_ngram
                e_idx = s_idx + heads_per_ngram
                mixed = shifted[0] * layer_multipliers[0]
                for p in range(1, ng):
                    mixed = torch.bitwise_xor(mixed, shifted[p] * layer_multipliers[p])
                h_vs = ngram_heads_vocab_sizes[s_idx:e_idx]
                h_off = ngram_heads_offsets[s_idx:e_idx]
                ng_ids = torch.remainder(mixed.unsqueeze(-1), h_vs.view(1, 1, -1)) + h_off.view(1, 1, -1)
                blocks.append(ng_ids)
            ng_all = torch.cat(blocks, dim=-1)[:, -inp.shape[1] :]  # [1, S, 16]
            all_ngram_ids.append(ng_all)

            flat = ng_all.reshape(-1).numpy()
            sh_ids = flat // shard_rows
            loc_ids = flat % shard_rows
            for sh_i, loc_i in zip(sh_ids.tolist(), loc_ids.tolist()):
                unique_rows_per_shard[sh_i].add(loc_i)

        # Group shard_ids by safetensors file so each file is opened once
        file_to_shards: Dict[str, List[int]] = defaultdict(list)
        for sh_i in sorted(unique_rows_per_shard.keys()):
            tname = f"{prefix}ngram_embedding.shard_{sh_i}.weight"
            file_to_shards[self.weight_map[tname]].append(sh_i)

        # Gather unique rows per shard into compact lookup tables
        shard_cache: Dict[int, Tuple[np.ndarray, torch.Tensor]] = {}
        for sf_name, sh_list in file_to_shards.items():
            sf_path = os.path.join(self.src_dir, sf_name)
            with safe_open(sf_path, framework="pt", device="cpu") as f:
                for sh_i in sh_list:
                    tname = f"{prefix}ngram_embedding.shard_{sh_i}.weight"
                    sl = f.get_slice(tname)
                    sorted_locs = np.array(sorted(unique_rows_per_shard[sh_i]), dtype=np.int64)
                    # PySlice / fancy indexing on safetensors slice: read tensor or rows
                    # SafeTensors slice supports integer list indexing in safetensors >= 0.4!
                    rows = sl[sorted_locs.tolist()]
                    shard_cache[sh_i] = (sorted_locs, rows)

        # Assemble [1, S, 16 * head_dim] BF16 per sequence
        results: List[torch.Tensor] = []
        for ng_all in all_ngram_ids:
            slen = ng_all.shape[1]
            flat = ng_all.reshape(-1).numpy()
            out = torch.empty((len(flat), head_dim), dtype=torch.bfloat16)
            sh_ids = flat // shard_rows
            loc_ids = flat % shard_rows
            for sh_i in np.unique(sh_ids):
                mask = sh_ids == sh_i
                sorted_locs, rows = shard_cache[int(sh_i)]
                pos = np.searchsorted(sorted_locs, loc_ids[mask])
                out[torch.from_numpy(mask)] = rows[torch.from_numpy(pos)]
            results.append(out.reshape(1, slen, 16 * head_dim))
        return results


class _PrecomputedPleEmbedding(nn.Module):
    """Drop-in replacement for Qwen4MoeTextNGramEmbedding during layer-streamed Layer-1 forward."""

    def __init__(self) -> None:
        super().__init__()
        self.current_emb: Optional[torch.Tensor] = None

    def forward(self, input_ids: torch.Tensor, cache: Any = None, **kwargs: Any) -> torch.Tensor:
        assert self.current_emb is not None
        return self.current_emb.to(device=input_ids.device, dtype=torch.bfloat16)


def run_streamed_forward(
    store: ShardedSafetensorsStore,
    seqs_ids: List[torch.Tensor],
    device: torch.device,
    layer_hook: Optional[Callable[[int, Qwen4MoeTextDecoderLayer], None]] = None,
    post_layer_hook: Optional[Callable[[int, List[torch.Tensor]], None]] = None,
    collect_logits: bool = True,
    lm_head_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    layer_range: Tuple[int, int] = (0, 40),
    verbose: bool = True,
) -> Optional[List[torch.Tensor]]:
    """Run exact layer-streamed BF16 (or hooked-quant) forward pass across `seqs_ids`.

    Args:
      seqs_ids: list of 1D int64 CPU tensors `[seq_len]`.
      layer_hook: called as `layer_hook(layer_idx, layer)` right after layer weights load onto `device`
                  (can quantize/dequantize weights in-place or register Hessian forward hooks).
      post_layer_hook: called after layer finishes all sequences.
      collect_logits: if True, runs `hyper_connection_mixer` + `lm_head` and returns list of
                      `[seq_len - 1, vocab_size]` float32/bf16 CPU tensors (shifted next-token logits).
    """
    cfg = store.text_config
    # Step 1: Embed tokens on CPU (lossless BF16) -> repeat hc_count=4 -> [1, S, 8192] BF16
    embed_w = store.load_tensor("model.language_model.embed_tokens.weight", device="cpu")
    states: List[torch.Tensor] = []
    for ids in seqs_ids:
        emb = F.embedding(ids.long().view(1, -1), embed_w)  # [1, S, 2048] BF16
        states.append(emb.repeat(1, 1, cfg.hc_count).contiguous())
    del embed_w
    gc.collect()

    # Pre-gather lossless Layer-1 PLE embeddings on CPU if Layer 1 is in range
    ple_embs: Optional[List[torch.Tensor]] = None
    if layer_range[0] <= 1 < layer_range[1]:
        if verbose:
            print("[stream] Gathering Layer-1 lossless BF16 PLE N-gram embeddings on CPU...", flush=True)
        ple_embs = store.gather_ple_embeddings(seqs_ids, layer_idx=1)

    rotary = Qwen4MoeTextRotaryEmbedding(config=cfg).to(device)

    with torch.no_grad():
        for layer_idx in range(layer_range[0], layer_range[1]):
            # Instantiate single decoder layer on meta, load weights cleanly
            with torch.device("meta"):
                layer = Qwen4MoeTextDecoderLayer(cfg, layer_idx)
            # Exclude huge ngram_embedding shards for Layer 1
            exclude = (".ngram_embedding.shard_",) if layer_idx == 1 else ()
            sd = store.load_prefix(f"model.language_model.layers.{layer_idx}.", exclude_substrings=exclude)

            if layer_idx == 1:
                # Remove ple_embedding metadata buffers from strict load and replace module
                for k in list(sd.keys()):
                    if k.startswith("ple.ple_embedding."):
                        del sd[k]
                layer.ple.ple_embedding = _PrecomputedPleEmbedding()

            missing, unexpected = layer.load_state_dict(sd, strict=False, assign=True)
            real_missing = [m for m in missing if not m.startswith("ple.ple_embedding.")]
            if real_missing or unexpected:
                raise RuntimeError(f"Layer {layer_idx} load mismatch: missing={real_missing}, unexpected={unexpected}")
            del sd
            layer = layer.to(device=device, dtype=torch.bfloat16)
            layer.eval()

            if layer_hook is not None:
                layer_hook(layer_idx, layer)

            for seq_i, (ids, h_cpu) in enumerate(zip(seqs_ids, states)):
                slen = int(ids.shape[0])
                h = h_cpu.to(device=device, dtype=torch.bfloat16)
                pos_ids = torch.arange(slen, device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
                # rotary expects inputs_embeds-like tensor for dtype/device
                pos_emb = rotary(h[:, :, : cfg.hidden_size], pos_ids)

                mask_kwargs = {
                    "config": cfg,
                    "inputs_embeds": h[:, :, : cfg.hidden_size],
                    "attention_mask": None,
                    "cache": None,
                }
                attn_mask = (
                    create_compression_mask(**mask_kwargs)
                    if layer.layer_type != "linear_attention"
                    else None
                )
                conv_mask = create_recurrent_attention_mask(**mask_kwargs)

                if layer_idx == 1:
                    assert ple_embs is not None
                    layer.ple.ple_embedding.current_emb = ple_embs[seq_i]

                h_out = layer(
                    h,
                    position_embeddings=pos_emb,
                    attention_mask=attn_mask,
                    conv_mask=conv_mask,
                    cache=None,
                    ple_input_ids=ids.view(1, -1).to(device),
                )
                states[seq_i] = h_out.cpu()
                del h, h_out, pos_emb, attn_mask, conv_mask

            if post_layer_hook is not None:
                post_layer_hook(layer_idx, states)

            del layer
            torch.cuda.empty_cache()

            if verbose and (layer_idx % 8 == 7 or layer_idx == layer_range[1] - 1):
                print(f"[stream] completed layer {layer_idx:2d}/{layer_range[1]-1}", flush=True)

        if not collect_logits:
            return None

        # Final hyper_connection_mixer + lm_head
        with torch.device("meta"):
            mixer = Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        mixer_sd = store.load_prefix("model.language_model.hyper_connection_mixer.")
        mixer.load_state_dict(mixer_sd, strict=True, assign=True)
        mixer = mixer.to(device=device, dtype=torch.bfloat16).eval()

        lm_head_w = store.load_tensor("lm_head.weight", device="cpu").to(device=device, dtype=torch.bfloat16)
        if lm_head_transform is not None:
            lm_head_w = lm_head_transform(lm_head_w)

        all_logits: List[torch.Tensor] = []
        for h_cpu in states:
            h = h_cpu.to(device=device, dtype=torch.bfloat16)
            mixed = mixer(h)  # [1, S, 2048]
            # Predict next token for positions 0..S-2
            mixed_pred = mixed[0, :-1, :]  # [S-1, 2048]
            logits = F.linear(mixed_pred, lm_head_w)  # [S-1, 248320] BF16
            all_logits.append(logits.cpu())
            del h, mixed, logits

        del mixer, lm_head_w
        torch.cuda.empty_cache()
        return all_logits
