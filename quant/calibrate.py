#!/usr/bin/env python3
"""Layer-streamed BF16 Hessian calibration & expert routing frequency ranker for Qwen/Qwen4-35B-A3B.

Streams diverse calibration sequences (coding-agent tool-calling sessions, Rust/CUDA/Python code,
math/reasoning & technical docs) through Qwen4-35B-A3B one layer at a time on GPU0 (< 10 GB VRAM):
  1. Accumulates exact per-expert input Hessians:
       - H1[e] = sum(x_e^T @ x_e)  for gate_up_proj [2048, 2048]
       - H2[e] = sum(z_e^T @ z_e)  for down_proj    [512, 512]
     plus layer-shared H1_shared / H2_shared for smooth shrinkage on rare experts.
  2. Saves compact upper-triangular fp32 Hessians to `~/ai/qwen4/quants/hessians/L{00..39}.pt`.
  3. Computes exact per-layer expert routing frequencies & 50/50 (and 48/52) load-balanced
     GPU0/GPU1 expert partitions -> `~/ai/qwen4/quants/expert-rank.json`.

CRITICAL: Always run under `flock /tmp/q4x-gpu.lock` on .102!
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextRotaryEmbedding,
    create_compression_mask,
    create_recurrent_attention_mask,
)

from build_draft_assets import load_qwen4_tiktoken
from qwen4_stream import ShardedSafetensorsStore, _PrecomputedPleEmbedding


def pack_upper_tri(mat: torch.Tensor) -> torch.Tensor:
    """Pack [..., D, D] symmetric matrix into [..., D*(D+1)//2] upper-triangular tensor."""
    d = mat.shape[-1]
    idx = torch.triu_indices(d, d, device=mat.device)
    return mat[..., idx[0], idx[1]].contiguous()


def unpack_upper_tri(tri: torch.Tensor, d: int) -> torch.Tensor:
    """Unpack [..., D*(D+1)//2] upper-triangular tensor back into symmetric [..., D, D]."""
    out = torch.zeros(tri.shape[:-1] + (d, d), dtype=tri.dtype, device=tri.device)
    idx = torch.triu_indices(d, d, device=tri.device)
    out[..., idx[0], idx[1]] = tri
    out[..., idx[1], idx[0]] = tri
    return out


def build_calibration_tokens(
    model_dir: str,
    num_seqs: int = 64,
    seq_len: int = 1024,
    cache_path: str | None = None,
) -> List[torch.Tensor]:
    """Build deterministic diverse calibration token sequences (agent sessions + code + math/docs)."""
    if cache_path and os.path.exists(cache_path):
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        if len(data) == num_seqs and all(int(x.shape[0]) == seq_len for x in data):
            print(f"[calib] Loaded cached {num_seqs}x{seq_len} calib tokens from {cache_path}", flush=True)
            return data

    enc, _, special, _ = load_qwen4_tiktoken(model_dir)
    im_start = special.get("<|im_start|>", 248045)
    im_end = special.get("<|im_end|>", 248046)
    think_s = special.get("<think>", 248068)
    think_e = special.get("</think>", 248069)
    tc_s = special.get("<tool_call>", 248058)
    tc_e = special.get("</tool_call>", 248059)

    def enc_ord(s: str) -> List[int]:
        return enc.encode_ordinary(s)

    # Target mix: 28 agent/tool-call sessions, 22 code (Rust/CUDA/Python/C++), 14 math/reasoning/docs
    n_agent = int(round(num_seqs * 0.44))
    n_code = int(round(num_seqs * 0.34))
    n_docs = num_seqs - n_agent - n_code

    # 1. Agent tool-calling sessions formatted with Qwen4 control tokens
    agent_buf: List[int] = []
    sess_dir = os.path.expanduser("~/ai/ds41/calib-sessions")
    sess_files = sorted(glob.glob(os.path.join(sess_dir, "**", "*.jsonl"), recursive=True))
    need_agent = n_agent * seq_len
    for fp in sess_files:
        if len(agent_buf) >= need_agent:
            break
        try:
            with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if len(agent_buf) >= need_agent:
                        break
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    msg = obj.get("message") if isinstance(obj, dict) else None
                    if not isinstance(msg, dict):
                        continue
                    role = msg.get("role", "user")
                    content = msg.get("content")
                    turn_ids = [im_start] + enc_ord(f"{role}\n")
                    if isinstance(content, str) and content.strip():
                        turn_ids.extend(enc_ord(content[:4000]))
                    elif isinstance(content, list):
                        for part in content:
                            if not isinstance(part, dict):
                                continue
                            if part.get("thinking"):
                                turn_ids.extend([think_s] + enc_ord("\n" + str(part["thinking"])[:2500] + "\n") + [think_e] + enc_ord("\n"))
                            if part.get("text"):
                                turn_ids.extend(enc_ord(str(part["text"])[:3000]))
                            if part.get("type") == "tool_use":
                                tc_str = json.dumps({"name": part.get("name", ""), "arguments": part.get("input", {})}, ensure_ascii=False)
                                turn_ids.extend([tc_s] + enc_ord("\n" + tc_str[:2000] + "\n") + [tc_e] + enc_ord("\n"))
                    turn_ids.extend([im_end] + enc_ord("\n"))
                    if len(turn_ids) > 12:
                        agent_buf.extend(turn_ids)
        except Exception:
            continue

    # 2. Code corpus (Rust, CUDA, Python, C++)
    code_buf: List[int] = []
    need_code = n_code * seq_len
    code_roots = [
        os.path.expanduser("~/ai/ds41/dsx"),
        os.path.expanduser("~/ai/HyperQwen"),
        os.path.expanduser("~/ai/Strata/engine/src"),
        os.path.expanduser("~/ai/exl3bench/exllamav3/exllamav3"),
    ]
    for root in code_roots:
        if not os.path.isdir(root) or len(code_buf) >= need_code:
            break
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in (".git", "target", "build", "__pycache__", ".venv")]
            for fn in sorted(fns):
                if len(code_buf) >= need_code:
                    break
                if not fn.endswith((".rs", ".cu", ".cuh", ".py", ".cpp", ".h")):
                    continue
                fp = os.path.join(dp, fn)
                try:
                    sz = os.path.getsize(fp)
                    if sz < 400 or sz > 200_000:
                        continue
                    txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
                    code_buf.extend(enc_ord(f"// file: {fn}\n{txt}\n"))
                except Exception:
                    continue

    # 3. Docs + synthetic math/reasoning/algorithmic prompts
    math_reasoning_seeds = [
        "Solve step by step: Let p be an odd prime and let a, b be integers such that a^2 + b^2 is divisible by p. Prove that if p ≡ 3 (mod 4), then p divides both a and b. Use Fermat's Little Theorem and quadratic residues.",
        "Derive the block LDL^T factorization of a symmetric positive definite Hessian H = X^T X for GPTQ/LDLQ quantization with damping sigma_reg * mean(diag(H)). Show how error feedback updates remaining columns in O(K^2 N) flops.",
        "Explain the Gated DeltaNet recurrent update rule S_t = alpha_t * S_{t-1} + beta_t * (v_t - S_{t-1} k_t) k_t^T, why L2-normalizing q and k stabilizes long-context memory retention, and why FP16 state (10-bit mantissa) avoids BF16 drift.",
        "Implement a lock-free multi-GPU producer-consumer ring using CUDA cuStreamWaitValue32_v2 and cuStreamWriteValue32_v2 over PCIe mapped write-combined host memory, analyzing memory ordering fences and PCIe x4 vs x16 asymmetry.",
        "Analyze the birthday problem for MoE speculative verification: with E=256 experts, top_k=8 active per token, and M=8 draft tokens verified in parallel, compute the expected number of unique experts activated under uniform and Zipfian routing.",
    ]
    docs_buf: List[int] = []
    need_docs = n_docs * seq_len
    for seed in math_reasoning_seeds:
        docs_buf.extend([im_start] + enc_ord("user\n" + seed) + [im_end] + enc_ord("\n") + [im_start] + enc_ord("assistant\n") + [think_s] + enc_ord("\n"))
    doc_roots = [
        os.path.expanduser("~/ai/ds41/dsx"),
        os.path.expanduser("~/ai/HyperQwen"),
        os.path.expanduser("~/ai/qwen4/Qwen4-35B-A3B"),
    ]
    for root in doc_roots:
        if not os.path.isdir(root) or len(docs_buf) >= need_docs:
            break
        for dp, dns, fns in os.walk(root):
            dns[:] = [d for d in dns if d not in (".git", "target", "build", ".venv")]
            for fn in sorted(fns):
                if len(docs_buf) >= need_docs:
                    break
                if not fn.endswith((".md", ".txt")):
                    continue
                fp = os.path.join(dp, fn)
                try:
                    txt = open(fp, "r", encoding="utf-8", errors="ignore").read()
                    if len(txt) >= 300:
                        docs_buf.extend(enc_ord(txt + "\n\n"))
                except Exception:
                    continue

    # Slice into exact [seq_len] chunks; pad from other buffers if any bucket came up short
    all_buf = agent_buf[:need_agent] + code_buf[:need_code] + docs_buf[:need_docs]
    fallback = agent_buf + code_buf + docs_buf
    while len(all_buf) < num_seqs * seq_len:
        all_buf.extend(fallback[: num_seqs * seq_len - len(all_buf)])

    seqs = [
        torch.tensor(all_buf[i * seq_len : (i + 1) * seq_len], dtype=torch.long)
        for i in range(num_seqs)
    ]
    if cache_path:
        os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
        torch.save(seqs, cache_path)
    print(
        f"[calib] Built {num_seqs}x{seq_len} = {num_seqs*seq_len:,} calib tokens "
        f"(agent={min(len(agent_buf), need_agent)//seq_len}, code={min(len(code_buf), need_code)//seq_len}, "
        f"docs={min(len(docs_buf), need_docs)//seq_len})",
        flush=True,
    )
    return seqs


def balanced_gpu_split(counts: List[int], n_gpu0: int) -> Tuple[List[int], List[int], float, float]:
    """Partition 256 experts into GPU0 (`n_gpu0` experts) and GPU1 (`256 - n_gpu0` experts)
    balancing expected routing frequency proportionally to `(n_gpu0/256, (256-n_gpu0)/256)`
    (or exact 50/50 when n_gpu0 == 128) using greedy LPT with cardinality caps."""
    n_total = len(counts)
    n_gpu1 = n_total - n_gpu0
    order = sorted(range(n_total), key=lambda e: (-counts[e], e))
    g0: List[int] = []
    g1: List[int] = []
    s0 = 0.0
    s1 = 0.0
    total = float(sum(counts)) or 1.0
    target0 = total * 0.5  # Always aim for 50/50 active-expert compute load!
    target1 = total * 0.5

    for e in order:
        c = float(counts[e])
        rem0 = n_gpu0 - len(g0)
        rem1 = n_gpu1 - len(g1)
        if rem0 == 0:
            g1.append(e)
            s1 += c
        elif rem1 == 0:
            g0.append(e)
            s0 += c
        else:
            # Place on whichever GPU currently has lower accumulated routing traffic
            if s0 / target0 <= s1 / target1:
                g0.append(e)
                s0 += c
            else:
                g1.append(e)
                s1 += c
    return sorted(g0), sorted(g1), s0 / total, s1 / total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="~/ai/qwen4/Qwen4-35B-A3B")
    ap.add_argument("--out-dir", default="~/ai/qwen4/quants")
    ap.add_argument("--num-seqs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--skip-existing", action="store_true", help="Resume from existing L*.pt Hessians")
    ap.add_argument("--no-save-hessians", action="store_true", help="Only write expert-rank.json")
    args = ap.parse_args()

    src_dir = os.path.expanduser(args.src)
    out_dir = os.path.expanduser(args.out_dir)
    hess_dir = os.path.join(out_dir, "hessians")
    os.makedirs(hess_dir, exist_ok=True)
    device = torch.device(args.device)

    t0 = time.time()
    seqs_ids = build_calibration_tokens(
        src_dir,
        num_seqs=args.num_seqs,
        seq_len=args.seq_len,
        cache_path=os.path.join(hess_dir, "calib_tokens.pt"),
    )
    total_tokens = args.num_seqs * args.seq_len

    store = ShardedSafetensorsStore(src_dir)
    cfg = store.text_config
    num_layers = int(cfg.num_hidden_layers)
    num_experts = int(cfg.num_experts)
    hidden_size = int(cfg.hidden_size)
    inter_size = int(cfg.moe_intermediate_size)

    # Initial embeddings -> [1, S, 8192] BF16 on CPU
    embed_w = store.load_tensor("model.language_model.embed_tokens.weight", device="cpu")
    states: List[torch.Tensor] = [
        F.embedding(ids.long().view(1, -1), embed_w).repeat(1, 1, cfg.hc_count).contiguous()
        for ids in seqs_ids
    ]
    del embed_w
    gc.collect()

    print("[calib] Gathering Layer-1 lossless BF16 PLE embeddings...", flush=True)
    ple_embs = store.gather_ple_embeddings(seqs_ids, layer_idx=1)

    rotary = Qwen4MoeTextRotaryEmbedding(config=cfg).to(device)
    rank_layers: List[Dict] = []

    with torch.no_grad():
        for layer_idx in range(num_layers):
            lt0 = time.time()
            h_path = os.path.join(hess_dir, f"L{layer_idx:02d}.pt")

            # Load layer weights onto GPU
            with torch.device("meta"):
                layer = Qwen4MoeTextDecoderLayer(cfg, layer_idx)
            exclude = (".ngram_embedding.shard_",) if layer_idx == 1 else ()
            sd = store.load_prefix(f"model.language_model.layers.{layer_idx}.", exclude_substrings=exclude)
            if layer_idx == 1:
                for k in list(sd.keys()):
                    if k.startswith("ple.ple_embedding."):
                        del sd[k]
                layer.ple.ple_embedding = _PrecomputedPleEmbedding()
            layer.load_state_dict(sd, strict=False, assign=True)
            del sd
            layer = layer.to(device=device, dtype=torch.bfloat16).eval()

            # Preallocate per-expert Hessians on GPU (4.29 GB + 0.27 GB = 4.56 GB VRAM)
            need_hess = not (args.no_save_hessians or (args.skip_existing and os.path.exists(h_path)))
            if need_hess:
                H1 = torch.zeros((num_experts, hidden_size, hidden_size), dtype=torch.float32, device=device)
                H2 = torch.zeros((num_experts, inter_size, inter_size), dtype=torch.float32, device=device)
                H1_shared = torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=device)
                H2_shared = torch.zeros((inter_size, inter_size), dtype=torch.float32, device=device)
            counts = torch.zeros(num_experts, dtype=torch.long, device=device)
            weight_sum = torch.zeros(num_experts, dtype=torch.float64, device=device)

            # Run Attention + HC + PLE per sequence, collecting MLP inputs to run MoE in large chunks
            mlp_inputs_cpu: List[torch.Tensor] = []
            hyper_inputs_cpu: List[torch.Tensor] = []
            inj_weights_cpu: List[torch.Tensor] = []

            for seq_i, (ids, h_cpu) in enumerate(zip(seqs_ids, states)):
                slen = int(ids.shape[0])
                h = h_cpu.to(device=device, dtype=torch.bfloat16)
                pos_ids = torch.arange(slen, device=device, dtype=torch.long).view(1, 1, -1).expand(3, 1, -1)
                pos_emb = rotary(h[:, :, :hidden_size], pos_ids)
                mask_kwargs = {
                    "config": cfg,
                    "inputs_embeds": h[:, :, :hidden_size],
                    "attention_mask": None,
                    "cache": None,
                }
                attn_mask = create_compression_mask(**mask_kwargs) if layer.layer_type != "linear_attention" else None
                conv_mask = create_recurrent_attention_mask(**mask_kwargs)

                if layer_idx == 1:
                    layer.ple.ple_embedding.current_emb = ple_embs[seq_i]
                    h = h + layer.ple(h, ids.view(1, -1).to(device), None, conv_mask=conv_mask)

                x_attn, hyper_in, inj_w = layer.attn_hyper_connection(h)
                if layer.layer_type == "linear_attention":
                    attn_out = layer.linear_attn(x_attn, cache=None, attention_mask=conv_mask)
                else:
                    attn_out, _ = layer.self_attn(x_attn, pos_emb, attention_mask=attn_mask, cache=None)
                h = hyper_in + (attn_out.unsqueeze(-2) * inj_w.unsqueeze(-1)).flatten(-2)

                x_mlp, mlp_hyper_in, mlp_inj_w = layer.mlp_hyper_connection(h)
                mlp_inputs_cpu.append(x_mlp.squeeze(0).cpu())       # [S, 2048]
                hyper_inputs_cpu.append(mlp_hyper_in.squeeze(0).cpu())  # [S, 8192]
                inj_weights_cpu.append(mlp_inj_w.squeeze(0).cpu())  # [S, 4]
                del h, x_attn, hyper_in, inj_w, attn_out, x_mlp, mlp_hyper_in, mlp_inj_w, pos_emb, attn_mask, conv_mask

            if layer_idx == 1:
                del ple_embs
                ple_embs = []

            # Now run MoE + Hessian accumulation in big chunks of 16 sequences (16,384 tokens)
            chunk_seqs = 16
            gate_up_w = layer.mlp.experts.gate_up_proj  # [256, 1024, 2048]
            down_w = layer.mlp.experts.down_proj        # [256, 2048, 512]
            act_fn = layer.mlp.experts.act_fn

            for cs in range(0, len(seqs_ids), chunk_seqs):
                ce = min(cs + chunk_seqs, len(seqs_ids))
                x_flat = torch.cat(mlp_inputs_cpu[cs:ce], dim=0).to(device=device, dtype=torch.bfloat16)  # [T, 2048]
                t_len = x_flat.shape[0]

                shared_out = layer.mlp.shared_expert(x_flat)
                shared_out = F.sigmoid(layer.mlp.shared_expert_gate(x_flat)) * shared_out
                _, routing_weights, selected_experts = layer.mlp.gate(x_flat)  # [T, 8], [T, 8]

                if need_hess:
                    xf = x_flat.float()
                    H1_shared.addmm_(xf.t(), xf)
                    del xf

                # Group tokens by expert ID via argsort (much faster than one_hot for T=16384!)
                flat_exp = selected_experts.reshape(-1)        # [T*8]
                flat_w = routing_weights.reshape(-1)           # [T*8]
                flat_tok = torch.arange(t_len, device=device).repeat_interleave(cfg.num_experts_per_tok)

                order = torch.argsort(flat_exp, stable=False)
                sorted_exp = flat_exp[order]
                sorted_tok = flat_tok[order]
                sorted_w = flat_w[order]

                exp_counts = torch.bincount(sorted_exp, minlength=num_experts)
                counts += exp_counts
                weight_sum.scatter_add_(0, sorted_exp, sorted_w.double())

                exp_offsets = torch.zeros(num_experts + 1, dtype=torch.long, device=device)
                torch.cumsum(exp_counts, dim=0, out=exp_offsets[1:])
                exp_counts_cpu = exp_counts.cpu().tolist()
                exp_offsets_cpu = exp_offsets.cpu().tolist()

                moe_out = torch.zeros_like(x_flat)
                for e in range(num_experts):
                    cnt = exp_counts_cpu[e]
                    if cnt == 0:
                        continue
                    s_off = exp_offsets_cpu[e]
                    e_off = exp_offsets_cpu[e + 1]
                    tok_idx = sorted_tok[s_off:e_off]
                    w_e = sorted_w[s_off:e_off]
                    x_e = x_flat.index_select(0, tok_idx)  # [cnt, 2048]

                    gu = F.linear(x_e, gate_up_w[e])       # [cnt, 1024]
                    gate, up = gu.chunk(2, dim=-1)
                    z_e = act_fn(gate) * up                # [cnt, 512]
                    y_e = F.linear(z_e, down_w[e])         # [cnt, 2048]

                    if need_hess:
                        xe_f = x_e.float()
                        ze_f = z_e.float()
                        H1[e].addmm_(xe_f.t(), xe_f)
                        H2[e].addmm_(ze_f.t(), ze_f)
                        H2_shared.addmm_(ze_f.t(), ze_f)

                    moe_out.index_add_(0, tok_idx, (y_e * w_e.unsqueeze(-1)).to(moe_out.dtype))

                comb = (moe_out + shared_out).cpu()  # [T, 2048]
                # Scatter back to per-sequence HC residual states
                pos = 0
                for seq_i in range(cs, ce):
                    slen = int(seqs_ids[seq_i].shape[0])
                    m_out = comb[pos : pos + slen]  # [S, 2048]
                    pos += slen
                    h_new = hyper_inputs_cpu[seq_i] + (
                        m_out.unsqueeze(-2) * inj_weights_cpu[seq_i].unsqueeze(-1)
                    ).flatten(-2)
                    states[seq_i] = h_new.unsqueeze(0).contiguous()

                del x_flat, shared_out, routing_weights, selected_experts, moe_out, comb

            del mlp_inputs_cpu, hyper_inputs_cpu, inj_weights_cpu

            counts_list = counts.cpu().tolist()
            wsum_list = weight_sum.cpu().tolist()
            tot_hits = sum(counts_list)
            probs = [c / max(tot_hits, 1) for c in counts_list]
            entropy = -sum(p * math.log(p) for p in probs if p > 0) / math.log(num_experts)

            # Save compact upper-triangular fp32 Hessians atomically
            if need_hess:
                payload = {
                    "layer": layer_idx,
                    "n_tokens": total_tokens,
                    "counts": counts.cpu(),
                    "weight_sum": weight_sum.cpu(),
                    "H1_tri": pack_upper_tri(H1).cpu(),          # [256, 2098176] fp32 (~2.15 GB)
                    "H2_tri": pack_upper_tri(H2).cpu(),          # [256, 131328]  fp32 (~0.13 GB)
                    "H1_shared": H1_shared.cpu(),                # [2048, 2048]   fp32
                    "H2_shared": H2_shared.cpu(),                # [512, 512]     fp32
                }
                torch.save(payload, h_path + ".tmp")
                os.replace(h_path + ".tmp", h_path)
                del payload, H1, H2, H1_shared, H2_shared

            g0_50, g1_50, f0_50, f1_50 = balanced_gpu_split(counts_list, 128)
            g0_48, g1_48, f0_48, f1_48 = balanced_gpu_split(counts_list, 122)
            rank_order = sorted(range(num_experts), key=lambda e: (-counts_list[e], e))

            rank_layers.append(
                {
                    "layer": layer_idx,
                    "layer_type": layer.layer_type,
                    "total_hits": tot_hits,
                    "min_hits": min(counts_list),
                    "max_hits": max(counts_list),
                    "zero_hit_experts": sum(1 for c in counts_list if c == 0),
                    "norm_entropy": round(entropy, 5),
                    "counts": counts_list,
                    "weight_sum": [round(w, 4) for w in wsum_list],
                    "rank_order": rank_order,
                    "split_50_50": {
                        "gpu0": g0_50,
                        "gpu1": g1_50,
                        "gpu0_traffic_frac": round(f0_50, 6),
                        "gpu1_traffic_frac": round(f1_50, 6),
                    },
                    "split_48_52": {
                        "gpu0": g0_48,
                        "gpu1": g1_48,
                        "gpu0_traffic_frac": round(f0_48, 6),
                        "gpu1_traffic_frac": round(f1_48, 6),
                    },
                }
            )

            del layer, counts, weight_sum
            torch.cuda.empty_cache()

            dt = time.time() - lt0
            print(
                f"[calib] L{layer_idx:02d} ({dt:4.1f}s) hits=[{min(counts_list)}..{max(counts_list)}] "
                f"zero={rank_layers[-1]['zero_hit_experts']} H_ent={entropy:.4f} "
                f"50/50_traffic={f0_50*100:.2f}%/{f1_50*100:.2f}%",
                flush=True,
            )

    rank_doc = {
        "model": "Qwen/Qwen4-35B-A3B",
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_experts_per_tok": int(cfg.num_experts_per_tok),
        "calibration_tokens": total_tokens,
        "num_seqs": args.num_seqs,
        "seq_len": args.seq_len,
        "elapsed_seconds": round(time.time() - t0, 1),
        # Exact `q4x_core::format::ExpertRank` schema:
        "layers": [rl["rank_order"] for rl in rank_layers],
        "counts": [rl["counts"] for rl in rank_layers],
        # Rich per-layer diagnostics + precomputed 50/50 & 48/52 load-balanced splits:
        "details": rank_layers,
    }
    rank_path = os.path.join(out_dir, "expert-rank.json")
    with open(rank_path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(rank_doc, f, indent=2)
    os.replace(rank_path + ".tmp", rank_path)

    print(
        f"[calib] DONE in {time.time()-t0:.1f}s! Wrote {rank_path} "
        f"(and {num_layers} layer Hessians in {hess_dir})"
    )


if __name__ == "__main__":
    main()
