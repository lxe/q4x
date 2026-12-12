#!/usr/bin/env python3
"""Zero-Hessian-disk streamed BF16 calibration + EXL3 Trellis quantization for Qwen4-35B-A3B derivatives.

Streams 65,536 calibration tokens one layer at a time on a single GPU:
  1. Computes exact per-expert Hessians (H1, H2) and routing frequencies on the target checkpoint.
  2. Immediately applies empirical-Bayes shrinkage (default alpha_shrink=256.0) and quantizes
     gate_up_proj + down_proj with exllamav3 (default sigma_reg=0.5, single-GPU pinned to avoid
     exllamav3's multi-GPU ldlq_batched race) with fail-fast proxy assertions.
  3. Writes per-layer tiles atomically into `--cache-dir`, discards the 2.2 GB layer Hessian from
     RAM (0 GB Hessian disk footprint vs 86 GB), writes `expert-rank.json`, and packs the final
     Q4X v1 checkpoint.

CRITICAL: Always run under `flock /tmp/q4x-gpu.lock` on .102 (and respect GPU power limits)!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from typing import Dict, List

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer,
    Qwen4MoeTextRotaryEmbedding,
    create_compression_mask,
    create_recurrent_attention_mask,
)

from calibrate import balanced_gpu_split, build_calibration_tokens
from quantize_trellis import (
    discover_source_tensors,
    get_bit_plan,
    quantize_and_pack_model,
    quantize_experts_trellis,
)
from qwen4_stream import ShardedSafetensorsStore, _PrecomputedPleEmbedding


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="BF16 safetensors model directory")
    ap.add_argument("--calib-tokens", default="~/ai/qwen4/quants/hessians/calib_tokens.pt")
    ap.add_argument("--cache-dir", required=True, help="Directory for cached EXL3 layer tiles")
    ap.add_argument("--rank-out", required=True, help="Output path for expert-rank.json")
    ap.add_argument("--out", required=True, help="Output .q4x checkpoint path")
    ap.add_argument("--plan", default="trellis_backhalf_int5.2")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--sigma-reg", type=float, default=0.5)
    ap.add_argument("--alpha-shrink", type=float, default=256.0)
    ap.add_argument("--codebook", default="mul1", choices=["mul1", "mcg"])
    ap.add_argument("--mtp-bpw", type=float, default=5.0)
    ap.add_argument("--num-seqs", type=int, default=64)
    ap.add_argument("--seq-len", type=int, default=1024)
    args = ap.parse_args()

    src_dir = os.path.expanduser(args.src)
    cache_dir = os.path.expanduser(args.cache_dir)
    rank_out = os.path.expanduser(args.rank_out)
    out_path = os.path.expanduser(args.out)
    calib_path = os.path.expanduser(args.calib_tokens)
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(os.path.dirname(rank_out), exist_ok=True)

    device = torch.device(args.device)
    t0 = time.time()

    seqs_ids = build_calibration_tokens(
        src_dir, num_seqs=args.num_seqs, seq_len=args.seq_len, cache_path=calib_path
    )
    total_tokens = args.num_seqs * args.seq_len

    store = ShardedSafetensorsStore(src_dir)
    cfg = store.text_config
    num_layers = int(cfg.num_hidden_layers)
    num_experts = int(cfg.num_experts)
    hidden_size = int(cfg.hidden_size)
    inter_size = int(cfg.moe_intermediate_size)
    plan = get_bit_plan(args.plan, num_layers)
    name_to_shard, _ = discover_source_tensors(src_dir)

    print(
        f"[stream_quant] src={src_dir} plan={args.plan} alpha={args.alpha_shrink} "
        f"sigma_reg={args.sigma_reg} device={device}",
        flush=True,
    )

    embed_w = store.load_tensor("model.language_model.embed_tokens.weight", device="cpu")
    states: List[torch.Tensor] = [
        F.embedding(ids.long().view(1, -1), embed_w).repeat(1, 1, cfg.hc_count).contiguous()
        for ids in seqs_ids
    ]
    del embed_w
    gc.collect()

    print("[stream_quant] Gathering Layer-1 lossless BF16 PLE embeddings...", flush=True)
    ple_embs = store.gather_ple_embeddings(seqs_ids, layer_idx=1)
    rotary = Qwen4MoeTextRotaryEmbedding(config=cfg).to(device)
    rank_layers: List[Dict] = []

    with torch.no_grad():
        for layer_idx in range(num_layers):
            lt0 = time.time()
            k_gu, k_dn = plan[layer_idx]
            k2_gu, k2_dn = int(round(k_gu * 2)), int(round(k_dn * 2))
            gu_path = os.path.join(cache_dir, f"L{layer_idx:02d}_gu_k2_{k2_gu}.safetensors")
            dn_path = os.path.join(cache_dir, f"L{layer_idx:02d}_dn_k2_{k2_dn}.safetensors")
            need_gu = not os.path.exists(gu_path)
            need_dn = not os.path.exists(dn_path)
            need_hess = need_gu or need_dn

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

            if need_hess:
                H1 = torch.zeros((num_experts, hidden_size, hidden_size), dtype=torch.float32, device=device)
                H2 = torch.zeros((num_experts, inter_size, inter_size), dtype=torch.float32, device=device)
                H1_shared = torch.zeros((hidden_size, hidden_size), dtype=torch.float32, device=device)
                H2_shared = torch.zeros((inter_size, inter_size), dtype=torch.float32, device=device)
            counts = torch.zeros(num_experts, dtype=torch.long, device=device)
            weight_sum = torch.zeros(num_experts, dtype=torch.float64, device=device)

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
                mlp_inputs_cpu.append(x_mlp.squeeze(0).cpu())
                hyper_inputs_cpu.append(mlp_hyper_in.squeeze(0).cpu())
                inj_weights_cpu.append(mlp_inj_w.squeeze(0).cpu())
                del h, x_attn, hyper_in, inj_w, attn_out, x_mlp, mlp_hyper_in, mlp_inj_w, pos_emb, attn_mask, conv_mask

            if layer_idx == 1:
                del ple_embs
                ple_embs = []

            chunk_seqs = 16
            gate_up_w = layer.mlp.experts.gate_up_proj
            down_w = layer.mlp.experts.down_proj
            act_fn = layer.mlp.experts.act_fn

            for cs in range(0, len(seqs_ids), chunk_seqs):
                ce = min(cs + chunk_seqs, len(seqs_ids))
                x_flat = torch.cat(mlp_inputs_cpu[cs:ce], dim=0).to(device=device, dtype=torch.bfloat16)
                t_len = x_flat.shape[0]

                shared_out = layer.mlp.shared_expert(x_flat)
                shared_out = F.sigmoid(layer.mlp.shared_expert_gate(x_flat)) * shared_out
                _, routing_weights, selected_experts = layer.mlp.gate(x_flat)

                if need_hess:
                    xf = x_flat.float()
                    H1_shared.addmm_(xf.t(), xf)
                    del xf

                flat_exp = selected_experts.reshape(-1)
                flat_w = routing_weights.reshape(-1)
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
                    x_e = x_flat.index_select(0, tok_idx)

                    gu = F.linear(x_e, gate_up_w[e])
                    gate, up = gu.chunk(2, dim=-1)
                    z_e = act_fn(gate) * up
                    y_e = F.linear(z_e, down_w[e])

                    if need_hess:
                        xe_f = x_e.float()
                        ze_f = z_e.float()
                        H1[e].addmm_(xe_f.t(), xe_f)
                        H2[e].addmm_(ze_f.t(), ze_f)
                        H2_shared.addmm_(ze_f.t(), ze_f)

                    moe_out.index_add_(0, tok_idx, (y_e * w_e.unsqueeze(-1)).to(moe_out.dtype))

                comb = (moe_out + shared_out).cpu()
                pos = 0
                for seq_i in range(cs, ce):
                    slen = int(seqs_ids[seq_i].shape[0])
                    m_out = comb[pos : pos + slen]
                    pos += slen
                    h_new = hyper_inputs_cpu[seq_i] + (
                        m_out.unsqueeze(-2) * inj_weights_cpu[seq_i].unsqueeze(-1)
                    ).flatten(-2)
                    states[seq_i] = h_new.unsqueeze(0).contiguous()

                del x_flat, shared_out, routing_weights, selected_experts, moe_out, comb

            del mlp_inputs_cpu, hyper_inputs_cpu, inj_weights_cpu

            counts_cpu = counts.cpu()
            counts_list = counts_cpu.tolist()
            wsum_list = weight_sum.cpu().tolist()
            tot_hits = sum(counts_list)
            probs = [c / max(tot_hits, 1) for c in counts_list]
            entropy = -sum(p * math.log(p) for p in probs if p > 0) / math.log(num_experts)

            layer_type = layer.layer_type
            del layer, counts, weight_sum
            torch.cuda.empty_cache()

            # Build empirical-Bayes shrunk Hessians in CPU RAM, free GPU VRAM, then quantize!
            st_gu: Dict = {}
            st_dn: Dict = {}
            if need_hess:
                denom = (counts_cpu.float() + args.alpha_shrink).view(-1, 1, 1)
                H1_sh = (H1_shared.cpu() / max(float(total_tokens), 1.0)).unsqueeze(0)
                H2_sh = (H2_shared.cpu() / max(float(tot_hits), 1.0)).unsqueeze(0)
                H1_eff = (H1.cpu() + args.alpha_shrink * H1_sh) / denom if need_gu else None
                H2_eff = (H2.cpu() + args.alpha_shrink * H2_sh) / denom if need_dn else None
                del H1, H2, H1_shared, H2_shared, H1_sh, H2_sh
                torch.cuda.empty_cache()

                if need_gu:
                    gu_name = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
                    with safe_open(name_to_shard[gu_name], framework="pt", device="cpu") as sf:
                        W_gu = sf.get_tensor(gu_name)
                    tr_gu, su_gu, sv_gu, st_gu, _ = quantize_experts_trellis(
                        W_gu, H1_eff, bpw=k_gu, devices=[device],
                        sigma_reg=args.sigma_reg, batch_size=32, codebook=args.codebook,
                    )
                    assert st_gu["mean_proxy"] < 0.005 and st_gu["max_proxy"] < 0.03, f"Corrupt L{layer_idx:02d} gu: {st_gu}"
                    save_file(
                        {"trellis": tr_gu.contiguous(), "suh": su_gu.contiguous(), "svh": sv_gu.contiguous()},
                        gu_path + ".tmp",
                        metadata={"stats": json.dumps(st_gu)},
                    )
                    os.replace(gu_path + ".tmp", gu_path)
                    del W_gu, tr_gu, su_gu, sv_gu, H1_eff
                    gc.collect()

                if need_dn:
                    dn_name = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
                    with safe_open(name_to_shard[dn_name], framework="pt", device="cpu") as sf:
                        W_dn = sf.get_tensor(dn_name)
                    tr_dn, su_dn, sv_dn, st_dn, _ = quantize_experts_trellis(
                        W_dn, H2_eff, bpw=k_dn, devices=[device],
                        sigma_reg=args.sigma_reg, batch_size=64, codebook=args.codebook,
                    )
                    assert st_dn["mean_proxy"] < 0.005 and st_dn["max_proxy"] < 0.03, f"Corrupt L{layer_idx:02d} dn: {st_dn}"
                    save_file(
                        {"trellis": tr_dn.contiguous(), "suh": su_dn.contiguous(), "svh": sv_dn.contiguous()},
                        dn_path + ".tmp",
                        metadata={"stats": json.dumps(st_dn)},
                    )
                    os.replace(dn_path + ".tmp", dn_path)
                    del W_dn, tr_dn, su_dn, sv_dn, H2_eff
                    gc.collect()

            g0_50, g1_50, f0_50, f1_50 = balanced_gpu_split(counts_list, 128)
            g0_48, g1_48, f0_48, f1_48 = balanced_gpu_split(counts_list, 122)
            rank_order = sorted(range(num_experts), key=lambda e: (-counts_list[e], e))
            rank_layers.append(
                {
                    "layer": layer_idx,
                    "layer_type": layer_type,
                    "total_hits": tot_hits,
                    "min_hits": min(counts_list),
                    "max_hits": max(counts_list),
                    "zero_hit_experts": sum(1 for c in counts_list if c == 0),
                    "norm_entropy": round(entropy, 5),
                    "counts": counts_list,
                    "weight_sum": [round(w, 4) for w in wsum_list],
                    "rank_order": rank_order,
                    "split_50_50": {
                        "gpu0": g0_50, "gpu1": g1_50,
                        "gpu0_traffic_frac": round(f0_50, 6), "gpu1_traffic_frac": round(f1_50, 6),
                    },
                    "split_48_52": {
                        "gpu0": g0_48, "gpu1": g1_48,
                        "gpu0_traffic_frac": round(f0_48, 6), "gpu1_traffic_frac": round(f1_48, 6),
                    },
                }
            )
            print(
                f"[stream_quant] L{layer_idx:02d} ({time.time()-lt0:5.1f}s) "
                f"gu={k_gu:.1f}(p={st_gu.get('mean_proxy', -1):.6f}) "
                f"dn={k_dn:.1f}(p={st_dn.get('mean_proxy', -1):.6f}) "
                f"H_ent={entropy:.4f}",
                flush=True,
            )

    rank_doc = {
        "model": os.path.basename(src_dir),
        "num_layers": num_layers,
        "num_experts": num_experts,
        "num_experts_per_tok": int(cfg.num_experts_per_tok),
        "calibration_tokens": total_tokens,
        "num_seqs": args.num_seqs,
        "seq_len": args.seq_len,
        "elapsed_seconds": round(time.time() - t0, 1),
        "layers": [rl["rank_order"] for rl in rank_layers],
        "counts": [rl["counts"] for rl in rank_layers],
        "details": rank_layers,
    }
    with open(rank_out + ".tmp", "w", encoding="utf-8") as f:
        json.dump(rank_doc, f, indent=2)
    os.replace(rank_out + ".tmp", rank_out)
    print(f"[stream_quant] Wrote {rank_out}; packing final checkpoint {out_path}...", flush=True)

    # All 40 layers are now cached; quantize_and_pack_model handles MTP + final 64B-aligned Q4X pack!
    quantize_and_pack_model(
        src_dir=src_dir,
        hess_dir="/nonexistent-cached",
        cache_dir=cache_dir,
        out_path=out_path,
        plan_name=args.plan,
        devices=[device],
        mtp_bpw=args.mtp_bpw,
        sigma_reg=args.sigma_reg,
        alpha_shrink=args.alpha_shrink,
        codebook=args.codebook,
    )


if __name__ == "__main__":
    main()
