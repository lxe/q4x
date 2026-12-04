#!/usr/bin/env python3
"""Empirical KL divergence & top-1 agreement sensitivity ablation harness against BF16 teacher_eval.bin.

Evaluates the exact Pareto frontier of `(format, VRAM GB, free KV headroom, KL vs BF16, top-1)`:
  1. Dense sensitivity (against exact BF16 teacher_eval.bin):
     - `bf16_sanity`: exact BF16 forward (verifies KL ~ 0.0000, top-1 ~ 100.0%)
     - `dense_q8_all`: GDN + QSA + Shared + lm_head in Q8_0 (in_proj_a/b BF16)
     - `dense_q8_with_ab`: also quantize linear_attn.in_proj_a/b to Q8_0 (tests sensitivity!)
     - `dense_q8_bf16_head`: GDN + QSA + Shared in Q8_0, lm_head in BF16 (tests lm_head sensitivity!)
  2. Full-model Routed Expert Pareto sweep (with winning dense config):
     - `profile_a_bf16dense_q8exp`: BF16 dense + Q8_0 experts
     - `profile_a_q8`: Q8_0 dense + Q8_0 experts (exact `qwen4-q8.q4x`!)
     - `trellis_6.0`: Q8_0 dense + EXL3/Trellis 6.0 bpw (`mul1`) experts
     - `trellis_5.0`: Q8_0 dense + EXL3/Trellis 5.0 bpw (`mul1`) experts
     - `trellis_mixed_5.0`: Q8_0 dense + Sensitivity-allocated mixed EXL3/Trellis (~5.07 bpw: 6.0 on L0-3 & L36-39, 4.5 gu / 5.5 dn on middle!)
     - `trellis_4.5`: Q8_0 dense + EXL3/Trellis 4.5 bpw (`mul1`) experts
     - `gptq_had_int4`: Q8_0 dense + GPTQ + Hadamard-128 INT4_G128 (4.25 bpw) experts

CRITICAL: Always run under `flock /tmp/q4x-gpu.lock` on .102!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from q4x_io import Q4xReader, dequantize_q8_0, quantize_q8_0
from quantize_trellis import (
    avg_plan_bpw,
    dequant_trellis_batch,
    get_bit_plan,
    load_layer_hessians,
    quantize_experts_gptq_int4_had,
    quantize_experts_trellis,
)
from qwen4_stream import (
    ShardedSafetensorsStore,
    compute_kl_and_top1,
    load_teacher_eval,
    run_streamed_forward,
)


def fake_q8_0_gpu(w: torch.Tensor) -> torch.Tensor:
    """Exact bit-identical Q8_0 roundtrip on GPU (f16 d = amax/127, i8 round clamp -127..127)."""
    orig_dtype = w.dtype
    orig_shape = w.shape
    assert orig_shape[-1] % 32 == 0
    x = w.detach().float().reshape(-1, 32)
    d = (x.abs().amax(dim=1, keepdim=True) / 127.0).half().float()
    inv_d = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(x * inv_d).clamp(-127, 127)
    return (q * d).reshape(orig_shape).to(orig_dtype)


def apply_dense_q8_0(layer: torch.nn.Module, include_ab: bool = False, include_hc: bool = False) -> None:
    """In-place Q8_0 roundtrip on Tier-1 dense projections of one decoder layer."""
    if getattr(layer, "layer_type", None) == "linear_attention":
        la = layer.linear_attn
        la.in_proj_qkv.weight.data.copy_(fake_q8_0_gpu(la.in_proj_qkv.weight.data))
        la.in_proj_z.weight.data.copy_(fake_q8_0_gpu(la.in_proj_z.weight.data))
        la.out_proj.weight.data.copy_(fake_q8_0_gpu(la.out_proj.weight.data))
        if include_ab:
            la.in_proj_a.weight.data.copy_(fake_q8_0_gpu(la.in_proj_a.weight.data))
            la.in_proj_b.weight.data.copy_(fake_q8_0_gpu(la.in_proj_b.weight.data))
    else:
        sa = layer.self_attn
        sa.q_proj.weight.data.copy_(fake_q8_0_gpu(sa.q_proj.weight.data))
        sa.k_proj.weight.data.copy_(fake_q8_0_gpu(sa.k_proj.weight.data))
        sa.v_proj.weight.data.copy_(fake_q8_0_gpu(sa.v_proj.weight.data))
        sa.o_proj.weight.data.copy_(fake_q8_0_gpu(sa.o_proj.weight.data))
    se = layer.mlp.shared_expert
    se.gate_proj.weight.data.copy_(fake_q8_0_gpu(se.gate_proj.weight.data))
    se.up_proj.weight.data.copy_(fake_q8_0_gpu(se.up_proj.weight.data))
    se.down_proj.weight.data.copy_(fake_q8_0_gpu(se.down_proj.weight.data))
    if include_hc:
        for hc in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
            hc.input_mix_weight_down.weight.data.copy_(fake_q8_0_gpu(hc.input_mix_weight_down.weight.data))
            hc.input_mix_weight_up.weight.data.copy_(fake_q8_0_gpu(hc.input_mix_weight_up.weight.data))


def estimate_vram_gb(dense_q8: bool, lm_head_q8: bool, expert_bpw: float, mtp_in_vram: bool = True) -> Tuple[float, float, str]:
    """Compute exact VRAM footprint on .102 (46.4 GB usable across 2x RTX 3090), free KV headroom, max FP8 KV ctx."""
    # Tier 0 BF16 in VRAM: HC 0.686 + routers 0.042 + indexer 0.026 + PLE proj 0.042 + norms/conv/ab 0.010 + MTP dense 0.107
    tier0 = 0.913 if mtp_in_vram else 0.806
    # Tier 1 dense (GDN + QSA + Shared): BF16 = 2.820 GB, Q8_0 = 1.503 GB
    tier1_body = 1.503 if dense_q8 else 2.820
    # lm_head: BF16 = 1.017 GB, Q8_0 = 0.540 GB (+ 0.088 GB 40K draft head when speculating)
    head = 0.540 if lm_head_q8 else 1.017
    # Routed experts: 32.212B params (+ 0.805B MTP experts)
    # Note: Trellis suh/svh adds ~0.04 bpw overhead; Q8_0 is 8.50 bpw; INT4_G128 is 4.125 bpw (+0.02 suh)
    exp_params_b = 32.212 + (0.805 if mtp_in_vram else 0.0)
    experts_gb = exp_params_b * (expert_bpw / 8.0)
    # DFlash2 (0.42–0.55 GB) + CUDA runtime / scratch overhead (~0.8 GB)
    total_vram = tier0 + tier1_body + head + experts_gb
    usable = 46.4
    free_kv = max(0.0, usable - total_vram)
    # FP8 KV + Indexer K = 1.15 GB / 100K tokens (11.5 GB at 1M context)
    max_k = int((free_kv / 1.15) * 100)
    ctx_str = "1M+" if max_k >= 1024 else f"~{max_k}K"
    return round(total_vram, 2), round(free_kv, 2), ctx_str


def eval_candidate(
    name: str,
    store: ShardedSafetensorsStore,
    tseqs: List[Any],
    device: torch.device,
    layer_hook: Optional[Callable[[int, torch.nn.Module], None]],
    lm_head_transform: Optional[Callable[[torch.Tensor], torch.Tensor]],
    vram_tuple: Tuple[float, float, str],
    extra_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    t0 = time.time()
    seqs_ids = [torch.from_numpy(s.input_ids) for s in tseqs]
    logits_list = run_streamed_forward(
        store=store,
        seqs_ids=seqs_ids,
        device=device,
        layer_hook=layer_hook,
        collect_logits=True,
        lm_head_transform=lm_head_transform,
        verbose=False,
    )
    assert logits_list is not None

    per_seq: Dict[str, Dict[str, float]] = {}
    tot_pos = 0
    kl_wsum = 0.0
    top1_wsum = 0.0
    nll_wsum = 0.0

    for s, logits_cpu in zip(tseqs, logits_list):
        m = compute_kl_and_top1(logits_cpu.to(device), s.topk_ids, s.topk_logprobs)
        per_seq[s.name] = {k: round(v, 6) if isinstance(v, float) else v for k, v in m.items()}
        p = m["positions"]
        tot_pos += p
        kl_wsum += m["kl"] * p
        top1_wsum += m["top1"] * p
        nll_wsum += m["nll_top1"] * p

    mean_kl = kl_wsum / tot_pos
    mean_top1 = top1_wsum / tot_pos
    mean_nll = nll_wsum / tot_pos
    elapsed = round(time.time() - t0, 1)

    res = {
        "name": name,
        "vram_gb": vram_tuple[0],
        "free_vram_gb": vram_tuple[1],
        "max_fp8_kv_ctx": vram_tuple[2],
        "mean_kl": round(mean_kl, 6),
        "mean_top1": round(mean_top1, 6),
        "mean_nll_top1": round(mean_nll, 6),
        "total_positions": tot_pos,
        "elapsed_s": elapsed,
        "per_seq": per_seq,
    }
    if extra_meta:
        res.update(extra_meta)

    print(
        f"[ablate] {name:28s} | VRAM={vram_tuple[0]:5.2f} GB (free {vram_tuple[1]:5.2f} GB, {vram_tuple[2]:>5s}) | "
        f"KL={mean_kl:.6f} | top1={mean_top1*100:6.2f}% | NLL={mean_nll:.4f} ({elapsed}s)",
        flush=True,
    )
    return res


def ensure_trellis_layer(
    layer_idx: int,
    W_gu: torch.Tensor,
    W_dn: torch.Tensor,
    k_gu: float,
    k_dn: float,
    hess_dir: str,
    cache_root: str,
    devices: List[torch.device],
    sigma_reg: float = 0.025,
    alpha_shrink: float = 32.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load or quantize layer `layer_idx` experts at `(k_gu, k_dn)` and return dequantized BF16 tensors on `devices[0]`."""
    k2_gu, k2_dn = int(round(k_gu * 2)), int(round(k_dn * 2))
    os.makedirs(cache_root, exist_ok=True)
    # Key cache per individual (layer, role, k2) so mixed plans REUSE uniform 6.0 / 5.5 / 5.0 / 4.5 layers with ZERO duplicate work!
    gu_path = os.path.join(cache_root, f"L{layer_idx:02d}_gu_k2_{k2_gu}.safetensors")
    dn_path = os.path.join(cache_root, f"L{layer_idx:02d}_dn_k2_{k2_dn}.safetensors")
    dev0 = devices[0]

    need_gu = not os.path.exists(gu_path)
    need_dn = not os.path.exists(dn_path)
    if need_gu or need_dn:
        H1_eff, H2_eff, _ = load_layer_hessians(os.path.join(hess_dir, f"L{layer_idx:02d}.pt"), alpha_shrink=alpha_shrink)
        if need_gu:
            tr, su, sv, st, wq_gu = quantize_experts_trellis(
                W_gu.cpu(), H1_eff, bpw=k_gu, devices=[dev0], sigma_reg=sigma_reg, batch_size=32, return_dequant=True
            )
            save_file({"trellis": tr.contiguous(), "suh": su.contiguous(), "svh": sv.contiguous()}, gu_path + ".tmp", metadata={"stats": json.dumps(st)})
            os.replace(gu_path + ".tmp", gu_path)
        else:
            wq_gu = None
        if need_dn:
            tr, su, sv, st, wq_dn = quantize_experts_trellis(
                W_dn.cpu(), H2_eff, bpw=k_dn, devices=[dev0], sigma_reg=sigma_reg, batch_size=64, return_dequant=True
            )
            save_file({"trellis": tr.contiguous(), "suh": su.contiguous(), "svh": sv.contiguous()}, dn_path + ".tmp", metadata={"stats": json.dumps(st)})
            os.replace(dn_path + ".tmp", dn_path)
        else:
            wq_dn = None
        del H1_eff, H2_eff
        gc.collect()
        print(f"    [trellis-quant] L{layer_idx:02d} gu={k_gu:.1f} dn={k_dn:.1f} cached", flush=True)
    else:
        wq_gu, wq_dn = None, None

    if wq_gu is None:
        with safe_open(gu_path, framework="pt", device="cpu") as sf:
            wq_gu = dequant_trellis_batch(sf.get_tensor("trellis"), sf.get_tensor("suh"), sf.get_tensor("svh"), k2=k2_gu, device=dev0)
    if wq_dn is None:
        with safe_open(dn_path, framework="pt", device="cpu") as sf:
            wq_dn = dequant_trellis_batch(sf.get_tensor("trellis"), sf.get_tensor("suh"), sf.get_tensor("svh"), k2=k2_dn, device=dev0)
    return wq_gu, wq_dn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="~/ai/qwen4/Qwen4-35B-A3B")
    ap.add_argument("--teacher", default="~/ai/qwen4/fixtures/teacher_eval.bin")
    ap.add_argument("--hess-dir", default="~/ai/qwen4/quants/hessians")
    ap.add_argument("--cache-dir", default="~/ai/qwen4/quants/trellis_tiles")
    ap.add_argument("--out-json", default="~/ai/qwen4/quants/ablation_pareto.json")
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument(
        "--runs",
        default="bf16_sanity,dense_q8_all,dense_q8_with_ab,dense_q8_bf16_head,profile_a_bf16dense_q8exp,profile_a_q8,trellis_6.0,trellis_5.0,trellis_mixed_5.0,trellis_4.5,gptq_had_int4",
        help="Comma-separated list of ablation configs to run",
    )
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--alpha-shrink", type=float, default=32.0)
    args = ap.parse_args()

    src_dir = os.path.expanduser(args.src)
    teacher_path = os.path.expanduser(args.teacher)
    hess_dir = os.path.expanduser(args.hess_dir)
    cache_dir = os.path.expanduser(args.cache_dir)
    out_json = os.path.expanduser(args.out_json)
    devices = [torch.device(d.strip()) for d in args.devices.split(",") if d.strip()]
    dev0 = devices[0]

    meta, tseqs = load_teacher_eval(teacher_path)
    print(
        f"[ablate] Loaded teacher_eval.bin: {meta['num_seqs']} seqs, topk={meta['topk']}, "
        f"total_scored_pos={sum(len(s.input_ids)-1 for s in tseqs)}",
        flush=True,
    )
    store = ShardedSafetensorsStore(src_dir)

    # Load previous results if resuming so we accumulate the full table
    results: List[Dict[str, Any]] = []
    done_names = set()
    if os.path.exists(out_json):
        prev = json.load(open(out_json))
        results = prev.get("results", [])
        done_names = {r["name"] for r in results}

    run_list = [r.strip() for r in args.runs.split(",") if r.strip()]

    def save_results() -> None:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json + ".tmp", "w") as f:
            json.dump({"teacher": meta, "results": results}, f, indent=2)
        os.replace(out_json + ".tmp", out_json)

    for run in run_list:
        if run in done_names:
            print(f"[ablate] skipping already-recorded {run}", flush=True)
            continue

        if run == "bf16_sanity":
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=None, lm_head_transform=None,
                vram_tuple=estimate_vram_gb(False, False, 16.0),
                extra_meta={"dense": "BF16", "experts": "BF16", "avg_expert_bpw": 16.0},
            )
        elif run == "dense_q8_all":
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=lambda l, m: apply_dense_q8_0(m, include_ab=False),
                lm_head_transform=fake_q8_0_gpu,
                vram_tuple=estimate_vram_gb(True, True, 16.0),
                extra_meta={"dense": "Q8_0 (ab=BF16)", "experts": "BF16", "avg_expert_bpw": 16.0},
            )
        elif run == "dense_q8_with_ab":
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=lambda l, m: apply_dense_q8_0(m, include_ab=True),
                lm_head_transform=fake_q8_0_gpu,
                vram_tuple=estimate_vram_gb(True, True, 16.0),
                extra_meta={"dense": "Q8_0 (ab=Q8_0)", "experts": "BF16", "avg_expert_bpw": 16.0},
            )
        elif run == "dense_q8_with_hc":
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=lambda l, m: apply_dense_q8_0(m, include_ab=False, include_hc=True),
                lm_head_transform=fake_q8_0_gpu,
                vram_tuple=estimate_vram_gb(True, True, 16.0),
                extra_meta={"dense": "Q8_0 (ab=BF16, hc=Q8_0)", "experts": "BF16", "avg_expert_bpw": 16.0},
            )
        elif run == "dense_q8_bf16_head":
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=lambda l, m: apply_dense_q8_0(m, include_ab=False),
                lm_head_transform=None,
                vram_tuple=estimate_vram_gb(True, False, 16.0),
                extra_meta={"dense": "Q8_0 (head=BF16)", "experts": "BF16", "avg_expert_bpw": 16.0},
            )
        elif run == "profile_a_bf16dense_q8exp":
            def hook_a0(l, m):
                m.mlp.experts.gate_up_proj.data.copy_(fake_q8_0_gpu(m.mlp.experts.gate_up_proj.data))
                m.mlp.experts.down_proj.data.copy_(fake_q8_0_gpu(m.mlp.experts.down_proj.data))
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=hook_a0, lm_head_transform=None,
                vram_tuple=estimate_vram_gb(False, False, 8.50),
                extra_meta={"dense": "BF16", "experts": "Q8_0 (8.5 bpw)", "avg_expert_bpw": 8.50},
            )
        elif run == "profile_a_q8":
            def hook_a1(l, m):
                apply_dense_q8_0(m, include_ab=False)
                m.mlp.experts.gate_up_proj.data.copy_(fake_q8_0_gpu(m.mlp.experts.gate_up_proj.data))
                m.mlp.experts.down_proj.data.copy_(fake_q8_0_gpu(m.mlp.experts.down_proj.data))
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=hook_a1, lm_head_transform=fake_q8_0_gpu,
                vram_tuple=estimate_vram_gb(True, True, 8.50),
                extra_meta={"dense": "Q8_0 (ab=BF16)", "experts": "Q8_0 (8.5 bpw)", "avg_expert_bpw": 8.50},
            )
        elif run.startswith("trellis_"):
            plan = get_bit_plan(run, 40)
            abpw = avg_plan_bpw(plan)
            # Effective bpw including suh+svh f16 scales (~0.025 bpw)
            eff_bpw = abpw + 0.025
            def make_trellis_hook(pl):
                def hook_t(l, m):
                    apply_dense_q8_0(m, include_ab=False)
                    k_gu, k_dn = pl[l]
                    wq_gu, wq_dn = ensure_trellis_layer(
                        l, m.mlp.experts.gate_up_proj.data, m.mlp.experts.down_proj.data,
                        k_gu, k_dn, hess_dir, cache_dir, devices,
                        sigma_reg=args.sigma_reg, alpha_shrink=args.alpha_shrink,
                    )
                    m.mlp.experts.gate_up_proj.data.copy_(wq_gu)
                    m.mlp.experts.down_proj.data.copy_(wq_dn)
                return hook_t
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=make_trellis_hook(plan), lm_head_transform=fake_q8_0_gpu,
                vram_tuple=estimate_vram_gb(True, True, eff_bpw),
                extra_meta={"dense": "Q8_0 (ab=BF16)", "experts": f"EXL3 {run} ({abpw:.2f} bpw)", "avg_expert_bpw": round(abpw, 3)},
            )
        elif run == "gptq_had_int4":
            def hook_gptq(l, m):
                apply_dense_q8_0(m, include_ab=False)
                H1_eff, H2_eff, _ = load_layer_hessians(os.path.join(hess_dir, f"L{l:02d}.pt"), alpha_shrink=args.alpha_shrink)
                wq_gu, _ = quantize_experts_gptq_int4_had(m.mlp.experts.gate_up_proj.data, H1_eff, device=dev0)
                wq_dn, _ = quantize_experts_gptq_int4_had(m.mlp.experts.down_proj.data, H2_eff, device=dev0)
                m.mlp.experts.gate_up_proj.data.copy_(wq_gu)
                m.mlp.experts.down_proj.data.copy_(wq_dn)
                del H1_eff, H2_eff, wq_gu, wq_dn
            r = eval_candidate(
                run, store, tseqs, dev0,
                layer_hook=hook_gptq, lm_head_transform=fake_q8_0_gpu,
                vram_tuple=estimate_vram_gb(True, True, 4.15),
                extra_meta={"dense": "Q8_0 (ab=BF16)", "experts": "GPTQ+Had128 INT4_G128 (4.15 bpw)", "avg_expert_bpw": 4.15},
            )
        else:
            raise ValueError(f"Unknown ablation run: {run}")

        results.append(r)
        done_names.add(run)
        save_results()

    print("\n=== EMPIRICAL PARETO TABLE (vs BF16 teacher_eval.bin, 7,418 pos) ===")
    print(f"| {'Config':26s} | {'VRAM GB':>7s} | {'Free KV':>7s} | {'FP8 Ctx':>7s} | {'KL vs BF16':>10s} | {'Top-1 %':>7s} | {'NLL':>6s} |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['name']:26s} | {r['vram_gb']:7.2f} | {r['free_vram_gb']:7.2f} | {r['max_fp8_kv_ctx']:>7s} | "
            f"{r['mean_kl']:10.6f} | {r['mean_top1']*100:6.2f}% | {r['mean_nll_top1']:6.4f} |"
        )


if __name__ == "__main__":
    main()
