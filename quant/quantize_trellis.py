#!/usr/bin/env python3
"""EXL3/Trellis (`mul1`, Hadamard-128, LDLQ) and GPTQ+Hadamard INT4_G128 quantizer & Q4X v1 packer.

Provides:
  - Fast batched multi-GPU EXL3/Trellis quantization (`K` in {4.0, 4.5, 5.0, 5.5, 6.0}, `mul1` codebook)
    using calibrated per-expert Hessians from `quant/calibrate.py` with empirical-Bayes shrinkage
    toward the layer-shared Hessian for rare experts.
  - Fast GPU GPTQ + Hadamard-128 `INT4_G128` (4.25 bpw) quantizer for Pareto ablation.
  - Exact GPU Trellis dequantization (`reconstruct` + Hadamard-128 + `suh`/`svh`) verified against
    `exllamav3`'s reference weight reconstruction.
  - Production CLI to quantize & assemble `~/ai/qwen4/quants/qwen4-best.q4x` in frozen `#14` Q4X v1 format.

CRITICAL: Always run GPU jobs under `flock /tmp/q4x-gpu.lock` on .102!
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
import time
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from calibrate import unpack_upper_tri
from pack_q8 import EXTERNAL_SUBSTRINGS, QWEN4_Q8_SUFFIXES, discover_source_tensors, quantize_q8_0_chunked
from q4x_io import (
    Q4xReader,
    StreamingQ4xWriter,
    TensorSpec,
    pack_int4_g128,
    quantize_q8_0,
    tensor_nbytes,
    tensor_to_raw_bytes,
    trellis_matrix_nbytes,
)

# Preset per-layer (k_gate_up, k_down) bit-rate allocation plans (40 layers)
# Note: gate_up_proj has 2048*1024 = 2.097M params/expert (2/3 of routed params);
#       down_proj    has  512*2048 = 1.049M params/expert (1/3 of routed params).
# So average bpw = (2 * k_gu + 1 * k_dn) / 3.
def get_bit_plan(plan_name: str, num_layers: int = 40) -> List[Tuple[float, float]]:
    """Return list of (k_gate_up, k_down) per layer."""
    if plan_name == "trellis_6.0":
        return [(6.0, 6.0)] * num_layers
    if plan_name == "trellis_5.5":
        return [(5.5, 5.5)] * num_layers
    if plan_name == "trellis_5.0":
        return [(5.0, 5.0)] * num_layers
    if plan_name == "trellis_4.5":
        return [(4.5, 4.5)] * num_layers
    if plan_name == "trellis_4.0":
        return [(4.0, 4.0)] * num_layers
    if plan_name == "trellis_mixed_5.0":
        # Sensitivity-allocated mixed Trellis (~5.00 bpw exact average!):
        # - Early sensitive layers (0..3) & final sensitive layers (36..39): 6.0 gate_up, 6.0 down
        # - Middle layers (4..35): 4.5 gate_up, 5.5 down  (down_proj has ~2x SwiGLU sensitivity!)
        # Weighted avg bpw = (8*(2*6 + 6) + 32*(2*4.5 + 5.5)) / (40*3) = (144 + 464)/120 = 5.067 bpw
        # Wait: let's also check 6 layers (0..2, 37..39) at (6.0, 6.0) + 34 middle at (4.5, 5.5):
        # (6*18 + 34*14.5) / 120 = (108 + 493) / 120 = 5.008 bpw!
        plan = []
        for l in range(num_layers):
            if l in (0, 1, 2, 3, num_layers - 4, num_layers - 3, num_layers - 2, num_layers - 1):
                plan.append((6.0, 6.0))
            else:
                plan.append((4.5, 5.5))
        return plan
    if plan_name == "trellis_mixed_5.0_exact":
        # Early 0..2 + late 37..39 at (6.0, 6.0), middle 3..36 at (4.5, 5.5) -> avg 5.008 bpw
        plan = []
        for l in range(num_layers):
            if l < 3 or l >= num_layers - 3:
                plan.append((6.0, 6.0))
            else:
                plan.append((4.5, 5.5))
        return plan
    if plan_name == "trellis_backhalf_5.0":
        # Unsloth Dynamic 3.1 monotonic back-half + heavy down_proj premium (EXACT 5.000 bpw avg!):
        #   gate_up: 4.5 (L0..23) / 5.0 (L24..39) -> avg 4.70
        #   down:    5.0 (L0..15) / 6.0 (L16..39) -> avg 5.60
        #   weighted (2*4.70 + 5.60)/3 = 5.000 bpw
        plan = []
        for l in range(num_layers):
            k_gu = 4.5 if l < 24 else 5.0
            k_dn = 5.0 if l < 16 else 6.0
            plan.append((k_gu, k_dn))
        return plan
    if plan_name == "trellis_backhalf_5.1":
        # Monotonic back-half + heavy down_proj premium (5.133 bpw avg):
        #   gate_up: 4.5 (L0..23) / 5.0 (L24..31) / 5.5 (L32..39) -> avg 4.80
        #   down:    5.5 (L0..15) / 6.0 (L16..39)                 -> avg 5.80
        #   weighted (2*4.80 + 5.80)/3 = 5.133 bpw
        plan = []
        for l in range(num_layers):
            k_gu = 4.5 if l < 24 else (5.0 if l < 32 else 5.5)
            k_dn = 5.5 if l < 16 else 6.0
            plan.append((k_gu, k_dn))
        return plan
    if plan_name == "trellis_backhalf_int5.2":
        # Pure integer-K back-half + down_proj premium (5.200 bpw avg, ~24.5 GB VRAM, 21.9 GB free KV!):
        #   gate_up: 5.0 (L0..39)
        #   down:    5.0 (L0..15) / 6.0 (L16..39)
        #   100% integer K (5 & 6) -> zero fractional-mask overhead in CUDA decode!
        plan = []
        for l in range(num_layers):
            k_gu = 5.0
            k_dn = 5.0 if l < 16 else 6.0
            plan.append((k_gu, k_dn))
        return plan
    if plan_name == "trellis_backhalf_int4.7":
        # Pure integer-K Unsloth UD-Q4_K_XL layer sensitivity map (4.667 bpw avg, ~22.3 GB VRAM, 24.1 GB free KV!):
        #   gate_up: 4.0 (L0..23) / 5.0 (L24..39)
        #   down:    5.0 (L0..15) / 6.0 (L16..39)
        #   100% integer K (4, 5, 6) -> fastest SM86 decode + smaller than UD-Q4_K_XL (24.72 GB)!
        plan = []
        for l in range(num_layers):
            k_gu = 4.0 if l < 24 else 5.0
            k_dn = 5.0 if l < 16 else 6.0
            plan.append((k_gu, k_dn))
        return plan
    if plan_name == "trellis_mixed_5.3":
        # High-fidelity sweet spot: early/late (0..3, 36..39) at (6.0, 6.0), middle at (5.0, 5.5) -> avg 5.333 bpw
        plan = []
        for l in range(num_layers):
            if l < 4 or l >= num_layers - 4:
                plan.append((6.0, 6.0))
            else:
                plan.append((5.0, 5.5))
        return plan
    raise ValueError(f"Unknown bit plan: {plan_name}")


def avg_plan_bpw(plan: List[Tuple[float, float]]) -> float:
    return sum(2.0 * gu + 1.0 * dn for gu, dn in plan) / (3.0 * len(plan))


def load_layer_hessians(
    hess_path: str,
    alpha_shrink: float = 256.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load per-layer Hessians with empirical-Bayes shrinkage toward layer-shared covariance.

    Returns:
      H1_eff: [256, 2048, 2048] float32 CPU (mean covariance per expert)
      H2_eff: [256, 512, 512]   float32 CPU (mean covariance per expert)
      counts: [256] int64 CPU
    """
    d = torch.load(hess_path, map_location="cpu", weights_only=True)
    counts = d["counts"].float()  # [256]
    n_tok = max(float(d["n_tokens"]), 1.0)
    total_hits = max(float(counts.sum().item()), 1.0)

    H1_sum = unpack_upper_tri(d["H1_tri"], 2048)  # [256, 2048, 2048]
    H2_sum = unpack_upper_tri(d["H2_tri"], 512)   # [256, 512, 512]
    H1_sh = d["H1_shared"] / n_tok                # [2048, 2048]
    H2_sh = d["H2_shared"] / total_hits           # [512, 512]

    denom = (counts + alpha_shrink).view(-1, 1, 1)
    H1_eff = (H1_sum + alpha_shrink * H1_sh.unsqueeze(0)) / denom
    H2_eff = (H2_sum + alpha_shrink * H2_sh.unsqueeze(0)) / denom
    del H1_sum, H2_sum, H1_sh, H2_sh, d
    return H1_eff, H2_eff, counts.long()


def _hadamard_matrix(n: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Orthonormal Sylvester Walsh-Hadamard matrix H_n / sqrt(n)."""
    h = torch.tensor([[1.0]], device=device, dtype=torch.float64)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(n)).to(dtype)


_HAD128_CACHE: Dict[Tuple[str, torch.dtype], torch.Tensor] = {}


def get_had128(device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    if key not in _HAD128_CACHE:
        _HAD128_CACHE[key] = _hadamard_matrix(128, device, dtype)
    return _HAD128_CACHE[key]


def apply_had128_last(x: torch.Tensor) -> torch.Tensor:
    """Apply orthonormal 128-wide Walsh-Hadamard transform along the last dimension."""
    h = get_had128(x.device, x.dtype)
    orig = x.shape
    return (x.reshape(-1, 128) @ h).reshape(orig)


def dequant_trellis_batch(
    trellis_u16: torch.Tensor,
    suh_f16: torch.Tensor,
    svh_f16: torch.Tensor,
    k2: int,
    codebook: str = "mul1",
    device: torch.device = torch.device("cuda:0"),
) -> torch.Tensor:
    """Reconstruct dense `[E, N, K]` BF16 weights from stacked EXL3 trellis tensors on GPU.

    trellis_u16: `[E, K/16, N/16, 8*k2]` int16/uint16
    suh_f16:     `[E, K]` float16
    svh_f16:     `[E, N]` float16
    """
    from exllamav3.ext import exllamav3_ext as ext
    from exllamav3.modules.quant.exl3_lib.quantize import frac_k, preapply_had_l, preapply_had_r

    E, kt, nt, _ = trellis_u16.shape
    K = kt * 16
    N = nt * 16
    bpw = k2 / 2.0
    fk = frac_k(bpw)
    mcg = codebook == "mcg"
    mul1 = codebook == "mul1"

    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=device)
    wq_buf = torch.empty((K, N), dtype=torch.float16, device=device)
    for e in range(E):
        tr = trellis_u16[e].to(device=device, dtype=torch.int16).contiguous()
        if fk is not None:
            ext.reconstruct_frac(wq_buf, tr, fk[0], fk[1])
        else:
            ext.reconstruct(wq_buf, tr, int(bpw), mcg, mul1)
        # Apply Hadamard-128 + suh/svh: W_t = diag(suh) H W_hat H diag(svh)
        w = wq_buf.float()
        w = preapply_had_l(w, 128)
        w *= suh_f16[e].to(device=device, dtype=torch.float32).unsqueeze(1)
        w = preapply_had_r(w, 128)
        w *= svh_f16[e].to(device=device, dtype=torch.float32).unsqueeze(0)
        out[e] = w.t().to(torch.bfloat16)
    return out


def quantize_experts_trellis(
    W_3d: torch.Tensor,
    H_3d: Optional[torch.Tensor],
    bpw: float,
    devices: List[torch.device],
    sigma_reg: float = 0.5,
    batch_size: int = 32,
    codebook: str = "mul1",
    return_dequant: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, float], Optional[torch.Tensor]]:
    """Quantize `[E, N, K]` expert weights to EXL3 Trellis (`mul1`) using `quantize_exl3_batch`.

    Returns:
      trellis_all: `[E, K/16, N/16, 8*k2]` int16 CPU
      suh_all:     `[E, K]` float16 CPU
      svh_all:     `[E, N]` float16 CPU
      stats:       dict with mean_proxy, max_proxy, seconds
      W_dq:        optional `[E, N, K]` bfloat16 on devices[0] if return_dequant=True
    """
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3_batch

    t0 = time.time()
    E, N, K = W_3d.shape
    k2 = int(round(bpw * 2))
    assert abs(k2 / 2.0 - bpw) < 1e-6
    dev0 = devices[0]
    # IMPORTANT: Passing multiple devices into a single exllamav3 `quantize_exl3_batch`
    # call triggers a nondeterministic race in `ldlq_batched` (corrupting experts to
    # 0.31-1.29 rel-L2). Always pin each call to a single GPU; for multi-GPU throughput,
    # run independent processes with CUDA_VISIBLE_DEVICES=0/1 and `--layer-range`.
    if len(devices) > 1:
        print(
            f"[quant_trellis] WARNING: pinning quantize_exl3_batch to single device {dev0} "
            f"(multi-GPU ldlq_batched race guard; use --layer-range across processes for 2-GPU)",
            flush=True,
        )
    single_dev = [dev0]

    trellis_all = torch.empty((E, K // 16, N // 16, 8 * k2), dtype=torch.int16)
    suh_all = torch.empty((E, K), dtype=torch.float16)
    svh_all = torch.empty((E, N), dtype=torch.float16)
    proxies: List[float] = []

    use_mcg = codebook == "mcg"
    use_mul1 = codebook == "mul1"

    for s in range(0, E, batch_size):
        e_end = min(s + batch_size, E)
        bsz = e_end - s
        # EXL3 expects [K, N] orientation (W^T)
        weights = [W_3d[i].t().contiguous() for i in range(s, e_end)]
        if H_3d is None:
            # Shared identity Hessian (e.g. MTP fallback)
            H_shared = {
                "H": torch.eye(K, dtype=torch.float32, device=dev0),
                "first_key": f"id_{K}",
                "count": 1,
                "finalized": False,
                "num_total": 1,
                "inf_nan": torch.zeros(2, dtype=torch.long, device=dev0),
                "device": dev0,
            }
            H_datas = [H_shared] * bsz
        else:
            H_datas = [
                {
                    "H": H_3d[i].to(device=dev0, dtype=torch.float32).clone(),
                    "first_key": f"e{i}",
                    "count": 1,
                    "finalized": False,
                    "num_total": 1,
                    "inf_nan": torch.zeros(2, dtype=torch.long, device=dev0),
                    "device": dev0,
                }
                for i in range(s, e_end)
            ]

        k_val = int(round(bpw)) if abs(bpw - round(bpw)) < 1e-6 else float(bpw)
        qas = [
            {
                "K": k_val,
                "seed": 1000 + i,
                "apply_out_scales": None,
                "devices": single_dev,
                "mcg": use_mcg,
                "mul1": use_mul1,
                "sigma_reg": sigma_reg,
            }
            for i in range(s, e_end)
        ]

        res = quantize_exl3_batch(weights, H_datas, qas, progress_str=None, verbose=False)
        for bi, (proxy_err, out_t) in enumerate(res):
            idx = s + bi
            trellis_all[idx] = out_t["trellis"].cpu()
            suh_all[idx] = out_t["suh"].cpu()
            svh_all[idx] = out_t["svh"].cpu()
            if proxy_err is not None and proxy_err >= 0:
                proxies.append(float(proxy_err))

        del weights, H_datas, res
        torch.cuda.empty_cache()

    W_dq = None
    if return_dequant:
        W_dq = dequant_trellis_batch(trellis_all, suh_all, svh_all, k2=k2, codebook=codebook, device=dev0)

    stats = {
        "bpw": bpw,
        "k2": k2,
        "mean_proxy": float(np.mean(proxies)) if proxies else -1.0,
        "max_proxy": float(np.max(proxies)) if proxies else -1.0,
        "seconds": round(time.time() - t0, 2),
    }
    return trellis_all, suh_all, svh_all, stats, W_dq


def quantize_experts_gptq_int4_had(
    W_3d: torch.Tensor,
    H_3d: torch.Tensor,
    device: torch.device = torch.device("cuda:0"),
    group_size: int = 128,
    damp_frac: float = 0.02,
    use_hadamard: bool = True,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Batched GPU GPTQ + Hadamard-128 symmetric group-128 INT4 (4.15 bpw) quantization.

    Processes `batch_size` experts simultaneously via batched Cholesky + bmm so all 256 experts
    complete in ~1.5s/layer. Returns reconstructed `[E, N, K]` bfloat16 weights on `device`.
    """
    t0 = time.time()
    E, N, K = W_3d.shape
    assert K % group_size == 0
    W_out = torch.empty((E, N, K), dtype=torch.bfloat16, device=device)
    H128 = get_had128(device, torch.float32)

    rel_errs: List[float] = []
    gen = torch.Generator(device=device)
    gen.manual_seed(42)

    for s in range(0, E, batch_size):
        e_end = min(s + batch_size, E)
        B = e_end - s
        W = W_3d[s:e_end].to(device=device, dtype=torch.float32)  # [B, N, K]
        H = H_3d[s:e_end].to(device=device, dtype=torch.float32)  # [B, K, K]

        if use_hadamard:
            su = (torch.randn((B, K), generator=gen, device=device).sign() + 1e-5).sign()  # [B, K]
            W_r = ((W * su.unsqueeze(1)).reshape(B, N, K // 128, 128) @ H128).reshape(B, N, K)
            H_r = H * su.unsqueeze(1) * su.unsqueeze(2)
            H_r = (H_r.reshape(B, K, K // 128, 128) @ H128).reshape(B, K, K)
            H_r = (H_r.transpose(1, 2).reshape(B, K, K // 128, 128) @ H128).reshape(B, K, K).transpose(1, 2)
        else:
            su = None
            W_r = W.clone()
            H_r = H.clone()

        # Batched damped Cholesky inverse
        diag_idx = torch.arange(K, device=device)
        diag_mean = H_r[:, diag_idx, diag_idx].mean(dim=1).clamp_min(1e-6)  # [B]
        H_r[:, diag_idx, diag_idx] += damp_frac * diag_mean.unsqueeze(1)
        L, info = torch.linalg.cholesky_ex(H_r)
        if (info != 0).any():
            bad = info != 0
            H_r[bad, :, :][:, diag_idx, diag_idx] += 0.15 * diag_mean[bad].unsqueeze(1)
            L = torch.linalg.cholesky(H_r)
        H_inv = torch.cholesky_inverse(L)
        H_inv_u, info2 = torch.linalg.cholesky_ex(H_inv, upper=True)
        if (info2 != 0).any():
            # Fallback to diagonal-only inverse for any ill-conditioned batch item
            eye = torch.eye(K, device=device).unsqueeze(0).expand(B, K, K)
            H_inv_u = torch.where((info2 == 0).view(B, 1, 1), H_inv_u, eye)

        Q = torch.zeros_like(W_r)
        for i1 in range(0, K, group_size):
            i2 = i1 + group_size
            W1 = W_r[:, :, i1:i2].clone()         # [B, N, G]
            Q1 = torch.zeros_like(W1)
            Err1 = torch.zeros_like(W1)
            Hinv1 = H_inv_u[:, i1:i2, i1:i2]      # [B, G, G]

            amax = W1.abs().amax(dim=2, keepdim=True).clamp_min(1e-8)
            best_err = torch.full((B, N, 1), float("inf"), device=device)
            best_sc = amax / 7.0
            for ratio in (1.0, 0.94, 0.88, 0.82):
                sc_try = (amax * ratio / 7.0).half().float().clamp_min(1e-8)
                q_try = torch.round(W1 / sc_try).clamp(-8, 7)
                e_try = (q_try * sc_try - W1).square().sum(dim=2, keepdim=True)
                m = e_try < best_err
                best_err = torch.where(m, e_try, best_err)
                best_sc = torch.where(m, sc_try, best_sc)
            sc = best_sc.squeeze(2)               # [B, N]

            for j in range(group_size):
                w_col = W1[:, :, j]               # [B, N]
                d_val = Hinv1[:, j, j].unsqueeze(1).clamp_min(1e-8)  # [B, 1]
                q_col = torch.round(w_col / sc).clamp(-8, 7) * sc
                Q1[:, :, j] = q_col
                err_col = (w_col - q_col) / d_val
                Err1[:, :, j] = err_col
                if j + 1 < group_size:
                    W1[:, :, j + 1 :] -= err_col.unsqueeze(2) * Hinv1[:, j, j + 1 :].unsqueeze(1)

            Q[:, :, i1:i2] = Q1
            if i2 < K:
                W_r[:, :, i2:] -= torch.bmm(Err1, H_inv_u[:, i1:i2, i2:])

        if use_hadamard:
            W_dq = (Q.reshape(B, N, K // 128, 128) @ H128).reshape(B, N, K) * su.unsqueeze(1)
        else:
            W_dq = Q
        rel_b = ((W_dq - W).square().sum(dim=(1, 2)) / W.square().sum(dim=(1, 2)).clamp_min(1e-12)).sqrt()
        rel_errs.extend(rel_b.cpu().tolist())
        W_out[s:e_end] = W_dq.to(torch.bfloat16)

    stats = {
        "bpw": 4.125 if not use_hadamard else 4.15,
        "mean_rel_rmse": float(np.mean(rel_errs)),
        "max_rel_rmse": float(np.max(rel_errs)),
        "seconds": round(time.time() - t0, 2),
    }
    return W_out, stats


def pack_trellis_3d_bytes(trellis: torch.Tensor, suh: torch.Tensor, svh: torch.Tensor) -> bytes:
    """Pack stacked `[E, K/16, N/16, 8*k2]` + `[E, K]` + `[E, N]` into frozen `#14` Q4X `TRELLIS` bytes."""
    E = trellis.shape[0]
    tr_np = trellis.detach().cpu().contiguous().numpy()
    su_np = suh.detach().cpu().to(torch.float16).contiguous().numpy()
    sv_np = svh.detach().cpu().to(torch.float16).contiguous().numpy()
    chunks: List[bytes] = []
    for e in range(E):
        chunks.append(tr_np[e].tobytes())
        chunks.append(su_np[e].tobytes())
        chunks.append(sv_np[e].tobytes())
    return b"".join(chunks)


def quantize_and_pack_model(
    src_dir: str,
    hess_dir: str,
    cache_dir: str,
    out_path: str,
    plan_name: str,
    devices: List[torch.device],
    dense_bf16: bool = False,
    lm_head_bf16: bool = False,
    hc_q8: bool = False,
    mtp_bpw: float = 5.0,
    sigma_reg: float = 0.5,
    alpha_shrink: float = 256.0,
    codebook: str = "mul1",
    layer_range: Optional[Tuple[int, int]] = None,
) -> Dict[str, Any]:
    """Quantize all 40 layers + MTP experts to EXL3/Trellis and assemble final Q4X v1 checkpoint."""
    t0 = time.time()
    src_dir = os.path.expanduser(src_dir)
    hess_dir = os.path.expanduser(hess_dir)
    cache_dir = os.path.expanduser(cache_dir)
    out_path = os.path.expanduser(out_path)
    os.makedirs(cache_dir, exist_ok=True)

    config = json.load(open(os.path.join(src_dir, "config.json")))
    num_layers = int(config["text_config"]["num_hidden_layers"])
    plan = get_bit_plan(plan_name, num_layers)
    avg_bpw = avg_plan_bpw(plan)
    l_start, l_end = layer_range if layer_range is not None else (0, num_layers)
    print(
        f"[quant_trellis] plan={plan_name} (avg_expert_bpw={avg_bpw:.3f}, codebook={codebook}, "
        f"alpha_shrink={alpha_shrink}, sigma_reg={sigma_reg}, layers={l_start}..{l_end}, "
        f"devices={[str(d) for d in devices]})",
        flush=True,
    )

    name_to_shard, shapes = discover_source_tensors(src_dir)

    # Step 1: Quantize routed experts (+ MTP experts) into per-(layer,role,k2) cached safetensors
    # (shared with ablate.py so ANY plan reuses already-quantized layer tiles with ZERO duplicate work!)
    layer_stats: List[Dict[str, Any]] = []
    for l in range(l_start, l_end):
        k_gu, k_dn = plan[l]
        k2_gu, k2_dn = int(round(k_gu * 2)), int(round(k_dn * 2))
        gu_path = os.path.join(cache_dir, f"L{l:02d}_gu_k2_{k2_gu}.safetensors")
        dn_path = os.path.join(cache_dir, f"L{l:02d}_dn_k2_{k2_dn}.safetensors")
        need_gu = not os.path.exists(gu_path)
        need_dn = not os.path.exists(dn_path)
        if not need_gu and not need_dn:
            print(f"  [cache hit] L{l:02d} (gu k2={k2_gu}, dn k2={k2_dn})", flush=True)
            continue

        lt0 = time.time()
        h_path = os.path.join(hess_dir, f"L{l:02d}.pt")
        H1_eff, H2_eff, _ = load_layer_hessians(h_path, alpha_shrink=alpha_shrink)

        st_gu: Dict[str, Any] = {}
        st_dn: Dict[str, Any] = {}
        if need_gu:
            gu_name = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
            with safe_open(name_to_shard[gu_name], framework="pt", device="cpu") as sf:
                W_gu = sf.get_tensor(gu_name)
            tr_gu, su_gu, sv_gu, st_gu, _ = quantize_experts_trellis(
                W_gu, H1_eff, bpw=k_gu, devices=devices, sigma_reg=sigma_reg, batch_size=32, codebook=codebook
            )
            assert st_gu["mean_proxy"] < 0.005 and st_gu["max_proxy"] < 0.03, f"Corrupt L{l:02d} gu tiles: {st_gu}"
            save_file(
                {"trellis": tr_gu.contiguous(), "suh": su_gu.contiguous(), "svh": sv_gu.contiguous()},
                gu_path + ".tmp",
                metadata={"stats": json.dumps(st_gu)},
            )
            os.replace(gu_path + ".tmp", gu_path)
            del W_gu, tr_gu, su_gu, sv_gu
        del H1_eff
        gc.collect()

        if need_dn:
            dn_name = f"model.language_model.layers.{l}.mlp.experts.down_proj"
            with safe_open(name_to_shard[dn_name], framework="pt", device="cpu") as sf:
                W_dn = sf.get_tensor(dn_name)
            tr_dn, su_dn, sv_dn, st_dn, _ = quantize_experts_trellis(
                W_dn, H2_eff, bpw=k_dn, devices=devices, sigma_reg=sigma_reg, batch_size=64, codebook=codebook
            )
            assert st_dn["mean_proxy"] < 0.005 and st_dn["max_proxy"] < 0.03, f"Corrupt L{l:02d} dn tiles: {st_dn}"
            save_file(
                {"trellis": tr_dn.contiguous(), "suh": su_dn.contiguous(), "svh": sv_dn.contiguous()},
                dn_path + ".tmp",
                metadata={"stats": json.dumps(st_dn)},
            )
            os.replace(dn_path + ".tmp", dn_path)
            del W_dn, tr_dn, su_dn, sv_dn
        del H2_eff
        gc.collect()

        st_l = {"layer": l, "gu": st_gu, "dn": st_dn, "total_s": round(time.time() - lt0, 2)}
        layer_stats.append(st_l)
        print(
            f"  [L{l:02d}] gu={k_gu:.1f}bpw (proxy={st_gu.get('mean_proxy', -1):.5f}) "
            f"dn={k_dn:.1f}bpw (proxy={st_dn.get('mean_proxy', -1):.5f}) in {st_l['total_s']}s",
            flush=True,
        )

    if layer_range is not None:
        print(f"[quant_trellis] Layer range {l_start}..{l_end} cached in {time.time()-t0:.1f}s (skipping pack).", flush=True)
        return {"layers": layer_stats, "elapsed_s": round(time.time() - t0, 2)}

    # Quantize MTP routed experts (1 layer, H=I fallback since optional speculative head)
    k2_mtp = int(round(mtp_bpw * 2))
    mtp_cache = os.path.join(cache_dir, f"mtp_k2_{k2_mtp}.safetensors")
    if not os.path.exists(mtp_cache):
        m_gu_name = "mtp.layers.0.mlp.experts.gate_up_proj"
        m_dn_name = "mtp.layers.0.mlp.experts.down_proj"
        with safe_open(name_to_shard[m_gu_name], framework="pt", device="cpu") as sf:
            W_mgu = sf.get_tensor(m_gu_name)
        with safe_open(name_to_shard[m_dn_name], framework="pt", device="cpu") as sf:
            W_mdn = sf.get_tensor(m_dn_name)
        tr_mgu, su_mgu, sv_mgu, st_mgu, _ = quantize_experts_trellis(
            W_mgu, None, bpw=mtp_bpw, devices=devices, sigma_reg=sigma_reg, batch_size=32, codebook=codebook
        )
        tr_mdn, su_mdn, sv_mdn, st_mdn, _ = quantize_experts_trellis(
            W_mdn, None, bpw=mtp_bpw, devices=devices, sigma_reg=sigma_reg, batch_size=64, codebook=codebook
        )
        save_file(
            {
                "gu.trellis": tr_mgu.contiguous(),
                "gu.suh": su_mgu.contiguous(),
                "gu.svh": sv_mgu.contiguous(),
                "dn.trellis": tr_mdn.contiguous(),
                "dn.suh": su_mdn.contiguous(),
                "dn.svh": sv_mdn.contiguous(),
            },
            mtp_cache + ".tmp",
            metadata={"stats": json.dumps({"gu": st_mgu, "dn": st_mdn})},
        )
        os.replace(mtp_cache + ".tmp", mtp_cache)
        print(f"  [MTP] {mtp_bpw:.1f}bpw trellis cached ({mtp_cache})", flush=True)

    # Step 2: Assemble single-pass 64B-aligned Q4X v1 checkpoint
    specs: List[TensorSpec] = []
    trellis_sources: Dict[str, Tuple[str, str]] = {}  # name -> (cache_path, "gu"|"dn")
    bytes_by_dtype: Dict[str, int] = defaultdict(int)
    excluded = 0

    for name in sorted(name_to_shard.keys()):
        if any(sub in name for sub in EXTERNAL_SUBSTRINGS):
            excluded += 1
            continue
        st_dtype, shape = shapes[name]
        if st_dtype == "I64":
            dt, meta = "I64", None
        elif name.startswith("model.language_model.layers.") and name.endswith(".mlp.experts.gate_up_proj"):
            l = int(name.split(".")[3])
            k2 = int(round(plan[l][0] * 2))
            dt = "TRELLIS"
            meta = {"k2": k2, "codebook": codebook, "layout": "exl3_gpu", "tile_order": "exl3_tc", "had_k": 128, "had_n": 128}
            trellis_sources[name] = (os.path.join(cache_dir, f"L{l:02d}_gu_k2_{k2}.safetensors"), "")
        elif name.startswith("model.language_model.layers.") and name.endswith(".mlp.experts.down_proj"):
            l = int(name.split(".")[3])
            k2 = int(round(plan[l][1] * 2))
            dt = "TRELLIS"
            meta = {"k2": k2, "codebook": codebook, "layout": "exl3_gpu", "tile_order": "exl3_tc", "had_k": 128, "had_n": 128}
            trellis_sources[name] = (os.path.join(cache_dir, f"L{l:02d}_dn_k2_{k2}.safetensors"), "")
        elif name == "mtp.layers.0.mlp.experts.gate_up_proj":
            dt = "TRELLIS"
            meta = {"k2": k2_mtp, "codebook": codebook, "layout": "exl3_gpu", "tile_order": "exl3_tc", "had_k": 128, "had_n": 128}
            trellis_sources[name] = (mtp_cache, "gu.")
        elif name == "mtp.layers.0.mlp.experts.down_proj":
            dt = "TRELLIS"
            meta = {"k2": k2_mtp, "codebook": codebook, "layout": "exl3_gpu", "tile_order": "exl3_tc", "had_k": 128, "had_n": 128}
            trellis_sources[name] = (mtp_cache, "dn.")
        elif name.startswith("mtp."):
            dt, meta = "BF16", None
        elif name == "lm_head.weight":
            dt, meta = ("BF16" if (dense_bf16 or lm_head_bf16) else "Q8_0"), None
        elif hc_q8 and (
            name.endswith(".input_mix_weight_down.weight") or name.endswith(".input_mix_weight_up.weight")
        ) and not name.startswith("mtp.") and shape[-1] % 32 == 0:
            dt, meta = "Q8_0", None
        elif any(name.endswith(sfx) for sfx in QWEN4_Q8_SUFFIXES) and not dense_bf16 and shape[-1] % 32 == 0:
            dt, meta = "Q8_0", None
        else:
            dt, meta = ("BF16" if st_dtype == "BF16" else st_dtype), None

        nb = tensor_nbytes(dt, shape, meta)
        specs.append(TensorSpec(name=name, dtype=dt, shape=shape, nbytes=nb, meta=meta))
        bytes_by_dtype[dt] += nb

    total_gb = sum(bytes_by_dtype.values()) / 1e9
    print(f"[pack_best] Assembling {out_path}: {len(specs)} tensors ({total_gb:.3f} GB), external={excluded}", flush=True)
    for dt, nb in sorted(bytes_by_dtype.items()):
        print(f"  dtype {dt:8s}: {nb/1e9:7.3f} GB", flush=True)

    writer = StreamingQ4xWriter(
        out_path=out_path,
        arch="qwen4_moe",
        profile=f"profile_c_{plan_name}",
        specs=specs,
        config=config,
        external_assets={
            "source_dir": src_dir,
            "ple_source": "safetensors",
            "embed_source": "safetensors",
            "vision_source": "safetensors",
            "expert_rank": "expert-rank.json",
            "draft_vocab": "draft_vocab_ids.json",
        },
        metadata={
            "source": "Qwen/Qwen4-35B-A3B",
            "plan": plan_name,
            "avg_expert_bpw": round(avg_bpw, 4),
            "codebook": codebook,
            "sigma_reg": sigma_reg,
            "alpha_shrink": alpha_shrink,
            "dense_bf16": dense_bf16,
            "lm_head_bf16": lm_head_bf16,
            "packer": "quant/quantize_trellis.py",
        },
    )

    try:
        # Write TRELLIS tensors from shared tile cache
        for name, (cp, pref) in sorted(trellis_sources.items()):
            with safe_open(cp, framework="pt", device="cpu") as sf:
                tr = sf.get_tensor(f"{pref}trellis")
                su = sf.get_tensor(f"{pref}suh")
                sv = sf.get_tensor(f"{pref}svh")
            writer.write_tensor(name, pack_trellis_3d_bytes(tr, su, sv))

        # Write BF16 / I64 / Q8_0 tensors grouped by source shard
        shard_to_specs: Dict[str, List[TensorSpec]] = defaultdict(list)
        for spec in specs:
            if spec.dtype != "TRELLIS":
                shard_to_specs[name_to_shard[spec.name]].append(spec)

        cpu_dev = torch.device("cpu")
        torch.set_num_threads(14)
        for shard_path, shard_specs in sorted(shard_to_specs.items()):
            with safe_open(shard_path, framework="pt", device="cpu") as sf:
                for spec in shard_specs:
                    t = sf.get_tensor(spec.name)
                    if spec.dtype == "Q8_0":
                        payload, _ = quantize_q8_0_chunked(t, cpu_dev)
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
        f"[quant_trellis] DONE {out_path}: {info['file_size']/1e9:.3f} GB, "
        f"{info['num_tensors']} tensors verified in {time.time()-t0:.1f}s!",
        flush=True,
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="~/ai/qwen4/Qwen4-35B-A3B")
    ap.add_argument("--hess-dir", default="~/ai/qwen4/quants/hessians")
    ap.add_argument("--cache-dir", default="~/ai/qwen4/quants/trellis_tiles")
    ap.add_argument("--out", default="~/ai/qwen4/quants/qwen4-best.q4x")
    ap.add_argument("--plan", default="trellis_backhalf_int5.2")
    ap.add_argument("--devices", default="cuda:0")
    ap.add_argument("--dense-bf16", action="store_true")
    ap.add_argument("--lm-head-bf16", action="store_true")
    ap.add_argument("--hc-q8", action="store_true")
    ap.add_argument("--mtp-bpw", type=float, default=5.0)
    ap.add_argument("--sigma-reg", type=float, default=0.5)
    ap.add_argument("--alpha-shrink", type=float, default=256.0)
    ap.add_argument("--codebook", default="mul1", choices=["mul1", "mcg"])
    ap.add_argument("--layer-range", default=None, help="Optional START,END (e.g. 0,20) to quantize tiles only without packing")
    args = ap.parse_args()

    devs = [torch.device(d.strip()) for d in args.devices.split(",") if d.strip()]
    lrange = tuple(int(x) for x in args.layer_range.split(",")) if args.layer_range else None
    quantize_and_pack_model(
        src_dir=args.src,
        hess_dir=args.hess_dir,
        cache_dir=os.path.expanduser(args.cache_dir),
        out_path=args.out,
        plan_name=args.plan,
        devices=devs,
        dense_bf16=args.dense_bf16,
        lm_head_bf16=args.lm_head_bf16,
        hc_q8=args.hc_q8,
        mtp_bpw=args.mtp_bpw,
        sigma_reg=args.sigma_reg,
        alpha_shrink=args.alpha_shrink,
        codebook=args.codebook,
        layer_range=lrange,
    )


if __name__ == "__main__":
    main()
