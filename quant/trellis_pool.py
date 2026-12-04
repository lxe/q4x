#!/usr/bin/env python3
"""Dual-GPU independent worker pool for fast EXL3/Trellis tile quantization on .102.

Spawns two isolated single-GPU worker processes (`CUDA_VISIBLE_DEVICES=0` and `1`) so
there is ZERO cross-GPU PCIe 3.0 x4 transfer overhead, saturating both RTX 3090s
independently at 100% SM86 utilization.

Reads a list of `(layer_idx, role, bpw)` jobs from a plan name (or comma-separated plans),
skips any `(layer, role, k2)` already cached in `~/ai/qwen4/quants/trellis_tiles/`, and
atomically writes each completed `L{l:02d}_{gu|dn}_k2_{k2}.safetensors`.

CRITICAL: Wrap in `flock /tmp/q4x-gpu.lock` on .102! Use `--limit N` to keep GPU leases bounded.
"""

from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import time
from typing import List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from pack_q8 import discover_source_tensors
from quantize_trellis import get_bit_plan, load_layer_hessians, quantize_experts_trellis


def worker_loop(
    gpu_id: int,
    jobs: List[Tuple[int, str, float]],
    src_dir: str,
    hess_dir: str,
    cache_dir: str,
    sigma_reg: float,
    alpha_shrink: float,
    codebook: str,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    torch.set_num_threads(4)
    dev = torch.device("cuda:0")
    wm, _ = discover_source_tensors(src_dir)

    # Group jobs by layer so each Hessian file L{l:02d}.pt is loaded ONCE per layer
    by_layer: dict[int, List[Tuple[str, float]]] = {}
    for l, role, bpw in jobs:
        by_layer.setdefault(l, []).append((role, bpw))

    for l in sorted(by_layer.keys()):
        layer_jobs = by_layer[l]
        # Filter out any that appeared while running
        todo = []
        for role, bpw in layer_jobs:
            k2 = int(round(bpw * 2))
            out_p = os.path.join(cache_dir, f"L{l:02d}_{role}_k2_{k2}.safetensors")
            if not os.path.exists(out_p):
                todo.append((role, bpw, k2, out_p))
        if not todo:
            continue

        lt0 = time.time()
        H1_eff, H2_eff, _ = load_layer_hessians(os.path.join(hess_dir, f"L{l:02d}.pt"), alpha_shrink=alpha_shrink)

        for role, bpw, k2, out_p in todo:
            jt0 = time.time()
            if role == "gu":
                tname = f"model.language_model.layers.{l}.mlp.experts.gate_up_proj"
                with safe_open(wm[tname], framework="pt", device="cpu") as sf:
                    W = sf.get_tensor(tname)
                tr, su, sv, st, _ = quantize_experts_trellis(
                    W, H1_eff, bpw=bpw, devices=[dev], sigma_reg=sigma_reg, batch_size=32, codebook=codebook
                )
            else:
                tname = f"model.language_model.layers.{l}.mlp.experts.down_proj"
                with safe_open(wm[tname], framework="pt", device="cpu") as sf:
                    W = sf.get_tensor(tname)
                tr, su, sv, st, _ = quantize_experts_trellis(
                    W, H2_eff, bpw=bpw, devices=[dev], sigma_reg=sigma_reg, batch_size=64, codebook=codebook
                )
            save_file(
                {"trellis": tr.contiguous(), "suh": su.contiguous(), "svh": sv.contiguous()},
                out_p + f".gpu{gpu_id}.tmp",
                metadata={"stats": json.dumps(st)},
            )
            os.replace(out_p + f".gpu{gpu_id}.tmp", out_p)
            print(
                f"[gpu{gpu_id}] L{l:02d} {role} k={bpw:.1f} (k2={k2}) proxy={st['mean_proxy']:.6f} in {time.time()-jt0:.1f}s",
                flush=True,
            )
            del W, tr, su, sv
            torch.cuda.empty_cache()

        del H1_eff, H2_eff
        gc.collect()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="~/ai/qwen4/Qwen4-35B-A3B")
    ap.add_argument("--hess-dir", default="~/ai/qwen4/quants/hessians")
    ap.add_argument("--cache-dir", default="~/ai/qwen4/quants/trellis_tiles")
    ap.add_argument("--plans", required=True, help="Comma-separated bit plans (e.g. trellis_backhalf_5.0,trellis_5.0)")
    ap.add_argument("--gpus", default="0,1")
    ap.add_argument("--limit", type=int, default=0, help="Max pending (layer,role,bpw) jobs to run in this lease (0=all)")
    ap.add_argument("--sigma-reg", type=float, default=0.025)
    ap.add_argument("--alpha-shrink", type=float, default=32.0)
    ap.add_argument("--codebook", default="mul1")
    args = ap.parse_args()

    src_dir = os.path.expanduser(args.src)
    hess_dir = os.path.expanduser(args.hess_dir)
    cache_dir = os.path.expanduser(args.cache_dir)
    os.makedirs(cache_dir, exist_ok=True)
    gpu_ids = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]

    # Deduplicate all required (layer, role, bpw) jobs across requested plans
    seen = set()
    pending: List[Tuple[int, str, float]] = []
    for pname in [p.strip() for p in args.plans.split(",") if p.strip()]:
        plan = get_bit_plan(pname, 40)
        for l, (k_gu, k_dn) in enumerate(plan):
            for role, bpw in (("gu", k_gu), ("dn", k_dn)):
                k2 = int(round(bpw * 2))
                key = (l, role, k2)
                if key in seen:
                    continue
                seen.add(key)
                out_p = os.path.join(cache_dir, f"L{l:02d}_{role}_k2_{k2}.safetensors")
                if not os.path.exists(out_p):
                    pending.append((l, role, bpw))

    if args.limit > 0:
        pending = pending[: args.limit]

    print(
        f"[trellis_pool] plans={args.plans} gpus={gpu_ids} total_unique={len(seen)} pending_this_run={len(pending)}",
        flush=True,
    )
    if not pending:
        return

    # Partition layers cleanly across GPUs so each layer's Hessian is only loaded on one GPU
    layers_order = sorted({j[0] for j in pending})
    gpu_jobs: Dict[int, List[Tuple[int, str, float]]] = {g: [] for g in gpu_ids}
    layer_to_gpu = {l: gpu_ids[i % len(gpu_ids)] for i, l in enumerate(layers_order)}
    for job in pending:
        gpu_jobs[layer_to_gpu[job[0]]].append(job)

    t0 = time.time()
    ctx = mp.get_context("spawn")
    procs = []
    for g in gpu_ids:
        if not gpu_jobs[g]:
            continue
        p = ctx.Process(
            target=worker_loop,
            args=(g, gpu_jobs[g], src_dir, hess_dir, cache_dir, args.sigma_reg, args.alpha_shrink, args.codebook),
        )
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Worker exited with code {p.exitcode}")

    print(f"[trellis_pool] DONE {len(pending)} jobs across GPUs {gpu_ids} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
