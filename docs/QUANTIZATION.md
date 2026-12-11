# q4x Quantization Methodology & Pareto Study

This document summarizes the quantization design, external research synthesis, and empirical KL divergence / VRAM Pareto study for **`Qwen/Qwen4-35B-A3B`** on dual RTX 3090s (48 GB total / `46.4 GB` usable VRAM + 128 GB host RAM). Raw data and per-sequence breakdowns live in [`quant/PARETO_REPORT.md`](../quant/PARETO_REPORT.md) and [`quant/ablation_pareto.json`](../quant/ablation_pareto.json).

---

## 1. Sensitivity Hierarchy (External + Empirical Consensus)

Cross-referencing official `Qwen/Qwen4-35B-A3B-FP8`, `RadixArk/Qwen4-35B-A3B-NVFP4`, `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, Unsloth Dynamic 3.1 GGUF headers (`UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q6_K_XL`), and our own `.102` ablations against exact BF16 teacher logits (`teacher_eval.bin`, 7,418 positions across 6 domains):

1. **Tier 0 — Always Lossless BF16 (`0.913 GB` VRAM + `42.9 GB` Host RAM):**
   - **Host RAM:** Layer-1 PLE N-gram table (`40.96 GB`, 0.0000 RMSE vs Unsloth IQ4_NL `0.0758`), `embed_tokens` (`1.02 GB`), lazy `vision_tower` (`0.89 GB`).
   - **GPU0 VRAM:** All `hyper_connection*` (`0.686 GB`; empirically confirmed Q8_0 HC degrades Prose+Long KL by `+0.0016` and All-6 top-1 by `-0.51%`), MoE routers (`mlp.gate`), `shared_expert_gate`, QSA `indexer.*`, Layer-1 `ple.{key_proj,value_proj,conv1d}`, GDN `in_proj_a`/`in_proj_b` (`3.9 MB`, saves `0.004` All-6 KL), all norms/`A_log`/`dt_bias`/`conv1d`, and MTP dense.
2. **Tier 1 — Repacked `Q8_0` (`2.033 GB` VRAM):**
   - GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`), QSA (`q/k/v/o_proj`), `shared_expert`, and `lm_head` (`lm_head` Q8_0 vs BF16 measured `0.00001` KL delta while halving head bandwidth).
3. **Tier 2 — Back-Half & `down_proj`-Weighted EXL3 `mul1` Trellis (`21.560 GB` VRAM):**
   - Unsloth's Dynamic 3.1 GGUF headers and our own Hessian proxy-error measurements both revealed two strong structural gradients in Qwen4-35B-A3B:
     - **`down_proj` has ~4× higher quantization error than `gate_up_proj`** at equal bit-width.
     - **Back-half layers (L16–39) are monotonically more sensitive than front-half layers (L0–15).**
   - **Per-Expert Hessians (`H1[e]`):** Collecting per-expert Hessians with empirical-Bayes shrinkage (`α=256` toward layer-shared `H1_shared`, `sigma_reg=0.5` diagonal damping — upgraded in `qwen4-best-v2.q4x` from `α=32, sigma_reg=0.025` to eliminate Marchenko-Pastur `N≈D=2048` overfitting on ~2,048 hits/expert, cutting out-of-domain layer error by `9.4–18.2%` and closing 61% of the Prose+Long KL gap to `Q8_0` at zero speed cost). Always run `exllamav3` `quantize_exl3_batch` pinned to a single GPU per process (`--layer-range` across independent `CUDA_VISIBLE_DEVICES=0/1` workers for 2-GPU speed) to avoid an `exllamav3` multi-GPU `ldlq_batched` race.
   - **Winning `trellis_backhalf_int5.2` plan (`qwen4-best.q4x`):**
     - `gate_up_proj`: `5.0 bpw` (`k2=10`) across L0–39
     - `down_proj`: `5.0 bpw` (`k2=10`) on L0–15, **`6.0 bpw` (`k2=12`) on L16–39**
     - `mtp.layers.0.mlp.experts`: `5.0 bpw` (`k2=10`)
     - 100% integer `K ∈ {5, 6}` enables branchless 64-bit GPU unpacking without half-bit alignment overhead, and adding just `+0.83 GB` over uniform 5.0 bpw cuts **38%** of the remaining All-6 KL gap to Q8_0.

---

## 2. Empirical KL Divergence & VRAM Pareto Table

Evaluated against exact BF16 teacher top-256 log-probs (`teacher_eval.bin`, **7,418 scored positions** across 6 domains including a 2,304-token sequence exercising QSA's `budget=2048` sparse indexer):

| Checkpoint / Config | Expert bpw | VRAM | Free VRAM (2× 3090) | Max FP8 KV Ctx | Prose+Long KL (`mass>0.995`) | Prose+Long Top-1 | All-6 KL (incl. masked chat prompts) | All-6 Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Teacher (`Qwen/Qwen4-35B-A3B`) | 16.00 | 70.78 GB | — | — | `0.00000` | 100.00% | `0.00000` | 100.00% |
| `qwen4-q8.q4x` (Profile A, Q8_0, PyTorch ref) | 8.50 | 38.03 GB | 8.37 GB | ~727K | `0.01637` | 96.66% | `0.13258` | 92.42% |
| `qwen4-q8.q4x` (**live `q4x-cuda`**, `kv=int8`, FP32 GDN) | 8.50 | 38.03 GB | 8.37 GB | ~727K | **`0.01780`** | **96.18%** | `0.12579` | 91.47% |
| `qwen4-6bpw-v2.q4x` (`trellis_6.0`, `α=256, σ=0.5`, **live `q4x-cuda`**, `kv=int8`, FP32 GDN) | 6.00 | 27.73 GB | 18.67 GB | 1M+ | `0.02018` | **95.79%** | `0.13280` | **91.12%** |
| **`qwen4-best-v2.q4x`** (`trellis_backhalf_int5.2`, `α=256, σ=0.5`, **live `q4x-cuda`**, `kv=int8`, FP32 GDN) ★ | **5.20** | **24.51 GB** | **21.89 GB** | **1M+** | **`0.01892`** | **95.52%** | **`0.12779`** | **91.05%** |
| **`qwen4-best.q4x`** (`trellis_backhalf_int5.2`, `α=32, σ=0.025`, PyTorch ref) | **5.20** | **24.51 GB** | **21.89 GB** | **1M+** | `0.01941` | `95.91%` | `0.14785` | `91.56%` |
| **`qwen4-best.q4x`** (**live `q4x-cuda`**, `kv=int8`, FP32 GDN) | **5.20** | **24.51 GB** | **21.89 GB** | **1M+** | `0.02064` | `95.79%` | `0.12854` | `91.01%` |
| **`amalgam-pleq8.q4x`** (**live `q4x-cuda`**, `kv=int8`, **`Q8_0` PLE**, `48.7 GB` total) ★ | **5.20** | **24.51 GB** | **21.89 GB** | **1M+** | **`0.02044`** | **95.34%** | **`0.15680`** | **90.91%** |
| **`qwen4-best.q4x`** (**live `q4x-cuda`**, `kv=nvfp4`) | **5.20** | **24.51 GB** | **21.89 GB** | **1M+ (`~6.4 GB` KV)** | **`0.02431`** | **95.40%** | `0.19481` | `89.77%` |
| `trellis_5.0` (uniform 5.0 bpw) | 5.00 | 23.69 GB | 22.71 GB | 1M+ | `0.02017` | 96.03% | `0.15704` | 91.35% |
| `trellis_backhalf_int4.7` (4/5 gu, 5/6 dn) | 4.80 | 22.87 GB | 23.53 GB | 1M+ | `0.02327` | 95.16% | `0.16623` | 90.63% |
| `gptq_had_int4` (`INT4_G128` + Had128) | 4.15 | 20.08 GB | 26.32 GB | 1M+ | `0.04324` | 92.96% | `0.22385` | 87.67% |
| *External ref: Unsloth `UD-Q6_K_XL`* | *~6.6* | *30.45 GB* | *15.95 GB* | *1M+* | *`0.0247`* | *94.52%* | — | — |
| *External ref: Unsloth `UD-Q4_K_XL`* | *~4.8* | *24.72 GB* | *21.68 GB* | *1M+* | *`0.0375`* | *93.20%* | — | — |

---

## 3. Chat-Template KL Floor Diagnostic

During ablation, we observed that **even a `1e-4` Gaussian perturbation on Layer 0 `down_proj`** produces `KL ≈ 0.31` on `agentic_tools` while staying `KL ≈ 0.014` on `factual_recall` and `long_qsa_2304`. Root-cause tracing revealed:
- Qwen4 masks post-training loss on `<|im_start|>system` and `<|im_start|>user` prompt tokens (`pos 0..256` of chat-templated sequences), where teacher top-256 probability mass drops to `0.655` (min `0.047`) and Layer 1's `sqrt(|gate|)` PLE gate amplifies small early perturbations.
- On **assistant generation spans (`<think>...</think><tool_call>`, `mass = 0.996`)** and **in-distribution prose/long-context (`factual_recall`, `long_qsa_2304`, `mass > 0.995`)**, `qwen4-q8.q4x` scores **`KL = 0.01637` (`96.66%` top-1)** and `qwen4-best.q4x` scores **`KL = 0.01941` (`95.91%` top-1)** (`0.02049` live in `q4x-cuda` with `kv=int8`).

Both **Prose+Long (`mass > 0.995`)** and **All-6 (incl. masked chat prompts)** columns are reported in `README.md` and `quant/PARETO_REPORT.md` for full transparency.

---

## 4. Binary Container Format (`Q4X` v1)

Every `.q4x` file uses a 64-byte-aligned zero-copy `mmap` container:
- Bytes `0..4`: magic `b"Q4X\0"`
- Bytes `4..8`: `version: u32 LE = 1`
- Bytes `8..16`: `header_json_len: u64 LE`
- Bytes `16..16+len`: UTF-8 JSON header (`format`, `version`, `arch`, `profile`, `config`, `external_assets`, `metadata`, `tensors` map)
- Zero-padded to `data_base = align64(16 + header_json_len)`; all tensor offsets are 64-byte aligned relative to `data_base`.
- Supported dtypes: `BF16`, `F16`, `F32`, `I64`, `Q8_0`, `Q8_0_GPU`, `TRELLIS` (`exl3_gpu` / `dsx_stored`, `mul1`/`mcg`/`t16`/`3inst`, Hadamard-128 `suh`/`svh`), and `INT4_G128`.
- **Single-Amalgam Containers (`quant/pack_amalgam.py`, `quant/pack_ple_q8.py`):** Natively loaded by `q4x serve|eval|bench` with zero extra flags. Available in two variants: lossless BF16 PLE (`qwen4-35b-a3b-amalgam.q4x`, `67.93 GB`, ideal for 128 GB+ RAM) and near-lossless `Q8_0` PLE (`qwen4-35b-a3b-amalgam-pleq8.q4x`, `48.73 GB`, ideal for 64 GB RAM, plus standalone `qwen4-ple-q8.q4x` at `22.78 GB`).

---

## 5. Archived Experiment: Trellis-RCO (`exp/gsq-rco-quant`)

We also experimented with Riemannian Coordinate Optimization (`arXiv:2605.00649`) to reallocate bits toward early layers (`L00–L14`) and build lower-bit checkpoints (`qwen4-rco-iso52.q4x`, `optA`, `optB`) using `exl3-fast-quant` tiles.

While the fixed `floor=5.0` RCO plan achieved slightly lower offline teacher-forced KL (`0.1236` vs `0.1298` on `qwen4-best.q4x`), **controlled live agentic coding A/B testing (`T=0.7`) showed clear regressions** (broken wireframe geometry, coding mistakes, and `79.7s` vs `37.4s` completion time compared to `qwen4-best.q4x` on the identical `v0.2.1` engine).

Accordingly:
- **`qwen4-best.q4x` (`trellis_backhalf_int5.2`, `5.20 bpw`, `24.51 GB`) remains the primary recommended checkpoint** on `main` (`v0.2.2`), paired with `W4-Sel4` DFlash-2 (`qwen4-dflash2-w4-sel4.q4x`, `0.22 GB`) and `SuffixDrafter v5` (`323–352 tok/s` live code, `855 tok/s` live edit peak, `1,006–1,142 tok/s` synthetic edits/progressions).
- The RCO optimizer (`quant/rco_trellis.py`) and bit-allocation plans are preserved on branch [`exp/gsq-rco-quant`](https://github.com/lxe/q4x/tree/exp/gsq-rco-quant).
- See **[docs/RCO_POSTMORTEM.md](RCO_POSTMORTEM.md)** for the complete failure write-up, A/B run log, root-cause hypotheses, and lessons learned.
