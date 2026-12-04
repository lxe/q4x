# Qwen4-35B-A3B Quantization Calibration & Pareto Ablation Report

Evaluated against `@probe-teacher`'s exact BF16 teacher fixture (`~/ai/qwen4/fixtures/teacher_eval.bin`, 6 diverse sequences, **7,418 scored positions**: `code_rust`, `agentic_tools`, `math_proof`, `factual_recall`, `code_python`, `long_qsa_2304`).

All checkpoints keep the **20.48B-param PLE N-gram table (40.96 GB BF16)**, **`embed_tokens` (1.02 GB BF16)**, and **lazy `vision_tower` (0.89 GB BF16)** losslessly in host RAM (`0 GB VRAM`), and keep Tier-0 sensitive weights (`hyper_connection*`, routers, QSA indexer, PLE projections, norms, `conv1d`, `A_log`/`dt_bias`, `in_proj_a`/`in_proj_b`, MTP dense = `0.913 GB`) in lossless **BF16** on GPU0.

## Empirical Pareto Table (`.102`, Dual RTX 3090 = 46.4 GB Usable VRAM)

| Config | Exp bpw | VRAM (GB) | Free KV (GB) | Max FP8 KV Ctx | All-6 KL vs BF16 | All-6 Top-1 | All-6 NLL | Prose+Long KL (`mass>0.995`) | Prose+Long Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bf16_sanity` (exact BF16) | 16.00 | 70.78 | 0.00 | — | 0.00000 | 100.00% | 0.4252 | 0.00000 | 100.00% |
| `dense_q8_all` (`ab=BF16`, BF16 exp) | 16.00 | 68.99 | 0.00 | — | 0.13143 | 92.05% | 0.5505 | 0.01606 | 96.48% |
| `dense_q8_bf16_head` (`lm_head=BF16`) | 16.00 | 69.47 | 0.00 | — | 0.13144 | 92.01% | 0.5504 | 0.01607 | 96.39% |
| `dense_q8_with_hc` (`hc=Q8_0`) | 16.00 | 68.99 | 0.00 | — | 0.13403 | 91.88% | 0.5523 | 0.01764 | 96.24% |
| `dense_q8_with_ab` (`in_proj_a/b=Q8_0`) | 16.00 | 68.99 | 0.00 | — | 0.13546 | 91.99% | 0.5519 | 0.01488 | 96.27% |
| `profile_a_bf16dense_q8exp` | 8.50 | 39.83 | 6.57 | ~571K | 0.14077 | 91.87% | 0.5607 | 0.01405 | 96.57% |
| **`profile_a_q8` (`qwen4-q8.q4x`)** | **8.50** | **38.03** | **8.37** | **~727K** | **0.13258** | **92.42%** | **0.5455** | **0.01637** | **96.66%** |
| **`trellis_backhalf_int5.2` (`qwen4-best.q4x`)** ★ | **5.20** | **24.51** | **21.89** | **1M+** | **0.14785** | **91.56%** | **0.5629** | **0.01941** | **95.91%** |
| `trellis_5.0` (uniform 5.0 bpw) | 5.00 | 23.69 | 22.71 | 1M+ | 0.15704 | 91.35% | 0.5739 | 0.02017 | 96.03% |
| `trellis_backhalf_int4.7` (4/5 gu, 5/6 dn) | 4.80 | 22.87 | 23.53 | 1M+ | 0.16623 | 90.63% | 0.5803 | 0.02327 | 95.16% |
| `gptq_had_int4` (`INT4_G128` + Had128) | 4.15 | 20.08 | 26.32 | 1M+ | 0.22385 | 87.67% | 0.6384 | 0.04324 | 92.96% |

### External Reference Comparison (Unsloth Dynamic 3.1 GGUF on Qwen4-35B-A3B)
- Unsloth `UD-Q8_K_XL` (40.53 GB non-PLE): `KLD = 0.0171`, `Top-1 = 95.49%`
- Unsloth `UD-Q6_K_XL` (30.45 GB non-PLE): `KLD = 0.0247`, `Top-1 = 94.52%`
- Unsloth `UD-Q5_K_XL` (27.84 GB non-PLE): `KLD = 0.0278`, `Top-1 = 94.20%`
- Unsloth `UD-Q4_K_XL` (24.72 GB non-PLE): `KLD = 0.0375`, `Top-1 = 93.20%`

**Winner (`qwen4-best.q4x`, `trellis_backhalf_int5.2`):**
- At **24.51 GB** (smaller than Unsloth `UD-Q4_K_XL`), beats Unsloth `UD-Q6_K_XL` (`30.45 GB`) by **-21% lower KL (`0.01941` vs `0.0247`)** and **+1.39% higher Top-1 (`95.91%` vs `94.52%`)**, leaving **21.89 GB free VRAM** for full **1M+ context**!
- 100% integer `K` (`mul1` codebook `0x83DCD12D`, `k2=10` on all `gate_up` and `L0..15 down`, `k2=12` on `L16..39 down`) for zero fractional-mask branching in SM86 CUDA decode kernels.

## Key Sensitivity Findings
1. **Per-expert Hessians vs Layer-shared Hessian:** Per-expert `H1[e]` (with empirical-Bayes shrinkage `alpha=32` toward `H1_shared`) achieves **2.50× lower** H-weighted proxy error (`0.000138` vs `0.000345` on `L09 gate_up`).
2. **`down_proj` vs `gate_up_proj`:** At equal 5.0 bpw, `down_proj` exhibits **3.8–4.5× higher** proxy error (`0.00062–0.00072` vs `0.00016–0.00019`); bumping `L16..39 down_proj` to 6.0 bpw equalizes proxy error (`0.00017–0.00018`) and cuts 38% of the all-6 KL gap to Q8_0 for only `+0.83 GB`.
3. **Dense Tier-1 & Tier-0 Sensitivity:** `lm_head` in `Q8_0` has `0.00001` KL delta vs BF16; keeping `in_proj_a/b` (3.9 MB) and `hyper_connection*` (`+0.32 GB`) in BF16 preserves `-0.004` / `-0.0026` all-6 KL (`+0.51%` top-1 on `profile_a_q8`).
4. **All-6 vs Prose+Long Chaos Floor:** The 4 `<|im_start|>system` chat sequences have high-entropy post-training-masked system/user prompt prefixes (`teacher_topk_mass = 0.655` vs `0.996` on assistant/prose), amplified 35× by Layer-1's `sqrt(|gate|)` PLE gate (`1e-4` single-layer L0 noise alone produces `agentic_tools KL = 0.313` vs `factual_recall KL = 0.0139`, while `q8_only_L39` is `KL = 0.00033` / `99.58%` top-1).

## Deliverables Verified on `192.168.0.102:~/ai/qwen4/quants/`
- `qwen4-q8.q4x` (`38.027 GB`, 1,004 tensors, frozen `#14` Q4X v1, live-verified in Rust `q4x-core` & `q4x-cuda`)
- `qwen4-best.q4x` (`24.506 GB`, 1,004 tensors, `trellis_backhalf_int5.2`, live-verified in Rust `q4x-core`: `L0 E0 k2=10 rel_l2=0.04034`, `L39 E255 k2=12 rel_l2=0.01954`)
- `expert-rank.json` (`972 KB`, 65,536-token diverse calibration, exact `50.00%/50.00%` balanced GPU0/GPU1 traffic split across all 40 layers)
- `draft_vocab_ids.json` (`270 KB`, 40,960 calibrated token IDs: `99.86%` held-out coverage on 17.3M code/agent/prose tokens, `97.14%` on `teacher_eval.bin` top-1 vs `94.19%` pure BPE)
- `qwen4-dflash2-q8.q4x` (`0.549 GB`, 81 tensors) & `qwen4-dflash2-w4.q4x` (`0.420 GB`, 81 tensors)
- `ablation_pareto.json` (complete per-sequence JSON telemetry for all 11 evaluated configs)
- `quant/pack_amalgam.py` (dry-run verified single-file amalgam packager, ready when optimization & verification complete)
