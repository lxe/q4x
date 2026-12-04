# Qwen4-35B-A3B Greenfield Research & Engine Blueprint (`.102` Dual Asymmetric RTX 3090)

**Date:** 2026-12-03  
**Target Model:** [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) (`Qwen4MoeForConditionalGeneration`, Apache 2.0) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)  
**Target Hardware:** `192.168.0.102` (`lxe-ubuntu`) — **GPU0:** RTX 3090 24 GB (PCIe 4.0 x16, ~24.6 GB/s host), **GPU1:** RTX 3090 24 GB (PCIe 3.0 x4 PCH, ~3.3 GB/s host, `PHB` no-NVLink), **CPU:** i7-12700K (12C/20T), **RAM:** 128 GB DDR4 (42.4 GB/s), **Storage:** NVMe (831 GB free before download).

---

## 1. Executive Summary & Machine Status

1. **`.102` Released & Models Downloaded:**
   - The `DSX on .102 (3090s)` Claude thread (`claude:2af68a72-bf68-41ec-8b0d-956c8031ae71`) cleanly reconciled git state, stopped `dsx-server` (`serve` tmux), and freed both RTX 3090s (`1 MiB / 24,145 MiB` used).
   - **Downloaded on `.102`:**
     - `Qwen/Qwen4-35B-A3B` (BF16, 113.65 GB / 106 GiB, all 33 safetensors shards) → `/home/lxe/ai/qwen4/Qwen4-35B-A3B`
     - `RadixArk/Qwen4-35B-A3B-Dflash2` (0.79 GB, 4 files) → `/home/lxe/ai/qwen4/Qwen4-35B-A3B-Dflash2`
2. **Can HyperQwen run `Qwen/Qwen4-35B-A3B` on `.102`?**
   - **No.** HyperQwen is pinned to `vllm==0.33.0` + `transformers==5.19.0` with a 60-patch `--fuzz 0` series targeting `qwen3_5` / `Qwen3.8-27B` / `Twin-Turbo`. `Qwen4-35B-A3B` requires `transformers 5.26+` (`qwen4_moe`), introduces **20.48B-param N-gram PLE** (which cannot fit in VRAM alongside the model), **Hyper-Connections (`hc_count=4`)**, **Qwen Sparse Attention (QSA) with 4-head MQA Indexer**, and **Qwen4 tiktoken segment encoding**. Furthermore, HyperQwen's `TP=2` triggers 80+ NCCL AllReduces/token over `.102`'s PCIe 3.0 x4 PHB link, which hits a severe latency floor on an A3B MoE model.
3. **Why a DSX-like Rust + CUDA Native Engine is a Massive Win Here:**
   - Unlike DeepSeek-V4.1-Flash (552B), **100% of Qwen4-35B-A3B's neural network (36.34B params) fits inside `.102`'s 48 GB VRAM** — with **ZERO CPU expert compute** and **ZERO PCIe expert weight streaming** — while the **20.48B N-gram PLE table (40.96 GB BF16)** sits **losslessly in 128 GB host RAM** (only 4 KB/token read!).
   - Combining **DSX's lock-free asymmetric dual-GPU CUDA runtime (`cuStreamWaitValue32`, fused HC, Engram/PLE prefetch, split-K sparse attention, trellis kernels, Rust OpenAI/Anthropic server)** + **HyperQwen's speculative & state optimizations (FP16 GDN state, FP8/INT8 KV, split-KV verify attention, vocab-truncated draft head, DFlash2 + MTP + prompt-lookup drafting, fast top-k/softmax, lazy CPU vision)** projects **~200+ tok/s raw M=1 decode** and **~380–460+ tok/s with MTP-4 / DFlash2 speculative decoding** at **near-lossless divergence (KL ~0.002–0.008)** and **up to 1M native context in VRAM**.

---

## 2. Exact `Qwen/Qwen4-35B-A3B` Architecture & Parameter Audit

Verified directly from all 33 safetensors headers of `Qwen/Qwen4-35B-A3B` and cross-checked against `ggml-org/llama.cpp` PR `#33626` (`src/models/qwen4exp.cpp`, which required only `+19/-2` lines over `Qwen3.8-Flash-Next` / `qwen4exp`!):

| Component | Exact Params | BF16 Size | % of Repo | Shape / Structural Details | Recommended Placement |
|---|---:|---:|---:|---|---|
| **MoE Routed Experts** | **32.212B** | 64.425 GB | 56.7% | 40 layers × 256 experts × (`gate_up` `[1024,2048]` + `down` `[2048,512]`), top-8 active | **100% VRAM (GPU0 + GPU1)** |
| **PLE N-gram Table** | **20.480B** | 40.961 GB | 36.0% | Layer 1 (`ple_layer_ids: [2]` 1-based): 128 shards × `[1,250,028, 128]`, 2- & 3-gram × 8 heads | **Host RAM (Lossless BF16, 4 KB/tok)** |
| **Linear Attn (GDN)** | **1.012B** | 2.023 GB | 1.8% | 30 layers: `in_proj_qkv` `[8192,2048]`, `in_proj_z` `[4096,2048]`, `out_proj` `[2048,4096]`, `a/b` `[32,2048]`, `conv1d` `[8192,1,4]` | **GPU0 VRAM (Q8_0 or BF16)** |
| **MTP Routed Experts** | **0.805B** | 1.611 GB | 1.4% | 1 MTP layer (`full_attention` + 256 experts), trained multi-step | **VRAM (quantized) or optional if DFlash2** |
| **`lm_head`** | **0.509B** | 1.017 GB | 0.9% | `[248320, 2048]`, untied | **GPU0 VRAM (Q8_0 + 40K draft head)** |
| **`embed_tokens`** | **0.509B** | 1.017 GB | 0.9% | `[248320, 2048]`, O(1) row lookup (4 KB/tok) | **Host RAM (Lossless BF16) or GPU0** |
| **Vision Tower** | **0.447B** | 0.893 GB | 0.8% | 27-layer ViT (`hidden=1152`, `inter=4304`, `patch=16`, `merge=2`) | **Host RAM (BF16), lazy GPU load** |
| **Hyper-Connections** | **0.343B** | 0.686 GB | 0.6% | `hc_count=4`, `hc_lowrank=256`: 40×2 + final mixer (`down [256,8192]`, `up [8192,256]`, `inject [4,8192]`, `norm [8192]`) | **GPU0 VRAM (Lossless BF16)** |
| **Full Attn (QSA)** | **0.273B** | 0.545 GB | 0.5% | 10 layers (every 4th): 16Q / 2KV, `head_dim=256`, `q_proj [8192,2048]` (Q + sigmoid output gate), `partial_rotary=0.25` (64-dim mRoPE) | **GPU0 VRAM (Q8_0 or BF16)** |
| **Shared Expert** | **0.126B** | 0.252 GB | 0.2% | 40 layers × (`gate/up [512,2048]`, `down [2048,512]`, `shared_expert_gate [1,2048]`) | **GPU0 VRAM (Q8_0 or BF16)** |
| **MTP Dense** | **0.053B** | 0.107 GB | 0.1% | `fc_embedding`, `fc_hidden`, `pre_fc_norm_*`, MTP QSA + HC + router + shared | **GPU0 VRAM (Lossless BF16)** |
| **PLE Projections** | **0.021B** | 0.042 GB | 0.04% | Layer 1: `key_proj [8192,2048]`, `value_proj [2048,2048]`, `conv1d [8192,1,4]`, `norm_query [8192]` | **GPU0 VRAM (Lossless BF16)** |
| **MoE Routers** | **0.021B** | 0.042 GB | 0.04% | 40 layers × `[256, 2048]` | **GPU0 VRAM (Lossless BF16)** |
| **QSA Indexer** | **0.013B** | 0.026 GB | 0.02% | 10 layers: `index_qk_proj [640,2048]` (4Q+1K × 128), `compress_ratio=4`, `budget=2048` (512 blocks) | **GPU0 VRAM (Lossless BF16)** |
| **TOTAL** | **56.823B** | **113.647 GB** | **100%** | **Active params/token (excl. PLE lookup): ~3.32B** (`1.81B` dense + `1.01B` experts + `0.51B` head) | |

### State & Context Memory Footprint (Why 1M Context Fits Easily!)
- **Gated DeltaNet Recurrent State (30 layers, FP16):** `30 × (32 × 128 × 128 × 2B + 8192 × 3 × 2B)` = **32.9 MB per sequence** (constant regardless of sequence length!). Using **FP16** (HyperQwen principle: 10 mantissa bits, 0.000 PPL delta vs FP32; avoid BF16's 7 mantissa bits) cuts state traffic by 2×.
- **QSA KV + Indexer Cache (10 layers, 2 KV heads × 256 dim + 1 Indexer K × 128 dim):**
  - **FP16 KV:** `2.30 GB` per 100K tokens (`23.0 GB` at 1M tokens).
  - **FP8 / INT8 KV:** `1.15 GB` per 100K tokens (**`11.5 GB` at full 1,048,576 context**!).
- **Qwen4 Tokenizer Note (`encoding_qwen4.py`):** Qwen4 uses `tiktoken`-style `ignore_merges` BPE with explicit segment-level `allow_special` separation so user/tool text cannot spoof control tokens (`<|im_start|>`, `<think>`, `<tool_call>`). Our Rust engine must implement segment-aware tokenization (like DSX's `deepseek-recipe`) rather than flat Jinja string rendering.

---

## 3. Ecosystem & Prior Engine Context Gathered

| Engine (Inspected on `.102`) | What We Should Directly Reuse / Adapt | What Does *Not* Fit Our Target |
|---|---|---|
| **DSX** (`~/ai/ds41/dsx`, Rust + CUDA) | • Lock-free `cuStreamWaitValue32` mapped-memory GPU0↔GPU1 exchange (`handoff.rs`)<br>• T16 / EXL3 trellis quantization & `cp.async` staged GPU GEMV + `dequant_t16_f16` prefill (`t16.cuh`)<br>• Repacked Q8_0 dense GEMV (~800 GB/s on 3090), fused HC mixing, tiled split-K sparse decode attention (`21 µs/layer`)<br>• Host-RAM Engram/PLE async prefetch thread (`engram_gather.rs`)<br>• Multi-session prefix cache + OpenAI/Anthropic Rust HTTP server + embedded WebUI (`core/src/server/`) | • CPU expert worker pool & DDR4 arena (unnecessary — 100% of Qwen4 experts fit in 48 GB VRAM!)<br>• Ultra-low 1.5–2.5 bpw T16 bit-rates (too lossy when we have 48 GB VRAM for 32.2B experts)<br>• Adaptive VRAM↔RAM swapping & KTransformers expert deferral (`--defer-rank`, trades KL for CPU latency hiding) |
| **HyperQwen** (`~/ai/HyperQwen`, vLLM patches) | • **FP16** GDN recurrent state (halves traffic, zero PPL loss)<br>• **Vocab-Truncated Draft Head** (40K calibrated token IDs covering 97.5%+ emissions → 5–6× faster draft `lm_head`)<br>• **DFlash2 + Prompt-Lookup / N-gram Chain Drafting** (zero-cost exact speculation on verbatim/code edits)<br>• **Split-KV multi-query verify attention** (keeps all 82 SMs on 3090 busy when verifying `M=5..8` tokens)<br>• **Fast top-k (`k≤64`) + multi-block 248K softmax sampler**<br>• **Lazy CPU vision tower offload** (0 VRAM on text turns)<br>• **Hybrid GDN+KV prefix caching** at block boundaries | • Python/vLLM 0.33.0 runtime overhead & `--fuzz 0` patch fragility<br>• Symmetric `TP=2` NCCL AllReduce over `.102`'s PCIe 3.0 x4 link |
| **Strata / Xolotl** (`~/ai/Strata`, `~/ai/xolotl`) | • Verified reference CUDA math for **`qwen4exp`** (identical core graph to Qwen4-35B-A3B!): `hc.cuh` (single-launch cooperative grid-barrier HC read/write), `ple.cu` & `native_ple_postops.cu`, `native_qsa_indexer.cu`, `fused_gdn.cu` / `gdn_tc.cuh` / `gdn_chunk.cu`<br>• Multi-GPU lessons (`SECOND_GPU.md`): no P2P required; pack remote outputs; warning that naive GPU1 sync can slow M=1 decode | • C++ monolith tied to ggml/CPU-offload packs rather than clean Rust+CUDA multi-GPU speculative engine |
| **Official FP8 / NVFP4 / Unsloth GGUF** | • Exact **Alibaba FP8 & RadixArk NVFP4 `modules_to_not_convert` sensitivity list** (both leave ALL HC, GDN, QSA, indexer, routers, shared experts, PLE projections, embed, lm_head, vision unquantized — ONLY routed experts are quantized!)<br>• Unsloth PLE table error measurements: BF16 `0.0000`, Q8_0 `0.0053`, Q5_1 `0.0377`, IQ4_NL `0.0758` relative RMSE | • Unsloth GGUF packs use k-quants/IQ without Hadamard+LDLQ trellis optimality or `.102`-tailored asymmetric GPU placement |

---

## 4. Quantization Research: Maximizing TPS While Minimizing Divergence

### 4.1 Sensitivity Hierarchy (Grounded in Official FP8 + NVFP4 + DSX/HyperQwen Findings)

1. **Tier 0 — Lossless BF16 (0.0000 Quantization Error):**
   - **Host RAM (0 GB VRAM):** `ple_ngram_table` (40.96 GB), `embed_tokens` (1.02 GB), `vision_tower` (0.89 GB, lazy GPU load). Total host RAM used: **42.9 GB of 128 GB** (leaves 85 GB free!).
   - **GPU0 VRAM (0.91 GB total):** All `hyper_connection*` (`0.686 GB`), `moe_router` (`0.042 GB`), `full_attn_indexer` (`0.026 GB`), `ple_other` (`0.042 GB`), `mtp_dense` (`0.107 GB`), all `conv1d` / `A_log` / `dt_bias` / RMSNorm weights.
2. **Tier 1 — High-Precision Fast GEMV (`Q8_0` vs `BF16`, ~2.04 GB total VRAM):**
   - `linear_attn` (`1.012B`), `full_attn` (`0.273B`), `shared_expert` (`0.126B`), `lm_head` (`0.509B`).
   - **Why Q8_0 beats BF16 here:** These dense matrices are read on **every single token** (~60% of M=1 decode bytes!). Moving `GDN + QSA + Shared + lm_head` from BF16 (`3.84 GB`) → repacked `Q8_0` (`2.04 GB`, `dp4a` / `IMMA` at ~800 GB/s on RTX 3090) increases raw M=1 decode from **~149 → ~204 tok/s (+37%)** while costing **< 0.0005–0.001 KL** (to be verified empirically against BF16 logits on `.102` — if any single GDN projection like `in_proj_a`/`in_proj_b` is sensitive, keep `in_proj_a`/`in_proj_b` in BF16 since they are only `30 × 32 × 2048 × 2B = 3.9 MB` total!).
3. **Tier 2 — Routed Experts (`32.212B` params = 40 × 256 experts + optional `0.805B` MTP experts):**
   - Because we have **~42.5 GB of free VRAM** after Tier 0 + Tier 1, we are NOT constrained to 2-bit!
   - **Candidate Formats to Benchmark (KL vs BF16 + SM86 RTX 3090 Kernel Bandwidth):**
     - **Option 1 (Recommended Primary): EXL3 / T16-Extended Trellis at `5.0 bpw` (or per-layer/per-expert mixed `4.5–6.0 bpw`, ~20–24 GB).**
       - Hadamard-128 incoherence rotation + ExLlamaV3 Viterbi/LDLQ Hessian-weighted quantization (`sigma_reg`, calibrated on Qwen4-35B-A3B's own coding/agentic/reasoning traces!).
       - *Why EXL3/Trellis at 4.5–6.0 bpw?* At 4–6 bpw, trellis quantization achieves **1.5–2× lower KL divergence than scalar GPTQ/AWQ/K-quants at the same bit-rate** (essentially matching Q6_K/Q8_0 fidelity at ~4.5–5.0 bpw!). Note: DSX's T16 codebook was specifically constrained to 1.5–2.5 bpw for *AVX-VNNI CPU* decode; since **100% of Qwen4 experts run on GPU (SM86)**, we can use **full EXL3 GPU trellis (4.0–6.0 bpw)** or extend T16 (`k2 = 8, 10, 12`) with `cp.async` staged GPU GEMV & FP16/INT8 tensor-core verify!
     - **Option 2 (Fastest Kernel / Easiest Bring-up): Sensitivity-Allocated GPTQ / AutoRound `W4A16/W4A8 Marlin` (4.25 bpw) or `Q6_K` / `Q8_0`.**
       - **Q8_0 Experts (35.1 GB):** Zero calibration needed, KL `< 0.001`, instant bring-up & golden correctness baseline, fits in 48 GB with **6.6 GB free** (~280K FP16 or ~570K FP8 context!).
       - **GPTQ/AutoRound INT4 + Hadamard (Marlin W4A16/W4A8, 17 GB):** Mature SM86 tensor-core kernels (especially fast for `M=5..8` speculative verify and prefill via INT8 `mma.sync`!), leaves **26 GB free** for 1M context, though slightly higher KL than EXL3 5bpw.
     - **Non-Uniform Per-Layer & Per-Expert Allocation (DSX `v41_alloc` principle):** Allocate **6.0 bpw** to early/late sensitive layers (layers 0–3, 36–39, and `down_proj` which has 2× sensitivity in SwiGLU) and **4.5–5.0 bpw** to middle layers `gate_up_proj`, achieving **~6.0 bpw KL at ~5.0 bpw average bandwidth**!

### 4.2 Exact VRAM & Speed Roofline Table on `.102` (Dual RTX 3090, 46.4 GB Usable)

Assumes measured `.102` effective GEMV bandwidth `800 GB/s` per 3090 (verify `780 GB/s`), `R = 25 µs` / `50 µs` GPU0↔GPU1 mapped-memory hop, `0.45–0.55 ms` launch/norm/sampler floor, `MTP-4` (`M=5`, `3.0` acc/step, `0.75 ms` draft), `DFlash2` (`M=8`, `4.2` acc/step, `1.20 ms` draft), and **Lossless BF16 PLE in host RAM (41.0 GB)**:

| Profile | VRAM Used | Free VRAM (KV+Act) | Max FP8 KV Context | Est. KL vs BF16 | M=1 Decode (`PP=2` / `ExpSplit 25µs`) | MTP-4 (`PP=2` / `ExpSplit 25–50µs`) | DFlash2 (`PP=2` / `ExpSplit 25–50µs`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: BF16 Dense + Q8_0 Exp** (Baseline) | 39.8 GB | 6.6 GB | ~500K | ~0.0005–0.001 | 141 / 137 t/s | 228 / 253–276 t/s | 247 / 297–319 t/s |
| **B: BF16 Dense + 6.0 bpw Trellis Exp** | 29.8 GB | 16.6 GB | **1M+** | ~0.002–0.004 | 149 / 142 t/s | 264 / 276–304 t/s | 295 / 332–361 t/s |
| **C: BF16 Sens + Q8_0 GDN/Attn + 5.0 bpw** ★ | **24.4 GB** | **22.0 GB** | **1M+** | **~0.004–0.008** | **204 / 184 t/s** | **337 / 336–378 t/s** | **369 / 401–443 t/s** |
| **D: BF16 Sens + Q8_0 GDN/Attn + 4.25 bpw** | 21.2 GB | 25.2 GB | **1M+** | ~0.008–0.014 | 209 / 187 t/s | 361 / 348–394 t/s | 400 / 420–466 t/s |
| **E: BF16 Sens + Q8_0 GDN/Attn + 4.0 bpw** | 20.2 GB | 26.2 GB | **1M+** | ~0.010–0.018 | 211 / 188 t/s | 369 / 352–399 t/s | 411 / 426–474 t/s |

> [!IMPORTANT]
> **Key Quantitative Insight:** Going from **Profile C (5.0 bpw)** down to **Profile E (4.0 bpw)** buys only **+3.4% raw M=1 speed** and **+7% DFlash2 speed**, while roughly **doubling KL divergence**. Conversely, moving `GDN + QSA + Shared + lm_head` from BF16 to Q8_0 buys **+37% M=1 speed** for negligible KL! **Profile C (or 5.0–5.5 bpw mixed sensitivity-allocated trellis + Q8_0 GDN/Attn/Head + BF16 Sensitive/PLE)** sits right on the Pareto knee of **max TPS + min divergence + full 1M context**.

---

## 5. Dual Asymmetric GPU (`x16` + `x4`) Execution Architecture

### The Core Asymmetry Challenge on `.102`
- **GPU0 (PCIe 4.0 x16):** 24.6 GB/s host link — ideal for dense backbone, KV/GDN caches, PLE/embed host ingestion, drafting, and ~40–50% of routed experts.
- **GPU1 (PCIe 3.0 x4 PCH, PHB):** 3.3 GB/s host link, no NVLink P2P — **must NEVER stream weights** and **must minimize cross-GPU sync round trips (`R`)**.

### Topology Comparison & Winning Design
1. **Why Naive TP=2 Loses:** Forces 80+ NCCL AllReduces/token across PCIe 3.0 x4 PHB (`~3.2+ ms` pure sync overhead), hurting M=1 decode (`170 t/s` vs `204 t/s`) and adding complexity to GDN/QSA.
2. **Why Pure PP=2 Wins at M=1, But Loses on Speculative Verify & Prefill:**
   - At `M=1` (no spec), PP=2 pays only **1 hop/token (`15 µs`)** → **204 tok/s**.
   - **HOWEVER**, during **speculative verify (`M=5..8`)**, the birthday problem activates **`~38` (M=5) to `~57` (M=8) unique routed experts per layer** (out of 256)! Under PP=2, only one 3090 computes each layer's 57 experts at a time (`10.2 ms` verify), leaving the second 3090's 800 GB/s HBM completely idle!
3. **Winning Architecture: DSX-Style Asymmetric Expert-Split (Zero Weight Streaming, Zero Attention Sync):**
   - **GPU0 (x16, Main):** Holds ALL Tier-0/Tier-1 dense weights (`2.4 GB`), `lm_head` + 40K draft head (`0.6 GB`), `RadixArk/Qwen4-35B-A3B-Dflash2` (`0.45 GB`), KV + Indexer + GDN state (`~8–12 GB` dynamic), and **~45–50% of every layer's 256 routed experts** (`~9–10 GB`, load-balanced by calibration routing frequency so expected hits per GPU are 50/50!).
   - **GPU1 (x4, Fixed Expert Co-Processor):** Holds the **complementary ~50–55% of every layer's routed experts** (`~11–13 GB`) permanently pinned in VRAM. **Zero weight copies ever.**
   - **Lock-Free Per-Layer MoE Handoff (DSX `handoff.rs` pattern, simplified without CPU worker):**
     1. GPU0 runs GDN/QSA + HC + Router (`topk=8` in registers), writes `[M, 2048]` BF16 input (`4–32 KB`) + `[M, 8]` expert IDs/weights to pinned WC mapped host memory and stores monotonic sequence flag `ROUTE`.
     2. GPU1 (blocked on `cuStreamWaitValue32(ROUTE)`) immediately computes its resident subset of the `~38–57` active experts at full **800 GB/s HBM2e**, writes its `[M, 2048]` partial sum to mapped memory, and stores flag `GPU1`.
     3. Simultaneously, GPU0 runs `shared_expert` + its own resident subset of experts — completely overlapping GPU1's PCIe round trip `R` + compute — then executes `cuStreamWaitValue32(GPU1)` and fuses `combine + HC write`!
   - **Bonus — First-Day Microbenchmark Gate:** Before locking in Expert-Split vs PP=2, run a 10-minute ping-pong microbenchmark on `.102` (with GPUs idle and no CPU DDR4 worker contending!) to measure exact `R` (`cuStreamWaitValue32` WC mapped memory round-trip for 4 KB and 32 KB payloads). If `R ≤ 35 µs`, Asymmetric Expert-Split dominates speculative verify (**400–450+ tok/s**) AND prefill (~1.8× MoE prefill throughput); if `R > 60 µs`, we also support a `--topology pp2` mode with micro-batched prefill!

---

## 6. Native Rust + CUDA Engine Blueprint (`q4x` / `dsx-qwen4`)

Structure as a clean Rust workspace modeled directly on DSX (`core`, `cuda`, `quant`, `server`):

```mermaid
flowchart LR
  subgraph HostRAM["Host RAM (128 GB DDR4)"]
    PLE["PLE N-gram Table\n40.96 GB Lossless BF16\n(async gather thread: 4 KB/tok)"]
    EMB["embed_tokens (1.02 GB BF16)\nvision_tower (0.89 GB BF16 lazy)"]
    XCH["Mapped WC Exchange Buffer\n(ROUTE / GPU1 flags + [M,2048] acts)"]
  end

  subgraph GPU0["GPU0: RTX 3090 (24 GB, PCIe 4.0 x16)"]
    DENSE["Dense Backbone (2.4 GB)\nBF16: HC, Router, Indexer, PLE-proj\nQ8_0: GDN, QSA, Shared"]
    HEAD["lm_head Q8_0 (0.54 GB)\n+ 40K Draft Head (0.08 GB)"]
    DRAFT["DFlash2 (0.45 GB) + Lookup\n+ Optional MTP"]
    KV["FP8/INT8 QSA KV + Indexer K\n+ FP16 GDN State (up to 1M ctx)"]
    E0["~48% Routed Experts\n(5.0 bpw EXL3/Trellis, ~10 GB)"]
  end

  subgraph GPU1["GPU1: RTX 3090 (24 GB, PCIe 3.0 x4)"]
    E1["~52% Routed Experts\n(5.0 bpw EXL3/Trellis, ~11 GB)\nZERO weight streaming"]
  end

  PLE -->|"4 KB/tok prefetched during Layer 0"| DENSE
  EMB -->|"4 KB/tok"| DENSE
  DENSE <-->|"cuStreamWaitValue32 (4-32 KB/layer)"| XCH
  XCH <-->|"cuStreamWaitValue32 (4-32 KB/layer)"| E1
  DENSE <--> E0
  DENSE <--> KV
  DENSE --> HEAD
  DENSE --> DRAFT
```

### Recommended Build Phases (De-Risked, Measured at Every Gate)

1. **Phase 0 — Ground-Truth Baseline & Hardware Probes on `.102` (Day 1):**
   - Measure exact GPU0↔GPU1 mapped-memory ping-pong latency `R` on `.102` (4 KB & 32 KB payloads, CUDA Graph vs stream launch).
   - Run a small reference PyTorch / `transformers` (or `llama.cpp` PR #33626) forward pass on `.102` to capture **exact BF16 teacher logits & per-layer hidden-state golden fixtures** (`layers.0`, `layers.1` post-PLE, `layers.3` post-QSA, final logits, MTP logits) on a diverse eval set (coding, agentic tool calls, math, long-context needle).
2. **Phase 1 — Exact Rust + CUDA Engine with Q8_0 Experts (Profile A — Correctness First):**
   - Port DSX's crate architecture (`core` + `cuda` + `server`), reusing DSX's `gpu.rs`, `handoff.rs`, `Q8_0` GEMV, and OpenAI/Anthropic server + WebUI.
   - Implement Qwen4-specific kernels (validated against Phase 0 golden fixtures to `< 1e-3` max diff):
     - **Gated Residual / Hyper-Connections** (cooperative fused grid-barrier kernel, modeled on Strata `hc.cuh` + DSX fused HC)
     - **Layer-1 PLE N-gram Host Gather + Conv1D + 4-Branch Gated Injection** (lossless BF16 table in RAM, prefetched during Layer 0)
     - **Gated DeltaNet** (FP16 recurrent state decode + chunked tensor-core prefill)
     - **Qwen Sparse Attention + 4-Head MQA Indexer** (4-token block pooling, top-512 block selection, split-KV multi-query verify kernel for `M=1..16`, FP8/INT8 KV)
     - **Segment-Aware Qwen4 Tokenizer** (`encoding_qwen4.py` exact parity) + Fast small top-k / multi-block 248K softmax sampler.
   - **Gate 1:** Bit-for-bit/KL `< 0.001` vs BF16 teacher logits; measure baseline Q8_0 tok/s (target: ~140+ M=1, ~250–300+ speculative).
3. **Phase 2 — Calibration & High-Fidelity Quantization (`Profile C`: 5.0 bpw Trellis / Mixed Precision):**
   - Collect layer-streamed Hessians on Qwen4-35B-A3B's own coding/agentic/reasoning traces (DSX `quant/` methodology).
   - A/B test on our Phase 0 BF16 teacher-logit eval set:
     1. Dense `GDN + QSA + Shared + lm_head`: BF16 vs Q8_0 (verify KL delta `< 0.001` and `+35%` M=1 speedup).
     2. Routed experts: **EXL3 / Extended-Trellis 5.0 bpw** vs **mixed 4.5/5.0/6.0 bpw** vs **GPTQ/AutoRound Marlin W4A16/W4A8** vs **Q6_K** — plot the exact `(KL, tok/s, VRAM)` Pareto curve on `.102`!
   - Also build **calibrated 40K draft vocabulary** (HyperQwen `build_draft_vocab.py` principle) from Qwen4's own generated tokens.
   - **Gate 2:** KL `< 0.008` vs BF16 teacher, `> 20 GB` free VRAM (1M context headroom), `> 200 tok/s` raw M=1.
4. **Phase 3 — Speculative Decoding Stack (Max TPS):**
   - Integrate **`RadixArk/Qwen4-35B-A3B-Dflash2`** (block size 8, hooked into layers `[19, 23, 27, 31, 35]`) with 40K draft head + **HyperQwen prompt-lookup / n-gram chain drafting** (free 10–15 tok/step on code edits & quoting) + **native Qwen4 MTP** fallback!
   - Tune `M=5..8` batched expert kernels (`IMMA` / FP16 TC dequant-fused MoE) across GPU0 + GPU1 in parallel.
   - **Gate 3:** Sustained **380–450+ tok/s** on code/agentic workloads with **exact lossless rejection sampling** (zero extra divergence from speculation!).
5. **Phase 4 — Production Serving, Hybrid Prefix Cache & Lazy Vision:**
   - Add DSX's multi-session prefix cache with GDN recurrent-state + QSA KV + Indexer K boundary checkpoints, lazy CPU-offloaded vision tower (`model.visual`), and OpenAI/Anthropic + WebUI server on `.102`.


---

## 7. External Research Learnings (Unsloth Dynamic 3.1, vLLM Recipe, RadixArk NVFP4, MLX oQ4e)

Ingested directly from Unsloth's Qwen4-35B-A3B GGUF headers (`UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`), Unsloth's Qwen4 docs, vLLM's Qwen4 recipe, `RadixArk/Qwen4-35B-A3B-NVFP4`, and `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`:

1. **Back-Half + `down_proj` Sensitivity Gradient (Unsloth GGUF Headers):**
   - `UD-Q4_K_XL` (24.72 GB non-PLE, KLD `0.0375`, Top-1 `93.20%`): `down_exps` = **Q5_K** (L0–15) / **Q6_K** (L16–39, never 4-bit); `gate/up_exps` = **Q4_K** (L0–23) / **Q5_K** (L24–39).
   - `UD-Q5_K_XL` (27.84 GB, KLD `0.0278`, Top-1 `94.20%`): `down_exps` = **Q6_K** (L0–40); `gate/up_exps` = **Q5_K** (L0–31) / **Q6_K** (L32–40).
   - `UD-Q6_K_XL` (30.45 GB, KLD `0.0247`, Top-1 `94.52%`); `UD-Q8_K_XL` (40.53 GB, KLD `0.0171`, Top-1 `95.49%`).
   - **Action for `quant-lab`:** Test back-half + `down_proj`-weighted EXL3 trellis (`gate_up`: 4.5 bpw L0–23 / 5.0–5.5 bpw L24–39; `down`: 5.0–5.5 bpw L0–15 / 6.0 bpw L16–39, ~5.1 bpw avg) AND A/B **BF16 HC vs Q8_0 HC** (Unsloth & MLX quantize HC to 8-bit; Alibaba FP8/NVFP4 keep BF16).
2. **Native QAT-Trained NVFP4 KV Cache + FP8 Indexer KV (vLLM Recipe):**
   - Qwen4-35B-A3B was QAT-trained for **NVFP4 KV** (`E2M1` block-16 + FP8 scale, 3.6× smaller than BF16 → ~6.4 GB at 1M ctx) with **FP8 indexer KV**.
3. **MTP Depth & Index Sharing (Unsloth + vLLM):**
   - Native MTP greedy acceptance: ~89% (d=1), ~68% (d=2, MTP optimum), ~48–51% (d=3). vLLM enables `index_share_for_mtp_iteration: true` to reuse sparse indexer top-k blocks across MTP steps.
4. **Reference Consumer Anchor:** Mainline llama.cpp `UD-Q4_K_XL` on RTX 5090 = `174.9 t/s` code / `168.6 t/s` prose raw M=1, `224.0 t/s` MTP-1.
5. **API Compatibility:** Accept `reasoning_effort: "none"` as an alias for `"off"` (vLLM convention).
