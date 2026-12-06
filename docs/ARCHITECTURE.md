# q4x Architecture

`q4x` is a native Rust + CUDA (`sm_86`+) inference engine engineered specifically for **`Qwen/Qwen4-35B-A3B`** (`qwen4_moe`) on asymmetric desktop multi-GPU hardware (reference target: **GPU0** RTX 3090 24 GB on PCIe 4.0 x16, **GPU1** RTX 3090 24 GB on PCIe 3.0 x4 PCH without NVLink/P2P, 128 GB host DDR4).

---

## 1. Model Anatomy & Memory Placement

`Qwen/Qwen4-35B-A3B` contains **56.823B** total parameters (`113.65 GB` BF16 across 33 shards), split cleanly between host RAM and dual-GPU VRAM:

| Component | Params | BF16 Size | `qwen4-best.q4x` | Placement | Access Pattern |
|---|---:|---:|---:|---|---|
| **PLE N-gram Table** (Layer 1, 128 shards) | 20.480B | 40.96 GB | Lossless BF16 (external) | **Host RAM** | 4 KB/token (`16 × 128` BF16) via persistent `PlePrefetcher` |
| **`embed_tokens`** (`[248320, 2048]`) | 0.509B | 1.02 GB | Lossless BF16 (external) | **Host RAM** | 4 KB/token O(1) row lookup |
| **Vision Tower** (27-layer ViT) | 0.447B | 0.89 GB | Lossless BF16 (external) | **Host RAM (lazy)** | Streamed on demand when images arrive (`0 GB` VRAM on text turns) |
| **Tier-0 Sensitive Weights** (HC, routers, indexers, PLE proj, `in_proj_a/b`, norms, MTP dense) | 0.456B | 0.91 GB | **Lossless BF16** | **GPU0 VRAM** | Read every token; never quantized |
| **Tier-1 Dense GEMVs** (30× GDN, 10× QSA, 40× shared expert, `lm_head`) | 1.920B | 3.84 GB | **Repacked `Q8_0`** (`2.03 GB`) | **GPU0 VRAM** | Planar DP4A GEMV (`~800 GB/s` on 3090); `lm_head` Q8_0 adds `0.00001` KL |
| **Tier-2 Routed Experts** (40×256 MoE + MTP experts) | 33.017B | 66.04 GB | **EXL3 `mul1` Trellis** (`21.56 GB`) | **GPU0 (~50%) + GPU1 (~50%)** | Zero CPU experts, zero PCIe weight streaming; 50.00%/50.00% traffic split |
| **DFlash2 Speculative Drafter** (`RadixArk`) | 0.40B | 0.79 GB | **`Q8_0`** (`0.55 GB`) + 40K draft head | **GPU0 VRAM** | Parallel block-size-8 drafting hooked into target layers `[19,23,27,31,35]` |

Total VRAM for `qwen4-best.q4x` + `DFlash2-Q8`: **`~25.0 GB`** across `46.4 GB` usable dual-3090 VRAM, leaving **`~21.4 GB`** free for KV cache, GDN recurrent state, and activations:
- **Gated DeltaNet Recurrent State (30 layers, FP16):** `32.9 MB` per sequence (constant with context length; FP16 keeps 10 mantissa bits vs BF16's 7, halving state bandwidth with zero PPL loss).
- **QSA KV + Indexer K Cache (10 layers, 2 KV heads × 256 dim + 1 Indexer K × 128 dim):**
  - `--kv-mode int8` (default): `1.15 GB / 100K` tokens (`11.5 GB` at full native **1,048,576** context).
  - `--kv-mode nvfp4`: QAT-native block-16 `E2M1` FP4 (`0.625 B/elem` incl. FP16 block scales → `~6.4 GB` QSA KV + `~3.2 GB` FP16 indexer K at **1,048,576** context).
- **Host-RAM PLE Pre-Warmer:** `HostEmbedPle::maybe_prewarm_ram` (`Q4X_PLE_PREWARM=bg|sync|0`, default `bg` when `MemAvailable >= 48 GiB`) sequentially faults all 128 BF16 PLE shards into Linux page cache, cutting Layer-1 PLE gather time during `M=8` verify from `2.03 ms` down to **`0.15 ms`**.

---

## 2. Forward Pass Execution Flow

```mermaid
flowchart TD
  Tok["Segment-Aware Qwen4 Tokenizer (tiktoken + allow_special)"] --> Emb["Host-RAM BF16 embed_tokens (4 KB/tok)\n+ Async PlePrefetcher (16x128 BF16)"]
  Emb --> L0["Layer 0: HC Read -> Gated DeltaNet (FP16 state) -> HC Write\n-> MoE (GPU0 + GPU1 ExpertSplit)"]
  L0 --> L1["Layer 1: PLE Injection (dilated d=3 k=4 conv1d + 4-branch gate)\n-> GDN -> MoE"]
  L1 --> Loop["Layers 2..39: 10x [3x GDN + 1x QSA Sparse Attn (budget=2048)]\nEach layer: Fused HC -> Attn/GDN -> Router top-8 -> Dual-GPU MoE"]
  Loop --> Mix["Final Hyper-Connection Mixer (no extra RMSNorm) -> Q8_0 lm_head"]
  Mix --> Samp["Fast Small-k Top-k (k=20) + Multi-Block 248K Softmax"]
  Loop -.->|"Layers 19,23,27,31,35 hidden taps"| DF2["DFlash2 Block-8 Drafter + 40K Draft Head\n+ Zero-Cost Prompt-Lookup"]
  DF2 -.->|"M=8 parallel verify + lossless rejection + state rollback"| Loop
```

### Key Qwen4-Specific Operators (`crates/q4x-cuda/src/kernels/`)
1. **Hyper-Connections (`hc.cuh`):** 4 parallel residual streams (`hc_count=4`, `hc_lowrank=256`, `8192`-wide state) with learned low-rank down/up projections and branch injection gates before every attention and MoE block, plus a final `hyper_connection_mixer` feeding `lm_head` directly. Decode (`M=1`) uses 2-row/CTA bit-shift BF16 `hc_down_inject_t1` + 1 KB smem `hc_up_mix_t1`; speculative verify (`M=2..8`) uses **SM86 BF16 Tensor Core `mma.sync.m16n8k16`** (`hc_down_inject_mma_t8` + `hc_up_mix_mma_t8`, cutting HC from `4.58 ms` → **`2.20 ms`**) plus fused `hc_combine_and_norm` and `moe_combine_hc_and_norm` across layers 1–38.
2. **Layer-1 PLE N-gram Injection (`ple.cuh` + `q4x-core::ple`):** Bigram/trigram hash lookup using `layer_multipliers`, `ngram_heads_offsets`, and `ngram_heads_vocab_sizes` across 128 host-RAM shards (`0/256` hash mismatches vs BF16 teacher), passed through a **dilated causal `conv1d` (`dilation=3, kernel=4`)**, `norm_query`, `key_proj [8192,2048]`, and `value_proj [2048,2048]` gated residual injection.
3. **Gated DeltaNet (`gdn.cuh`):** 30 linear-attention layers (`16` QK heads × `128`, `32` V heads × `128`), fused `gdn_conv1d_silu_l2norm` (double-buffered, eliminating HBM round-trip), fused `gemv_bf16_dual_k2048` (`in_proj_a+b`), `A_log`/`dt_bias` decay (FP64 transcendentals hoisted/parallelized), **FP16** recurrent state (`gdn_recurrent_f16` for decode/verify and **`gdn_keyhead_f16`** for prefill — grouping both V-heads per K-head in 128 CTAs with double-buffered 16B `cp.async` token-block prefetch, 4-way split FMA chains, and 2 `__syncthreads()`/token, cutting 4K GDN prefill `349 → 113 ms`, **3.1× faster**!), gated RMSNorm with fused in-place `Q8_INPLACE` quantization (`gdn_gated_rmsnorm_sigmoid`), and fused dual-projection `gemv_q8r_dual_mma_t8` / coalesced `int4` `__dp4a` `out_proj`.
4. **Qwen Sparse Attention + 4-Head MQA Indexer (`qsa.cuh`):** 10 full-attention layers (`16` Q / `2` KV, `head_dim=256`, 64-dim partial interleaved mRoPE via zero-`pow()` `__constant__` `QSA_INV_FREQ_1E7`, Q sigmoid output gate) paired with a lightweight 4Q/1K (`dim=128`) sparse indexer that pools keys in 4-token blocks and selects top-512 blocks (`budget=2048`) via a persistent grid-stride `qsa_indexer_score` (`<= 128` X-blocks even at 1M ctx). Supports `INT8`, QAT-native block-16 `E2M1` `NVFP4` (warp-coalesced `uint32_t` loads + branchless pure-ALU E2M1 → IEEE-754 FP16 bit conversion + `__hmul2`), and `FP16` KV, with **SM86 FP16 Tensor Core FlashAttention (`qsa_attn_prefill_mma`, `151 → 36 ms`, 4.2× faster)** for dense causal prefill, **SM86 FP16 Tensor Core GQA-8 sparse prefill (`qsa_attn_sparse_prefill_mma`, `182 → 111 ms`, zero `part_o`, fused sigmoid gate)** for `>2048` prefill, and **SM86 Tensor Core `mma.sync.m16n8k16` split-KV (`qsa_attn_splitkv`, `341 → 107 µs/layer`)** + fused `Q8_INPLACE` output gate for decode/verify, with device-side `pos_ptr` for static CUDA Graph capture.
5. **EXL3 Trellis & Unique-Expert Grouped MoE (`trellis.cuh`, `moe.cuh`):**
   - Fast `__funnelshift_r` EXL3 trellis unpacker supporting `k2 = 8..12` (4.0–6.0 bpw) across `mul1` (`0x83DCD12D`), `mcg`, and `t16` codebooks with Hadamard-128 (`suh`/`svh`).
   - 1-warp raw-logit top-8 router (`8 expf`, zero `__syncthreads()`) fused with shared-expert gate scalar (`gemv_bf16_aux1_k2048`).
   - Lean low-register **SM86 FP16 Tensor Core `mma.sync.m16n8k16`** grouped Trellis kernels: `moe_trellis_inner_mma_mul1` / `moe_trellis_inner_m1_mul1` for decode/verify, and **`moe_trellis_inner_mma_prefill_mul1`** (`N=64, M=64` smem-staged No-Split-K with `s_x[2][64][16]` shared across 4 warps and `grid.z = 4` hot-expert M-splitting, cutting 4K MoE prefill `348 → 142 ms`, **2.45× faster**!) paired with **2,048-token chunked CSR prefill** (`moe_group_unique_csr` + aliased `_work_arena` Scratch keeping GPU0 at `23.8 / 24.6 GB` at full 1M NVFP4 context!).
   - Asymmetric PCIe 3.0 x4 exchange: BF16 zero-copy WC handoff for `M=1..16` decode/verify and **block-32 `Q8_0` WC exchange** (`router_topk8_publish_q8`, `moe_unpack_x_q8`, Q8 `moe_trellis_down_reduce`, Q8 `moe_combine_hc`) for `T >= 64` prefill, cutting GPU1 PCIe 3.0 x4 transfer traffic in half (`8.0 → 4.25 MB`, `410 → 236 ms` on 4K prefill!).

---

## 3. Asymmetric Dual-GPU Execution (`handoff.rs`)

Hardware probe (`probes/pcie_pingpong.cu`, `.102` SM86, CUDA 13.5, GPU0 x16 ↔ GPU1 x4 PCH):
- Zero-copy kernel store/load over `CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP | WRITECOMBINED` + `cuStreamWaitValue32_v2`/`cuStreamWriteValue32_v2`:
  - `0 B` flag floor: **`12.4 µs/hop`**
  - `4 KB` (`M=1`): **`24.2 µs/hop`** (vs `38.6 µs` for `cuMemcpyAsync`)
  - `32 KB` (`M=8`): **`37.5 µs/hop`** (vs `60.1 µs` for `cuMemcpyAsync`)

### Three Supported Topologies (`--topology`)
- **`expert-split` (default):** Every layer's 256 experts are partitioned 50/50 by calibrated routing frequency (`expert-rank.json`) into exact 50.00%/50.00% expected traffic between GPU0 and GPU1. GPU0 publishes `[M, 2048]` BF16 input + `[M, 8]` router picks directly into mapped WC host memory and increments the monotonic `ROUTE` flag; GPU1 wakes via `cuStreamWaitValue32_v2`, runs its resident unique experts at full HBM2e bandwidth, writes `[M, 2048]` partial sums, and increments `GPU1`. GPU0 overlaps `shared_expert` + its own resident experts with GPU1's entire round-trip (`wait_gpu1 = 3.1 µs` at `M=8` verify).
- **`pp2`:** Layers 0–19 on GPU0, layers 20–39 on GPU1 (1 hop/token, forwarding DFlash2 hidden taps from L19/23/27/31/35). Slightly faster at raw `M=1` (`110.3` vs `102.4 tok/s`), slower on prefill (`560.7` vs `626.3 tok/s`).
- **`single`:** All weights on GPU0 (only viable for short context without DFlash2 on 24 GB).

### Dual-GPU CUDA Graphs
Full **`M = 1..=8`** decode and speculative verify graphs are captured on demand across both GPU0 and GPU1 streams (using device-side `pos_ptr` and `cuStreamWaitValue32_v2` nodes) across dense and sparse QSA regimes, supporting **both greedy (`temp = 0`) and non-greedy (`temp > 0`) sampling** (`24/24` bit-exact parity vs eager).

---

## 4. Speculative Decoding & Serving Stack

- **Speculative Decoding (`crates/q4x-cuda/src/spec.rs`):**
  - **Prompt-Lookup Drafting:** Zero-cost (`0.00 ms`) n-gram continuation lookup from the request's own token history (verbatim/code edits).
  - **RadixArk DFlash2 (`Qwen4-35B-A3B-Dflash2`):** 5-layer sliding-window block-size-8 drafter conditioned on target hidden states from layers `[19, 23, 27, 31, 35]`, with fused `Q+K+V` triple MMA, fused `gate+up+SwiGLU` MMA, **FP16 sliding-window KV rings** (snapshotted/restored in the prefix cache) + **SM86 Tensor-Core `mma.sync.m16n8k16` block attention (`df2_block_attn`, `242 → 67 µs/layer`)**, and an INT8 Tensor-Core 40,960-token calibrated draft head (`draft_vocab_ids.json`, 99.86% held-out code/agent coverage).
  - **Native MTP (`--spec mtp`):** Built-in Qwen4 Layer-40 full-attention MoE drafter with fast KV-only prefill/accepted-token ingestion (`mtp_ingest_kv`) and `M = 5` CUDA Graphs.
  - **Exact Lossless Verification & GPU Top-K Sampling:** Exact rejection sampling with GPU `sampler_topk_p1/p2` (`1.28 KB` D2H instead of `7.95 MB` FP32 logits for non-greedy `T > 0` verify) and `0.07–0.10 ms` rollback of GDN FP16 state, conv1d ring, QSA KV position, PLE conv1d ring, and indexer state.
- **Serving & Hybrid Prefix Cache (`crates/q4x-server/`):**
  - OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages` with `thinking` + `tool_use`), **incremental live-streaming `<tool_call>` JSON argument deltas**, and embedded llama.cpp WebUI (`/`, `/props`, `/slots`, SSE `timings`) compiled directly into the binary via `rust-embed`.
  - Exact `encoding_qwen4.py` segment tokenizer (`allow_special` anti-injection isolation, `reasoning_effort`: `xhigh|high|low|off|none`, `parse_assistant_response_ids`).
  - Bounded host-RAM LRU multi-session prefix cache snapshotting GDN FP16 recurrent+conv1d states, QSA KV+Indexer K, and the compact FP16 DFlash2 KV ring at prompt and periodic anchor boundaries.

---

## 5. Verified Hardware Benchmarks (2× RTX 3090, SM86, CUDA 13.5)

Measured live on `.102` (GPU0 RTX 3090 PCIe 4.0 x16 + GPU1 RTX 3090 PCIe 3.0 x4 PCH, full **`--ctx 1048576 --kv-mode nvfp4`** 1M context, `qwen4-35b-a3b-amalgam.q4x`, Dual-GPU CUDA Graphs enabled, `16/16` 100% golden top-1 parity):

| Workload / Config | Topology | VRAM (GPU0 / GPU1 + 1M KV) | Prefill | Decode Throughput |
|---|---|---:|---:|---:|
| **`v0.1.5` Live Server (`live_bench.py` + `3.5K` Agent Prompts, `M=8`, `VL1=0.12`, `Q80P` + `ReplaySSM`)** | `expert-split` (`0.50`) | **22.8 / 10.6 GiB** (`nvidia-smi`, 1M NVFP4) | **3,332–3,643 tok/s** (`1.7K–11.5K`) | **313–346 tok/s** short code (`T=0.0`/`T=1.0`), **308–454 tok/s** @ `2.8K–3.5K` agent context (`10.1–11.4 ms/step`, 0 eager misses) |
| **Wave 5 `v0.1.4` Live Server (`live_bench.py`, `M=8`, `VL1=0.12`, `Q80P` + `ReplaySSM`)** | `expert-split` (`0.50`) | **22.8 / 10.6 GiB** (`nvidia-smi`, 1M NVFP4) | **3,316–3,646 tok/s** (`1.7K–11.5K`) | **308–344 tok/s** live code (`T=0.0`/`T=1.0`), **243–299 tok/s** live prose (`10.1–11.4 ms/step`) |
| **Raw `M=1` Decode** (`--spec none`) | `pp2` | 11.74 / 11.40 GB (+9.63 GB split) | 1,483 / 1,736 tok/s (`pp512`/`pp2048`) | **136.7 tok/s** (`7.31 ms/tok`) |
| **Raw `M=1` Decode** (`--spec none`) | `expert-split` (`0.48`) | 12.67 / 10.46 GB (+9.63 GB) | **1,968 / 3,203 / 3,244 / 3,242 / 3,203 tok/s** (`pp512`/`2K`/`4K`/`8K`/`16K`) | **127.7 tok/s** (`7.83 ms/tok`) |
| **DFlash2-Q8 (`q4x bench`, `pp2K–16K`, `M=8`)** | `expert-split` (`0.48`) | 23.82 / 10.90 GiB total (`nvidia-smi`, 1M KV) | **3,243.6 tok/s** (`4,096` tok in `1.26 s`; **`3,203 tok/s`** @ `16K` in `5.12 s`) | **208–262 tok/s** (`17.2 ms/step`) |
| **Native MTP (`M=5`, `seq 1` / `seq 2`)** | `expert-split` (`0.40`) | 11.35 / 12.40 GB (+9.63 GB) | 1,655–1,684 tok/s | **147.6–152.0 tok/s** (`15.0 ms/step`) |
| **Live Server API — Python Code (`pt=37`, `T=0.0`)** | `expert-split` (`0.48`) | 23.82 / 10.90 GiB (`nvidia-smi`) | — | **235.9 tok/s** (`256` tok) |
| **Live Server API — Thinking (`pt=37`, `T=1.0`)** | `expert-split` (`0.48`) | 23.82 / 10.90 GiB (`nvidia-smi`) | — | **160.9 tok/s** (`256` tok) |
| **Live Server API — 1.7K Context (`pt=1,692`, `T=0.0`)** | `expert-split` (`0.48`) | 23.82 / 10.90 GiB (`nvidia-smi`) | **3,454.1 tok/s** (`0.49 s` TTFT) | **169.8 tok/s** (`pt=1,807`) |
| **Live Server API — 6K Sparse Needle (`pt=5,750`, `T=0.0`)** | `expert-split` (`0.48`) | 23.82 / 10.90 GiB (`nvidia-smi`) | **3,232.6 tok/s** (`1.78 s` TTFT) | **141.2 tok/s** (flat `2K → 6K+`) |
| **Live Server API — 6K Sparse Thinking (`pt=5,739`, `T=1.0`)** | `expert-split` (`0.48`) | 23.82 / 10.90 GiB (`nvidia-smi`) | **3,192.1 tok/s** (`1.80 s` TTFT) | **126.3 tok/s** |
| **Live Server API — 11.5K Sparse Needle (`pt=11,458`, `T=0.0`)** | `expert-split` (`0.48`) | 23.82 / 10.90 GiB (`nvidia-smi`) | **3,146.1 tok/s** (`3.64 s` TTFT) | **117.9 tok/s** (exact needle recall) |

### 4,096-Token Prefill `nsys` Breakdown (`2,048`-tok chunks, `1.26 s` wall = `3,244 tok/s`, up from `2.28 s` / `1,796 tok/s`)
- **GPU0 (`~890 ms` active compute):**
  - cuBLAS FP16/BF16 dense projections (`Kernel2` + `ampere_s16816gemm_*`): `~280 ms` (`dequant_q8r_f16` down `87.6 → 11.2 ms`)
  - `moe_trellis_inner_mma_prefill_mul1` (`N=64, M=64` smem-tiled No-Split-K): **`142.3 ms`** (down from `348.4 ms`, **2.45× faster**)
  - `gdn_keyhead_f16` (`2` V-heads/CTA, `cp.async`, 2 syncs/tok): **`112.5 ms`** (down from `349.2 ms`, **3.10× faster**)
  - `qsa_attn_sparse_prefill_mma` (`>2048` sparse Tensor Core + pure-ALU NVFP4): **`110.8 ms`** (down from `182.0 ms`, **1.64× faster**, zero `part_o`)
  - `qsa_attn_prefill_mma` (`<=2048` dense FlashAttention + pure-ALU NVFP4): **`36.0 ms`** (down from `150.7 ms`, **4.18× faster**)
  - `gdn_conv1d_silu_l2norm`: `49.2 ms`; `hc_*`: `~80 ms`; `router_topk8_publish_q8` + `moe_combine_hc`: `63.8 ms`.
- **GPU1 (`373 ms` total across 80 layers, down from `682 ms`):**
  - `moe_trellis_inner_mma_prefill_mul1`: **`124.1 ms`** (down from `260.4 ms`, **2.10× faster**)
  - Block-32 `Q8_0` PCIe 3.0 x4 exchange (`moe_unpack_x_q8` `113.3 ms` + `moe_trellis_down_reduce` `123.1 ms`): **`236.4 ms`** (down from `409.7 ms` BF16).

### Graphed `M=8` Sparse Verify `nsys` Breakdown (`4,096` ctx, `qwen4-35b-a3b-amalgam.q4x`, `expert-split 0.48`)
- **40-layer graphed `M=8` sparse forward + DFlash2 draft = `~15.9 ms/step` (`97%+` GPU0 util, `0.09 ms` GPU1 wait):**
  - `moe_trellis_inner_mma_mul1`: `2.36 ms` (GPU1 overlapped in parallel)
  - `gemv_q8r_dp4a_t8` + `gemv_q8r_dual_mma_t8`: `3.36 ms` (QSA/GDN/lm_head projections)
  - `hc` BF16 MMA (`hc_down_inject_mma_t8` + `hc_up_mix_mma_t8`): `2.24 ms`
  - `qsa_attn_splitkv` (SM86 FP16 Tensor Core `mma.sync.m16n8k16`, `2,052` sparse NVFP4 KV): **`1.07 ms`** (`107.0 µs/layer`, down from `3.41 ms`)
  - `gdn_recurrent_f16`: `0.88 ms` (`29.3 µs/layer`)
  - `df2_block_attn` (SM86 FP16 Tensor Core `mma.sync.m16n8k16`, `2,048` FP16 ring): **`0.33 ms`** (`66.6 µs/layer`, down from `1.21 ms`)
  - `qsa_indexer_select`: `0.24 ms`; `qsa_indexer_score` (persistent grid): `< 0.15 ms`; `rollback`: `0.08 ms`.

---

## 6. Repository Layout

```text
q4x/
├── crates/
│   ├── q4x-core/     # Qwen4 config, sharded safetensors, Q4X v1 format, exact tiktoken segment tokenizer,
│   │                 # lossless host-RAM PLE N-gram hasher/prefetcher, Q8/Trellis/INT4 & CPU ref ops
│   ├── q4x-cuda/     # SM86 CUDA runtime, lock-free dual-GPU handoff, Dual-GPU CUDA Graphs,
│   │                 # HC/PLE/GDN/QSA+Indexer/Q8/Trellis/MoE/Sampler kernels, DFlash2/Lookup/MTP, q4x-verify
│   └── q4x-server/   # OpenAI + Anthropic HTTP server, embedded llama.cpp WebUI (rust-embed),
│                     # multi-session hybrid GDN+KV prefix cache, `q4x serve | eval | bench` CLI
├── quant/            # Q4X packer (`pack_q8.py`), per-expert Hessian calibration, KL/Top-1 Pareto ablation
│                     # (`ablate.py`), dual-GPU EXL3 trellis builder (`trellis_pool.py`), draft vocab builder,
│                     # single-amalgam packager (`pack_amalgam.py`), and `PARETO_REPORT.md`
├── probes/           # PCIe asymmetric ping-pong microbenchmark (`pcie_pingpong.cu`), tokenizer vector &
│                     # exact BF16 teacher fixture generators
├── scripts/          # `.102` exclusive GPU lock (`gpu-lock-102.sh`) and remote sync/build (`sync-build-102.sh`)
└── docs/             # ARCHITECTURE.md, QUANTIZATION.md, BLUEPRINT.md
```
