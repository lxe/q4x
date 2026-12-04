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
- **QSA KV + Indexer K Cache (10 layers, 2 KV heads × 256 dim + 1 Indexer K × 128 dim):** `1.15 GB / 100K` tokens in INT8/FP8 (`11.5 GB` at full native **1,048,576** context).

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
1. **Hyper-Connections (`hc.cuh`):** 4 parallel residual streams (`hc_count=4`, `hc_lowrank=256`, `8192`-wide state) with learned low-rank down/up projections and branch injection gates before every attention and MoE block, plus a final `hyper_connection_mixer` feeding `lm_head` directly.
2. **Layer-1 PLE N-gram Injection (`ple.cuh` + `q4x-core::ple`):** Bigram/trigram hash lookup using `layer_multipliers`, `ngram_heads_offsets`, and `ngram_heads_vocab_sizes` across 128 host-RAM shards (`0/256` hash mismatches vs BF16 teacher), passed through a **dilated causal `conv1d` (`dilation=3, kernel=4`)**, `norm_query`, `key_proj [8192,2048]`, and `value_proj [2048,2048]` gated residual injection.
3. **Gated DeltaNet (`gdn.cuh`):** 30 linear-attention layers (`16` QK heads × `128`, `32` V heads × `128`), causal `conv1d` (`k=4`), `A_log`/`dt_bias` decay, L2 normalization, **FP16** recurrent state update (`100%` coalesced 64B warp layout), gated RMSNorm, and `out_proj`.
4. **Qwen Sparse Attention + 4-Head MQA Indexer (`qsa.cuh`):** 10 full-attention layers (`16` Q / `2` KV, `head_dim=256`, 64-dim partial interleaved mRoPE, Q sigmoid output gate) paired with a lightweight 4Q/1K (`dim=128`) sparse indexer that pools keys in 4-token blocks and selects top-512 blocks (`budget=2048`). Supports `INT8`/`FP8`/`FP16` KV and split-KV multi-query verify (`M=1..16`) with device-side `pos_ptr` for static CUDA Graph capture.
5. **EXL3 Trellis & Unique-Expert Grouped MoE (`trellis.cuh`, `moe.cuh`):**
   - Branchless 64-bit EXL3 trellis unpacker supporting `k2 = 8..12` (4.0–6.0 bpw) across `mul1` (`0x83DCD12D`), `mcg`, and `t16` codebooks with Hadamard-128 (`suh`/`svh`).
   - 4-way Split-K GEMV (`-28.5%` M=1 MoE latency) and `moe_group_unique_experts` (`<1.5 µs`) deduplicating active experts across `M=8` verify tokens (`64 → 17–22` unique experts, **~3.2× HBM reduction**).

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
Full `M=1` and `M=8` decode/verify graphs are captured across both GPU0 and GPU1 streams (using device-side `pos_ptr` and `cuStreamWaitValue32_v2` nodes) across dense and sparse QSA regimes (`24/24` bit-exact parity vs eager).

---

## 4. Speculative Decoding & Serving Stack

- **Speculative Decoding (`crates/q4x-cuda/src/spec.rs`):**
  - **Prompt-Lookup Drafting:** Zero-cost (`0.00 ms`) n-gram continuation lookup from the request's own token history (verbatim/code edits).
  - **RadixArk DFlash2 (`Qwen4-35B-A3B-Dflash2`):** 5-layer sliding-window block-size-8 drafter conditioned on target hidden states from layers `[19, 23, 27, 31, 35]`, paired with a **40,960-token calibrated draft vocabulary** (`draft_vocab_ids.json`, 99.86% held-out code/agent coverage).
  - **Native MTP:** Built-in Qwen4 Layer-40 full-attention MoE drafter supported as `--spec mtp`.
  - **Exact Lossless Verification:** Exact rejection sampling with `0.08–0.11 ms` rollback of GDN FP16 state, conv1d ring, QSA KV position, PLE conv1d ring, and indexer state.
- **Serving & Hybrid Prefix Cache (`crates/q4x-server/`):**
  - OpenAI (`/v1/chat/completions`, `/v1/responses`, `/v1/models`), Anthropic (`/v1/messages` with `thinking` + `tool_use`), and embedded llama.cpp WebUI (`/`, `/props`, `/slots`, SSE `timings`) compiled directly into the binary via `rust-embed`.
  - Exact `encoding_qwen4.py` segment tokenizer (`allow_special` anti-injection isolation, `reasoning_effort`: `xhigh|high|low|off|none`, `parse_assistant_response_ids`).
  - Bounded host-RAM LRU multi-session prefix cache snapshotting both GDN FP16 recurrent+conv1d states and QSA KV+Indexer K at prompt and periodic anchor boundaries.
