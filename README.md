<h1 align="center">q4x</h1>

<p align="center"><b>Native Rust + CUDA inference engine for <a href="https://huggingface.co/Qwen/Qwen4-35B-A3B">Qwen4-35B-A3B</a> on dual asymmetric consumer GPUs</b><br>
2× RTX 3090 (PCIe 4.0 x16 + PCIe 3.0 x4) &amp; 128 GB RAM · 24.5 GB VRAM (22 GB free for 1M+ FP8 KV) · Lossless BF16 N-gram PLE in host RAM · EXL3 Hadamard-128 Trellis · Dual-GPU CUDA Graphs · DFlash2 + Prompt-Lookup + MTP · OpenAI &amp; Anthropic API + embedded llama.cpp WebUI</p>

<p align="center">
<a href="https://huggingface.co/lxe/Qwen4-35B-A3B-q4x"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20checkpoint-lxe%2FQwen4--35B--A3B--q4x-yellow" alt="HF Checkpoint"></a>
<a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/docs-Architecture-blue" alt="Architecture"></a>
<a href="docs/QUANTIZATION.md"><img src="https://img.shields.io/badge/docs-Quantization%20%26%20Pareto-green" alt="Quantization"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
</p>

`q4x` is a native Rust and CUDA (`sm_86`+) inference engine built from the ground up for **`Qwen/Qwen4-35B-A3B`** (`qwen4_moe`) on asymmetric desktop multi-GPU hardware (such as an RTX 3090 on PCIe 4.0 x16 paired with a second RTX 3090 on a PCIe 3.0 x4 PCH slot without NVLink/P2P).

- **Architecture Deep Dive:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- **Quantization & KL Pareto Study:** [docs/QUANTIZATION.md](docs/QUANTIZATION.md) · [quant/PARETO_REPORT.md](quant/PARETO_REPORT.md)
- **Pre-Quantized Checkpoint (24.5 GB + DFlash2):** [`lxe/Qwen4-35B-A3B-q4x`](https://huggingface.co/lxe/Qwen4-35B-A3B-q4x)

It combines **[dsx](https://github.com/lxe/dsx)**'s lock-free Rust+CUDA asymmetric runtime (`cuStreamWaitValue32` mapped write-combined handoff, zero x4 weight streaming, host-RAM N-gram prefetch, multi-session prefix caching, embedded llama.cpp WebUI) with **[HyperQwen](https://github.com/syv-ai/HyperQwen)**'s serving and speculation principles (FP16 Gated DeltaNet recurrent state, calibrated 40K truncated draft vocabulary, parallel DFlash2 + prompt-lookup speculative decoding, split-KV multi-query verify, fast small-`k` / multi-block 248K softmax sampler).

---

## Architecture Highlights

`Qwen/Qwen4-35B-A3B` ships 56.82B total parameters (113.65 GB BF16):
- **20.48B (40.96 GB BF16)** is the Layer-1 Per-Layer N-gram Embedding (PLE) table (`128` shards, 2- & 3-gram × 8 heads) — each token reads only **4 KB** (`16 × 128` BF16). `q4x` keeps the entire PLE table **losslessly in BF16 in host RAM** (`0 GB` VRAM, prefetched asynchronously during Layer 0).
- **36.34B** is the neural network (`32.21B` routed MoE experts across 40 layers × 256 experts top-8, `0.81B` MTP experts, `1.86B` dense GDN/QSA/HC/shared/router/indexer, `0.51B` `lm_head`, `0.51B` `embed_tokens` in RAM, `0.45B` lazy CPU vision tower). **100% of active + routed weights live in VRAM** — zero CPU expert compute and zero PCIe weight streaming.

### Dual Asymmetric GPU Design (`.102`: GPU0 PCIe 4.0 x16 + GPU1 PCIe 3.0 x4 PHB)
- Measured `.102` 40-hop mapped write-combined zero-copy round-trip latency (`probes/pcie_pingpong.cu`, CUDA 13.5): **`24.2 µs/hop`** at 4 KB (`M=1`) and **`37.5 µs/hop`** at 32 KB (`M=8`) — beating `cuMemcpyAsync` by `14–23 µs/hop`.
- **`--topology expert-split` (default):** GPU0 (x16) holds Tier-0/Tier-1 dense weights, `lm_head`, DFlash2 + 40K draft head, FP8/INT8 QSA KV + FP16 GDN state, and ~50% of routed experts (load-balanced to exact **50.00%/50.00%** traffic per layer via `expert-rank.json`). GPU1 (x4) holds the fixed complementary ~50% of routed experts. Lock-free `cuStreamWaitValue32_v2`/`cuStreamWriteValue32_v2` overlaps GPU1 expert execution with GPU0's shared + local experts (**`wait_gpu1 = 3.1 µs`** at `M=8` verify) and deduplicates unique active experts across verify batches (`17–22 / 64` slots ≈ **3.2× HBM reduction**).
- **`--topology pp2`:** Pipeline-parallel split across GPU0 (L0–19) and GPU1 (L20–39) with a single cross-GPU hop per step.
- **`--topology single`:** Single-GPU mode on GPU0 alone (short context only; OOMs with DFlash2 or long context on 24 GB).
- **Full Dual-GPU CUDA Graph Capture:** Captures & replays full `M=1` and `M=8` decode/verify graphs across both dense and sparse QSA regimes (`24/24` bit-exact vs eager).

---

## Quantization & KL Divergence Pareto Results

Calibrated with per-expert Hessians (`H1[e]` with shrinkage `α=32`, cutting proxy error **2.50×** vs layer-shared Hessians) on diverse coding/agentic/math/reasoning corpora, incorporating the monotonic back-half + `down_proj` sensitivity gradient observed in external Qwen4 analyses (Unsloth Dynamic 3.1, Alibaba FP8, RadixArk NVFP4, MLX oQ4e).

Evaluated against exact BF16 teacher top-256 log-probs (`teacher_eval.bin`, **7,418 scored positions** across 6 domains including a 2,304-token sequence exercising QSA's `budget=2048` sparse indexer):

| Checkpoint / Config | Expert bpw | VRAM | Free VRAM (2× 3090) | Max FP8 KV Ctx | Prose+Long KL (`mass>0.995`) | Prose+Long Top-1 | All-6 KL (incl. masked chat prompts) | All-6 Top-1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BF16 Teacher (`Qwen/Qwen4-35B-A3B`) | 16.00 | 70.78 GB | — | — | `0.00000` | 100.00% | `0.00000` | 100.00% |
| `qwen4-q8.q4x` (Profile A, Q8_0, PyTorch ref) | 8.50 | 38.03 GB | 8.37 GB | ~727K | `0.01637` | 96.66% | `0.13258` | 92.42% |
| `qwen4-q8.q4x` (**live `q4x-cuda`**, `kv=int8`) | 8.50 | 38.03 GB | 8.37 GB | ~727K | **`0.01680`** | — | `0.13997` | 91.67% |
| **`qwen4-best.q4x`** (`trellis_backhalf_int5.2`, PyTorch ref) ★ | **5.20** | **24.51 GB** | **21.89 GB** | **1M+** | **`0.01941`** | **95.91%** | **`0.14785`** | **91.56%** |
| **`qwen4-best.q4x`** (**live `q4x-cuda`**, `kv=int8`) ★ | **5.20** | **24.51 GB** | **21.89 GB** | **1M+** | **`0.02049`** | **95.88%** | **`0.14987`** | **91.13%** |
| `trellis_5.0` (uniform 5.0 bpw) | 5.00 | 23.69 GB | 22.71 GB | 1M+ | `0.02017` | 96.03% | `0.15704` | 91.35% |
| `trellis_backhalf_int4.7` (4/5 gu, 5/6 dn) | 4.80 | 22.87 GB | 23.53 GB | 1M+ | `0.02327` | 95.16% | `0.16623` | 90.63% |
| `gptq_had_int4` (`INT4_G128` + Had128) | 4.15 | 20.08 GB | 26.32 GB | 1M+ | `0.04324` | 92.96% | `0.22385` | 87.67% |
| *External ref: Unsloth `UD-Q6_K_XL`* | *~6.6* | *30.45 GB* | *15.95 GB* | *1M+* | *`0.0247`* | *94.52%* | — | — |
| *External ref: Unsloth `UD-Q4_K_XL`* | *~4.8* | *24.72 GB* | *21.68 GB* | *1M+* | *`0.0375`* | *93.20%* | — | — |

**Precision recipe in `qwen4-best.q4x` (`24.51 GB`):**
- **Tier 0 — Lossless BF16 (`0.913 GB` VRAM + `42.9 GB` host RAM):** All Hyper-Connections (`hc_*`), MoE routers, shared-expert gates, QSA indexers, PLE projections/conv1d, `in_proj_a`/`in_proj_b`, norms, MTP dense, plus external BF16 PLE N-gram table, `embed_tokens`, and lazy vision tower.
- **Tier 1 — Repacked `Q8_0` (`2.033 GB` VRAM):** GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`), QSA (`q/k/v/o_proj`), `shared_expert`, and `lm_head` (`0.00001` KL delta vs BF16).
- **Tier 2 — Integer-`K` EXL3 `mul1` Hadamard-128 Trellis (`21.560 GB` VRAM):** `gate_up_proj` at `5.0 bpw` (`k2=10`) across L0–39; `down_proj` at `5.0 bpw` on L0–15 and `6.0 bpw` (`k2=12`) on L16–39 (`5.20 bpw` avg).

---

## Verified Hardware Benchmarks (2× RTX 3090, SM86, CUDA 13.5)

Measured live on `.102` (`--ctx 4096`, `kv=int8`, `math_proof`, 512 prefill + 128 decode, `DFlash2-Q8` with calibrated 40,960-token draft vocab):

| Model & Topology | VRAM (GPU0 / GPU1) | Free VRAM | Prefill 512 | Prefill 4096 | M=1 Decode | DFlash2-Q8 (40K vocab) |
|---|---:|---:|---:|---:|---:|---:|
| `qwen4-best.q4x` — **`expert-split`** (primary) | 12.39 / 10.46 GB | **~22 GB** | **626.3 tok/s** | **519.8 tok/s** | 102.4 tok/s | **114.8–128.8 tok/s** (`25.3 ms/step`, `wait_gpu1=3.1 µs`) |
| `qwen4-best.q4x` — **`pp2`** | 11.45 / 11.40 GB | **~22 GB** | 560.7 tok/s | — | **110.3 tok/s** | **122.4 tok/s** (`avg 3.12`, `25.5 ms/step`) |
| `qwen4-best.q4x` — `single` (1× 3090 x16) | 22.85 / 0.00 GB | ~1 GB | 523.1 tok/s | OOM | 99.5 tok/s | OOM (`>24 GB` w/ DFlash2) |
| `qwen4-q8.q4x` — `expert-split` | 17.73 / 18.00 GB | ~10 GB | 540.7 tok/s | — | 103.4 tok/s (`110.7` PP2) | 115.1 tok/s (`avg 2.98`, `25.8 ms/step`) |

### Per-Stage `M=8` Verify Profile (`Q4X_PROFILE=1`, `qwen4-best.q4x`, `expert-split`) & Next Optimization Targets
- **Current `M=8` DFlash2 step (`~27.5 ms`, `23.4 ms` on prompt-lookup hit):** `draft = 2.24–2.47 ms` (`0.00 ms` on prompt-lookup), `verify_dense = 15.1 ms` (`hc=4.61`, `gdn=5.39`, `qsa=2.96`, `ple=2.03` cold mmap pages, `head+df2=0.25`), `verify_moe = 8.39–8.76 ms` (`wait_gpu1 = 3.1 µs`), `rollback = 0.08–0.11 ms`.
- **Clear headroom for the next optimization pass (before publishing a single-amalgam checkpoint):**
  1. Pin / `mlock` / warm PLE N-gram pages in RAM (`ple: 2.03 ms → ~0.1 ms`).
  2. Batched tensor-core `M=8` dense projections for `hc` + `gdn` + `qsa` (`13.0 ms → ~4–5 ms`), which targets pushing DFlash2 verify from `25 ms → ~13–14 ms` (**220–280+ tok/s**).
  3. Native QAT-trained block-16 `E2M1` NVFP4 KV cache (`~6.4 GB` at 1M context, 3.6× smaller than BF16).

---

## Repository Layout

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
└── docs/BLUEPRINT.md # Full greenfield research & architecture notes
```

---

## Quick Start

### 1. Build (CUDA `sm_86` for RTX 3090)

```bash
CUDA_ARCHS=86 cargo build --release --workspace --features cuda
# Run unit tests (CPU):
cargo test --workspace
```

### 2. Serve with Embedded llama.cpp WebUI, OpenAI & Anthropic APIs

```bash
./target/release/q4x serve \
  --model /path/to/qwen4-best.q4x \
  --ple /path/to/Qwen4-35B-A3B \
  --dflash2 /path/to/qwen4-dflash2-q8.q4x \
  --draft-vocab /path/to/draft_vocab_ids.json \
  --rank /path/to/expert-rank.json \
  --topology expert-split \
  --spec dflash2 \
  --ctx 262144 \
  --host 0.0.0.0 --port 8090
```

- **WebUI:** open `http://<host>:8090/` (embedded llama.cpp server UI — standalone binary, no external static directory required; `/props`, `/slots`, and SSE `timings` supported).
- **OpenAI API:** `POST /v1/chat/completions`, `POST /v1/responses`, `GET /v1/models` (supports `reasoning_effort`: `xhigh | high | low | off | none`, tool calling, streaming).
- **Anthropic API:** `POST /v1/messages` (supports `thinking` blocks and `tool_use` / `tool_result`).

### 3. Evaluate KL Divergence & Benchmark

```bash
# Exact per-position KL divergence & top-1 agreement vs BF16 teacher logits:
./target/release/q4x eval \
  --model /path/to/qwen4-best.q4x \
  --ple /path/to/Qwen4-35B-A3B \
  --rank /path/to/expert-rank.json \
  --teacher /path/to/teacher_eval.bin \
  --per-pos eval.tsv

# Throughput benchmark (prefill, decode, DFlash2/MTP/none, GPU0/GPU1 wait telemetry):
./target/release/q4x bench \
  --model /path/to/qwen4-best.q4x \
  --ple /path/to/Qwen4-35B-A3B \
  --dflash2 /path/to/qwen4-dflash2-q8.q4x \
  --draft-vocab /path/to/draft_vocab_ids.json \
  --rank /path/to/expert-rank.json \
  --topology expert-split --spec dflash2 --prompt-len 4096 --gen-len 256
```

### 4. Single-Amalgam Checkpoint Packaging (Deferred Until Final Optimization)

`quant/pack_amalgam.py` is ready (`--dry-run` verified) to bundle the quantized model, lossless BF16 PLE N-gram table, `embed_tokens`, lazy vision weights, quantized DFlash2 drafter, `draft_vocab_ids.json`, `expert-rank.json`, and tokenizer into a single self-contained `Q4X` amalgam checkpoint once the next dense-verify optimization pass is complete.

---

## License

MIT — see [LICENSE](LICENSE). Model weights (`Qwen/Qwen4-35B-A3B` and `RadixArk/Qwen4-35B-A3B-Dflash2`) are subject to their respective Apache-2.0 licenses.
