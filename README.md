<h1 align="center">q4x</h1>

<p align="center">
  <b>Native Rust + CUDA inference engine for <a href="https://huggingface.co/Qwen/Qwen4-35B-A3B">Qwen4-35B-A3B</a> on dual consumer GPUs</b>
</p>

<p align="center">
  <a href="https://huggingface.co/lxe/Qwen4-35B-A3B-q4x"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20checkpoint-lxe%2FQwen4--35B--A3B--q4x-yellow" alt="HF Checkpoint"></a>
  <a href="https://huggingface.co/lxe/Swift-Qwen4-35B-A3B-q4x"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Swift-lxe%2FSwift--Qwen4--35B--A3B--q4x-orange" alt="Swift Checkpoint"></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/docs-Architecture-blue" alt="Architecture"></a>
  <a href="docs/QUANTIZATION.md"><img src="https://img.shields.io/badge/docs-Quantization%20%26%20Pareto-green" alt="Quantization"></a>
  <a href="docs/PI.md"><img src="https://img.shields.io/badge/docs-Pi%20%26%20Top--16%20Guide-purple" alt="Pi Guide"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
</p>

`q4x` runs **Qwen4-35B-A3B** (56.8B total parameters, 113.6 GB in BF16) natively in Rust and CUDA on desktop hardware. It is built specifically for dual RTX 3090 rigs with mismatched PCIe slots (PCIe 4.0 x16 + PCIe 3.0 x4, no NVLink) and 64–128 GB of system RAM.

---

## Overview

- **Full-precision N-gram table in RAM (0 GB VRAM):** Over a third of Qwen4's weights (20.5B parameters, 41 GB in BF16) is a lookup table that reads only 4 KB per token. `q4x` keeps that table in host RAM and prefetches rows while Layer 0 runs, leaving GPU memory free for active weights and long context. Machines with 64 GB RAM can use the compact 21.8 GB `Q8_0` table instead.
- **High-fidelity 5.2 bpw weights:** Our `qwen4-best-v2.q4x` and `swift-qwen4-best-v2.q4x` checkpoints fit all 256 routed experts in **24.5 GB VRAM** using back-half-weighted EXL3 Trellis quantization with regularized per-expert Hessians. They deliver lower KL divergence than Unsloth's 30.5 GB `UD-Q6_K_XL` and half the KL divergence of `UD-Q4_K_XL`.
- **Calibrated Top-16 MoE routing (default in `q4x serve`):** Activates 16 routed experts per token while preserving the original top-8 normalization scale (`token_alpha`, zero retraining). Paired with [`Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) at `xhigh` reasoning effort, it eliminates overthinking loops, cuts thinking tokens by **39%**, and finishes real multi-tool coding tasks **34% faster** than 8-expert Swift.
- **Fast long context and speculative decoding:** Runs 512K context in `INT8` KV cache (`20.1–21.5 / 13.5 GiB` across 2× 3090) or full 1M context in `NVFP4` KV cache, accelerated by 1207 multi-step MTP drafting, `W4-Sel4` DFlash-2, and suffix-based burst editing.
- **Drop-in server:** Single static binary with OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), multimodal vision support, composable zero-reload runtime overlays, and an embedded WebUI.

---

## Agent Quality & Calibrated Top-16 Routing

Qwen4 normally routes each token to 8 of 256 experts and normalizes their weights to sum to `1.0`. Simply activating 16 experts and renormalizing all 16 dilutes the original top-8 experts. Following the *Watch Your Norms* / [SGLang `token_alpha`](https://github.com/sgl-project/sglang/issues/57122) formula, `q4x serve` defaults to **calibrated top-16 routing (`--moe-top-k 16`)**: it keeps the top-8 denominator and adds experts #9–#16 on top without shrinking the top-8 weights. The shared expert and 1207 MTP drafter stay at their native configuration.

To measure real end-to-end agent capability—not just offline perplexity—we ran an **88-trial matched Pi agent gauntlet** on 2× RTX 3090 (230 W cap, `T=1.0`, `top_p=0.95`, `top_k=20`, identical general prompt) covering seven independent tasks: live UI-only browser automation, OS release rollout/rollback, financial CSV reconciliation, DP interval scheduling, streaming parser repair, an ANSI truecolor terminal meter checked in a real PTY with 135 exact rounding cases, and a symlink-heavy filesystem pruning policy, plus a live 44×20 PTY Buckyball animation check:

| Setup | Effort | 7-Task Score | 6 Coding/OS/FS Tasks | Overthinking Loops / Timeouts | Avg Wall Time | Avg Tokens | Live Decode | Buckyball (44×20 PTY) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Swift + 16 cal`** *(default)* | **`xhigh`** | **12/14 (85.7%)** | **11/12 (91.7%)** | **0** | **30.6s** | **5,690** | 220 tok/s | **Pass** (`94.8s`, 20/20 lines, 1 edit) |
| `Swift + 8` | `xhigh` | 12/14 (85.7%) | 11/12 (91.7%) | 0 | 46.4s | 9,261 | 251 tok/s | **Fail** (`113.7s`, blank PTY screen) |
| `Vanilla + 16 cal` | `xhigh` | 11/14 (78.6%) | 10/12 (83.3%) | 1 (24.5K loop) | 41.7s | 8,052 | 222 tok/s | — |
| `Vanilla + 8` | `high` | 11/14 (78.6%) | 11/12 (91.7%) | 1 (180s timeout) | 37.3s | 6,894 | 254 tok/s | — |
| `Vanilla + 8` | `xhigh` | 5/7 (71.4%) | 5/6 (83.3%) | 1 (24.5K loop) | 44.8s | 10,618 | 261 tok/s | — |
| `Swift + 8` | `high` | 5/7 (71.4%) | 5/6 (83.3%) | 0 | 20.3s | 3,940 | 256 tok/s | — |
| `Vanilla + 16 cal` | `high` | 5/7 (71.4%) | 4/6 (66.7%) | 0 | 21.8s | 4,007 | 221 tok/s | — |
| `Swift + 16 cal` | `high` | 4/7 (57.1%) | 4/6 (66.7%) | 0 | 20.0s | 3,353 | 218 tok/s | — |

Even though evaluating 16 experts reduces raw live decode speed by ~15%, cutting `xhigh` thinking tokens by **39%** makes **`Swift + 16 cal` at `xhigh` finish real tasks 34% faster than `Swift + 8 xhigh`** and **18% faster than `Vanilla + 8 high`**, with zero overthinking loops. Pass `--moe-top-k 8` to `q4x serve` if you prefer stock 8-expert routing (both `q4x eval` and `q4x bench` still default to `8` for exact BF16 reference comparisons).

See **[Pi & Calibrated Top-16 Guide](docs/PI.md)** for the complete write-up, task descriptions, raw CSV data ([`eval/pi-gauntlet-xhigh.csv`](eval/pi-gauntlet-xhigh.csv)), and drop-in Pi config ([`examples/pi/`](examples/pi/)).

---

## Quantization Quality Comparison

Evaluated against exact BF16 teacher logits on `teacher_eval.bin` (7,418 scored positions across code, math, tool-calling, factual prose, and 2,304-token sparse attention, stock top-8 routing):

| Checkpoint | Format | Weight VRAM | Prose + Long KL ↓ | Factual KL ↓ | Top-1 Match ↑ |
|---|---|---:|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B` | BF16 reference | 70.78 GB | `0.0000` | `0.0000` | 100.0% |
| `qwen4-q8.q4x` | Q8_0 (`q4x`, `kv=int8`) | 38.03 GB | `0.0178` | `0.0157` | 96.2% |
| **`qwen4-best-v2.q4x`** *(recommended)* | **EXL3 5.20 bpw (`α=256, σ=0.5`)** | **24.51 GB** | **`0.0189`** | **`0.0156`** | **95.5%** *(96.5% factual)* |
| `qwen4-best.q4x` *(v1)* | EXL3 5.20 bpw (`α=32, σ=0.025`) | 24.51 GB | `0.0206` | `0.0196` | 95.8% |
| Unsloth `UD-Q6_K_XL` *(ref)* | GGUF ~6.6 bpw | 30.45 GB | `0.0247` | — | 94.5% |
| Unsloth `UD-Q4_K_XL` *(ref)* | GGUF ~4.8 bpw | 24.72 GB | `0.0375` | — | 93.2% |

---

## Hardware Throughput (2× RTX 3090, PCIe 4.0 x16 + PCIe 3.0 x4, 230 W Cap)

Measured with `--kv-mode int8 --ctx 524288 --spec mtp --burst-edit`:

| Workload | Stock Top-8 | Calibrated Top-16 *(serve default)* | Notes |
|---|---:|---:|---|
| **4K Prompt Prefill** | **4,105 tok/s** | ~3,800 tok/s | ~1.0 s TTFT (`4,006 tok/s` at 16K) |
| **4K + MTP Decode** | **460 – 672 tok/s** | ~390 – 560 tok/s | 1207 multi-step MTP drafter, 97–98% acceptance |
| **Live Multi-Turn Agent (`xhigh`)** | 251 – 261 tok/s | **220 tok/s (34% faster wall time)** | 39% fewer thinking tokens on Swift |
| **Live File Edits (burst peak)** | **1,340 – 1,385 tok/s** | ~1,100+ tok/s | Suffix-automaton burst verification |
| **VRAM (512K INT8 KV + Vision + 5 overlays)** | 21.3 / 13.3 GiB | **21.5 / 13.5 GiB** | Fits comfortably on 2× 24 GB GPUs |

---

## Quick Start

### 1. Build (`sm_86` for RTX 3090)

```bash
CUDA_ARCHS=86 cargo build --release --workspace --features cuda
```

### 2. Recommended Default: Swift + Calibrated Top-16 (`xhigh`)

**Option A — Dedicated Swift Server (simplest, single 24.5 GB checkpoint):**

```bash
# Download Swift v2 checkpoint
hf download lxe/Swift-Qwen4-35B-A3B-q4x \
  swift-qwen4-best-v2.q4x \
  swift-expert-rank.json \
  draft_vocab_ids.json \
  --local-dir ./swift-q4x

# Download shared helpers (PLE N-gram table, 1207 MTP drafter, vision tower)
hf download lxe/Qwen4-35B-A3B-q4x \
  qwen4-mtp-1207-int4-q8d.q4x \
  qwen4-vision.q4x \
  qwen4-ple-q8.q4x \
  --local-dir ./swift-q4x

# Start server (calibrated top-16 is enabled by default in `q4x serve`)
./target/release/q4x serve \
  --model ./swift-q4x/swift-qwen4-best-v2.q4x \
  --ple ./swift-q4x/qwen4-ple-q8.q4x \
  --mtp ./swift-q4x/qwen4-mtp-1207-int4-q8d.q4x \
  --vision-tower ./swift-q4x/qwen4-vision.q4x \
  --draft-vocab ./swift-q4x/draft_vocab_ids.json \
  --rank ./swift-q4x/swift-expert-rank.json \
  --topology expert-split --gpu0-expert-frac 0.42 \
  --spec mtp --burst-edit --kv-mode int8 --ctx 524288 \
  --host 0.0.0.0 --port 8090
```

**Option B — Multi-Model Server (Base + Swift + All Overlays, 0 ms Hot-Swap):**

Load `qwen4-best-v2.q4x` as the base checkpoint, pull Swift-calibrated routed experts via `--expert-weights-from` (100% byte-exact parity with standalone Swift on `Qwen4-35B-A3B:swift`, zero extra VRAM), and attach `swift-attn-overlay.q4x` plus any style or writer overlays:

```bash
./target/release/q4x serve \
  --model ./qwen4-q4x/qwen4-best-v2.q4x \
  --expert-weights-from ./swift-q4x/swift-qwen4-best-v2.q4x \
  --ple ./qwen4-q4x/qwen4-ple-q8.q4x \
  --mtp ./qwen4-q4x/qwen4-mtp-1207-int4-q8d.q4x \
  --vision-tower ./qwen4-q4x/qwen4-vision.q4x \
  --draft-vocab ./qwen4-q4x/draft_vocab_ids.json \
  --rank ./swift-q4x/swift-expert-rank.json \
  --attn-overlay swift=./overlays/swift-attn-overlay.q4x \
  --topology expert-split --gpu0-expert-frac 0.42 \
  --spec mtp --burst-edit --kv-mode int8 --ctx 524288 \
  --host 0.0.0.0 --port 8090
```

Then request `Qwen4-35B-A3B:swift` with `reasoning_effort: "xhigh"` (and native `temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 0`).

> **Tips:**
> - Machines with **128 GB+ RAM** can point `--ple` at the original BF16 `Qwen/Qwen4-35B-A3B` directory instead of `qwen4-ple-q8.q4x` for a lossless N-gram table.
> - Pass `--moe-top-k 8` to switch back to stock 8-expert routing; check `moe_top_k` on `GET /health`.
> - For standard Vanilla Qwen4 without Swift experts, omit `--expert-weights-from` and use `expert-rank.json`.

---

## Choosing a Serving Mode

| Goal | Recommended Setup | VRAM (2× 3090) |
|---|---|---:|
| **Best agent reliability + speed (default)** | Swift + calibrated top-16 (`--kv-mode int8 --ctx 524288`, `xhigh`) | 21.5 / 13.5 GiB |
| **Vanilla Qwen4 (512K context)** | `qwen4-best-v2.q4x` + `qwen4-mtp-1207-int4-q8d.q4x` (`--kv-mode int8`) | 20.1 / 13.3 GiB |
| **Full 1M native context** | `qwen4-best-v2.q4x` + `qwen4-mtp-1207-int4-q8d.q4x` (`--kv-mode nvfp4 --ctx 1048576`) | 22.5 / 11.0 GiB |
| **Single-file drop-in (128 GB RAM)** | `qwen4-35b-a3b-amalgam.q4x` (67.9 GB, BF16 PLE + DFlash-2 bundled) | 22.8 / 10.6 GiB |
| **Single-file drop-in (64 GB RAM)** | `qwen4-35b-a3b-amalgam-pleq8.q4x` (48.7 GB, `Q8_0` PLE bundled) | 22.8 / 10.6 GiB |
| **Multi-replica serving** | `--replicas 2 --gpus 0,1 --kv-mode int8` (with single-GPU quants) | Per-GPU |

---

## Runtime Overlays & Fine-Tunes

`q4x` supports loading attention overlays, style tunes, and uncensored/abliterated writer overlays directly on top of the base checkpoint with **0 ms reload time** and isolated prefix caches. Switch between base and overlay combinations per request or from the WebUI model dropdown.

| Overlay | CLI Flag | Extra VRAM | Hugging Face | Upstream Source |
|---|---|---:|---|---|
| **`swift`** *(less overthinking)* | `--attn-overlay` | +1.27 GiB (`130` `Q8_0` attn matrices) | [`lxe/Swift-Qwen4-35B-A3B-q4x-overlay`](https://huggingface.co/lxe/Swift-Qwen4-35B-A3B-q4x-overlay) | [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) |
| **`styletune`** *(creative writing)* | `--lm-head-overlay` | +532 MiB (`lm_head` + draft head) | [`lxe/Qwen4-35B-A3B-StyleTune-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-StyleTune-q4x-overlay) | [`Gryphe/Qwen4-35B-A3B-StyleTune`](https://huggingface.co/Gryphe/Qwen4-35B-A3B-StyleTune) |
| **`uncensored`** *(AtomicChat)* | `--writer-overlay` | 8 KB (rank-1 writer edit) | [`lxe/Qwen4-35B-A3B-AtomicChat-Uncensored-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-AtomicChat-Uncensored-q4x-overlay) | [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) |
| **`openuncensored`** | `--writer-overlay` | < 1 MiB (rank-2 writer edit) | [`lxe/Qwen4-35B-A3B-OpenUncensored-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-OpenUncensored-q4x-overlay) | [`OpenUncensored/Qwen4-35B-A3B-Uncensored`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) |
| **`orcarouter`** *(abliterated)* | `--writer-overlay` | 2 MiB (rank-3 writer edit) | [`lxe/Qwen4-35B-A3B-OrcaRouter-Abliterated-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-OrcaRouter-Abliterated-q4x-overlay) | [`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) |

Pass `--attn-overlay swift=...`, `--lm-head-overlay styletune=...`, and `--writer-overlay name=path:scale` to `q4x serve`, then select models such as `Qwen4-35B-A3B:swift`, `Qwen4-35B-A3B:styletune`, `Qwen4-35B-A3B:uncensored`, or composed routes like `Qwen4-35B-A3B:swift+openuncensored`.

> **Standalone Swift checkpoint:** A full 5.20 bpw EXL3 checkpoint freshly calibrated on Swift is available at [`lxe/Swift-Qwen4-35B-A3B-q4x`](https://huggingface.co/lxe/Swift-Qwen4-35B-A3B-q4x).

---

## Documentation

- **[Pi & Calibrated Top-16 Guide](docs/PI.md)** — 88-trial gauntlet write-up, calibrated top-16 math, Buckyball PTY results, and drop-in Pi setup.
- **[Architecture & Benchmarks](docs/ARCHITECTURE.md)** — model anatomy, dual-GPU handoff design, CUDA graphs, and kernel details.
- **[Quantization & Pareto Study](docs/QUANTIZATION.md)** — layer sensitivity, Hessian regularization, KL tables, and the `Q4X` file format.
- **[RCO & Control-Vector Postmortem](docs/RCO_POSTMORTEM.md)** — why GSQ/Trellis-RCO quants were archived and why live coding tests matter alongside offline KL.
- **[Recurrent-Depth Loop Eval](eval/LOOP_EVAL.md)** — `--loop` benchmarks for `Looped-Qwen4-35B-A3B`.
- **[Pre-Quantized Weights](https://huggingface.co/lxe/Qwen4-35B-A3B-q4x)** — Hugging Face repository with `qwen4-best-v2.q4x`, drafters, vision tower, and single-file amalgams.

## License

MIT — see [LICENSE](LICENSE). Model weights (`Qwen/Qwen4-35B-A3B`, `ukisai/Swift-Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-Dflash2`) are Apache-2.0.
