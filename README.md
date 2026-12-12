<h1 align="center">q4x</h1>

<p align="center">
  <b>Native Rust + CUDA inference engine for <a href="https://huggingface.co/Qwen/Qwen4-35B-A3B">Qwen4-35B-A3B</a> on dual consumer GPUs</b>
</p>

<p align="center">
  <a href="https://huggingface.co/lxe/Qwen4-35B-A3B-q4x"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20checkpoint-lxe%2FQwen4--35B--A3B--q4x-yellow" alt="HF Checkpoint"></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/docs-Architecture-blue" alt="Architecture"></a>
  <a href="docs/QUANTIZATION.md"><img src="https://img.shields.io/badge/docs-Quantization%20%26%20Pareto-green" alt="Quantization"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
</p>

`q4x` runs **Qwen4-35B-A3B** (56.8B total parameters, 113.6 GB in BF16) natively in Rust and CUDA on desktop hardware. It is built specifically for dual RTX 3090 rigs with mismatched PCIe slots (PCIe 4.0 x16 + PCIe 3.0 x4, no NVLink) and 64–128 GB of system RAM.

---

## Overview

- **Full-precision N-gram table in RAM (0 GB VRAM):** Over a third of Qwen4's weights (20.5B parameters, 41 GB in BF16) is a lookup table that reads only 4 KB per token. `q4x` keeps that table in host RAM and prefetches rows while Layer 0 runs, leaving GPU memory free for active weights and long context. Machines with 64 GB RAM can use the compact 21.8 GB `Q8_0` table instead.
- **High-fidelity 5.2 bpw weights:** Our `qwen4-best-v2.q4x` checkpoint fits all 256 routed experts in **24.5 GB VRAM** using back-half-weighted EXL3 Trellis quantization with regularized per-expert Hessians. It delivers lower KL divergence than Unsloth's 30.5 GB `UD-Q6_K_XL` and half the KL divergence of `UD-Q4_K_XL`.
- **No CPU offload and no weight streaming:** Every routed expert stays pinned in GPU memory, split evenly across both GPUs so the slower PCIe 3.0 x4 link only carries small activation tensors.
- **Fast long context and speculative decoding:** Runs 512K context in `INT8` KV cache (`20.1 / 13.3 GiB` across 2× 3090) or full 1M context in `NVFP4` KV cache, accelerated by 1207 multi-step MTP drafting, `W4-Sel4` DFlash-2, and suffix-based burst editing.
- **Drop-in server:** Single static binary with OpenAI (`/v1/chat/completions`, `/v1/responses`), Anthropic (`/v1/messages`), multimodal vision support, composable zero-reload runtime overlays, and an embedded WebUI.

---

## Quality Comparison

Evaluated against exact BF16 teacher logits on `teacher_eval.bin` (7,418 scored positions across code, math, tool-calling, factual prose, and 2,304-token sparse attention):

| Checkpoint | Format | Weight VRAM | Prose + Long KL ↓ | Factual KL ↓ | Top-1 Match ↑ |
|---|---|---:|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B` | BF16 reference | 70.78 GB | `0.0000` | `0.0000` | 100.0% |
| `qwen4-q8.q4x` | Q8_0 (`q4x`, `kv=int8`) | 38.03 GB | `0.0178` | `0.0157` | 96.2% |
| **`qwen4-best-v2.q4x`** *(recommended)* | **EXL3 5.20 bpw (`α=256, σ=0.5`)** | **24.51 GB** | **`0.0189`** | **`0.0156`** | **95.5%** *(96.5% factual)* |
| `qwen4-best.q4x` *(v1)* | EXL3 5.20 bpw (`α=32, σ=0.025`) | 24.51 GB | `0.0206` | `0.0196` | 95.8% |
| Unsloth `UD-Q6_K_XL` *(ref)* | GGUF ~6.6 bpw | 30.45 GB | `0.0247` | — | 94.5% |
| Unsloth `UD-Q4_K_XL` *(ref)* | GGUF ~4.8 bpw | 24.72 GB | `0.0375` | — | 93.2% |

---

## Performance (2× RTX 3090, PCIe 4.0 x16 + PCIe 3.0 x4, 230 W Cap)

Measured on **`qwen4-best-v2.q4x`** with `--kv-mode int8 --ctx 524288 --spec mtp --burst-edit`:

| Workload | Speed | Notes |
|---|---:|---|
| **4K Prompt Prefill** | **4,105 tok/s** | 998 ms TTFT (4,006 tok/s at 16K) |
| **4K + MTP Decode** | **460 – 672 tok/s** | 1207 multi-step MTP drafter, ~97% acceptance |
| **Live Coding Agent (sustained)** | **292 – 390 tok/s** | Multi-turn tool calling (`T=0.7`) |
| **Live File Edits (burst peak)** | **1,340 – 1,385 tok/s** | Suffix-automaton burst verification |
| **VRAM Footprint (512K INT8 KV)** | **20.1 / 13.3 GiB** | `21.3 / 13.3 GiB` with Vision Tower + all 5 overlays (incl. `swift`) |

---

## Quick Start

```bash
# 1. Build (CUDA sm_86 for RTX 3090)
CUDA_ARCHS=86 cargo build --release --workspace --features cuda

# 2. Download the recommended v2 checkpoint and helpers
hf download lxe/Qwen4-35B-A3B-q4x \
  qwen4-best-v2.q4x \
  qwen4-mtp-1207-int4-q8d.q4x \
  qwen4-vision.q4x \
  qwen4-ple-q8.q4x \
  expert-rank.json \
  draft_vocab_ids.json \
  --local-dir ./qwen4-q4x

# 3. Start the OpenAI / Anthropic server and WebUI on :8090
./target/release/q4x serve \
  --model ./qwen4-q4x/qwen4-best-v2.q4x \
  --ple ./qwen4-q4x/qwen4-ple-q8.q4x \
  --mtp ./qwen4-q4x/qwen4-mtp-1207-int4-q8d.q4x \
  --vision-tower ./qwen4-q4x/qwen4-vision.q4x \
  --draft-vocab ./qwen4-q4x/draft_vocab_ids.json \
  --rank ./qwen4-q4x/expert-rank.json \
  --topology expert-split --gpu0-expert-frac 0.42 \
  --spec mtp --burst-edit --kv-mode int8 --ctx 524288 \
  --host 0.0.0.0 --port 8090
```

> Machines with 128 GB+ RAM can point `--ple` at the original BF16 `Qwen/Qwen4-35B-A3B` folder for a lossless N-gram table, or download a single-file amalgam (`qwen4-35b-a3b-amalgam.q4x`) for zero-flag startup.

---

## Choosing a Serving Mode

| Goal | Recommended Setup | VRAM (2× 3090) |
|---|---|---:|
| **Best quality + speed (512K context)** | `qwen4-best-v2.q4x` + `qwen4-mtp-1207-int4-q8d.q4x` (`--kv-mode int8 --ctx 524288`) | 20.1 / 13.3 GiB |
| **Full 1M native context** | `qwen4-best-v2.q4x` + `qwen4-mtp-1207-int4-q8d.q4x` (`--kv-mode nvfp4 --ctx 1048576`) | 22.5 / 11.0 GiB |
| **Single-file drop-in (128 GB RAM)** | `qwen4-35b-a3b-amalgam.q4x` (67.9 GB, BF16 PLE + DFlash-2 bundled) | 22.8 / 10.6 GiB |
| **Single-file drop-in (64 GB RAM)** | `qwen4-35b-a3b-amalgam-pleq8.q4x` (48.7 GB, `Q8_0` PLE bundled) | 22.8 / 10.6 GiB |
| **Multi-replica serving** | `--replicas 2 --gpus 0,1 --kv-mode int8` (with single-GPU quants) | Per-GPU |

---

## Experimental expert routing

Q4x routes each token to eight experts by default. Pass `--moe-top-k 16` to `serve`, `eval`, or `bench` to run the target model with sixteen routed experts. This option changes the model's predictions and increases work per token. The MTP drafter still uses eight experts, and the shared expert keeps its own gate.

The [token_alpha experiment](https://github.com/sgl-project/sglang/issues/57122) keeps the original eight weights while adding contributions from ranks 9 through 16. For each token and layer, Q4x sorts the router logits `z` in descending order and sets `w[i] = exp(z[i] - z[0]) / sum(exp(z[j] - z[0]) for j in 0..8)` for every selected expert. With sixteen equal logits each weight is 1/8, so the routed weights sum to two.

Routing width applies to all requests on the server. To test Swift with expanded routing, add `--moe-top-k 16 --attn-overlay swift=/path/to/swift-attn-overlay.q4x` to the launch command and request `Qwen4-35B-A3B:swift`. Check `moe_top_k` on `/health`. Restart without `--moe-top-k` to restore stock routing. The sampling parameter `top_k` still controls vocabulary selection.

## Expert calibration for Swift

Q4x can use the compressed experts from standalone Swift while keeping the original attention choices. With a compatible base Q4X checkpoint, add both flags to the server command.

```sh
--expert-weights-from /path/to/swift-qwen4-best-v2.q4x \
--attn-overlay swift=/path/to/swift-attn-overlay.q4x
```

`Qwen4-35B-A3B:swift` then selects Swift attention with Swift-calibrated experts. The unsuffixed model keeps the original attention. **Every route shares the selected expert weights**, including the unsuffixed route. Restart without `--expert-weights-from` for the original base quantization. The expert count remains independent of this option.

`serve`, `eval` and `bench` accept the flag. The loader checks the shape, data type, byte count and quantization metadata of the stacked gate/up and down matrices for every target layer. It uploads each expert only once. Routing gates, shared experts, embeddings and draft weights keep their original sources. Use two quantizations of the same underlying experts. Matching layouts alone cannot establish that the original weights agree.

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

> **Standalone Swift checkpoint:** A full 5.20 bpw EXL3 checkpoint freshly calibrated on Swift is also available at [`lxe/Swift-Qwen4-35B-A3B-q4x`](https://huggingface.co/lxe/Swift-Qwen4-35B-A3B-q4x).

---

## Documentation

- **[Pi with Swift](docs/PI.md)** — default model, prompt guidance, sampling, compaction, and task results.
- **[Architecture & Benchmarks](docs/ARCHITECTURE.md)** — model anatomy, dual-GPU handoff design, CUDA graphs, and kernel details.
- **[Quantization & Pareto Study](docs/QUANTIZATION.md)** — layer sensitivity, Hessian regularization, KL tables, and the `Q4X` file format.
- **[RCO & Control-Vector Postmortem](docs/RCO_POSTMORTEM.md)** — why GSQ/Trellis-RCO quants were archived and why live coding tests matter alongside offline KL.
- **[Recurrent-Depth Loop Eval](eval/LOOP_EVAL.md)** — `--loop` benchmarks for `Looped-Qwen4-35B-A3B`.
- **[Pre-Quantized Weights](https://huggingface.co/lxe/Qwen4-35B-A3B-q4x)** — Hugging Face repository with `qwen4-best-v2.q4x`, drafters, vision tower, and single-file amalgams.

## License

MIT — see [LICENSE](LICENSE). Model weights (`Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-Dflash2`) are Apache-2.0.
