<h1 align="center">q4x</h1>

<p align="center">
  <b>Native Rust + CUDA inference engine for <a href="https://huggingface.co/Qwen/Qwen4-35B-A3B">Qwen4-35B-A3B</a> on dual consumer GPUs</b>
</p>

<p align="center">
  <a href="https://huggingface.co/lxe/Qwen4-35B-A3B-q4x"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Qwen4--35B--A3B--q4x-yellow" alt="HF Checkpoint"></a>
  <a href="https://huggingface.co/lxe/Swift-Qwen4-35B-A3B-q4x"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Swift-Swift--Qwen4--35B--A3B--q4x-orange" alt="Swift Checkpoint"></a>
  <a href="docs/PI.md"><img src="https://img.shields.io/badge/docs-Agent%20%26%20Top--16%20Guide-purple" alt="Agent Guide"></a>
  <a href="docs/QUANTIZATION.md"><img src="https://img.shields.io/badge/docs-Quantization-green" alt="Quantization"></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/docs-Architecture-blue" alt="Architecture"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
</p>

`q4x` runs **Qwen4-35B-A3B** (56.8B parameters, 113.6 GB in BF16) natively in Rust and CUDA on dual RTX 3090 desktops—including mismatched PCIe 4.0 x16 + PCIe 3.0 x4 slots with no NVLink.

---

## Core Features

- **Zero-VRAM N-gram table:** Keeps Qwen4's 41 GB BF16 lookup table (or 22 GB `Q8_0` table on 64 GB RAM machines) in host RAM and prefetches rows asynchronously while Layer 0 runs.
- **High-fidelity 5.2 bpw EXL3 weights:** Fits all 256 routed experts in **24.5 GB VRAM** with lower KL divergence than Unsloth's 30.5 GB `UD-Q6_K_XL` and no CPU expert offloading.
- **Calibrated Top-16 MoE routing (default in `q4x serve`):** Activates 16 experts per token using the original top-8 normalization scale (zero retraining). Paired with **Swift at `xhigh`**, it eliminates overthinking loops, cuts thinking tokens by 39%, and finishes real coding tasks 34% faster than 8-expert Swift.
- **512K–1M context + fast speculative decoding:** Runs 512K context in `INT8` KV cache (`21.5 / 13.5 GiB` across 2× 3090) or 1M in `NVFP4`, accelerated by 1207 multi-step MTP drafting and suffix-based burst editing.
- **Drop-in OpenAI & Anthropic server:** Single static binary with `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, multimodal vision, 0 ms composable runtime overlays, and an embedded WebUI.

---

## At a Glance (2× RTX 3090, 230 W Cap)

| Metric | Result | Details |
|---|---|---|
| **Quantization Fidelity** | **0.0189 KL** (beats 30.5 GB `UD-Q6_K_XL`) | [Quantization & Pareto Study](docs/QUANTIZATION.md) |
| **Agent Reliability (`Swift + Top-16`, `xhigh`)** | **12/14 tasks (0 loops)** · **30.6s avg** | [88-Trial Pi & Top-16 Guide](docs/PI.md) |
| **Prefill / Decode Speed** | **4,105 tok/s** prefill · **220–672 tok/s** decode | [Architecture & Benchmarks](docs/ARCHITECTURE.md) |
| **File-Edit Burst Peak** | **1,340+ tok/s** (`--burst-edit`) | Suffix-automaton burst verification |
| **VRAM Footprint (512K `INT8` KV)** | **21.5 / 13.5 GiB** | Includes Vision, MTP, and all 5 overlays |

---

## Quick Start

```bash
# 1. Build (sm_86 for RTX 3090)
CUDA_ARCHS=86 cargo build --release --workspace --features cuda

# 2. Download the recommended Swift v2 checkpoint and shared helpers
hf download lxe/Swift-Qwen4-35B-A3B-q4x \
  swift-qwen4-best-v2.q4x swift-expert-rank.json draft_vocab_ids.json \
  --local-dir ./q4x-models

hf download lxe/Qwen4-35B-A3B-q4x \
  qwen4-mtp-1207-int4-q8d.q4x qwen4-vision.q4x qwen4-ple-q8.q4x \
  --local-dir ./q4x-models

# 3. Start the server on :8090 (calibrated top-16 routing is enabled by default)
./target/release/q4x serve \
  --model ./q4x-models/swift-qwen4-best-v2.q4x \
  --ple ./q4x-models/qwen4-ple-q8.q4x \
  --mtp ./q4x-models/qwen4-mtp-1207-int4-q8d.q4x \
  --vision-tower ./q4x-models/qwen4-vision.q4x \
  --draft-vocab ./q4x-models/draft_vocab_ids.json \
  --rank ./q4x-models/swift-expert-rank.json \
  --topology expert-split --gpu0-expert-frac 0.42 \
  --spec mtp --burst-edit --kv-mode int8 --ctx 524288 \
  --host 0.0.0.0 --port 8090
```

Send requests with `reasoning_effort: "xhigh"` and Qwen4's native sampling (`temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `presence_penalty: 0`).

- **Stock 8-expert routing:** pass `--moe-top-k 8` (`q4x eval` and `q4x bench` default to `8`).
- **128 GB+ RAM hosts:** point `--ple` at the original BF16 `Qwen/Qwen4-35B-A3B` folder for a lossless N-gram table.
- **Multi-model server (Base + Swift + Overlays):** see [docs/PI.md](docs/PI.md#how-to-run-the-recommended-default) for `--expert-weights-from` and drop-in Pi config ([examples/pi/](examples/pi/)).

---

## Runtime Overlays

Load fine-tunes directly on top of [`qwen4-best-v2.q4x`](https://huggingface.co/lxe/Qwen4-35B-A3B-q4x) with **0 ms reload time** and switch per request (e.g., `Qwen4-35B-A3B:swift`, `Qwen4-35B-A3B:swift+openuncensored`):

| Overlay | Flag | Extra VRAM | Hugging Face | Upstream |
|---|---|---:|---|---|
| **`swift`** | `--attn-overlay` | +1.27 GiB | [`lxe/Swift-Qwen4-35B-A3B-q4x-overlay`](https://huggingface.co/lxe/Swift-Qwen4-35B-A3B-q4x-overlay) | [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) |
| **`styletune`** | `--lm-head-overlay` | +532 MiB | [`lxe/Qwen4-35B-A3B-StyleTune-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-StyleTune-q4x-overlay) | [`Gryphe/Qwen4-35B-A3B-StyleTune`](https://huggingface.co/Gryphe/Qwen4-35B-A3B-StyleTune) |
| **`uncensored`** | `--writer-overlay` | 8 KB | [`lxe/Qwen4-35B-A3B-AtomicChat-Uncensored-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-AtomicChat-Uncensored-q4x-overlay) | [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) |
| **`openuncensored`** | `--writer-overlay` | < 1 MiB | [`lxe/Qwen4-35B-A3B-OpenUncensored-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-OpenUncensored-q4x-overlay) | [`OpenUncensored/Qwen4-35B-A3B-Uncensored`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) |
| **`orcarouter`** | `--writer-overlay` | 2 MiB | [`lxe/Qwen4-35B-A3B-OrcaRouter-Abliterated-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-OrcaRouter-Abliterated-q4x-overlay) | [`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) |

---

## Documentation

- **[Pi & Calibrated Top-16 Guide](docs/PI.md)** — full write-up of calibrated top-16 routing, 88-trial agent gauntlet results, Buckyball PTY verification, and Pi setup.
- **[Quantization & Pareto Study](docs/QUANTIZATION.md)** — EXL3 Trellis recipe, Hessian regularization, KL comparison tables, and Q4X file format.
- **[Architecture & Benchmarks](docs/ARCHITECTURE.md)** — dual-GPU expert split, CUDA graphs, speculative decoding, and serving modes (512K / 1M / amalgams / multi-replica).
- **[RCO & Control-Vector Postmortem](docs/RCO_POSTMORTEM.md)** — why GSQ/Trellis-RCO quants were archived.
- **[Recurrent-Depth Loop Eval](eval/LOOP_EVAL.md)** — `--loop` benchmarks for `Looped-Qwen4-35B-A3B`.

## License

MIT — see [LICENSE](LICENSE). Model weights (`Qwen/Qwen4-35B-A3B`, `ukisai/Swift-Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-Dflash2`) are Apache-2.0.
