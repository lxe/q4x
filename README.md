<h1 align="center">q4x</h1>

<p align="center">
  <b>Native Rust + CUDA inference engine for <a href="https://huggingface.co/Qwen/Qwen4-35B-A3B">Qwen4-35B-A3B</a> on dual asymmetric consumer GPUs</b>
</p>

<p align="center">
  <a href="https://huggingface.co/lxe/Qwen4-35B-A3B-q4x"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20checkpoint-lxe%2FQwen4--35B--A3B--q4x-yellow" alt="HF Checkpoint"></a>
  <a href="docs/ARCHITECTURE.md"><img src="https://img.shields.io/badge/docs-Architecture-blue" alt="Architecture"></a>
  <a href="docs/QUANTIZATION.md"><img src="https://img.shields.io/badge/docs-Quantization%20%26%20Pareto-green" alt="Quantization"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-lightgrey" alt="License: MIT"></a>
</p>

`q4x` runs **`Qwen/Qwen4-35B-A3B`** (`56.8B` total parameters, `113.65 GB` BF16) natively in Rust + CUDA (`sm_86`+) on desktop hardware with mismatched PCIe slots — specifically tuned for **2× RTX 3090 (PCIe 4.0 x16 + PCIe 3.0 x4 PCH, no NVLink/P2P) + 128 GB RAM**.

---

## Why `q4x` is Interesting

- **Lossless BF16 or Compact `Q8_0` N-gram table at 0 GB VRAM:** Over a third of Qwen4's weights (`20.48B` params) is a Layer-1 Per-Layer N-gram Embedding (PLE) table where each token reads just **4 KB**. `q4x` keeps it in host RAM (pre-warmed into page cache and prefetched asynchronously during Layer 0) — either **lossless BF16 (`41.0 GB`)** for 128 GB+ rigs or near-lossless **`Q8_0` (`21.8 GB`, `0.0204` KL)** for 64 GB RAM machines.
- **24.5 GB VRAM that beats 30.5 GB Q6_K:** Using per-expert Hessians (`H1[e]`, regularized with `α=256, σ=0.5` to prevent finite-sample overfitting) and a back-half / `down_proj`-weighted EXL3 Hadamard-128 Trellis recipe (`qwen4-best-v2.q4x`, `5.20 bpw` experts, lossless BF16 Hyper-Connections/routers/indexers, Q8_0 dense + `lm_head`), `q4x` achieves **`0.01892` Prose+Long KL (`0.01560` factual, beating `Q8_0`) / `95.5%` top-1** live in CUDA (`kv=int8`, FP32 GDN) — closing 61% of the remaining gap to `Q8_0` (`0.01780`) and outperforming Unsloth's `UD-Q6_K_XL` (`30.45 GB`, `0.0247` KL) while using less VRAM than `UD-Q4_K_XL` (`24.72 GB`, `0.0375` KL).
- **Built for an asymmetric PCIe 3.0 x4 second GPU:** Zero CPU experts and zero weight streaming over PCIe. Every routed expert lives permanently in VRAM, balanced across GPU0 and GPU1 (`--gpu0-expert-frac 0.42`) via lock-free `cuStreamWaitValue32_v2` mapped write-combined handoffs (128-bit vectorized block-32 `Q8_0` exchange on both decode and prefill, 3-stream full-duplex GPU1 MoE prefill DMA, inline multi-CTA `route_flag` / `gpu1_flag`, and GPU1 target graph pre-launch overlapped inside drafting), **FP32 GDN recurrent states** (`+30 MiB`), **pipelined 3-barrier `INT8` KV** (and QAT-native `NVFP4` KV for 1M ctx), **128-CTA SM86 grid-filled Q8 HC kernels**, **bit-split 3-plane `Q80P` (`hi4`/`mid2`/`lo2`) 2-GPU split `lm_head`** with exact causal `presence_penalty` inside fast top-64 CUDA graphs, **GDN `ReplaySSM` zero-snapshot verify**, **0-sync chained multi-step stochastic MTP (`1207`, INT4_G128 40K draft head)** + **`W4-Sel4` DFlash-2** + **`SuffixDrafter v5` (`--burst-edit`)**, and **SM86 Tensor Core MMA kernels** sustaining **`4,105 tok/s`** 4K prefill (`4,006 tok/s` @ 16K), **`460–672 tok/s`** 4K+MTP decode, and **`292–390 tok/s` sustained / `1,340–1,385 tok/s` peak** on live un-steered coding agents with **512K INT8 KV** (`20.1 / 13.3 GiB` VRAM).
- **22 GB free VRAM for 512K INT8 / 1M+ NVFP4 context & multi-session caching:** Leaving ~22 GB free on dual 3090s enables native **512K lossless-feeling `INT8` KV** (`20.1 / 13.3 GiB`) or **1M+ `NVFP4` KV** (`22.8 / 10.6 GiB`) with Qwen4's hybrid FP32 Gated DeltaNet + Qwen Sparse Attention, lazy BF16 **Vision Tower** (`--vision-tower`, 16-entry LRU + multi-turn image prefix caching), and a bounded host-RAM LRU prefix cache across concurrent agent sessions.
- **Native Speculative Decoding & Recurrent-Depth Loop Support:** Combines zero-cost **prompt-lookup**, **RadixArk DFlash2** (block-size-8 parallel drafting with a calibrated 40K draft vocabulary and unique-expert MoE deduplication for ~3.2× HBM reduction during verify), native **MTP**, and opt-in **`--loop`** support for [`Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (`T=2`/`T=3` Open-Channel `v4` `delta_rms_match` + `--loopcd-omega`, hitting `177–181 tok/s` on code at `T=3` / 72 effective layers with full DFlash2 + CUDA Graphs — see [eval/LOOP_EVAL.md](eval/LOOP_EVAL.md)).
- **Drop-in Server + Embedded WebUI + Single-File Amalgam:** Single static binary serving **OpenAI** (`/v1/chat/completions`, `/v1/responses`), **Anthropic** (`/v1/messages` with `thinking` + `tool_use`), **incremental live-streaming `tool_calls` JSON deltas**, live `/slots` tok/s telemetry, and the embedded **llama.cpp WebUI** (`/`), loading either modular checkpoints (`24.5 GB`) or one self-contained **single-amalgam `.q4x`** (`67.9 GB` with backbone, lossless RAM PLE, DFlash2-Q8, expert rank, draft vocab, and tokenizer bundled inside).

---

## Quick Start

```bash
# 1. Build (CUDA sm_86 for RTX 3090)
CUDA_ARCHS=86 cargo build --release --workspace --features cuda

# 2. Download a self-contained single-amalgam checkpoint:
#    - 128 GB+ RAM (lossless BF16 PLE, 67.9 GB): qwen4-35b-a3b-amalgam.q4x
#    - 64 GB RAM   (Q8_0 PLE, 48.7 GB):          qwen4-35b-a3b-amalgam-pleq8.q4x
hf download lxe/Qwen4-35B-A3B-q4x qwen4-35b-a3b-amalgam.q4x --local-dir ./qwen4-q4x

# 3. Serve OpenAI + Anthropic APIs & embedded WebUI on :8090 (auto-enables expert-split + DFlash2-Q8)
./target/release/q4x serve --model ./qwen4-q4x/qwen4-35b-a3b-amalgam.q4x --ctx 131072 --port 8090
```

Prefer modular files? Pair **`qwen4-best-v2.q4x`** (`24.51 GB`, `trellis_backhalf_int5.2`, `α=256, σ=0.5`) + **`qwen4-mtp-1207-int4-q8d.q4x`** (`0.49 GB`, 1207 multi-step MTP drafter, or **`qwen4-dflash2-w4-sel4.q4x`** at `0.22 GB`) + optional **`qwen4-vision.q4x`** (`0.89 GB` BF16 vision tower) with either `--ple /path/to/Qwen4-35B-A3B` (lossless BF16) or standalone `--ple ./qwen4-q4x/qwen4-ple-q8.q4x` (`22.8 GB` Q8_0 PLE). `q4x` also includes `q4x eval` (exact KL / top-1 vs BF16 teacher) and `q4x bench` (prefill, decode, speculation, and GPU0/GPU1 wait telemetry).

---

## Choosing a Checkpoint & Serving Mode (`v0.2.4`)

`v0.2.4` upgrades the recommended backbone to **`qwen4-best-v2.q4x`** (`trellis_backhalf_int5.2`, `5.20 bpw`, `α=256, σ=0.5` heavy Hessian regularization — closing 61% of the Prose+Long KL gap to `Q8_0` at **0% speed cost**), adds **FP32 GDN recurrent states**, **pipelined INT8 KV**, **0-sync chained stochastic MTP (`1207`) + INT4_G128 draft head**, **3-stream full-duplex GPU1 MoE prefill DMA** (`4,105 tok/s` @ 4K), **multimodal Vision Tower + multi-turn image prefix caching**, **`tool_choice` / `parallel_tool_calls`**, **composable zero-reload Runtime Overlays** (`--lm-head-overlay` + `--writer-overlay`), and **`SuffixDrafter v5` (`--burst-edit`)** hitting **`1,340–1,385 tok/s`** live edit peaks.

> **Why not the GSQ / Trellis-RCO quants?** Despite lower offline teacher-forced KL, our `qwen4-rco-*` checkpoints regressed real-world sampled (`T=0.7`) agentic coding and geometry compared to `qwen4-best.q4x` / `qwen4-best-v2.q4x`. We archived those experiments to branch [`exp/gsq-rco-quant`](https://github.com/lxe/q4x/tree/exp/gsq-rco-quant) and documented the full A/B failure analysis in **[docs/RCO_POSTMORTEM.md](docs/RCO_POSTMORTEM.md)**.

| Pick this when you want… | Checkpoint & Flags | GPUs / VRAM | Quality & Speed (2× RTX 3090) |
|---|---|---|---|
| **Best coherence + fastest speed + 512K INT8 KV** *(recommended default)* | **`qwen4-best-v2.q4x`** (`5.20 bpw`, 24.5 GB) + **`qwen4-mtp-1207-int4-q8d.q4x`** (`0.49 GB`) `--topology expert-split --gpu0-expert-frac 0.42 --spec mtp --burst-edit --kv-mode int8 --ctx 524288` | 2× 3090 (`20.1 / 13.3 GiB`) | **`0.01892` Prose+Long KL** (`0.01560` factual, beats Q8_0!) · **`4,105 tok/s`** 4K prefill · **`460–672 tok/s`** 4K+MTP decode · **`1,340+ tok/s`** live burst-edit peak |
| **Full 1M native context** | **`qwen4-best-v2.q4x`** (`24.5 GB`) + **`qwen4-mtp-1207-int4-q8d.q4x`** (or `qwen4-dflash2-w4-sel4.q4x`) `--kv-mode nvfp4 --ctx 1048576` | 2× 3090 (`22.5 / 11.0 GiB`) | 1M native context on 2× 3090 with full CUDA graphs + MTP/DFlash2 |
| **Single-file zero-flag setup (128 GB+ RAM)** | **`qwen4-35b-a3b-amalgam.q4x`** (`67.9 GB`, bundles `qwen4-best` + BF16 PLE + DFlash2-Q8) `--ctx 131072` | 2× 3090 (`~22.8 / 10.6 GiB` @ 1M NVFP4) | Zero-flag drop-in · auto-enables `expert-split` + DFlash2 |
| **Single-file setup for 64 GB RAM machines** | **`qwen4-35b-a3b-amalgam-pleq8.q4x`** (`48.7 GB`, bundles `Q8_0` PLE) `--ctx 131072` | 2× 3090 (`~22.8 / 10.6 GiB` @ 1M NVFP4) | Near-lossless `Q8_0` PLE (`0.0204` Prose+Long KL / `95.3%` Top-1) · fits comfortably in 64 GB host RAM |
| **Multi-replica serving (when using smaller single-GPU quants)** | `--replicas 2 --gpus 0,1 --kv-mode int8 --ctx 262144` (or `--topology single --device 0`) | 2× 3090 (or 1× 3090) | Independent per-GPU replicas with round-robin / least-busy scheduling across GPUs |

### Runtime Overlays (`--lm-head-overlay` & `--writer-overlay`)

Load style tunes and abliteration/writer-projection overlays **directly on top of `qwen4-best.q4x`** without re-quantizing or reloading the 24.5 GB backbone — switch between base, one overlay, or both in **0 ms** from the embedded WebUI's model selector dropdown or any OpenAI/Anthropic client:

| Overlay | Type & VRAM | Hugging Face Repo | Upstream Source |
|---|---|---|---|
| **`styletune`** | `Q80P` 42/58 `lm_head` + 40K draft head (`+240 / +292 MiB`) | [`lxe/Qwen4-35B-A3B-StyleTune-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-StyleTune-q4x-overlay) | [`Gryphe/Qwen4-35B-A3B-StyleTune`](https://huggingface.co/Gryphe/Qwen4-35B-A3B-StyleTune) |
| **`uncensored`** | Rank-1 exact writer projection (`8 KB` VRAM, 82 sites, default `1.8`) | [`lxe/Qwen4-35B-A3B-AtomicChat-Uncensored-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-AtomicChat-Uncensored-q4x-overlay) | [`AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF) |
| **`openuncensored`** | Rank-2 per-layer writer projection (`< 1 MiB` VRAM, 52 sites, `s=1.5`) | [`lxe/Qwen4-35B-A3B-OpenUncensored-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-OpenUncensored-q4x-overlay) | [`OpenUncensored/Qwen4-35B-A3B-Uncensored`](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored) |
| **`orcarouter`** | Rank-3 global writer projection (`2 MiB` VRAM, 82 sites, `s=1.0`) | [`lxe/Qwen4-35B-A3B-OrcaRouter-Abliterated-q4x-overlay`](https://huggingface.co/lxe/Qwen4-35B-A3B-OrcaRouter-Abliterated-q4x-overlay) | [`orcarouter/Qwen4-35B-A3B-abliterated-GGUF`](https://huggingface.co/orcarouter/Qwen4-35B-A3B-abliterated-GGUF) |

```bash
# Download overlays (or build locally with `python3 quant/extract_overlays.py --out-dir ./overlays --with-orcarouter`)
hf download lxe/Qwen4-35B-A3B-StyleTune-q4x-overlay styletune-lm-head.q4x --local-dir ./overlays
hf download lxe/Qwen4-35B-A3B-AtomicChat-Uncensored-q4x-overlay Qwen4-35B-A3B-Uncensored-LoRA.gguf --local-dir ./overlays
hf download lxe/Qwen4-35B-A3B-OpenUncensored-q4x-overlay openuncensored-edit.safetensors --local-dir ./overlays
hf download lxe/Qwen4-35B-A3B-OrcaRouter-Abliterated-q4x-overlay orcarouter-edit.safetensors --local-dir ./overlays

# Serve all combinations simultaneously (auto-enables WebUI Router Mode model picker + isolated prefix caches)
./target/release/q4x serve \
  --model /path/to/qwen4-best.q4x \
  --ple /path/to/Qwen4-35B-A3B \
  --dflash2 /path/to/qwen4-dflash2-w4-sel4.q4x \
  --lm-head-overlay styletune=./overlays/styletune-lm-head.q4x \
  --writer-overlay uncensored=./overlays/Qwen4-35B-A3B-Uncensored-LoRA.gguf:1.8 \
  --writer-overlay openuncensored=./overlays/openuncensored-edit.safetensors:1.0 \
  --writer-overlay orcarouter=./overlays/orcarouter-edit.safetensors:1.0 \
  --kv-mode nvfp4 --ctx 1048576 --port 8090
```

- **Select via model name** (advertised in `/v1/models` and the WebUI dropdown): `Qwen4-35B-A3B`, `Qwen4-35B-A3B:styletune`, `Qwen4-35B-A3B:uncensored`, `Qwen4-35B-A3B:openuncensored`, `Qwen4-35B-A3B:orcarouter`, `Qwen4-35B-A3B:styletune+uncensored`, `Qwen4-35B-A3B:styletune+openuncensored`, `Qwen4-35B-A3B:styletune+orcarouter` (inline scale override supported, e.g. `:orcarouter=1.2`; legacy `+` syntax also accepted).
- **Or select per-request via JSON:** pass `"overlays": ["styletune", "uncensored"]` or `"overlays": {"styletune": true, "uncensored": 1.4}` on `/v1/chat/completions`, `/v1/responses`, or `/v1/messages`.

### Runtime Steering / Control Vectors (`--control-vector`, Opt-In)

`q4x` can optionally apply a GGUF v2/v3 per-layer control vector (`direction.1..direction.39`) to the 4 Hyper-Connection residual streams at runtime — **without modifying model weights**, at **0 MiB extra VRAM** and **~0% speed overhead**:

- **OFF by default:** Leave disabled for coding agents — enabling `project` mode globally across `L1..L39` (`scale=0.6–1.0`) caused multi-turn tool-verification loops in Pi (see [docs/RCO_POSTMORTEM.md](docs/RCO_POSTMORTEM.md#failure-3-runtime-refusal-control-vector-induced-multi-turn-agent-loops)).
- **`--cvec-mode project` (default when flag is passed):** Orthogonally projects out the target direction (`h ← h - s·(h·v̂)·v̂`).
- **`--cvec-mode add`:** Additive steering (`h ← h + s·v`) for tone/style control vectors.
- **Per-request toggle (CUDA-graph safe):** Pass `"control_vector": false` (or `"cvec_scale": 0.5`) in any `/v1/chat/completions`, `/v1/responses`, or `/v1/messages` JSON body to enable, disable, or rescale steering on individual requests with zero graph re-capture.

```bash
./target/release/q4x serve \
  --model /path/to/qwen4-best.q4x \
  --ple /path/to/Qwen4-35B-A3B \
  --dflash2 /path/to/qwen4-dflash2-w4-sel4.q4x \
  --control-vector /path/to/qwen4-35b-a3b-cvec-nht.gguf:0.0 \
  --cvec-mode project --kv-mode nvfp4 --ctx 1048576
```

---

## Documentation

- **[Architecture & Hardware Benchmarks](docs/ARCHITECTURE.md)** — model anatomy, operators (`HC`, `PLE`, `GDN`, `QSA`, `EXL3 Trellis`), asymmetric dual-GPU handoff, CUDA graphs, benchmarks, and repo layout.
- **[Quantization & KL Pareto Study](docs/QUANTIZATION.md)** — sensitivity hierarchy, full KL/Top-1 Pareto table, chat-template KL floor analysis, and the `Q4X` v1 binary format (see also [quant/PARETO_REPORT.md](quant/PARETO_REPORT.md)).
- **[GSQ / Trellis-RCO & Control-Vector Postmortem](docs/RCO_POSTMORTEM.md)** — why we archived the RCO quants to `exp/gsq-rco-quant`, live A/B coding failure analysis, and lessons learned.
- **[Looped-Qwen4 (`--loop`) Evaluation](eval/LOOP_EVAL.md)** — reproducible `xhigh` 65K-token paired micro-eval ([eval/loop_micro_eval.py](eval/loop_micro_eval.py)), `teacher_eval` PPL comparison, and `T=1`/`T=2`/`T=3` DFlash2 throughput.
- **[Pre-Quantized Weights](https://huggingface.co/lxe/Qwen4-35B-A3B-q4x)** — recommended **`qwen4-best-v2.q4x`** (`24.51 GB`, `α=256, σ=0.5`), `qwen4-mtp-1207-int4-q8d.q4x` (`0.49 GB`), `qwen4-dflash2-w4-sel4.q4x` (`0.22 GB`), `qwen4-vision.q4x` (`0.89 GB`), plus self-contained amalgams (`qwen4-35b-a3b-amalgam.q4x` 67.9 GB BF16 PLE & `qwen4-35b-a3b-amalgam-pleq8.q4x` 48.7 GB Q8_0 PLE), `qwen4-ple-q8.q4x`, `expert-rank.json`, and `draft_vocab_ids.json`.

## License

MIT — see [LICENSE](LICENSE). Model weights (`Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-Dflash2`) are Apache-2.0.
