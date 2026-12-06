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
- **24.5 GB VRAM that beats 30.5 GB Q6_K:** Using per-expert Hessians (`H1[e]`) and a back-half / `down_proj`-weighted EXL3 Hadamard-128 Trellis recipe (`qwen4-best.q4x`, `5.2 bpw` experts, lossless BF16 Hyper-Connections/routers/indexers, Q8_0 dense + `lm_head`), `q4x` achieves **`0.0194` KL / `95.9%` top-1** vs exact BF16 teacher logits — outperforming Unsloth's `UD-Q6_K_XL` (`30.45 GB`, `0.0247` KL) while using less VRAM than `UD-Q4_K_XL` (`24.72 GB`).
- **Built for an asymmetric PCIe 3.0 x4 second GPU:** Zero CPU experts and zero weight streaming over PCIe. Every routed expert lives permanently in VRAM, balanced across GPU0 and GPU1 (`--gpu0-expert-frac 0.50`) via lock-free `cuStreamWaitValue32_v2` mapped write-combined handoffs (128-bit vectorized block-32 `Q8_0` exchange on both decode and prefill, inline multi-CTA `route_flag` / `gpu1_flag`, and GPU1 target graph pre-launch overlapped inside DFlash2 drafting), **bit-split 3-plane `Q80P` (`hi4`/`mid2`/`lo2`) 2-GPU split `lm_head`** (`324 µs` vs `713 µs`, freeing `214 MiB` GPU0 VRAM), **GDN `ReplaySSM` zero-snapshot verify + `gpu0.side`-overlapped batched replay commit** (freeing `468 MiB` GPU0 VRAM), **device-side adaptive `VL1` verify length** (`Q4X_VL1_TAU=0.12`, lossless cutoff inside fixed `M=8` CUDA graphs), **fused 40K DFlash2 top-16 draft head (`gemv_q8r_mma_topk16_t8`)**, **GPU `ple_q8_to_f32` unpack**, **SM86 Tensor Core MMA kernels** (EXL3 Trellis `k2 in {8, 10, 12}` `mul1` decode/prefill MMA, weight-only Q8_0 Hyper-Connections FP16 MMA, dense & sparse QSA FlashAttention with pure-ALU NVFP4 decode, Chunk-32 WY GDN prefill, 2,048-token chunked prefill sustaining **`3,346–3,640 tok/s`**), and **Dual-GPU CUDA Graphs (`M=1..=8`, greedy `hi4` + exact non-greedy `hi6` top-64, 100% graphed prompt-lookup & guarded 2,040-slot DFlash2 ring)** hitting **`10.1–11.4 ms/step`** verify+draft+rollback (**`313–346 tok/s` live code** at `T=0.0`/`T=1.0`, **`308–454 tok/s`** sustained on `2.8K–3.5K+` coding-agent prompts, **`243–299 tok/s` live prose**) with full **1M NVFP4 KV** allocated (`22.8 / 10.6 GiB` `nvidia-smi` — **`1.2 GiB` free on GPU0**).
- **22 GB free VRAM for 1M+ context & multi-session caching:** Leaving ~22 GB free on dual 3090s enables native **1M+ context** with Qwen4's hybrid Gated DeltaNet (`FP16` recurrent state, `32.9 MB`/session) + Qwen Sparse Attention (`INT8` or QAT-native block-16 `NVFP4` KV cache) and a bounded host-RAM LRU prefix cache (including the compact FP16 DFlash2 ring) across concurrent agent sessions.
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

Prefer modular files? Pair `qwen4-best.q4x` (`24.5 GB`) + `qwen4-dflash2-q8.q4x` (`0.55 GB`) with either `--ple /path/to/Qwen4-35B-A3B` (lossless BF16) or standalone `--ple ./qwen4-q4x/qwen4-ple-q8.q4x` (`22.8 GB` Q8_0 PLE). `q4x` also includes `q4x eval` (exact KL / top-1 vs BF16 teacher) and `q4x bench` (prefill, decode, speculation, and GPU0/GPU1 wait telemetry).

---

## Documentation

- **[Architecture & Hardware Benchmarks](docs/ARCHITECTURE.md)** — model anatomy, operators (`HC`, `PLE`, `GDN`, `QSA`, `EXL3 Trellis`), asymmetric dual-GPU handoff, CUDA graphs, benchmarks, and repo layout.
- **[Quantization & KL Pareto Study](docs/QUANTIZATION.md)** — sensitivity hierarchy, full KL/Top-1 Pareto table, chat-template KL floor analysis, and the `Q4X` v1 binary format (see also [quant/PARETO_REPORT.md](quant/PARETO_REPORT.md)).
- **[Looped-Qwen4 (`--loop`) Evaluation](eval/LOOP_EVAL.md)** — reproducible `xhigh` 65K-token paired micro-eval ([eval/loop_micro_eval.py](eval/loop_micro_eval.py)), `teacher_eval` PPL comparison, and `T=1`/`T=2`/`T=3` DFlash2 throughput.
- **[Pre-Quantized Weights](https://huggingface.co/lxe/Qwen4-35B-A3B-q4x)** — self-contained amalgams (`qwen4-35b-a3b-amalgam.q4x` 67.9 GB BF16 PLE & `qwen4-35b-a3b-amalgam-pleq8.q4x` 48.7 GB Q8_0 PLE) plus modular `qwen4-best.q4x`, `qwen4-ple-q8.q4x`, `qwen4-dflash2-q8.q4x`, `expert-rank.json`, and `draft_vocab_ids.json`.

## License

MIT — see [LICENSE](LICENSE). Model weights (`Qwen/Qwen4-35B-A3B`, `RadixArk/Qwen4-35B-A3B-Dflash2`) are Apache-2.0.
