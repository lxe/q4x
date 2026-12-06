# Postmortem: GSQ / Trellis-RCO Quantization & Runtime Control-Vector Experiments (`v0.2.0` → `v0.2.2`)

> **TL;DR:** Our `v0.2.x` **engine speedups** (`SuffixDrafter v5` with JSON/diff shadow SAMs + confidence-gated wide `M<=64` verify, `W4-Sel4` INT4 Tensor Core DFlash-2, Trellis `k2 ∈ {4, 6}` MMA kernels, `--device` / `--replicas` multi-replica serving, and opt-in `--control-vector`) are all rock-solid and remain on `main` for **`v0.2.2`**. However, the **Trellis-RCO checkpoints** (`qwen4-rco-iso52.q4x`, `optA`, `optB`) produced clear **real-world coding regressions** despite beating our baseline on offline teacher KL. We archived the RCO optimizer and bit-allocation plans to branch [`exp/gsq-rco-quant`](https://github.com/lxe/q4x/tree/exp/gsq-rco-quant) and restored **`qwen4-best.q4x`** (`trellis_backhalf_int5.2`, `5.20 bpw`, `24.51 GB`) as the primary recommended checkpoint.

---

## 1. What We Tried

Inspired by GSQ / Riemannian Coordinate Optimization (`arXiv:2605.00649`) and modern speculative-decoding / steering techniques, we ran a three-part experiment across `v0.2.0`–`v0.2.1`:

1. **Tier 1 — Engine Speedups (KEPT in `v0.2.2`):**
   - `SuffixDrafter v5`: raw suffix automaton + JSON-escaped and unified-diff shadow SAMs + cursor lock-on + degree 0..3 polynomial numeric progression + confidence-gated wide verify (`M<=64`).
   - `W4-Sel4` INT4 Tensor Core DFlash-2 (`qwen4-dflash2-w4-sel4.q4x`, `0.220 GB`, `-19%` draft latency, `-136 MiB` GPU0 VRAM vs `DFlash2-Q8`).
2. **Tier 2 — Trellis-RCO Mixed-Precision Quantization (ARCHIVED to `exp/gsq-rco-quant`):**
   - Built `quant/rco_trellis.py` to measure per-band BF16 teacher KL Jacobians (`8 depth bands × {gate_up, down}`) on `teacher_eval.bin`, solve a Riemannian bit-allocation manifold across `k2 ∈ {4, 6, 8, 10, 12}` (`2–6 bpw`), and assemble three checkpoints from `exl3-fast-quant` tiles:
     - `qwen4-rco-iso52.q4x` (`5.20 bpw`, `24.51 GB` — iso-size challenger to `qwen4-best.q4x`)
     - `qwen4-rco-optA.q4x` (`4.45 bpw`, `21.49 GB` — lower-VRAM 2× 3090 option)
     - `qwen4-rco-optB.q4x` (`3.25 bpw`, `16.65 GB` — single RTX 3090 / `--replicas 2` option)
3. **Tier 3 — Runtime Refusal / Steering Control Vector (KEPT strictly opt-in, OFF by default):**
   - GGUF v2/v3 per-layer control vector loader + CUDA-graph-safe `cvec_apply_streams` kernel (`--control-vector`, `--cvec-mode project|add`, per-request JSON toggles).

---

## 2. The Four Failures (and How Each Surfaced)

### Failure 1: Masked Chat-Template Tokens Poisoned the First RCO Calibration

In the first RCO run, `quant/rco_trellis.py` evaluated teacher KL across `all_tseqs[:3]`, which included `agentic_tools` **without** filtering out Qwen4's post-training loss-masked `<|im_start|>system` and `<|im_start|>user` prompt positions (where teacher top-256 probability mass drops as low as `0.047` and Layer 1's `sqrt(|gate|)` PLE gate amplifies tiny early perturbations — see [`docs/QUANTIZATION.md`](QUANTIZATION.md#3-chat-template-kl-floor-diagnostic)).

- **Symptom:** The Jacobian sweep reported a ~17× front-heavy sensitivity gradient (`L00–L14` vs `L30–L39`) and starved late layers `L30–L39` down to `3–4 bpw` to pay for `6 bpw` on `L00–L14`.
- **Fix attempted:** Filtered KL calibration strictly to unmasked positions (`mass >= 0.99`) and enforced a `floor=5.0` minimum bit-width for `qwen4-rco-iso52.q4x` (`L00–L14 dn=6.0`, `L05/07/08/09 gu=6.0`, all else `5.0`). On offline `teacher_eval.bin`, this produced a record **`0.1236` All-6 KL / `91.25%` Top-1** (and `0.0182` `factual_recall` KL), beating `qwen4-best.q4x` (`0.1298` KL / `90.82%` Top-1).

### Failure 2: `qwen4-rco-iso52.q4x` Still Degraded Live Agentic Coding (Even After Fixing Calibration)

Offline KL and 1-shot greedy tasks (`12/12` on `live_task_eval.py`) looked great — **until we ran our real-world end-to-end coding agent test** (Pi driving a 2-turn Braille 3D spinning wireframe cube + inner octahedron + orbiting ring demo at `T=0.7`, `reasoning_effort=off`).

Across **7 consecutive live runs** on `qwen4-rco-iso52.q4x` (both before and after the `floor=5.0` calibration fix), the model repeatedly produced coding and geometric errors that we never saw on `qwen4-best.q4x`:

| Run | Checkpoint & Config | Observed Result |
|---|---|---|
| Take 1 | `rco-iso52` (v1) + `cvec=1.0` | Fell into a **100× bash verification loop** (`148s` total) before finishing |
| Take 2 | `rco-iso52` (v1) + `cvec=1.0` | Generated broken Bresenham step direction (`sx, sy` infinite loop → blank pane) |
| Take 3 | `rco-iso52` (v1) + `cvec=1.0` | Hardcoded solid `0x28FF` (`⣿`) blocks instead of 2×4 Braille sub-pixel bitmasks |
| Take 4 | `rco-iso52` (v1) + `cvec=1.0` + `v0.2.1` | Fell into a **200× bash verification loop** (`144s` total) |
| Take 5 | `rco-iso52` (v1) + `cvec=0.6` + `v0.2.1` | Fell into another **200× bash verification loop** (cancelled) |
| Take 6 | `rco-iso52` (v1), `cvec=OFF`, `v0.2.1` | Fast (`31.0s`, zero loops), but omitted the `else` branch for empty canvas cells → collapsed garbled output |
| Take 7 | `rco-iso52` (`floor=5.0`, masked-filtered), `cvec=OFF`, `v0.2.1` | Extra self-check rounds (`79.7s`), and the outer cube had **crossed/bowtie wireframe edges** (not a valid 3D cube) |
| **A/B Control** | **`qwen4-best.q4x` (`trellis_backhalf_int5.2`), `cvec=OFF`, exact same `v0.2.1` engine** | **First-try success in `37.4s`**: zero loops, textbook 3D cube + golden octahedron + mint ring, `323–338 tok/s` sustained, **`855.1 tok/s` peak** |

**Controlled A/B verdict:** Changing **nothing except the quant file** (`qwen4-rco-iso52.q4x` → `qwen4-best.q4x`) on the identical `v0.2.1` binary, identical `W4-Sel4` DFlash-2, identical `1M NVFP4 KV`, and identical prompt immediately restored clean first-try geometry and halved wall-clock completion time (`79.7s` → `37.4s`).

**Two unisolated hypotheses behind the RCO checkpoint regression (left on `exp/gsq-rco-quant` for future investigation):**
1. **Quantizer implementation mismatch (`exl3-fast-quant` vs original `exllamav3`):** `qwen4-best.q4x` was quantized with original `exllamav3` (`Dec 3`), whereas all RCO checkpoints were assembled from `exl3-fast-quant` tiles (`Dec 6`). Subtle tile-codebook or rounding differences can pass short teacher-forced KL checks while hurting sampled multi-step code synthesis.
2. **Front-half (`L00–L14 dn=6.0`) vs back-half (`L16–L39 dn=6.0`) bit placement:** Teacher-forced KL weights single-step next-token log-prob error (amplified by early recurrent GDN layers), whereas coherent multi-step spatial reasoning and code formatting appear to rely heavily on late-layer (`L16–L39`) `down_proj` precision — matching Unsloth Dynamic 3.1's back-half weighting and our original `qwen4-best.q4x` recipe.

### Failure 3: Runtime Refusal Control Vector Induced Multi-Turn Agent Loops

Enabling `--control-vector qwen4-35b-a3b-cvec-nht.gguf` in `project` mode across `L1..L39` at both `scale=1.0` and `scale=0.6` reliably pushed the coding agent into **100–200× repetitive `bash` verification loops** (repeatedly inspecting `cube.py` / running `timeout 0.4 python3 cube.py` over and over despite zero errors). Turning `--control-vector` **off** eliminated the repetitive loops immediately.

- **Resolution:** Keep `--control-vector` strictly **opt-in (OFF by default)** and document this caveat clearly. Projecting a refusal vector out of all 39 Hyper-Connection residual layers alters stop/completion calibration in multi-turn tool-calling agents; if used at all, apply it per-request (`"cvec_scale"`) or restrict `--cvec-layer-start/end` and avoid enabling it globally for coding-agent servers.

### Failure 4 (Resolved in `v0.2.1`): Eager Wide-Verify Regression in `SuffixDrafter v5`

In `v0.2.0`, `model.rs` triggered the non-graphed wide verify path (`M > 8`, up to `M=64`) whenever `draft.len() >= 11`. On Pi's 2K-token system prompt, short random 4-token coincidences matched the suffix automaton and emitted 63-token drafts that broke out of the `10 ms` `M<=8` CUDA graph, dropping Turn 1 fresh-code decode from `327` down to `184 tok/s`.

- **Resolution (`51960e7`, `v0.2.1`):** Added `draft_with_confidence` in `crates/q4x-cuda/src/spec.rs` so wide `M > 8` verify only activates on high-confidence matches (locked cursor after `>= 4` accepted tokens, `>= 10`-token SAM match, or polynomial numeric progression); short coincidences stay capped at `<= 7` tokens inside the `M<=8` CUDA graph. Turn 1 jumped back to `323–354 tok/s` while live JSON edits still burst to **`855.1 tok/s` peak** (`1,006–1,142 tok/s` on synthetic edit/progression benchmarks).

---

## 3. What Stayed on `main` (`v0.2.2`) vs. What Moved to `exp/gsq-rco-quant`

| Component | Status in `v0.2.2` | Evidence |
|---|---|---|
| **`qwen4-best.q4x`** (`trellis_backhalf_int5.2`, `5.20 bpw`, `24.51 GB`) | **Restored as primary default** | Clean first-try 3D cube in `37.4s`, `0.0194` Prose+Long KL, `95.9%` top-1 |
| **`SuffixDrafter v5`** (JSON/diff shadow SAMs + confidence-gated `M<=64` wide verify) | **Kept** | `855.1 tok/s` live Pi edit peak; `1,006–1,142 tok/s` bench edits/progressions; zero Turn 1 regression |
| **`W4-Sel4` INT4 Tensor Core DFlash-2** (`qwen4-dflash2-w4-sel4.q4x`, `0.22 GB`) | **Kept** | `-19%` draft latency, `-136 MiB` GPU0 VRAM, lossless target distribution |
| **Trellis `k2 ∈ {4, 6}` SM86 MMA kernels** | **Kept** | `21/21` GPU vs CPU parity tests passing; zero overhead on `5/6 bpw` checkpoints |
| **`--device` & `--replicas N --gpus 0,1`** multi-replica serving | **Kept** | Verified server integration tests + independent per-GPU replicas |
| **`--control-vector`** GGUF v2/v3 runtime steering | **Kept (strictly opt-in, OFF by default)** | `52/52` tests passing, 0 MiB VRAM overhead; documented agent-loop warning |
| **`eval/live_task_eval.py`** live benchmark/task harness | **Kept** | Useful automated throughput & task regression suite |
| **`quant/rco_trellis.py` & RCO bit plans (`iso52`/`optA`/`optB`)** | **Archived to [`exp/gsq-rco-quant`](https://github.com/lxe/q4x/tree/exp/gsq-rco-quant)** | Regressed live sampled coding despite lower teacher-forced KL |

---

## 4. Lessons Learned

1. **Teacher-forced KL is necessary, never sufficient.** A checkpoint can achieve a lower aggregate KL (`0.1236` vs `0.1298`) and `12/12` on short greedy prompts while visibly degrading sampled (`T=0.7`) multi-turn coding and spatial geometry.
2. **Never bundle a new quantizer implementation with a new bit-allocation hypothesis.** Switching from `exllamav3` to `exl3-fast-quant` at the same time as switching from back-half (`L16–L39`) to front-half (`L00–L14`) confounded the failure; future quant experiments must vary one axis at a time.
3. **Always run live end-to-end sampled agent benchmarks before promoting a checkpoint or default flag.** Watching a real coding agent build and edit a non-trivial program caught both the RCO geometry/code degradation and the `--control-vector` tool-loop instability immediately.
