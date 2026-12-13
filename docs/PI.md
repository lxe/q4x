# Running Q4x with Swift, Calibrated Top-16 Routing, and Pi

For autonomous coding and terminal agents such as [Pi](https://github.com/badlogic/pi-mono), the default `q4x` configuration pairs **[`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B)** with **calibrated top-16 MoE routing (`--moe-top-k 16`)** at **`xhigh`** reasoning effort (`temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0`).

---

## How Calibrated Top-16 + Swift Works

- **Calibrated Top-16 MoE routing (`--moe-top-k 16`, default in `q4x serve`):** Qwen4 normally activates 8 of 256 routed experts per token and normalizes their softmax weights to sum to `1.0`. Simply expanding to 16 experts and renormalizing all 16 dilutes the original top-8 experts. Following the *Watch Your Norms* / [SGLang `token_alpha`](https://github.com/sgl-project/sglang/issues/57122) formula, `q4x` keeps the **top-8 normalization denominator** and adds experts #9–#16 without shrinking the top-8 weights:
  $$w_i = \frac{e^{z_i}}{\sum_{j \in \text{top-8}} e^{z_j}}, \quad i \in \text{top-16}$$
  The shared expert and 1207 MTP speculative drafter stay at their native configuration, with no retraining or extra weights. Raw decode speed drops ~15% (`~255 → ~220 tok/s`), while `xhigh` thinking tokens drop **30–39%**, making real multi-step tasks finish **18–34% faster in wall time**.
- **Swift with Swift-calibrated experts:** `Swift-Qwen4-35B-A3B` modifies only Qwen4's 130 dense attention matrices; all 10,240 BF16 routed experts are identical to Vanilla Qwen4. Because Swift's attention shifts activations entering those experts, calibrating EXL3 compression on Swift (`swift-qwen4-best-v2.q4x`) improves agreement with full-precision BF16 Swift (**91.18% vs. 90.77%** top-1 across 7,418 positions). Running Swift at its intended **`xhigh`** reasoning effort avoids overthinking loops while preserving full coding accuracy.

---

## Agent Benchmark Results

Evaluated across **88 matched Pi agent trials** on 2× RTX 3090 (230 W cap, 512K `INT8` KV, 1207 MTP, `--burst-edit`, `T=1.0`, `top_p=0.95`, `top_k=20`, `max_tokens=24576`, identical general guidelines) covering seven independent real-tool tasks—UI-only browser automation (`dispatch`), OS rollout/rollback (`release`), financial CSV reconciliation (`ledger`), DP interval scheduling (`planner`), streaming parser repair (`repair`), ANSI truecolor terminal progress meter in a 9-column PTY with 135 rounding cases (`frame`), and filesystem pruning (`ops`)—plus a 2-turn 44×20 PTY Buckyball visual check:

| Setup | Effort | 7-Task Score | 6 Coding/OS/FS Tasks | Loops / Timeouts | Avg Wall Time | Avg Tokens | Live Decode | Buckyball (44×20 PTY) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Swift + 16 cal`** *(default)* | **`xhigh`** | **12/14 (85.7%)** | **11/12 (91.7%)** | **0** | **30.6s** | **5,690** | 220 tok/s | **Pass** (`94.8s`, 20/20 lines, 1 edit) |
| `Swift + 8` | `xhigh` | 12/14 (85.7%) | 11/12 (91.7%) | 0 | 46.4s | 9,261 | 251 tok/s | Fail (`113.7s`, blank PTY) |
| `Vanilla + 16 cal` | `xhigh` | 11/14 (78.6%) | 10/12 (83.3%) | 1 (24.5K loop) | 41.7s | 8,052 | 222 tok/s | — |
| `Vanilla + 8` | `high` | 11/14 (78.6%) | 11/12 (91.7%) | 1 (180s timeout) | 37.3s | 6,894 | 254 tok/s | — |
| `Vanilla + 8` | `xhigh` | 5/7 (71.4%) | 5/6 (83.3%) | 1 (24.5K loop) | 44.8s | 10,618 | 261 tok/s | — |
| `Swift + 8` | `high` | 5/7 (71.4%) | 5/6 (83.3%) | 0 | 20.3s | 3,940 | 256 tok/s | — |
| `Vanilla + 16 cal` | `high` | 5/7 (71.4%) | 4/6 (66.7%) | 0 | 21.8s | 4,007 | 221 tok/s | — |
| `Swift + 16 cal` | `high` | 4/7 (57.1%) | 4/6 (66.7%) | 0 | 20.0s | 3,353 | 218 tok/s | — |

Raw per-trial data: [`eval/pi-gauntlet-xhigh.csv`](../eval/pi-gauntlet-xhigh.csv).

---

## How to Run the Recommended Default

### 1. Start `q4x serve` (Calibrated Top-16 is Enabled by Default)

**Option A — Multi-model server (Swift default + Vanilla + all overlays, 0 ms hot-swap):**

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
  --lm-head-overlay styletune=./overlays/styletune-lm-head.q4x \
  --writer-overlay uncensored=./overlays/Qwen4-35B-A3B-Uncensored-LoRA.gguf:1.8 \
  --writer-overlay openuncensored=./overlays/openuncensored-edit.safetensors:1.0 \
  --writer-overlay orcarouter=./overlays/orcarouter-edit.safetensors:1.0 \
  --topology expert-split --gpu0-expert-frac 0.42 \
  --spec mtp --burst-edit --kv-mode int8 --ctx 524288 \
  --host 0.0.0.0 --port 8090
```

`Qwen4-35B-A3B:swift` uses exact Swift attention + Swift-calibrated experts + calibrated top-16 routing, while every other overlay combination remains hot-swappable with 0 ms reload.

**Option B — Dedicated standalone Swift server (single checkpoint, no overlay flags):**

```bash
./target/release/q4x serve \
  --model ./swift-q4x/swift-qwen4-best-v2.q4x \
  --ple ./qwen4-q4x/qwen4-ple-q8.q4x \
  --mtp ./qwen4-q4x/qwen4-mtp-1207-int4-q8d.q4x \
  --vision-tower ./qwen4-q4x/qwen4-vision.q4x \
  --draft-vocab ./qwen4-q4x/draft_vocab_ids.json \
  --rank ./swift-q4x/swift-expert-rank.json \
  --topology expert-split --gpu0-expert-frac 0.42 \
  --spec mtp --burst-edit --kv-mode int8 --ctx 524288 \
  --host 0.0.0.0 --port 8090
```

> Pass `--moe-top-k 8` anytime to switch back to stock 8-expert routing (both `q4x eval` and `q4x bench` default to `8`). Verify `moe_top_k` on `GET /health`.

### 2. Configure Pi

| Setting | Value |
|---|---|
| Default model | `q4x / Qwen4-35B-A3B:swift` (all 16 overlay routes selectable via `/model`) |
| Reasoning effort | `xhigh` |
| Sampling | Native server defaults (`T=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0`) |
| Context window / Max output | `524,288` / `24,576` |
| Compaction trigger | `131,072` (`reserveTokens: 393216`, `keepRecentTokens: 32768`) |

Try the portable profile in an isolated temp directory from the repo root:

```bash
profile=$(mktemp -d)
mkdir -p "$profile/extensions"
cp examples/pi/models.json examples/pi/settings.json "$profile/"
cp examples/pi/q4x-swift.ts "$profile/extensions/"
PI_CODING_AGENT_DIR="$profile" pi
```

To install permanently, merge `providers.q4x` from [`examples/pi/models.json`](../examples/pi/models.json) into `~/.pi/agent/models.json`, merge [`examples/pi/settings.json`](../examples/pi/settings.json) into `~/.pi/agent/settings.json`, and copy [`examples/pi/q4x-swift.ts`](../examples/pi/q4x-swift.ts) into `~/.pi/agent/extensions/`.
