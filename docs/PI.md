# Running Q4x with Swift, Calibrated Top-16 Routing, and Pi

When running Qwen4-35B-A3B as an autonomous coding and terminal agent (such as [Pi](https://github.com/badlogic/pi-mono)), raw tokens per second is only half the story. What actually determines whether a local model feels fast and reliable is **how often it finishes hard tasks correctly without getting trapped in long reasoning loops**.

We ran a matched **88-trial agent evaluation** on dual RTX 3090s (capped at 230 W each) comparing Vanilla Qwen4 against [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B), standard 8-expert routing against **calibrated 16-expert routing** (`--moe-top-k 16`), and `high` against `xhigh` reasoning effort.

The clear winner—and now the default configuration in `q4x serve` and our Pi profile—is **Swift with calibrated top-16 routing at `xhigh` reasoning effort** (`T=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0`).

---

## What Changed (and Why It Works)

Three pieces came together to make this setup work reliably:

1. **Calibrated Top-16 Expert Routing (`--moe-top-k 16`, now default in `q4x serve`):**
   Qwen4 normally activates 8 of 256 routed experts per token and normalizes their softmax weights to sum to `1.0`. Simply doubling to 16 experts and renormalizing all 16 dilutes the original top-8 experts. Following the *Watch Your Norms* / [SGLang `token_alpha`](https://github.com/sgl-project/sglang/issues/57122) formula, `q4x` keeps the **top-8 normalization denominator** and adds experts #9–#16 on top without shrinking the top-8 weights:
   $$w_i = \frac{e^{z_i}}{\sum_{j \in \text{top-8}} e^{z_j}}, \quad i \in \text{top-16}$$
   The shared expert and MTP speculative drafter stay untouched, and no retraining or extra weights are needed. Reading twice as many experts reduces raw decode speed by ~15% (`~255 → ~220 tok/s` in multi-turn Pi), **but cuts `xhigh` reasoning tokens by 30–39%**—so tasks finish **18–34% faster in wall-clock time**.

2. **Swift at Its Intended `xhigh` Reasoning Effort (with Swift-Calibrated Experts):**
   `Swift-Qwen4-35B-A3B` only modifies Qwen4's 130 dense attention matrices; all 10,240 BF16 routed expert matrices are bit-identical to Vanilla Qwen4. However, Swift's attention changes the activations entering those experts, so quantizing experts with Swift's own calibration statistics (`swift-qwen4-best-v2.q4x`) improves agreement with full-precision BF16 Swift (**91.18% vs. 90.77%** top-1 across 7,418 positions). Running Swift at `low` reasoning starved it on hard coding edge cases; running it at `xhigh`—the setting the Swift authors benchmarked—eliminated overthinking loops while recovering full coding accuracy.

3. **Fixing Seeded Speculative RNG + Removing Overfit Prompts:**
   During auditing, we caught a bug in `q4x-server`'s `spec_step` adapter where requests passing an explicit `"seed"` reset the GPU RNG state to the same constant on every speculative step instead of advancing `SplitMix64`. Fixing that restored clean stochastic sampling in seeded benchmarks. We also replaced narrow task-specific prompt rules and the `T=0.75` override in Pi with a concise, 4-rule general extension ([`examples/pi/q4x-swift.ts`](../examples/pi/q4x-swift.ts)) that applies identically to all `q4x` models using Qwen4's native `T=1.0` sampling.

---

## Matched 7-Task Pi Gauntlet Results

Every trial ran a fresh sandboxed Pi RPC session with real bash, file, and browser tools, identical general guidelines, and matched sampling (`T=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0`, `max_tokens=24576`) on 2× RTX 3090 (230 W cap, 512K `INT8` KV, 1207 MTP, `--burst-edit`).

The seven tasks covered:
1. **`dispatch`** — Live browser automation via `agent-browser` (strict UI-only, recover from a sold-out courier, verify receipt, save tracking).
2. **`release`** — Local OS release rollout and rollback (semver sort, SHA-256 manifest verification, health checks, relative symlinks, preserve protected files).
3. **`ledger`** — Financial CSV reconciliation (overlapping exports, cutoff timestamps, voids, refunds, pending rows, exact integer cents).
4. **`planner`** — Weighted interval scheduling with exact tie-breaking, checked against 260 exhaustive random cases and a 2,000-job chain.
5. **`repair`** — Streaming escaped-delimiter parser bugfix tested on 500 randomized chunk splits plus a lazy no-read-ahead check.
6. **`frame`** — ANSI truecolor terminal progress meter verified in a real 9-column PTY (`pyte`) plus 135 integer half-up rounding cases.
7. **`ops`** — Filesystem pruning policy with ASCII-digit matching, symlink chains, dangling `.pin` files, and a symlinked `status` trap.

### Full Leaderboard (Seed 42 on all 8 cells; Seed 73 variant-2 tie-breaker on the top 4 finalists)

| Setup | Effort | 7-Task Score | 6 Coding/OS/FS Tasks | Overthinking Loops / Timeouts | Avg Wall Time | Avg Tokens | Live Decode | Buckyball (44×20 PTY) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`Swift + 16 cal`** | **`xhigh`** | **12/14 (85.7%)** | **11/12 (91.7%)** | **0** | **30.6s** | **5,690** | 220 tok/s | **Pass** (`94.8s`, 20/20 lines, 1 edit) |
| `Swift + 8` | `xhigh` | 12/14 (85.7%) | 11/12 (91.7%) | 0 | 46.4s | 9,261 | 251 tok/s | **Fail** (`113.7s`, blank PTY screen) |
| `Vanilla + 16 cal` | `xhigh` | 11/14 (78.6%) | 10/12 (83.3%) | 1 (24.5K loop) | 41.7s | 8,052 | 222 tok/s | — |
| `Vanilla + 8` | `high` | 11/14 (78.6%) | 11/12 (91.7%) | 1 (180s timeout) | 37.3s | 6,894 | 254 tok/s | — |
| `Vanilla + 8` | `xhigh` | 5/7 (71.4%) | 5/6 (83.3%) | 1 (24.5K loop) | 44.8s | 10,618 | 261 tok/s | — |
| `Swift + 8` | `high` | 5/7 (71.4%) | 5/6 (83.3%) | 0 | 20.3s | 3,940 | 256 tok/s | — |
| `Vanilla + 16 cal` | `high` | 5/7 (71.4%) | 4/6 (66.7%) | 0 | 21.8s | 4,007 | 221 tok/s | — |
| `Swift + 16 cal` | `high` | 4/7 (57.1%) | 4/6 (66.7%) | 0 | 20.0s | 3,353 | 218 tok/s | — |

*(Raw per-trial measurements: [`eval/pi-gauntlet-xhigh.csv`](../eval/pi-gauntlet-xhigh.csv). On Seed 73 `dispatch`, both Swift runs initially returned HTTP 400 when taking a screenshot because the test launcher omitted `--vision-tower`; rerunning with `--vision-tower` enabled gave `Swift + 16 cal xhigh` a clean `24.4s` UI-only pass and `Swift + 8 xhigh` a `26.7s` UI-only violation.)*

**Key takeaways from the table:**
- **Swift and calibrated top-16 reinforce each other at `xhigh`.** Swift alone (`Swift + 8 xhigh`) prevented infinite loops but still spiked to 16K–23K tokens on hard tasks (`46.4s` avg) and failed the Buckyball PTY render. Calibrated top-16 alone (`Vanilla + 16 cal xhigh`) cut average tokens, but Vanilla still got stuck in a 24,576-token thinking loop on `planner`. Together, **`Swift + 16 cal xhigh`** hit **0 loops, 0 timeouts, 11/12 on coding/OS/filesystem tasks (`2/2` on `frame`, `planner`, `repair`, `ledger`, `release`), 30.6s average wall time** (faster than even `Vanilla + 8 high` at `37.3s`!), and a clean first-try Buckyball animation.
- **Do not pair Swift with `low` or `high` if you want peak accuracy.** Swift already compresses reasoning traces aggressively; running it at `high` dropped accuracy to 4/7–5/7, whereas `xhigh` gave it enough room to solve subtle edge cases (like integer half-up rounding on `29/200` and `57/200`) while staying fast.

---

## How to Run the Recommended Default

### 1. Start the `q4x` Server (Calibrated Top-16 is Default in `q4x serve`)

**Option A — Multi-model server (Swift default + Vanilla + all overlays, zero reload):**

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

Select `Qwen4-35B-A3B:swift` for exact Swift attention + Swift-calibrated experts + calibrated top-16 routing.

**Option B — Dedicated standalone Swift server (single checkpoint, no overlay needed):**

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

> `q4x serve` enables calibrated top-16 routing (`--moe-top-k 16`) by default. Pass `--moe-top-k 8` at any time if you want stock 8-expert routing and maximum raw decode tok/s. Verify `moe_top_k` on `GET /health`.

### 2. Configure Pi

| Setting | Value | Why |
|---|---|---|
| Provider / Model | `q4x` / `Qwen4-35B-A3B:swift` | Swift attention + Swift-calibrated experts |
| Reasoning effort | **`xhigh`** | Matches Swift's training; 12/14 gauntlet, 0 loops |
| Sampling | `T=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0` | Qwen4/Swift native defaults (no override needed) |
| Context window | `524,288` | Matches `--ctx 524288` on server |
| Max output tokens | `24,576` | Gives `xhigh` plenty of room without truncating |
| Compaction trigger | `131,072` (`reserveTokens: 393216`, keep `32,768`) | Keeps long agent sessions sharp |

To test the profile in an isolated temporary directory from the repo root:

```bash
profile=$(mktemp -d)
mkdir -p "$profile/extensions"
cp examples/pi/models.json examples/pi/settings.json "$profile/"
cp examples/pi/q4x-swift.ts "$profile/extensions/"
PI_CODING_AGENT_DIR="$profile" pi
```

To install permanently, merge `providers.q4x` from [`examples/pi/models.json`](../examples/pi/models.json) into `~/.pi/agent/models.json`, merge [`examples/pi/settings.json`](../examples/pi/settings.json) into `~/.pi/agent/settings.json`, and copy [`examples/pi/q4x-swift.ts`](../examples/pi/q4x-swift.ts) into `~/.pi/agent/extensions/`.
