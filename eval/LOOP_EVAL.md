# Looped-Qwen4 (`--loop`) Evaluation in `q4x`

Paired evaluation of [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) (Open-Channel `v4` `delta_rms_match`, `23.4 MB` zero-LoRA BF16 sidecar looping `L12..27` for `T=2` or `T=3` passes) vs stock `T=1` on the exact same quantized `qwen4-35b-a3b-amalgam.q4x` (`5.2 bpw` EXL3 Trellis + `Q8_0`, `nvfp4` KV cache) weights on **2× RTX 3090 (PCIe 4.0 x16 + PCIe 3.0 x4)**.

Reproducible harness: [`eval/loop_micro_eval.py`](./loop_micro_eval.py)  
Raw JSON logs: [`results_t1_xhigh_65k.json`](./results_t1_xhigh_65k.json) · [`results_t3_xhigh_65k.json`](./results_t3_xhigh_65k.json)

---

## 1. Paired `xhigh` + 65,536-Token Micro-Eval (`T=1` vs `T=3`)

To test whether recurrent-depth gains hold up against a strong unconstrained baseline (`reasoning_effort = "xhigh"`, `max_tokens = 65,536`, Qwen4 recommended thinking sampling with `seed = 42`), we wrote 5 novel, strictly machine-gradable problems (3 algorithmic Python coding tasks graded against brute-force-verified unit suites + 2 exact-integer competition math problems):

- **`P1_digit_dp`:** Multi-state digit DP up to `10^15` (balanced even/odd digit sums + at least one peak + no equal adjacent digits, mod `1e9+7`; 12 test cases).
- **`P2_coupon_dijkstra`:** Directed shortest path with `k <= 5` halving coupons (`w // 2`), no consecutive coupons, and even edge-count parity (11 test cases including cycles & self-loops).
- **`P3_comb_derangement`:** Exact count of permutations of `{1..10}` that are derangements with no rising adjacent pair `p[i+1] = p[i] + 1` (exact answer `492812`).
- **`P4_nt_recurrence`:** Exact remainder of `sum_{k=0}^{2026} (a_k)^2 mod 10007` for `a_0=2, a_1=3, a_n = 5a_{n-1} - 6a_{n-2} + 4n + 1` (exact answer `401`).
- **`P5_interval_budget`:** Weighted interval scheduling (`n <= 400`) with cooldown `s2 >= e1 + cooldown` and knapsack `budget <= 200` (8 test cases).

| Problem | Stock `T=1` (`xhigh`, 65K cap) | Looped `T=3` (`xhigh`, 65K cap) | Token Delta |
| --- | --- | --- | ---: |
| `P1_digit_dp` | **FAIL** (`33,316` tok @ `241.8 t/s`, `138.0s`, runtime bug) | **PASS 12/12** (`47,549` tok @ `131.5 t/s`, `362.0s`) | `+42.7%` (solved) |
| `P2_coupon_dijkstra` | **PASS 11/11** (`2,707` tok @ `317.3 t/s`, `8.8s`) | **FAIL** (`6,818` tok @ `158.9 t/s`, `43.6s`, `got=-1 want=15`) | `+151.9%` (regressed) |
| `P3_comb_derangement` | **FAIL** (`65,536` cap @ `308.0 t/s`, `212.8s`) | **FAIL** (`65,536` cap @ `127.6 t/s`, `513.9s`) | `0%` (both capped) |
| `P4_nt_recurrence` | **PASS (`401`)** (`36,232` tok @ `221.6 t/s`, `163.9s`) | **PASS (`401`)** (`29,112` tok @ `135.8 t/s`, `214.6s`) | **`-19.7%`** |
| `P5_interval_budget` | **PASS 8/8** (`3,446` tok @ `304.1 t/s`, `11.6s`) | **PASS 8/8** (`2,032` tok @ `194.8 t/s`, `11.2s`) | **`-41.0%`** |
| **Total (`n=5`, 1 run)** | **`3/5`** (`141,237` tok, **`535.2s`**) | **`3/5`** (`151,047` tok, **`1,145.2s`**) | **`+6.9%` tok, `2.14×` wall** |

### Takeaways from the `xhigh` Micro-Eval
- **Small-`n` accuracy was a tie (`3/5` vs `3/5`, `+1/-1` paired swap):** At `n=5` with single-seed sampling, gains were not uniformly dominant over an unconstrained `xhigh` 65K-token baseline (`T=3` solved the hard digit DP `P1` that `T=1` missed, but regressed on `P2`).
- **Shorter CoT on jointly solved problems, but slower wall-clock:** On both `P4` (`-19.7%` tokens) and `P5` (`-41.0%` tokens), `T=3` reached the right answer in substantially fewer thinking tokens, though running 72 effective layers instead of 40 made wall-clock time `~1.3×–2.1×` slower overall.

---

## 2. Held-Out Teacher Eval (`teacher_eval.bin`, 7,418 positions, `nvfp4`)

Every looped arm improved overall NLL/PPL over stock `T=1` on `q4x eval`:

| Arm | All-6 PPL | All-6 NLL | `code_rust` PPL | `agentic_tools` PPL | `math_proof` PPL | `code_python` PPL | `factual_recall` KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock `T=1`** | `10.658` | `2.3663` | `50.01` | `97.46` | `7.726` | `30.61` | `0.0253` |
| **Looped `T=2`** | **`10.337`** | **`2.3358`** | `45.92` | **`87.22`** | `7.879` | `29.02` | **`0.0220`** |
| **Looped `T=3`** | `10.496` | `2.3510` | `48.77` | `94.26` | **`7.651`** | **`29.01`** | `0.0239` |
| **`T=3 + LoopCD (0.15)`** | **`10.339`** | **`2.3360`** | **`42.85`** | `89.68` | `8.038` | `29.52` | `0.0250` |

---

## 3. DFlash2 + Dual-GPU CUDA Graph Throughput (`512K` NVFP4 ctx)

DFlash2 speculative acceptance stayed flat across `T=1`, `T=2`, and `T=3` (`3.7–3.85` accepted tokens/step on code):

| Arm | Effective Layers | Rust (`tok/s` / `acc`) | Python (`tok/s` / `acc`) | Prose (`tok/s` / `acc`) | `ms/step` | VRAM (`G0 / G1` @ 512K) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Stock `T=1`** | 40 | `301.5` (`3.83`) | `301.0` (`3.72`) | `249.9` (`3.10`) | `12.4–12.7 ms` | `17.3 / 9.8 GiB` |
| **Looped `T=2`** | 56 | `220.3` (`3.68`) | `223.3` (`3.74`) | `181.6` (`3.09`) | `16.7–17.0 ms` | `19.2 / 9.8 GiB` |
| **Looped `T=3`** | 72 | `181.4` (`3.85`) | `176.5` (`3.72`) | `140.7` (`2.96`) | `21.0–21.2 ms` | `21.1 / 9.8 GiB` |
| **`T=3 + LoopCD`** | 72 | `166.8` (`3.50`) | `180.8` (`3.79`) | `145.6` (`3.05`) | `21.0 ms` | `21.1 / 9.8 GiB` |

## Usage

```bash
hf download sliderforthewin/Looped-Qwen4-35B-A3B --include "mlx/default_t3/*" --local-dir ./qwen4-loop

./target/release/q4x serve \
  --model ./qwen4-q4x/qwen4-35b-a3b-amalgam.q4x \
  --ctx 524288 --kv-mode nvfp4 --gpu0-expert-frac 0.50 \
  --loop ./qwen4-loop/mlx/default_t3 --loop-depth 3
```
