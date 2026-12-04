//! Speculative decoding & lossless rejection sampling for `q4x-cuda`:
//! 1. **HyperQwen Prompt-Lookup / N-gram Chain Drafting** (zero-cost exact speculation on verbatim/code edits).
//! 2. **RadixArk DFlash2 (`Qwen4-35B-A3B-Dflash2`)** 5-layer block-size-8 drafter hooked into
//!    target layers `[19, 23, 27, 31, 35]` with HyperQwen's 40K vocab-truncated draft head.
//! 3. **Native Qwen4 MTP Layer** fallback drafter.
//! 4. **Exact Lossless Rejection Sampling** (zero extra divergence vs target model!).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecMode {
    None,
    Dflash2,
    Mtp,
    Lookup,
}

impl Default for SpecMode {
    fn default() -> Self {
        Self::None
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SamplerParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub presence_penalty: f32,
    pub seed: u64,
}

impl Default for SamplerParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct SpecStepOut {
    pub tokens: Vec<u32>,
    pub drafted: usize,
    pub accepted_draft: usize,
    pub gpu0_wait_us: f64,
    pub gpu1_wait_us: f64,
}

/// HyperQwen Prompt-Lookup / N-gram Chain Drafter:
/// Searches backward in `history` for the longest recent n-gram match (`min_n..=max_n`) ending at
/// `last_token` and emits up to `max_draft` continuation tokens in < 5 us with ZERO GPU cost!
pub fn prompt_lookup_draft(
    history: &[u32],
    last_token: u32,
    max_draft: usize,
    min_n: usize,
    max_n: usize,
) -> Vec<u32> {
    if max_draft == 0 || history.len() < min_n {
        return Vec::new();
    }
    // Build the query suffix: last `(n - 1)` tokens of `history` followed by `last_token`.
    let max_n = max_n.min(history.len() + 1);
    for n in (min_n..=max_n).rev() {
        let prefix_len = n - 1;
        let suffix_start = history.len() - prefix_len;
        let suffix_prefix = &history[suffix_start..];
        // Search backward through history for the most recent occurrence with >= 1 token after it
        if history.len() <= n {
            continue;
        }
        let max_start = history.len() - n;
        for pos in (0..max_start).rev() {
            if history[pos + prefix_len] == last_token
                && &history[pos..pos + prefix_len] == suffix_prefix
            {
                let avail = (history.len() - (pos + n)).min(max_draft);
                if avail > 0 {
                    return history[pos + n..pos + n + avail].to_vec();
                }
            }
        }
    }
    Vec::new()
}

/// Deterministic fast xorshift64* PRNG returning uniform float in `[0, 1)`.
#[inline]
pub fn next_uniform(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9e3779b97f4a7c15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    let v = x.wrapping_mul(0x2545F4914F6CDD1D);
    ((v >> 40) as f32) * (1.0 / ((1u32 << 24) as f32))
}

/// Exact CPU softmax + top-k + top-p sampling over a logits row (used for exact lossless
/// rejection sampling on `M = 1..8` verified draft positions).
pub fn target_probs_and_sample(
    logits: &[f32],
    params: &SamplerParams,
    rng_state: &mut u64,
) -> (u32, Vec<(u32, f32)>) {
    if params.temperature <= 1e-6 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return (best_i as u32, vec![(best_i as u32, 1.0)]);
    }

    let k = if params.top_k == 0 {
        64
    } else {
        params.top_k.min(256)
    };

    // Maintain partial top-K (k <= 256, usually 20) in one linear pass over 248,320 logits
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    let mut min_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if top.len() < k {
            top.push((i as u32, v));
            if top.len() == k {
                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                min_val = top[k - 1].1;
            }
        } else if v > min_val {
            // Insert in sorted descending order
            let pos = top
                .binary_search_by(|a| b_cmp(a.1, v))
                .unwrap_or_else(|e| e);
            if pos < k {
                top.insert(pos, (i as u32, v));
                top.pop();
                min_val = top[k - 1].1;
            }
        }
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));

    let inv_t = 1.0 / params.temperature;
    let max_l = top[0].1;
    let mut sum = 0.0f32;
    for entry in &mut top {
        let e = ((entry.1 - max_l) * inv_t).exp();
        entry.1 = e;
        sum += e;
    }
    let inv_sum = 1.0 / sum.max(1e-30);
    let mut cum = 0.0f32;
    let mut cut = top.len();
    for (idx, entry) in top.iter_mut().enumerate() {
        entry.1 *= inv_sum;
        cum += entry.1;
        if cum >= params.top_p {
            cut = idx + 1;
            break;
        }
    }
    top.truncate(cut);
    let renorm = 1.0 / cum.max(1e-30);
    for entry in &mut top {
        entry.1 *= renorm;
    }

    let u = next_uniform(rng_state);
    let mut acc = 0.0f32;
    let mut picked = top[0].0;
    for &(id, p) in &top {
        acc += p;
        if u <= acc {
            picked = id;
            break;
        }
    }
    (picked, top)
}

#[inline]
fn b_cmp(a: f32, b: f32) -> std::cmp::Ordering {
    b.total_cmp(&a)
}

/// Exact lossless rejection sampling across `draft_tokens[0..K]` given target logits for
/// positions `0..=K` (`verify_logits.len() == K + 1`).
///
/// Returns `(accepted_tokens, n_accepted_draft)` where `accepted_tokens.len() == n_accepted_draft + 1`
/// (always emits at least 1 token: either the first rejected position resampled from target, or
/// all `K` draft tokens plus the bonus token sampled from `verify_logits[K]`).
///
/// For deterministic / greedy drafts (prompt-lookup, greedy DFlash2/MTP), `draft_probs` is `None`
/// (equivalent to `q(d_i) = 1.0`):
///   - When `temperature == 0`: accepts `d_i` iff `argmax(p_i) == d_i` (100% bit-identical to greedy!).
///   - When `temperature > 0`: accepts `d_i` with probability `p_target(d_i)` and on rejection
///     samples from normalized `max(0, p_target - delta_{d_i})`, which is mathematically lossless!
pub fn lossless_verify(
    draft_tokens: &[u32],
    draft_probs: Option<&[f32]>,
    verify_logits: &[&[f32]],
    params: &SamplerParams,
    rng_state: &mut u64,
) -> (Vec<u32>, usize) {
    let k = draft_tokens.len();
    debug_assert_eq!(verify_logits.len(), k + 1);
    let mut emitted = Vec::with_capacity(k + 1);

    for i in 0..k {
        let d_tok = draft_tokens[i];
        let (target_sample, dist) = target_probs_and_sample(verify_logits[i], params, rng_state);

        if params.temperature <= 1e-6 {
            // Greedy exact match
            if target_sample == d_tok {
                emitted.push(d_tok);
            } else {
                emitted.push(target_sample);
                return (emitted, i);
            }
        } else {
            let p_d = dist
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            let q_d = draft_probs.and_then(|dp| dp.get(i).copied()).unwrap_or(1.0);
            let accept_prob = (p_d / q_d.max(1e-12)).min(1.0);
            if next_uniform(rng_state) < accept_prob {
                emitted.push(d_tok);
            } else {
                // Exact residual distribution: p'(x) proportional to max(0, p(x) - q(x))
                // For delta draft q(d_tok)=1, p'(d_tok)=0 and p'(x)=p(x) for x != d_tok!
                let mut res_sum = 0.0f32;
                let mut res: Vec<(u32, f32)> = Vec::with_capacity(dist.len());
                for &(id, p) in &dist {
                    let qx = if id == d_tok { q_d } else { 0.0 };
                    let diff = (p - qx).max(0.0);
                    if diff > 0.0 {
                        res.push((id, diff));
                        res_sum += diff;
                    }
                }
                let fallback = if res_sum > 1e-12 {
                    let u = next_uniform(rng_state) * res_sum;
                    let mut acc = 0.0f32;
                    let mut pick = res[0].0;
                    for &(id, w) in &res {
                        acc += w;
                        if u <= acc {
                            pick = id;
                            break;
                        }
                    }
                    pick
                } else {
                    target_sample
                };
                emitted.push(fallback);
                return (emitted, i);
            }
        }
    }

    // All K draft tokens accepted! Sample the (K+1)-th bonus token from verify_logits[K].
    let (bonus, _) = target_probs_and_sample(verify_logits[k], params, rng_state);
    emitted.push(bonus);
    (emitted, k)
}

/// Fast GPU-backed exact lossless rejection sampling over pre-computed top-K normalized
/// target distributions (`top_ids[m * k]`, `top_probs[m * k]`, `m == draft_tokens.len() + 1`).
/// Mathematically identical to `lossless_verify` for delta drafts (`q(d_i) = 1.0`), avoiding
/// the 8 MB PCIe logits D2H copy and 2M-float CPU scan on every non-greedy verify step!
pub fn lossless_verify_topk(
    draft_tokens: &[u32],
    top_ids: &[i32],
    top_probs: &[f32],
    k: usize,
    rng_state: &mut u64,
) -> (Vec<u32>, usize) {
    let n_draft = draft_tokens.len();
    debug_assert!(top_ids.len() >= (n_draft + 1) * k);
    debug_assert!(top_probs.len() >= (n_draft + 1) * k);
    let mut emitted = Vec::with_capacity(n_draft + 1);

    let sample_row = |ids: &[i32], probs: &[f32], rng: &mut u64| -> u32 {
        let u = next_uniform(rng);
        let mut acc = 0.0f32;
        let mut pick = ids[0].max(0) as u32;
        for j in 0..ids.len() {
            let p = probs[j];
            if p <= 0.0 {
                break;
            }
            acc += p;
            if u <= acc {
                pick = ids[j].max(0) as u32;
                break;
            }
        }
        pick
    };

    for i in 0..n_draft {
        let d_tok = draft_tokens[i];
        let ids = &top_ids[i * k..(i + 1) * k];
        let probs = &top_probs[i * k..(i + 1) * k];

        let mut p_d = 0.0f32;
        for j in 0..k {
            if probs[j] <= 0.0 {
                break;
            }
            if ids[j] as u32 == d_tok {
                p_d = probs[j];
                break;
            }
        }
        if next_uniform(rng_state) < p_d.min(1.0) {
            emitted.push(d_tok);
        } else {
            // Exact residual distribution for delta draft q(d_tok)=1: p'(x) = p(x) for x != d_tok
            let mut res_sum = 0.0f32;
            for j in 0..k {
                let p = probs[j];
                if p <= 0.0 {
                    break;
                }
                if ids[j] as u32 != d_tok {
                    res_sum += p;
                }
            }
            let fallback = if res_sum > 1e-12 {
                let u = next_uniform(rng_state) * res_sum;
                let mut acc = 0.0f32;
                let mut pick = ids[0].max(0) as u32;
                for j in 0..k {
                    let p = probs[j];
                    if p <= 0.0 {
                        break;
                    }
                    if ids[j] as u32 != d_tok {
                        acc += p;
                        pick = ids[j].max(0) as u32;
                        if u <= acc {
                            break;
                        }
                    }
                }
                pick
            } else {
                sample_row(ids, probs, rng_state)
            };
            emitted.push(fallback);
            return (emitted, i);
        }
    }

    let bonus = sample_row(
        &top_ids[n_draft * k..(n_draft + 1) * k],
        &top_probs[n_draft * k..(n_draft + 1) * k],
        rng_state,
    );
    emitted.push(bonus);
    (emitted, n_draft)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_lookup_finds_longest_recent_match() {
        let hist = vec![10, 20, 30, 40, 50, 60, 70, 99, 10, 20, 30, 88, 99, 10, 20];
        // Last 2 in history = [10, 20], last_token = 30 -> most recent match at idx 8 -> continues [88, 99, 10]
        let d = prompt_lookup_draft(&hist, 30, 3, 2, 6);
        assert_eq!(d, vec![88, 99, 10]);
    }

    #[test]
    fn lossless_verify_greedy_accept_and_reject() {
        let mut l0 = vec![0.0f32; 16];
        let mut l1 = vec![0.0f32; 16];
        let mut l2 = vec![0.0f32; 16];
        l0[5] = 10.0;
        l1[7] = 10.0;
        l2[9] = 10.0;
        let views: Vec<&[f32]> = vec![&l0, &l1, &l2];
        let params = SamplerParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut rng = 123u64;

        // Exact match on both drafts -> emits [5, 7, 9], accepted_draft = 2
        let (em, acc) = lossless_verify(&[5, 7], None, &views, &params, &mut rng);
        assert_eq!(em, vec![5, 7, 9]);
        assert_eq!(acc, 2);

        // Reject at position 1 -> emits [5, 7], accepted_draft = 1
        let (em2, acc2) = lossless_verify(&[5, 3], None, &views, &params, &mut rng);
        assert_eq!(em2, vec![5, 7]);
        assert_eq!(acc2, 1);
    }

    #[test]
    fn lossless_verify_stochastic_preserves_target_distribution() {
        // 2-token distribution p(0)=0.25, p(1)=0.75; draft always proposes token 0!
        // Lossless rejection sampling MUST produce token 0 with prob 0.25 and token 1 with prob 0.75.
        let mut l0 = vec![-100.0f32; 4];
        l0[0] = 0.0;
        l0[1] = (3.0f32).ln();
        let l1 = l0.clone();
        let views: Vec<&[f32]> = vec![&l0, &l1];
        let params = SamplerParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 4,
            ..Default::default()
        };
        let mut rng = 0x1234_5678_9abc_def0;
        let n = 20_000;
        let mut c0 = 0usize;
        for _ in 0..n {
            let (em, _) = lossless_verify(&[0], None, &views, &params, &mut rng);
            if em[0] == 0 {
                c0 += 1;
            }
        }
        let freq0 = c0 as f64 / n as f64;
        assert!(
            (freq0 - 0.25).abs() < 0.015,
            "expected freq0 ~ 0.25, got {freq0:.4}"
        );
    }
}
