//! Qwen4 token sampling: greedy, temperature, top-k, top-p, presence/repetition penalties,
//! and lossless speculative acceptance/resampling.
//!
//! Qwen4 recommended defaults:
//! - Thinking (`low`/`high`/`xhigh`): `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `presence_penalty = 0.0`
//! - Non-thinking (`off`):            `temperature = 0.7`, `top_p = 0.80`, `top_k = 20`, `presence_penalty = 0.0` (opt-in via client `presence_penalty` so coding turns aren't penalized on repeated identifiers/syntax)

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

/// SplitMix64 PRNG: tiny, seedable, fast, deterministic across platforms.
#[derive(Debug, Clone, Copy)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [0, 1).
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn state(&self) -> u64 {
        self.0
    }
}

/// Sampling parameters passed to both CPU sampler and GPU speculative/fast-topk sampler.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    /// 0.0 = greedy argmax.
    pub temperature: f32,
    /// Nucleus sampling cutoff in (0, 1]. 1.0 disables top-p.
    pub top_p: f32,
    /// Top-k cutoff. 0 disables top-k.
    pub top_k: usize,
    /// Additive presence penalty subtracted from logits of tokens seen so far (OpenAI semantics).
    pub presence_penalty: f32,
    /// Multiplicative repetition penalty (> 1.0 penalizes seen tokens). 1.0 disables.
    pub repetition_penalty: f32,
    /// Optional RNG seed for deterministic sampling.
    pub seed: Option<u64>,
}

impl SamplingParams {
    /// Qwen4 recommended defaults for thinking mode (`reasoning_effort` in `low | high | xhigh`).
    pub fn qwen4_thinking() -> Self {
        Self {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 20,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }

    /// Qwen4 recommended defaults for non-thinking mode (`reasoning_effort == off`).
    /// Keeps `presence_penalty = 0.0` by default so long coding/tool turns aren't penalized
    /// for reusing variable names/syntax (clients may still pass explicit `presence_penalty`).
    pub fn qwen4_non_thinking() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.80,
            top_k: 20,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: None,
        }
    }

    pub fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            repetition_penalty: 1.0,
            seed: Some(0),
        }
    }
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self::qwen4_thinking()
    }
}

#[derive(Debug, Clone)]
pub struct Sampler {
    pub params: SamplingParams,
    rng: Rng,
    seen: HashSet<u32>,
}

impl Sampler {
    pub fn new(params: SamplingParams) -> Self {
        let seed = params.seed.unwrap_or_else(|| {
            let t = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default();
            t.as_nanos() as u64 ^ ((std::process::id() as u64) << 32)
        });
        Self {
            params,
            rng: Rng::new(seed),
            seen: HashSet::new(),
        }
    }

    /// Record generated (or prompt) tokens for presence / repetition penalty tracking.
    pub fn observe(&mut self, token: u32) {
        if self.params.presence_penalty != 0.0 || (self.params.repetition_penalty - 1.0).abs() > 1e-6
        {
            self.seen.insert(token);
        }
    }

    pub fn observe_slice(&mut self, tokens: &[u32]) {
        if self.params.presence_penalty != 0.0 || (self.params.repetition_penalty - 1.0).abs() > 1e-6
        {
            self.seen.extend(tokens.iter().copied());
        }
    }

    pub fn seen_tokens(&self) -> &HashSet<u32> {
        &self.seen
    }

    /// Draw a uniform float in [0, 1) (for GPU-side sampling or speculative verification).
    pub fn uniform_draw(&mut self) -> f64 {
        self.rng.next_f64()
    }

    /// Draw a fresh advancing 64-bit RNG word (deterministic across runs when `params.seed` is set,
    /// without resetting to a constant on every speculative step).
    pub fn next_seed_u64(&mut self) -> u64 {
        self.rng.next_u64()
    }

    pub fn is_greedy(&self) -> bool {
        self.params.temperature <= 0.0 || !self.params.temperature.is_finite()
    }

    /// Compute the active truncated/reweighted sampling distribution `(token, weight)` and total weight.
    /// Returns `None` for greedy decoding.
    fn dist(&self, logits: &[f32]) -> Option<(Vec<(u32, f64)>, f64)> {
        if self.is_greedy() || logits.is_empty() {
            return None;
        }
        let apply_pen =
            self.params.presence_penalty != 0.0 || (self.params.repetition_penalty - 1.0).abs() > 1e-6;
        let pres = self.params.presence_penalty;
        let rep = self.params.repetition_penalty;

        let adjusted = |i: usize, mut v: f32| -> f32 {
            if apply_pen && self.seen.contains(&(i as u32)) {
                if pres != 0.0 {
                    v -= pres;
                }
                if (rep - 1.0).abs() > 1e-6 {
                    if v > 0.0 {
                        v /= rep;
                    } else {
                        v *= rep;
                    }
                }
            }
            v
        };

        let mut mx = f32::NEG_INFINITY;
        for (i, &l) in logits.iter().enumerate() {
            if !l.is_nan() {
                let v = adjusted(i, l);
                if v > mx {
                    mx = v;
                }
            }
        }
        if !mx.is_finite() {
            return None;
        }

        let th = mx - 30.0 * self.params.temperature;
        let inv_t = 1.0 / self.params.temperature as f64;
        let mut c: Vec<(u32, f64)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &l)| {
                if l.is_nan() {
                    return None;
                }
                let v = adjusted(i, l);
                if v >= th {
                    Some((i as u32, ((v - mx) as f64 * inv_t).exp()))
                } else {
                    None
                }
            })
            .collect();

        if c.is_empty() {
            return None;
        }

        // Apply top-k first (Qwen4 order: top-k=20, then top-p).
        if self.params.top_k > 0 && self.params.top_k < c.len() {
            let k = self.params.top_k;
            c.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            c.truncate(k);
        }

        let sum: f64 = c.iter().map(|x| x.1).sum();
        let top_p = self.params.top_p as f64;
        if !(top_p < 1.0) {
            return Some((c, sum));
        }

        // Nucleus sampling: sort candidates descending (or grow k progressively for large vocab).
        let target = top_p.max(0.0) * sum;
        let mut k = 64.min(c.len());
        loop {
            if k < c.len() {
                c.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            }
            c[..k].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            let mut acc = 0.0;
            for j in 0..k {
                acc += c[j].1;
                if acc >= target {
                    c.truncate(j + 1);
                    return Some((c, acc));
                }
            }
            if k == c.len() {
                return Some((c, acc));
            }
            k = (k * 4).min(c.len());
        }
    }

    /// Sample one token from `logits` and record it in the seen set.
    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let tok = self.sample_without_observe(logits);
        self.observe(tok);
        tok
    }

    pub fn sample_without_observe(&mut self, logits: &[f32]) -> u32 {
        let Some((c, mass)) = self.dist(logits) else {
            return self.argmax_penalized(logits);
        };
        let mut r = self.rng.next_f64() * mass;
        for &(i, w) in &c {
            r -= w;
            if r < 0.0 {
                return i;
            }
        }
        c.last()
            .map(|x| x.0)
            .unwrap_or_else(|| self.argmax_penalized(logits))
    }

    /// Lossless speculative rejection sampling against a deterministic draft token `draft`.
    /// Accepts `draft` with probability `p(draft)` under this sampler's distribution; otherwise
    /// resamples from `p` with `draft` removed and renormalized.
    pub fn accept_or_resample(&mut self, logits: &[f32], draft: u32) -> (bool, u32) {
        let Some((c, mass)) = self.dist(logits) else {
            let a = self.argmax_penalized(logits);
            self.observe(a);
            return (a == draft, a);
        };
        let wd = c.iter().find(|x| x.0 == draft).map(|x| x.1).unwrap_or(0.0);
        if wd > 0.0 && self.rng.next_f64() < wd / mass {
            self.observe(draft);
            return (true, draft);
        }
        let rest = mass - wd;
        if rest <= 0.0 {
            self.observe(draft);
            return (true, draft);
        }
        let mut r = self.rng.next_f64() * rest;
        let mut last = draft;
        for &(i, w) in &c {
            if i == draft {
                continue;
            }
            last = i;
            r -= w;
            if r < 0.0 {
                self.observe(i);
                return (false, i);
            }
        }
        self.observe(last);
        (false, last)
    }

    fn argmax_penalized(&self, logits: &[f32]) -> u32 {
        let apply_pen =
            self.params.presence_penalty != 0.0 || (self.params.repetition_penalty - 1.0).abs() > 1e-6;
        let pres = self.params.presence_penalty;
        let rep = self.params.repetition_penalty;
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, &raw) in logits.iter().enumerate() {
            if raw.is_nan() {
                continue;
            }
            let mut v = raw;
            if apply_pen && self.seen.contains(&(i as u32)) {
                if pres != 0.0 {
                    v -= pres;
                }
                if (rep - 1.0).abs() > 1e-6 {
                    if v > 0.0 {
                        v /= rep;
                    } else {
                        v *= rep;
                    }
                }
            }
            if v > best.1 {
                best = (i, v);
            }
        }
        best.0 as u32
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_nan() && v > best.1 {
            best = (i, v);
        }
    }
    best.0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_logits() -> Vec<f32> {
        let mut l = vec![-10.0f32; 512];
        l[17] = 3.0;
        l[100] = 2.0;
        l[3] = 1.0;
        l[42] = 0.0;
        l
    }

    #[test]
    fn greedy_and_presence_penalty() {
        let l = test_logits();
        let mut s = Sampler::new(SamplingParams::greedy());
        assert_eq!(s.sample(&l), 17);
        assert_eq!(s.sample(&l), 17);

        let mut p = SamplingParams::greedy();
        p.presence_penalty = 1.5;
        let mut sp = Sampler::new(p);
        // First pick is 17 (3.0), then 17 drops to 1.5 so 100 (2.0) wins.
        assert_eq!(sp.sample(&l), 17);
        assert_eq!(sp.sample(&l), 100);
        // Now 17 is 1.5 and 100 is 0.5 -> 17 wins again.
        assert_eq!(sp.sample(&l), 17);
    }

    #[test]
    fn top_k_caps_support() {
        let l = test_logits();
        let mut p = SamplingParams::qwen4_thinking();
        p.top_k = 2;
        p.top_p = 1.0;
        p.seed = Some(123);
        let mut s = Sampler::new(p);
        for _ in 0..500 {
            let tok = s.sample(&l);
            assert!(tok == 17 || tok == 100, "unexpected token {tok}");
        }
    }

    #[test]
    fn speculative_distribution_matches_standard() {
        let l = test_logits();
        let mut p = SamplingParams::qwen4_thinking();
        p.seed = Some(7);
        let mut a = Sampler::new(p.clone());
        p.seed = Some(19);
        let mut b = Sampler::new(p);

        let n = 80_000;
        let mut ha = std::collections::HashMap::new();
        let mut hb = std::collections::HashMap::new();
        for k in 0..n {
            *ha.entry(a.sample(&l)).or_insert(0usize) += 1;
            let draft = [17u32, 100, 3, 5][k % 4];
            *hb.entry(b.accept_or_resample(&l, draft).1).or_insert(0usize) += 1;
        }
        for tok in [17u32, 100, 3, 42] {
            let fa = *ha.get(&tok).unwrap_or(&0) as f64 / n as f64;
            let fb = *hb.get(&tok).unwrap_or(&0) as f64 / n as f64;
            assert!((fa - fb).abs() < 0.01, "tok {tok}: {fa} vs {fb}");
        }
    }

    #[test]
    fn seeded_next_seed_u64_advances_deterministically() {
        let mut p = SamplingParams::qwen4_thinking();
        p.seed = Some(42);
        let mut a = Sampler::new(p.clone());
        let mut b = Sampler::new(p);
        let seq_a: Vec<u64> = (0..8).map(|_| a.next_seed_u64()).collect();
        let seq_b: Vec<u64> = (0..8).map(|_| b.next_seed_u64()).collect();
        assert_eq!(seq_a, seq_b);
        let uniq: HashSet<u64> = seq_a.iter().copied().collect();
        assert_eq!(uniq.len(), seq_a.len(), "seeded step RNG must advance every call");
    }
}
