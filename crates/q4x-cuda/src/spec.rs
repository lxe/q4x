//! Speculative decoding & lossless rejection sampling for `q4x-cuda`:
//! 1. **HyperQwen Prompt-Lookup / N-gram Chain Drafting** (zero-cost exact speculation on verbatim/code edits).
//! 2. **RadixArk DFlash2 (`Qwen4-35B-A3B-Dflash2`)** 5-layer block-size-8 drafter hooked into
//!    target layers `[19, 23, 27, 31, 35]` with HyperQwen's 40K vocab-truncated draft head.
//! 3. **Native Qwen4 MTP Layer** fallback drafter.
//! 4. **Exact Lossless Rejection Sampling** (zero extra divergence vs target model!).

use serde::{Deserialize, Serialize};
use std::sync::Arc;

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
    lossless_verify_topk_stochastic(draft_tokens, None, top_ids, top_probs, k, rng_state)
}

/// Exact lossless rejection sampling supporting BOTH temperature-matched stochastic draft
/// distributions (`draft_dists[i] = Some(q_i)`, Leviathan et al. 2023: accept with
/// `min(1, p_target(d)/q_i(d))`, residual `norm(max(0, p_target - q_i))`) AND deterministic
/// delta drafts (`draft_dists[i] = None`, `q_i(d) = 1.0`, e.g. lookup/burst/DFlash2).
pub fn lossless_verify_topk_stochastic(
    draft_tokens: &[u32],
    draft_dists: Option<&[Option<Vec<(u32, f32)>>]>,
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

        let q_dist = draft_dists.and_then(|dd| dd.get(i)).and_then(|o| o.as_deref());
        let q_d = match q_dist {
            Some(qd) => qd
                .iter()
                .find(|&&(id, _)| id == d_tok)
                .map(|&(_, q)| q)
                .unwrap_or(1.0),
            None => 1.0,
        };
        let accept_prob = (p_d / q_d.max(1e-12)).min(1.0);
        if next_uniform(rng_state) < accept_prob {
            emitted.push(d_tok);
        } else {
            // Exact residual distribution: p'(x) proportional to max(0, p_target(x) - q_draft(x)).
            let mut res_sum = 0.0f32;
            for j in 0..k {
                let p = probs[j];
                if p <= 0.0 {
                    break;
                }
                let id = ids[j] as u32;
                let qx = match q_dist {
                    Some(qd) => qd.iter().find(|&&(qid, _)| qid == id).map(|&(_, q)| q).unwrap_or(0.0),
                    None => if id == d_tok { 1.0 } else { 0.0 },
                };
                let diff = (p - qx).max(0.0);
                if diff > 0.0 {
                    res_sum += diff;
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
                    let id = ids[j] as u32;
                    let qx = match q_dist {
                        Some(qd) => qd.iter().find(|&&(qid, _)| qid == id).map(|&(_, q)| q).unwrap_or(0.0),
                        None => if id == d_tok { 1.0 } else { 0.0 },
                    };
                    let diff = (p - qx).max(0.0);
                    if diff > 0.0 {
                        acc += diff;
                        pick = id;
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

// ============================================================================
// SuffixDrafter v5: Raw + JSON/Diff Shadow Suffix Automaton + Numeric Progression
// ============================================================================

const SHADOW_SENTINEL: u32 = u32::MAX;
const SHADOW_MAX_PROMPT_TOKENS: usize = 32_768;
const SAM_QUERY_TAIL: usize = 64;

#[derive(Clone, Copy, Default)]
struct SamState {
    len: u32,
    link: i32,
    head_edge: i32,
    last_valid_pos: u32,
    has_valid: bool,
}

#[derive(Clone, Copy)]
struct SamEdge {
    from: i32,
    tok: u32,
    next: i32,
    next_from_state: i32,
}

impl Default for SamEdge {
    fn default() -> Self {
        Self {
            from: -1,
            tok: 0,
            next: -1,
            next_from_state: -1,
        }
    }
}

#[inline]
fn sam_hash(state: i32, tok: u32) -> usize {
    let mut x = ((state as u64) << 32) | (tok as u64);
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    (x ^ (x >> 33)) as usize
}

/// Compact O(N) Suffix Automaton returning the rightmost valid continuation for the longest
/// matching suffix of a query token sequence in O(SAM_QUERY_TAIL) (~200 ns).
#[derive(Default)]
struct SuffixAutomaton {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    edges: Vec<SamEdge>,
    edge_mask: usize,
}

impl SuffixAutomaton {
    fn clear(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.edges.clear();
        self.edge_mask = 0;
    }

    fn is_empty(&self) -> bool {
        self.tokens.is_empty() || self.states.is_empty()
    }

    #[inline]
    fn find_edge(&self, state: i32, tok: u32) -> i32 {
        if self.edges.is_empty() {
            return -1;
        }
        let mut idx = sam_hash(state, tok) & self.edge_mask;
        loop {
            let e = self.edges[idx];
            if e.from == -1 {
                return -1;
            }
            if e.from == state && e.tok == tok {
                return e.next;
            }
            idx = (idx + 1) & self.edge_mask;
        }
    }

    #[inline]
    fn set_edge(&mut self, state: i32, tok: u32, next: i32) {
        let mut idx = sam_hash(state, tok) & self.edge_mask;
        loop {
            let e = &mut self.edges[idx];
            if e.from == -1 {
                e.from = state;
                e.tok = tok;
                e.next = next;
                e.next_from_state = self.states[state as usize].head_edge;
                self.states[state as usize].head_edge = idx as i32;
                return;
            }
            if e.from == state && e.tok == tok {
                e.next = next;
                return;
            }
            idx = (idx + 1) & self.edge_mask;
        }
    }

    fn build(&mut self, tokens: Vec<u32>) {
        self.clear();
        if tokens.len() < 2 {
            return;
        }
        let n = tokens.len();
        self.tokens = tokens;
        self.states.reserve(n * 2 + 1);
        self.states.push(SamState {
            len: 0,
            link: -1,
            head_edge: -1,
            last_valid_pos: 0,
            has_valid: false,
        });
        let mut ecap = 16usize;
        while ecap < n * 6 + 16 {
            ecap <<= 1;
        }
        self.edges = vec![SamEdge::default(); ecap];
        self.edge_mask = ecap - 1;

        let mut last: i32 = 0;
        for p in 0..n {
            let tok = self.tokens[p];
            let cur = self.states.len() as i32;
            let has_valid = p + 1 < n && self.tokens[p + 1] != SHADOW_SENTINEL;
            self.states.push(SamState {
                len: self.states[last as usize].len + 1,
                link: -1,
                head_edge: -1,
                last_valid_pos: p as u32,
                has_valid,
            });

            let mut v = last;
            while v >= 0 && self.find_edge(v, tok) < 0 {
                self.set_edge(v, tok, cur);
                v = self.states[v as usize].link;
            }
            if v < 0 {
                self.states[cur as usize].link = 0;
            } else {
                let q = self.find_edge(v, tok);
                if self.states[v as usize].len + 1 == self.states[q as usize].len {
                    self.states[cur as usize].link = q;
                } else {
                    let clone = self.states.len() as i32;
                    let q_link = self.states[q as usize].link;
                    let q_head = self.states[q as usize].head_edge;
                    self.states.push(SamState {
                        len: self.states[v as usize].len + 1,
                        link: q_link,
                        head_edge: -1,
                        last_valid_pos: 0,
                        has_valid: false,
                    });
                    // Copy outgoing transitions of `q` into `clone`.
                    let mut ei = q_head;
                    while ei >= 0 {
                        let edge = self.edges[ei as usize];
                        self.set_edge(clone, edge.tok, edge.next);
                        ei = edge.next_from_state;
                    }
                    while v >= 0 && self.find_edge(v, tok) == q {
                        self.set_edge(v, tok, clone);
                        v = self.states[v as usize].link;
                    }
                    self.states[q as usize].link = clone;
                    self.states[cur as usize].link = clone;
                }
            }
            last = cur;
        }

        // O(N) counting sort by descending len to propagate rightmost valid end-pos up suffix links.
        let mut cnt = vec![0usize; n + 1];
        for s in &self.states {
            cnt[s.len as usize] += 1;
        }
        for i in 1..=n {
            cnt[i] += cnt[i - 1];
        }
        let mut order = vec![0i32; self.states.len()];
        for (idx, s) in self.states.iter().enumerate() {
            let l = s.len as usize;
            cnt[l] -= 1;
            order[cnt[l]] = idx as i32;
        }
        for &si in order.iter().rev() {
            let s = self.states[si as usize];
            if s.has_valid && s.link >= 0 {
                let parent = &mut self.states[s.link as usize];
                if !parent.has_valid || s.last_valid_pos > parent.last_valid_pos {
                    parent.last_valid_pos = s.last_valid_pos;
                    parent.has_valid = true;
                }
            }
        }
    }

    /// Match the longest suffix of `[history_tail..., last_token]` occurring in this automaton.
    /// Returns `(match_len, continuation_start_pos)` if `match_len >= min_match`.
    fn query_longest(
        &self,
        history: &[u32],
        last_token: u32,
        min_match: usize,
    ) -> Option<(usize, usize)> {
        if self.is_empty() {
            return None;
        }
        let tail_start = history.len().saturating_sub(SAM_QUERY_TAIL - 1);
        let mut v: i32 = 0;
        let mut cur_len: usize = 0;
        for &tok in history[tail_start..].iter().chain(std::iter::once(&last_token)) {
            if tok == SHADOW_SENTINEL {
                v = 0;
                cur_len = 0;
                continue;
            }
            while v >= 0 && self.find_edge(v, tok) < 0 {
                v = self.states[v as usize].link;
                cur_len = if v >= 0 {
                    self.states[v as usize].len as usize
                } else {
                    0
                };
            }
            if v < 0 {
                v = 0;
                cur_len = 0;
            } else {
                v = self.find_edge(v, tok);
                cur_len += 1;
            }
        }
        while v > 0 && !self.states[v as usize].has_valid {
            v = self.states[v as usize].link;
            if v >= 0 {
                cur_len = cur_len.min(self.states[v as usize].len as usize);
            }
        }
        if v <= 0 || cur_len < min_match || !self.states[v as usize].has_valid {
            return None;
        }
        let cont = self.states[v as usize].last_valid_pos as usize + 1;
        if cont < self.tokens.len() && self.tokens[cont] != SHADOW_SENTINEL {
            Some((cur_len, cont))
        } else {
            None
        }
    }

    fn emit_from(&self, cont_pos: usize, max_draft: usize) -> Vec<u32> {
        let mut out = Vec::with_capacity(max_draft);
        let end = (cont_pos + max_draft).min(self.tokens.len());
        for &tok in &self.tokens[cont_pos..end] {
            if tok == SHADOW_SENTINEL {
                break;
            }
            out.push(tok);
        }
        out
    }
}

/// Escape raw prompt text the way JSON string literals (`"content": "..."` in `write_file` /
/// `edit_file` tool calls) serialize it, without outer quotes.
pub fn json_escape_shadow(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + raw.len() / 8 + 16);
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(&mut out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

/// Prefix every line of `raw` with `prefix` (e.g. `'+'` or `' '` for unified diffs).
pub fn prefix_lines_shadow(raw: &str, prefix: char) -> String {
    if raw.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(raw.len() + raw.len() / 16 + 10);
    out.push('\n');
    out.push(prefix);
    let bytes = raw.as_bytes();
    for (i, ch) in raw.char_indices() {
        out.push(ch);
        if ch == '\n' && i + 1 < bytes.len() {
            out.push(prefix);
        }
    }
    out
}

#[derive(Clone, Copy, Default)]
struct ColFit {
    ok: bool,
    deg: usize,
    at: usize,
    tab: [i64; 4],
}

impl ColFit {
    fn advance(&mut self) -> i64 {
        for k in (0..self.deg).rev() {
            self.tab[k] = self.tab[k].saturating_add(self.tab[k + 1]);
        }
        self.tab[0]
    }
}

fn fit_poly_column(v: &[i64]) -> Option<ColFit> {
    let t = v.len();
    if t < 3 || t > 8 {
        return None;
    }
    let mut lvl = [[0i64; 8]; 4];
    let mut len = [0usize; 4];
    for i in 0..t {
        lvl[0][i] = v[i];
    }
    len[0] = t;
    for k in 1..4 {
        len[k] = len[k - 1].saturating_sub(1);
        for i in 0..len[k] {
            lvl[k][i] = lvl[k - 1][i + 1].saturating_sub(lvl[k - 1][i]);
        }
    }
    for deg in 0..4 {
        let need = if deg == 0 { 3 } else { deg + 2 };
        if t < need || len[deg] < 2 {
            continue;
        }
        let c0 = lvl[deg][0];
        if (1..len[deg]).all(|i| lvl[deg][i] == c0) {
            let mut f = ColFit {
                ok: true,
                deg,
                at: 0,
                tab: [0; 4],
            };
            for k in 0..=deg {
                f.tab[k] = lvl[k][len[k] - 1];
            }
            return Some(f);
        }
    }
    None
}

/// Degree 0..3 backward-difference polynomial numeric progression drafter (ported from Strata
/// SuffixDrafter v5). Predicts repeating numeric tables, numbered lists, IDs, and coordinate arrays
/// when digits `'0'..'9'` map to consecutive token IDs `digit0_id..digit0_id + 9`.
pub fn numeric_progression_draft(
    history: &[u32],
    last_token: u32,
    digit0_id: u32,
    max_k: usize,
) -> Vec<u32> {
    if max_k == 0 || history.len() < 7 {
        return Vec::new();
    }
    let w = (history.len() + 1).min(400);
    let h_start = (history.len() + 1) - w;
    let mut h: Vec<u32> = Vec::with_capacity(w);
    h.extend_from_slice(&history[h_start..]);
    h.push(last_token);

    let isd = |t: u32| t >= digit0_id && t < digit0_id + 10;
    let n = h.len();
    let mut segs: Vec<(usize, usize, bool)> = Vec::with_capacity(96);
    let mut i = 0;
    while i < n {
        let d = isd(h[i]);
        let mut j = i + 1;
        while j < n && isd(h[j]) == d {
            j += 1;
        }
        segs.push((i, j, d));
        i = j;
    }
    if segs.len() > 1 {
        segs.remove(0); // first segment may be cut by window boundary
    }
    let ns: Vec<usize> = segs
        .iter()
        .enumerate()
        .filter_map(|(k, &(_, _, d))| if d { Some(k) } else { None })
        .collect();
    let m = ns.len();
    if m < 4 {
        return Vec::new();
    }
    let ends_num = segs.last().map(|s| s.2).unwrap_or(false);
    let kn = if ends_num { m - 1 } else { m };
    let mut val = vec![-1i64; kn];
    for idx in 0..kn {
        let (s, e, _) = segs[ns[idx]];
        if e - s > 12 {
            continue;
        }
        let mut x = 0i64;
        for j in s..e {
            x = x * 10 + (h[j] - digit0_id) as i64;
        }
        val[idx] = x;
    }

    let sep_slice = |num_idx: usize| -> &[u32] {
        let (s, e, _) = segs[ns[num_idx] + 1];
        &h[s..e]
    };

    for p in 1..=8usize {
        if m < 3 * p + 1 {
            break;
        }
        let mut same = true;
        for idx in (m - 1 - 2 * p)..=(m - 2) {
            if sep_slice(idx) != sep_slice(idx - p) {
                same = false;
                break;
            }
        }
        if !same {
            continue;
        }
        let tsep = |c: usize| -> Option<usize> {
            let mut j = m as isize - 2;
            while j >= 0 && (j as usize) % p != c {
                j -= 1;
            }
            if j >= 0 { Some(j as usize) } else { None }
        };

        let mut fits = [ColFit::default(); 8];
        for c in 0..p {
            let mut v = Vec::with_capacity(6);
            let mut last_idx: Option<usize> = None;
            for idx in (0..kn).rev() {
                if v.len() >= 6 {
                    break;
                }
                if idx % p == c {
                    if val[idx] < 0 {
                        v.clear();
                        break;
                    }
                    if last_idx.is_none() {
                        last_idx = Some(idx);
                    }
                    v.push(val[idx]);
                }
            }
            v.reverse();
            if let (Some(li), Some(mut fit)) = (last_idx, fit_poly_column(&v)) {
                fit.at = li;
                fits[c] = fit;
            }
        }

        let mut number_at = |idx: usize| -> Option<i64> {
            let c = idx % p;
            if !fits[c].ok {
                return None;
            }
            let mut x = fits[c].tab[0];
            while fits[c].at < idx {
                x = fits[c].advance();
                fits[c].at += p;
            }
            if x >= 0 { Some(x) } else { None }
        };

        let mut toks: Vec<u32> = Vec::with_capacity(max_k + 16);
        let mut idx = m - 1;
        if ends_num {
            let Some(x) = number_at(idx) else {
                continue;
            };
            let d = x.to_string();
            let (gs, ge, _) = *segs.last().unwrap();
            let lp = ge - gs;
            if d.len() < lp {
                continue;
            }
            let db = d.as_bytes();
            if !(0..lp).all(|j| (db[j] - b'0') as u32 == h[gs + j] - digit0_id) {
                continue;
            }
            for &ch in &db[lp..] {
                toks.push(digit0_id + (ch - b'0') as u32);
            }
            let Some(t) = tsep(idx % p) else {
                continue;
            };
            toks.extend_from_slice(sep_slice(t));
        } else {
            let Some(t) = tsep(idx % p) else {
                continue;
            };
            let tmpl = sep_slice(t);
            let (gs, ge, _) = *segs.last().unwrap();
            let lp = ge - gs;
            if lp > tmpl.len() || &h[gs..ge] != &tmpl[..lp] {
                continue;
            }
            toks.extend_from_slice(&tmpl[lp..]);
        }

        while toks.len() < max_k {
            idx += 1;
            let Some(x) = number_at(idx) else {
                break;
            };
            for ch in x.to_string().bytes() {
                toks.push(digit0_id + (ch - b'0') as u32);
            }
            let Some(t) = tsep(idx % p) else {
                break;
            };
            toks.extend_from_slice(sep_slice(t));
        }
        if !toks.is_empty() {
            toks.truncate(max_k);
            return toks;
        }
    }
    Vec::new()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CursorSource {
    RawSam,
    ShadowSam,
}

#[derive(Clone, Copy, Debug)]
struct DraftCursor {
    source: CursorSource,
    cont_pos: usize,
}

/// Unified lossless CPU drafter (Strata SuffixDrafter v5 port):
/// 1. Raw prompt Suffix Automaton + trailing recent-generation lookup + cursor lock-on
/// 2. Lazy Shadow Suffix Automaton over JSON-escaped & unified-diff (`+`, ` `) prompt views
/// 3. Degree 0..3 polynomial numeric progression drafter
pub struct SuffixDrafter {
    tokenizer: Option<Arc<q4x_core::tokenizer::Qwen4Tokenizer>>,
    digit0_id: u32,
    prompt_len: usize,
    raw_sam: SuffixAutomaton,
    raw_built_for: usize,
    shadow_sam: SuffixAutomaton,
    shadow_built_for: usize,
    cursor: Option<DraftCursor>,
}

impl SuffixDrafter {
    pub fn new(tokenizer: Option<Arc<q4x_core::tokenizer::Qwen4Tokenizer>>) -> Self {
        // Detect `'0'` token ID dynamically when tokenizer is loaded; Qwen4 tiktoken uses 15..=24.
        let digit0_id = tokenizer
            .as_ref()
            .and_then(|tk| {
                let ids = tk.tokenize_segment("0123456789", false);
                if ids.len() == 10 && (1..10).all(|i| ids[i] == ids[0] + i as u32) {
                    Some(ids[0])
                } else {
                    None
                }
            })
            .unwrap_or(15);
        Self {
            tokenizer,
            digit0_id,
            prompt_len: 0,
            raw_sam: SuffixAutomaton::default(),
            raw_built_for: 0,
            shadow_sam: SuffixAutomaton::default(),
            shadow_built_for: 0,
            cursor: None,
        }
    }

    pub fn reset(&mut self) {
        self.prompt_len = 0;
        self.raw_sam.clear();
        self.raw_built_for = 0;
        self.shadow_sam.clear();
        self.shadow_built_for = 0;
        self.cursor = None;
    }

    /// Record the end of prompt prefill so SAMs build lazily on the first `draft()` call.
    pub fn on_prefill(&mut self, history_len: usize) {
        if history_len != self.prompt_len {
            self.prompt_len = history_len;
            self.raw_built_for = 0;
            self.shadow_built_for = 0;
            self.cursor = None;
        }
    }

    /// Update cursor lock-on after verification emitted `emitted` (`n_acc` accepted + 1 bonus).
    pub fn on_accept(&mut self, n_acc: usize, bonus_token: u32) {
        let Some(cur) = self.cursor.take() else {
            return;
        };
        // Require >= 4 accepted tokens before locking on for wide (M>8) continuation so
        // accidental 1-2 token coincidences never trigger eager M=64 verification.
        if n_acc < 4 {
            return;
        }
        let sam = match cur.source {
            CursorSource::RawSam => &self.raw_sam,
            CursorSource::ShadowSam => &self.shadow_sam,
        };
        let next_pos = cur.cont_pos + n_acc;
        if next_pos < sam.tokens.len() && sam.tokens[next_pos] == bonus_token {
            let new_cont = next_pos + 1;
            if new_cont < sam.tokens.len() && sam.tokens[new_cont] != SHADOW_SENTINEL {
                self.cursor = Some(DraftCursor {
                    source: cur.source,
                    cont_pos: new_cont,
                });
            }
        }
    }

    fn ensure_sams(&mut self, history: &[u32]) {
        let plen = self.prompt_len.min(history.len());
        if plen < 16 {
            return;
        }
        let slice_start = plen.saturating_sub(SHADOW_MAX_PROMPT_TOKENS);
        if self.raw_built_for != plen {
            self.raw_sam.build(history[slice_start..plen].to_vec());
            self.raw_built_for = plen;
        }
        if self.shadow_built_for != plen {
            self.shadow_built_for = plen;
            self.shadow_sam.clear();
            if let Some(tk) = &self.tokenizer {
                let raw_text = tk.decode(&history[slice_start..plen]);
                if raw_text.len() >= 32 {
                    let mut shadow_toks = Vec::with_capacity((plen - slice_start) * 3);
                    let json_esc = json_escape_shadow(&raw_text);
                    shadow_toks.extend_from_slice(&tk.tokenize_segment(&json_esc, false));
                    shadow_toks.push(SHADOW_SENTINEL);
                    let diff_plus = prefix_lines_shadow(&raw_text, '+');
                    shadow_toks.extend_from_slice(&tk.tokenize_segment(&diff_plus, false));
                    shadow_toks.push(SHADOW_SENTINEL);
                    let diff_sp = prefix_lines_shadow(&raw_text, ' ');
                    shadow_toks.extend_from_slice(&tk.tokenize_segment(&diff_sp, false));
                    self.shadow_sam.build(shadow_toks);
                }
            }
        }
    }

    /// Draft up to `max_draft` tokens using cursor lock-on -> raw SAM / recent history ->
    /// JSON/diff shadow SAM -> polynomial numeric progression.
    pub fn draft(
        &mut self,
        history: &[u32],
        last_token: u32,
        max_draft: usize,
        min_match: usize,
    ) -> Vec<u32> {
        self.draft_with_confidence(history, last_token, max_draft, min_match).0
    }

    /// Returns `(draft_tokens, allow_wide)` where `allow_wide == true` ONLY for high-confidence
    /// continuations (locked cursor after >=4 accepted, raw/shadow SAM match >= 10 tokens, or
    /// fitted polynomial numeric progression). Low-confidence matches stay `<= 7` tokens so
    /// verification never drops out of the 10 ms `M=8` CUDA graph on coincidental n-gram hits!
    pub fn draft_with_confidence(
        &mut self,
        history: &[u32],
        last_token: u32,
        max_draft: usize,
        min_match: usize,
    ) -> (Vec<u32>, bool) {
        if max_draft == 0 || history.len() < min_match {
            self.cursor = None;
            return (Vec::new(), false);
        }
        self.ensure_sams(history);

        // 1. O(1) cursor continuation if previous SAM match had >=4 accepted and aligned with bonus.
        if let Some(cur) = self.cursor {
            let sam = match cur.source {
                CursorSource::RawSam => &self.raw_sam,
                CursorSource::ShadowSam => &self.shadow_sam,
            };
            let out = sam.emit_from(cur.cont_pos, max_draft);
            if out.len() >= 5 {
                self.cursor = Some(DraftCursor {
                    source: cur.source,
                    cont_pos: cur.cont_pos,
                });
                return (out, true);
            }
            self.cursor = None;
        }

        // 2. Trailing recent-generation n-gram lookup (last 2,048 tokens — stays <= 7 unless long).
        let recent_start = history.len().saturating_sub(2048);
        let recent_draft = prompt_lookup_draft(
            &history[recent_start..],
            last_token,
            max_draft.min(7),
            min_match,
            10,
        );

        // 3. Raw prompt Suffix Automaton (handles up to 32K prompt in O(64)).
        let mut best_draft = recent_draft;
        let mut best_mlen: usize = if best_draft.is_empty() { 0 } else { min_match };
        let mut best_cursor: Option<DraftCursor> = None;
        let mut allow_wide = false;
        if let Some((mlen, cont_pos)) = self.raw_sam.query_longest(history, last_token, min_match) {
            let cap = if mlen >= 10 { max_draft } else { max_draft.min(7) };
            let d = self.raw_sam.emit_from(cont_pos, cap);
            if mlen > best_mlen || (mlen == best_mlen && d.len() > best_draft.len()) {
                best_cursor = Some(DraftCursor {
                    source: CursorSource::RawSam,
                    cont_pos,
                });
                best_draft = d;
                best_mlen = mlen;
                allow_wide = mlen >= 10;
            }
        }

        // 4. Shadow Suffix Automaton (JSON-escaped + unified diff `+`/` ` prompt views).
        if !allow_wide {
            let sh_min = min_match.max(5);
            if let Some((mlen, cont_pos)) =
                self.shadow_sam.query_longest(history, last_token, sh_min)
            {
                let cap = if mlen >= 10 { max_draft } else { max_draft.min(7) };
                let d = self.shadow_sam.emit_from(cont_pos, cap);
                if mlen > best_mlen || (mlen == best_mlen && d.len() > best_draft.len()) {
                    best_cursor = Some(DraftCursor {
                        source: CursorSource::ShadowSam,
                        cont_pos,
                    });
                    best_draft = d;
                    allow_wide = mlen >= 10;
                }
            }
        }

        // 5. Polynomial numeric progression drafter (tables, line numbers, JSON arrays).
        if !allow_wide && best_draft.len() < 5 {
            let num_d = numeric_progression_draft(history, last_token, self.digit0_id, max_draft);
            if num_d.len() > best_draft.len() {
                best_cursor = None;
                best_draft = num_d;
                allow_wide = true;
            }
        }

        self.cursor = best_cursor;
        (best_draft, allow_wide)
    }
}

// ============================================================================
// Burst Speculative Editing (`--burst-edit`):
// Flat zero-allocation 3-gram index + warm forward-cursor re-locking +
// AIMD adaptive burst controller over explicit `prediction` buffers, live
// conversation history, and lazy JSON/diff shadow views.
// ============================================================================

pub const BURST_SENTINEL: u32 = u32::MAX;
const BURST_N: usize = 3;
const BURST_CAND: usize = 64;
const BURST_MAXLEN: usize = 64;
const BURST_NONE: u32 = u32::MAX;
const BURST_HSIZE: usize = 1 << 19; // 512K buckets (2 MiB, lazily allocated)
const BURST_HMASK: usize = BURST_HSIZE - 1;

/// Flat zero-allocation intrusive 3-gram hash index supporting incremental `sync`,
/// `truncate`, sentinel-separated multi-buffer indexing, and forward-cursor biased search.
#[derive(Default)]
pub struct FlatNgramIndex {
    head: Vec<u32>,
    prev: Vec<u32>,
    pub tok: Vec<u32>,
}

impl FlatNgramIndex {
    #[inline]
    fn hash_ngram(t: &[u32]) -> u64 {
        let mut h = 1469598103934665603u64;
        for &tok in &t[..BURST_N] {
            h ^= tok as u64;
            h = h.wrapping_mul(1099598103934665603u64 ^ 0x9e37_79b9_7f4a_7c15);
        }
        h
    }

    #[inline]
    fn bucket_of(t: &[u32]) -> usize {
        let h = Self::hash_ngram(t);
        ((h ^ (h >> 32)) as usize) & BURST_HMASK
    }

    #[inline]
    fn has_sentinel(t: &[u32]) -> bool {
        t[..BURST_N].contains(&BURST_SENTINEL)
    }

    pub fn is_empty(&self) -> bool {
        self.tok.is_empty()
    }

    pub fn clear(&mut self) {
        if !self.head.is_empty() {
            self.head.fill(BURST_NONE);
        }
        self.prev.clear();
        self.tok.clear();
    }

    pub fn truncate(&mut self, c: usize) {
        if c >= self.tok.len() {
            return;
        }
        if !self.head.is_empty() {
            let lo = c.max(BURST_N);
            for p in (lo..self.tok.len()).rev() {
                if Self::has_sentinel(&self.tok[p - BURST_N..p]) {
                    continue;
                }
                let b = Self::bucket_of(&self.tok[p - BURST_N..p]);
                if self.head[b] == p as u32 {
                    self.head[b] = self.prev[p];
                }
            }
        }
        self.tok.truncate(c);
        self.prev.truncate(c);
    }

    pub fn sync(&mut self, src: &[u32], check_prefix: bool) {
        let mut c = self.tok.len().min(src.len());
        if check_prefix {
            let mut k = 0usize;
            while k < c && self.tok[k] == src[k] {
                k += 1;
            }
            c = k;
        }
        if c < self.tok.len() {
            self.truncate(c);
        }
        if src.len() > self.tok.len() {
            if self.head.is_empty() {
                self.head.resize(BURST_HSIZE, BURST_NONE);
            }
            let old_sz = self.tok.len();
            self.tok.extend_from_slice(&src[old_sz..]);
            self.prev.resize(src.len(), BURST_NONE);
            for p in old_sz.max(BURST_N)..src.len() {
                if Self::has_sentinel(&self.tok[p - BURST_N..p]) {
                    continue;
                }
                let b = Self::bucket_of(&self.tok[p - BURST_N..p]);
                self.prev[p] = self.head[b];
                self.head[b] = p as u32;
            }
        }
    }

    pub fn build(&mut self, src: &[u32]) {
        self.clear();
        self.sync(src, false);
    }

    /// Find the best backward match of `tail` in `self.tok`.
    /// Returns `Some((cont_pos, match_len, fwd_hit))`.
    /// When `cursor` is warm, candidates in `[cursor, cursor + fwd_win]` get a `+16` effective
    /// match-length boost so multi-hunk edits immediately re-lock onto the next unchanged line
    /// instead of jumping to distant duplicate boilerplate.
    pub fn find(
        &self,
        tail: &[u32],
        cursor: Option<usize>,
        fwd_win: usize,
    ) -> Option<(usize, usize, bool)> {
        if tail.len() < BURST_N || self.head.is_empty() || self.tok.is_empty() {
            return None;
        }
        let tail_key = &tail[tail.len() - BURST_N..];
        if Self::has_sentinel(tail_key) {
            return None;
        }

        // 1) O(1) fast path: check exact cursor continuation first.
        if let Some(cur) = cursor {
            if cur >= BURST_N && cur < self.tok.len() && self.tok[cur] != BURST_SENTINEL {
                let mut m = 0usize;
                let max_m = BURST_MAXLEN.min(cur).min(tail.len());
                while m < max_m
                    && self.tok[cur - 1 - m] != BURST_SENTINEL
                    && self.tok[cur - 1 - m] == tail[tail.len() - 1 - m]
                {
                    m += 1;
                }
                if m >= BURST_N {
                    return Some((cur, m, true));
                }
            }
        }

        // 2) Scan up to BURST_CAND most-recent occurrences in the 3-gram hash bucket.
        let b = Self::bucket_of(tail_key);
        let mut best_pos: Option<usize> = None;
        let mut best_len = 0usize;
        let mut best_score = 0usize;
        let mut best_dist = usize::MAX;
        let mut best_fwd = false;

        let mut p_u32 = self.head[b];
        let mut seen = 0usize;
        while p_u32 != BURST_NONE && seen < BURST_CAND {
            let p = p_u32 as usize;
            p_u32 = self.prev[p];
            seen += 1;

            if p >= self.tok.len() || self.tok[p] == BURST_SENTINEL {
                continue;
            }
            let mut m = 0usize;
            let max_m = BURST_MAXLEN.min(p).min(tail.len());
            while m < max_m
                && self.tok[p - 1 - m] != BURST_SENTINEL
                && self.tok[p - 1 - m] == tail[tail.len() - 1 - m]
            {
                m += 1;
            }
            if m < BURST_N {
                continue;
            }

            let in_fwd = cursor.is_some_and(|c| p >= c && p <= c.saturating_add(fwd_win));
            let dist = if in_fwd {
                p - cursor.unwrap()
            } else {
                usize::MAX
            };
            let score = m + if in_fwd { 16 } else { 0 };

            let better = if score > best_score {
                true
            } else if score == best_score {
                if in_fwd && best_fwd {
                    dist < best_dist
                } else {
                    m > best_len
                }
            } else {
                false
            };

            if better {
                best_pos = Some(p);
                best_len = m;
                best_score = score;
                best_dist = dist;
                best_fwd = in_fwd;
            }
        }

        best_pos.map(|p| (p, best_len, best_fwd))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BurstSource {
    None,
    Pred,
    Hist,
    Shadow,
    Numeric,
}

#[derive(Clone, Copy, Debug)]
pub struct BurstMatch {
    pub src: BurstSource,
    pub pos: usize,
    pub len: usize,
    pub fwd_hit: bool,
}

#[derive(Clone, Debug)]
pub struct BurstPlan {
    pub src: BurstSource,
    pub pos: usize,
    pub match_len: usize,
    pub draft: Vec<u32>,
}

/// Burst Speculative Editing controller (`--burst-edit`):
/// Combines flat 3-gram indexing over explicit `prediction` buffers + live history + lazy
/// JSON/diff shadow views, warm forward-cursor re-locking across multi-hunk edits, AIMD
/// adaptive burst sizing (`24..=127` drafts), and hybrid inline MTP-draft extension!
pub struct BurstDrafter {
    tokenizer: Option<Arc<q4x_core::tokenizer::Qwen4Tokenizer>>,
    digit0_id: u32,
    prompt_len: usize,
    shadow_built_for: usize,

    pub pred_idx: FlatNgramIndex,
    pub hist_idx: FlatNgramIndex,
    pub shadow_idx: FlatNgramIndex,

    // EMA acceptance rates by match-length bucket (<=4, <=8, <=16, >16)
    hist_rate: [f64; 4],
    pred_rate: [f64; 4],

    // Warm forward-cursor & AIMD burst state (per request)
    cursor_src: BurstSource,
    cursor_pos: Option<usize>,
    cursor_age: usize,
    pub burst_bet: usize,
    cooldown: usize,
    good: usize,
    bursts_seen: usize,
    clean_bursts: usize,

    // Tunables
    fwd_win: usize,
    max_cursor_age: usize,
    hist_smin: usize,
    pred_smin: usize,
}

impl BurstDrafter {
    pub fn new(tokenizer: Option<Arc<q4x_core::tokenizer::Qwen4Tokenizer>>) -> Self {
        let digit0_id = tokenizer
            .as_ref()
            .and_then(|tk| {
                let ids = tk.tokenize_segment("0123456789", false);
                if ids.len() == 10 && (1..10).all(|i| ids[i] == ids[0] + i as u32) {
                    Some(ids[0])
                } else {
                    None
                }
            })
            .unwrap_or(15);
        Self {
            tokenizer,
            digit0_id,
            prompt_len: 0,
            shadow_built_for: 0,
            pred_idx: FlatNgramIndex::default(),
            hist_idx: FlatNgramIndex::default(),
            shadow_idx: FlatNgramIndex::default(),
            hist_rate: [0.30, 0.50, 0.70, 0.85],
            pred_rate: [0.75, 0.85, 0.92, 0.96],
            cursor_src: BurstSource::None,
            cursor_pos: None,
            cursor_age: 0,
            burst_bet: 63,
            cooldown: 0,
            good: 0,
            bursts_seen: 0,
            clean_bursts: 0,
            fwd_win: 512,
            max_cursor_age: 512,
            hist_smin: 4,
            pred_smin: 4,
        }
    }

    #[inline]
    fn bucket(len: usize) -> usize {
        if len <= 4 {
            0
        } else if len <= 8 {
            1
        } else if len <= 16 {
            2
        } else {
            3
        }
    }

    pub fn has_prediction(&self) -> bool {
        !self.pred_idx.is_empty()
    }

    pub fn reset_request(&mut self) {
        self.pred_idx.clear();
        self.pred_rate = [0.75, 0.85, 0.92, 0.96];
        self.reset_cursor_state();
    }

    fn reset_cursor_state(&mut self) {
        self.cursor_src = BurstSource::None;
        self.cursor_pos = None;
        self.cursor_age = 0;
        self.burst_bet = 63;
        self.cooldown = 0;
        self.good = 0;
        self.bursts_seen = 0;
        self.clean_bursts = 0;
    }

    pub fn reset(&mut self) {
        self.prompt_len = 0;
        self.shadow_built_for = 0;
        self.hist_idx.clear();
        self.shadow_idx.clear();
        self.reset_request();
    }

    /// Install (or clear) an explicit per-request OpenAI `prediction` token buffer.
    /// Automatically appends a JSON-escaped mirror copy separated by `BURST_SENTINEL` when
    /// a tokenizer is present and escaping changes the text, and primes cursor at position 0.
    pub fn set_prediction(&mut self, pred_tokens: Option<&[u32]>) {
        self.reset_request();
        let Some(toks) = pred_tokens else {
            return;
        };
        if toks.is_empty() {
            return;
        }
        let mut buf: Vec<u32> = Vec::with_capacity(toks.len().min(SHADOW_MAX_PROMPT_TOKENS) * 2);
        let raw_slice = &toks[..toks.len().min(SHADOW_MAX_PROMPT_TOKENS)];
        if let Some(tk) = &self.tokenizer {
            // Place JSON-escaped shadow copy BEFORE raw tokens so raw tokens have higher
            // indices (scanned first in FlatNgramIndex's most-recent-first chain), while
            // cursor initializes at `raw_start` for O(1) top-of-file lock-on!
            let mut esc_toks: Vec<u32> = Vec::new();
            for seg in raw_slice.split(|&t| t == BURST_SENTINEL) {
                if seg.is_empty() {
                    continue;
                }
                let raw = tk.decode(seg);
                if raw.len() >= 16 {
                    let esc = json_escape_shadow(&raw);
                    if esc != raw {
                        let ids = tk.tokenize_segment(&esc, false);
                        if !ids.is_empty() {
                            if !esc_toks.is_empty() {
                                esc_toks.push(BURST_SENTINEL);
                            }
                            esc_toks.extend_from_slice(&ids);
                        }
                    }
                }
            }
            if !esc_toks.is_empty() {
                buf.extend_from_slice(&esc_toks);
                buf.push(BURST_SENTINEL);
            }
        }
        let raw_start = buf.len();
        buf.extend_from_slice(raw_slice);
        self.pred_idx.build(&buf);
        self.cursor_src = BurstSource::Pred;
        self.cursor_pos = Some(raw_start);
        self.cursor_age = 0;
        self.burst_bet = 63;
    }

    /// Record the end of prompt prefill. Preserves any active `prediction` buffer set for this turn.
    pub fn on_prefill(&mut self, history_len: usize) {
        if history_len != self.prompt_len {
            self.prompt_len = history_len;
            self.shadow_built_for = 0;
        }
        if self.has_prediction() {
            self.cursor_src = BurstSource::Pred;
            self.cursor_age = 0;
            self.burst_bet = 63;
            self.cooldown = 0;
            self.good = 0;
            self.bursts_seen = 0;
            self.clean_bursts = 0;
        } else {
            self.reset_cursor_state();
        }
    }

    fn ensure_synced(&mut self, history: &[u32]) {
        self.hist_idx.sync(history, true);
        let plen = self.prompt_len.min(history.len());
        if plen >= 16 && self.shadow_built_for != plen {
            self.shadow_built_for = plen;
            self.shadow_idx.clear();
            if let Some(tk) = &self.tokenizer {
                let slice_start = plen.saturating_sub(SHADOW_MAX_PROMPT_TOKENS);
                let raw_text = tk.decode(&history[slice_start..plen]);
                if raw_text.len() >= 32 {
                    let mut shadow_toks = Vec::with_capacity((plen - slice_start) * 3);
                    let json_esc = json_escape_shadow(&raw_text);
                    shadow_toks.extend_from_slice(&tk.tokenize_segment(&json_esc, false));
                    shadow_toks.push(BURST_SENTINEL);
                    let diff_plus = prefix_lines_shadow(&raw_text, '+');
                    shadow_toks.extend_from_slice(&tk.tokenize_segment(&diff_plus, false));
                    shadow_toks.push(BURST_SENTINEL);
                    let diff_sp = prefix_lines_shadow(&raw_text, ' ');
                    shadow_toks.extend_from_slice(&tk.tokenize_segment(&diff_sp, false));
                    self.shadow_idx.build(&shadow_toks);
                }
            }
        }
    }

    fn buf_of(&self, src: BurstSource) -> &[u32] {
        match src {
            BurstSource::Pred => &self.pred_idx.tok,
            BurstSource::Hist => &self.hist_idx.tok,
            BurstSource::Shadow => &self.shadow_idx.tok,
            BurstSource::None | BurstSource::Numeric => &[],
        }
    }

    fn build_tail(history: &[u32], last_token: u32, extra: &[u32]) -> Vec<u32> {
        let keep = BURST_MAXLEN.saturating_sub(1 + extra.len());
        let start = history.len().saturating_sub(keep);
        let mut tail = Vec::with_capacity(history.len() - start + 1 + extra.len());
        tail.extend_from_slice(&history[start..]);
        tail.push(last_token);
        tail.extend_from_slice(extra);
        tail
    }

    pub fn find_tail(&self, tail: &[u32]) -> Option<BurstMatch> {
        let cursor_warm = self.cursor_pos.is_some() && self.cursor_age <= self.max_cursor_age;

        let pm = if self.has_prediction() {
            let c = if cursor_warm && self.cursor_src == BurstSource::Pred {
                self.cursor_pos
            } else {
                None
            };
            self.pred_idx
                .find(tail, c, self.fwd_win)
                .map(|(pos, len, fwd_hit)| BurstMatch {
                    src: BurstSource::Pred,
                    pos,
                    len,
                    fwd_hit,
                })
        } else {
            None
        };

        let hm = if !self.hist_idx.is_empty() {
            let c = if cursor_warm && self.cursor_src == BurstSource::Hist {
                self.cursor_pos
            } else {
                None
            };
            self.hist_idx
                .find(tail, c, self.fwd_win)
                .map(|(pos, len, fwd_hit)| BurstMatch {
                    src: BurstSource::Hist,
                    pos,
                    len,
                    fwd_hit,
                })
        } else {
            None
        };

        let sm = if !self.shadow_idx.is_empty() {
            let c = if cursor_warm && self.cursor_src == BurstSource::Shadow {
                self.cursor_pos
            } else {
                None
            };
            self.shadow_idx
                .find(tail, c, self.fwd_win)
                .map(|(pos, len, fwd_hit)| BurstMatch {
                    src: BurstSource::Shadow,
                    pos,
                    len,
                    fwd_hit,
                })
        } else {
            None
        };

        // Pick best between Hist and Shadow first (preferring forward-cursor hit, then length).
        let best_hs = match (hm, sm) {
            (Some(h), Some(s)) => {
                let hs = h.len + if h.fwd_hit { 16 } else { 0 };
                let ss = s.len + if s.fwd_hit { 16 } else { 0 };
                if ss > hs { Some(s) } else { Some(h) }
            }
            (Some(h), None) => Some(h),
            (None, Some(s)) => Some(s),
            (None, None) => None,
        };

        if let Some(p) = pm {
            match best_hs {
                None => return Some(p),
                Some(h) if p.fwd_hit || p.len + 4 >= h.len => return Some(p),
                Some(h) => return Some(h),
            }
        }
        best_hs
    }

    fn emit_from_buf(&self, src: BurstSource, start: usize, max_toks: usize) -> Vec<u32> {
        let buf = self.buf_of(src);
        let end = (start + max_toks).min(buf.len());
        let mut out = Vec::with_capacity(end.saturating_sub(start));
        for &t in &buf[start..end] {
            if t == BURST_SENTINEL {
                break;
            }
            out.push(t);
        }
        out
    }

    /// Decide whether to fire a wide prefill-path burst verification (`16..=max_k` draft tokens).
    /// Tuned for `q4x`'s 10 ms `M=8` CUDA graph + O(1) ReplaySSM zero-refeed rollback:
    /// - Short unverified matches (4..9 tok) probe on the 10 ms `M=8` CUDA graph first (`draft_inline`
    ///   or `extend_neural_draft`) so false positives inside edit hunks never pay an eager pass.
    /// - Once verified (`good >= 4`) or on a strong match (`m.len >= 10`, or `m.len >= 8` with
    ///   explicit `prediction`), fires `63 -> 95 -> 127` token bursts directly!
    pub fn plan_burst(
        &mut self,
        history: &[u32],
        last_token: u32,
        max_k: usize,
    ) -> Option<BurstPlan> {
        if self.cooldown > 0 || max_k < 16 {
            return None;
        }
        self.ensure_synced(history);

        let min_draft = 16usize;
        let tail = Self::build_tail(history, last_token, &[]);
        if let Some(m) = self.find_tail(&tail) {
            let trigger = match m.src {
                BurstSource::Pred => {
                    // Require verified M=8 lock-on (`good >= 4`) or >=10-tok match so 6-8 tok
                    // structural indentation inside edit hunks probes on the 10 ms M=8 graph first.
                    m.len >= 10 || (self.good >= self.pred_smin && m.len >= 4)
                }
                BurstSource::Hist | BurstSource::Shadow => {
                    self.prompt_len >= 128
                        && ((self.good >= self.hist_smin && m.len >= 4) || m.len >= 10)
                }
                BurstSource::None | BurstSource::Numeric => false,
            };

            if trigger {
                let target_k = self.burst_bet.clamp(63.min(max_k), max_k);
                let draft = self.emit_from_buf(m.src, m.pos, target_k);
                if draft.len() >= min_draft {
                    return Some(BurstPlan {
                        src: m.src,
                        pos: m.pos,
                        match_len: m.len,
                        draft,
                    });
                }
            }
        }

        // Numeric progression fallback (tables, numbered lists, coordinates).
        let num_cap = self.burst_bet.clamp(min_draft, max_k.min(63));
        let num_d = numeric_progression_draft(history, last_token, self.digit0_id, num_cap);
        if num_d.len() >= min_draft {
            return Some(BurstPlan {
                src: BurstSource::Numeric,
                pos: 0,
                match_len: 8,
                draft: num_d,
            });
        }

        None
    }

    /// Inline `M <= 8` CUDA-graph lookup drafter: fires as a cheap 10 ms probe on prediction
    /// matches, warm forward-cursor re-locks (`len >= 4`), or strong history matches (`len >= 6`).
    pub fn draft_inline(
        &mut self,
        history: &[u32],
        last_token: u32,
        max_k: usize,
        allow_short: bool,
    ) -> Option<BurstPlan> {
        if max_k == 0 {
            return None;
        }
        self.ensure_synced(history);
        let tail = Self::build_tail(history, last_token, &[]);
        if let Some(m) = self.find_tail(&tail) {
            let strong = match m.src {
                BurstSource::Pred => (m.fwd_hit && m.len >= 4) || m.len >= 6,
                BurstSource::Hist | BurstSource::Shadow => {
                    allow_short
                        || (self.bursts_seen > 0 && m.fwd_hit && m.len >= 4)
                        || (self.prompt_len >= 128 && m.len >= 6)
                        || m.len >= 9
                }
                BurstSource::None | BurstSource::Numeric => false,
            };
            if strong {
                let draft = self.emit_from_buf(m.src, m.pos, max_k);
                if draft.len() >= if allow_short { 1 } else { 5 } {
                    return Some(BurstPlan {
                        src: m.src,
                        pos: m.pos,
                        match_len: m.len,
                        draft,
                    });
                }
            }
        }
        if allow_short {
            let num_d = numeric_progression_draft(history, last_token, self.digit0_id, max_k);
            if !num_d.is_empty() {
                return Some(BurstPlan {
                    src: BurstSource::Numeric,
                    pos: 0,
                    match_len: 8,
                    draft: num_d,
                });
            }
        }
        None
    }

    /// Hybrid MTP + Burst lookup extension within the `M = 8` CUDA graph:
    /// Only activates during active edit sessions (`bursts_seen > 0 || has_prediction()`) so
    /// pure greenfield codegen has zero overhead. When MTP finishes a short edit hunk and
    /// re-enters the warm forward window or prediction buffer, fills remaining slots up to
    /// `max_total` (`<= 7`) so edit-end + re-lock happen in the SAME 10 ms graph step!
    pub fn extend_neural_draft(
        &mut self,
        history: &[u32],
        last_token: u32,
        draft: &mut Vec<u32>,
        max_total: usize,
    ) -> Option<(BurstSource, usize, usize)> {
        if draft.len() >= max_total || (self.bursts_seen == 0 && !self.has_prediction()) {
            return None;
        }
        self.ensure_synced(history);
        let tail = Self::build_tail(history, last_token, draft);
        let m = self.find_tail(&tail)?;
        let ok = match m.src {
            BurstSource::Pred => m.len >= 3,
            BurstSource::Hist | BurstSource::Shadow => m.fwd_hit && m.len >= 3,
            BurstSource::None | BurstSource::Numeric => false,
        };
        if !ok {
            return None;
        }
        let room = max_total - draft.len();
        let ext = self.emit_from_buf(m.src, m.pos, room);
        if ext.is_empty() {
            return None;
        }
        draft.extend_from_slice(&ext);
        Some((m.src, m.pos, m.len))
    }

    fn update_rate(&mut self, src: BurstSource, match_len: usize, accepted: bool) {
        let b = Self::bucket(match_len);
        let r = match src {
            BurstSource::Pred => &mut self.pred_rate[b],
            BurstSource::Hist | BurstSource::Shadow => &mut self.hist_rate[b],
            BurstSource::None | BurstSource::Numeric => return,
        };
        *r = 0.9 * *r + 0.1 * if accepted { 1.0 } else { 0.0 };
    }

    /// Update warm forward cursor + AIMD burst window after a wide burst verification of `drafted`
    /// tokens where `accepted` matched (`0 <= accepted <= drafted`) and `bonus_token` was emitted.
    pub fn on_burst_result(
        &mut self,
        src: BurstSource,
        start_pos: usize,
        match_len: usize,
        drafted: usize,
        accepted: usize,
        bonus_token: u32,
        max_k: usize,
    ) {
        let full = accepted == drafted;
        if src != BurstSource::Numeric {
            self.update_rate(src, match_len, accepted >= 8 || full);
        }

        if full {
            if src != BurstSource::Numeric && src != BurstSource::None {
                let buf = self.buf_of(src);
                let mut next_pos = start_pos + accepted;
                if next_pos < buf.len() && buf[next_pos] == bonus_token {
                    next_pos += 1;
                }
                self.cursor_src = src;
                self.cursor_pos = Some(next_pos);
                self.cursor_age = 0;
            }
            self.good += accepted;
            self.bursts_seen += 1;
            self.clean_bursts += 1;
            // AIMD ramp tuned for q4x O(1) zero-refeed rollback:
            // Stay at 63 across short/medium multi-hunk spans; ramp straight to 127 after 2
            // consecutive 100%-clean bursts so long uninterrupted copies run at M=128 (~1,400+ tok/s).
            let next_bet = if self.clean_bursts >= 2 {
                max_k
            } else {
                63.min(max_k)
            };
            self.burst_bet = next_bet.min(max_k);
            self.cooldown = 0;
        } else if accepted >= 12 {
            // Partial accept: hit an edit hunk boundary! Keep cursor locked right at the boundary
            // and reset burst_bet to 63 (never below 63 on 2x3090 because O(1) rollback is free
            // and M=64 amortizes MoE bandwidth cleanly).
            if src != BurstSource::Numeric && src != BurstSource::None {
                self.cursor_src = src;
                self.cursor_pos = Some(start_pos + accepted);
                self.cursor_age = 1;
            }
            self.good = 0;
            self.bursts_seen += 1;
            self.clean_bursts = 0;
            self.burst_bet = 63.min(max_k);
            self.cooldown = 0;
        } else {
            // Bad burst: short cooldown so MTP/DFlash2 M=8 CUDA graph handles novel code cleanly.
            if accepted > 0 && src != BurstSource::Numeric && src != BurstSource::None {
                self.cursor_src = src;
                self.cursor_pos = Some(start_pos + accepted);
            }
            self.cursor_age = self.cursor_age.saturating_add(accepted + 1);
            self.good = 0;
            self.clean_bursts = 0;
            self.burst_bet = 63.min(max_k);
            self.cooldown = if accepted == 0 { 2 } else { 1 };
        }
    }

    /// Update warm cursor, `good` streak, and `cooldown` after a normal (`M <= 8`) verify round.
    pub fn on_normal_result(
        &mut self,
        drafted: usize,
        accepted: usize,
        bonus_token: u32,
        lookup_info: Option<(BurstSource, usize, usize, usize)>, // (src, start_pos, match_len, offset_in_draft)
    ) {
        if self.cooldown > 0 {
            self.cooldown -= 1;
        }
        if let Some((src, start_pos, match_len, offset)) = lookup_info {
            if accepted > offset && src != BurstSource::None && src != BurstSource::Numeric {
                let lk_acc = accepted - offset;
                self.good += lk_acc;
                let buf = self.buf_of(src);
                let mut next_pos = start_pos + lk_acc;
                if accepted == drafted && next_pos < buf.len() && buf[next_pos] == bonus_token {
                    next_pos += 1;
                    self.good += 1;
                }
                self.cursor_src = src;
                self.cursor_pos = Some(next_pos);
                self.cursor_age = 0;
                self.update_rate(src, match_len, true);
                if accepted < drafted {
                    self.good = 0;
                }
                return;
            }
            if accepted == offset && src != BurstSource::None && src != BurstSource::Numeric {
                self.update_rate(src, match_len, false);
            }
        }
        self.cursor_age = self.cursor_age.saturating_add(accepted + 1);
        self.good = 0;
    }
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

    #[test]
    fn suffix_automaton_longest_and_cursor_lockon() {
        let mut prompt: Vec<u32> = (100..200).collect();
        // Repeat a shorter subsequence [110, 111, 112, 113] -> 999 later, while [109..=113] -> 114..
        prompt.extend_from_slice(&[500, 110, 111, 112, 113, 999, 998]);
        let mut drafter = SuffixDrafter::new(None);
        drafter.on_prefill(prompt.len());

        // Query ends with [109, 110, 111, 112] + last=113 -> longest match is 5 tokens at idx 9 ->
        // continues 114.., capped to 7 tokens (allow_wide=false) until cursor locks on!
        let mut hist = prompt.clone();
        hist.extend_from_slice(&[777, 109, 110, 111, 112]);
        let (d, wide1) = drafter.draft_with_confidence(&hist, 113, 16, 4);
        assert!(!wide1);
        assert_eq!(d, (114..121).collect::<Vec<u32>>());

        // Simulate full acceptance of all 7 draft tokens + bonus token 121 -> cursor locks on and unlocks wide!
        drafter.on_accept(7, 121);
        hist.push(113);
        hist.extend_from_slice(&d);
        let (d2, wide2) = drafter.draft_with_confidence(&hist, 121, 16, 4);
        assert!(wide2);
        assert_eq!(d2, (122..138).collect::<Vec<u32>>());
    }

    #[test]
    fn json_and_diff_shadow_helpers() {
        let src = "fn main() {\n    println!(\"hi\");\n}\n";
        assert_eq!(
            json_escape_shadow(src),
            "fn main() {\\n    println!(\\\"hi\\\");\\n}\\n"
        );
        assert_eq!(
            prefix_lines_shadow("a\nb\nc", '+'),
            "\n+a\n+b\n+c"
        );
    }

    #[test]
    fn numeric_progression_arithmetic_and_quadratic() {
        // Encode "1, 2, 3, 4, 5, " with digit0 = 15, sep = [900] (", ")
        let d0 = 15u32;
        let sep = 900u32;
        let hist = vec![
            800,
            d0 + 1, sep,
            d0 + 2, sep,
            d0 + 3, sep,
            d0 + 4, sep,
            d0 + 5,
        ];
        // last_token = sep -> predicts "6, 7, 8, 9, 10, ..."
        let out = numeric_progression_draft(&hist, sep, d0, 10);
        assert_eq!(
            out,
            vec![d0 + 6, sep, d0 + 7, sep, d0 + 8, sep, d0 + 9, sep, d0 + 1, d0]
        );
    }

    #[test]
    fn flat_ngram_forward_cursor_beats_distant_duplicate() {
        // File has repeated boilerplate [10, 11, 12, 13] at pos 50 (near cursor=40)
        // and a LONGER match [9, 10, 11, 12, 13] at pos 900 (far away).
        let mut doc: Vec<u32> = (1000..2000).collect();
        doc[50..58].copy_from_slice(&[10, 11, 12, 13, 200, 201, 202, 203]);
        doc[900..909].copy_from_slice(&[9, 10, 11, 12, 13, 999, 998, 997, 996]);

        let mut idx = FlatNgramIndex::default();
        idx.build(&doc);

        let tail = vec![9, 10, 11, 12, 13];
        // Without cursor, longer match at 905 wins (len=5 -> continues 999..).
        let (p_no_cur, l_no_cur, fwd_no) = idx.find(&tail, None, 512).unwrap();
        assert_eq!(p_no_cur, 905);
        assert_eq!(l_no_cur, 5);
        assert!(!fwd_no);

        // With warm cursor=40, forward window [40..552] gives +16 score boost -> re-locks at 54!
        let (p_cur, l_cur, fwd_yes) = idx.find(&tail, Some(40), 512).unwrap();
        assert_eq!(p_cur, 54);
        assert_eq!(l_cur, 4);
        assert!(fwd_yes);
        assert_eq!(doc[p_cur], 200);
    }

    #[test]
    fn burst_drafter_multi_hunk_relock_aimd_and_extend() {
        // Build a 400-token source file in prompt.
        let file: Vec<u32> = (100..500).collect();
        let mut bd = BurstDrafter::new(None);
        bd.on_prefill(file.len());

        // Start rewriting the file: 10 matching tokens [100..=109] triggers initial 63-tok burst!
        let mut hist = file.clone();
        hist.extend_from_slice(&[9000, 100, 101, 102, 103, 104, 105, 106, 107, 108]);
        let bp1 = bd.plan_burst(&hist, 109, 127).expect("initial burst should fire");
        assert_eq!(bp1.src, BurstSource::Hist);
        assert_eq!(bp1.draft.len(), 63);
        assert_eq!(bp1.draft[0], 110);

        // Full accept 1 -> stays at 63; full accept 2 -> AIMD ramps to 127!
        bd.on_burst_result(bp1.src, bp1.pos, bp1.match_len, 63, 63, 173, 127);
        assert_eq!(bd.burst_bet, 63);
        hist.push(109);
        hist.extend_from_slice(&bp1.draft);
        let bp1b = bd.plan_burst(&hist, 173, 127).expect("second burst should fire");
        assert_eq!(bp1b.draft.len(), 63);
        bd.on_burst_result(bp1b.src, bp1b.pos, bp1b.match_len, 63, 63, 237, 127);
        assert_eq!(bd.burst_bet, 127);

        // Advance history and fire 127-tok burst, then simulate partial accept (20 tok) hitting an edit hunk!
        hist.push(173);
        hist.extend_from_slice(&bp1b.draft);
        let bp2 = bd.plan_burst(&hist, 237, 127).expect("third burst should fire");
        assert_eq!(bp2.draft.len(), 127);
        assert_eq!(bp2.draft[0], 238);
        // Partial accept of 20 tokens + edit bonus token 7777 -> keeps cursor locked near 258, resets bet to 63!
        bd.on_burst_result(bp2.src, bp2.pos, bp2.match_len, 127, 20, 7777, 127);
        assert_eq!(bd.burst_bet, 63);

        // Simulate 3-token edit [7777, 7778, 7779], then MTP proposes [7780, 265, 266, 267] re-entering file!
        hist.push(237);
        hist.extend_from_slice(&bp2.draft[..20]);
        hist.extend_from_slice(&[7777, 7778]);
        let mut mtp = vec![7780, 265, 266, 267];
        let ext = bd.extend_neural_draft(&hist, 7779, &mut mtp, 7);
        assert!(ext.is_some(), "should seamlessly extend MTP draft upon forward re-lock");
        assert_eq!(mtp, vec![7780, 265, 266, 267, 268, 269, 270]);

        // After that normal round accepts all 7 + bonus 271, plan_burst IMMEDIATELY re-locks on the next step!
        let (esrc, epos, elen) = ext.unwrap();
        bd.on_normal_result(7, 7, 271, Some((esrc, epos, elen, 4)));
        hist.push(7779);
        hist.extend_from_slice(&mtp);
        let bp3 = bd.plan_burst(&hist, 271, 127).expect("post-edit re-lock burst should fire");
        assert_eq!(bp3.draft[0], 272);
    }

    #[test]
    fn burst_drafter_explicit_prediction_and_cooldown() {
        let pred: Vec<u32> = (500..650).collect();
        let mut bd = BurstDrafter::new(None);
        bd.set_prediction(Some(&pred));
        bd.on_prefill(20);

        // 10-token match fires burst directly from explicit prediction near pos 0!
        let hist = vec![1, 2, 3, 4, 5, 500, 501, 502, 503, 504, 505, 506, 507, 508];
        let bp = bd.plan_burst(&hist, 509, 127).expect("prediction burst should fire on 10-tok match");
        assert_eq!(bp.src, BurstSource::Pred);
        assert_eq!(bp.draft[0], 510);

        // Bad burst (0 accepted) -> triggers cooldown=2 so we don't thrash!
        bd.on_burst_result(bp.src, bp.pos, bp.match_len, bp.draft.len(), 0, 9999, 127);
        assert!(bd.plan_burst(&hist, 509, 127).is_none());
        bd.on_normal_result(4, 2, 9998, None);
        assert!(bd.plan_burst(&hist, 509, 127).is_none());
        bd.on_normal_result(4, 2, 9997, None);
        // After 2 normal rounds, cooldown expires and burst can fire again.
        assert!(bd.plan_burst(&hist, 509, 127).is_some());
    }

    #[test]
    fn lossless_verify_topk_stochastic_draft_preserves_exact_target_dist() {
        // Target p = [0.50, 0.30, 0.20] on tokens [10, 20, 30].
        // Draft q = [0.25, 0.55, 0.20] (mismatched + high overlap -> ~75% accept rate!).
        // Even with mismatched stochastic q, emitted distribution MUST match p exactly!
        let p_ids = vec![10i32, 20, 30, 10, 20, 30];
        let p_probs = vec![0.50f32, 0.30, 0.20, 0.50, 0.30, 0.20];
        let q_dist = vec![(10u32, 0.25f32), (20, 0.55), (30, 0.20)];
        let q_slice = [Some(q_dist.clone())];

        let mut rng = 0xfeed_face_cafe_babeu64;
        let n = 40_000usize;
        let mut counts = [0usize; 3];
        let mut accepted = 0usize;
        for _ in 0..n {
            // Sample d ~ q
            let u = next_uniform(&mut rng);
            let d = if u < 0.25 {
                10
            } else if u < 0.80 {
                20
            } else {
                30
            };
            let (em, acc) = lossless_verify_topk_stochastic(
                &[d],
                Some(&q_slice),
                &p_ids,
                &p_probs,
                3,
                &mut rng,
            );
            accepted += acc;
            match em[0] {
                10 => counts[0] += 1,
                20 => counts[1] += 1,
                30 => counts[2] += 1,
                other => panic!("unexpected token {other}"),
            }
        }
        let f0 = counts[0] as f64 / n as f64;
        let f1 = counts[1] as f64 / n as f64;
        let f2 = counts[2] as f64 / n as f64;
        let acc_rate = accepted as f64 / n as f64;
        assert!((f0 - 0.50).abs() < 0.012, "f0={f0:.4}");
        assert!((f1 - 0.30).abs() < 0.012, "f1={f1:.4}");
        assert!((f2 - 0.20).abs() < 0.012, "f2={f2:.4}");
        // Expected acceptance = sum min(p, q) = 0.25 + 0.30 + 0.20 = 0.75 (vs only 0.50 with greedy delta!)
        assert!((acc_rate - 0.75).abs() < 0.012, "acc_rate={acc_rate:.4}");
    }
}
