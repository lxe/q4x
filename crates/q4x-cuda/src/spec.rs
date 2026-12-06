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
}
