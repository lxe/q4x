//! Multi-session hybrid prefix cache (modeled on DSX `session_cache.rs` + `prefix.rs` + HyperQwen
//! `PREFIX_CACHE=1`).
//!
//! Tracks multiple conversation lineages in bounded host RAM (`--cache-sessions N`,
//! `--session-cache-gb`), snapshotting **both GDN FP16 recurrent+conv1d state AND QSA KV+Indexer K**
//! at three granularities:
//! 1. **Parked full backing state** (complete lineage state at end of conversation for `A -> B -> A`).
//! 2. **Prompt-boundary checkpoints** (with boundary logits for 0-prefill exact retries & tool-call rewind).
//! 3. **Periodic prefix anchors** (without logits at block boundaries for cross-agent shared system/tool prefix reuse).

use std::path::Path;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::engine::{EngineSnapshot, InferenceEngine};

pub type SessionId = u64;

/// Configuration for the hybrid multi-session prefix cache.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrefixCacheConfig {
    /// Maximum number of retained conversation lineages (`0` disables prefix caching).
    pub max_sessions: usize,
    /// Hard host-RAM byte budget across all parked states, prompt checkpoints, and anchors.
    pub budget_bytes: usize,
    /// Maximum prompt-boundary checkpoints retained per session lineage.
    pub max_prompt_checkpoints: usize,
    /// Maximum periodic prefix anchors retained per session lineage.
    pub max_anchors: usize,
    /// Token stride between periodic prefix anchors (`0` disables periodic anchors).
    pub anchor_stride: usize,
}

impl Default for PrefixCacheConfig {
    fn default() -> Self {
        Self {
            max_sessions: 4,
            budget_bytes: 16 * 1024 * 1024 * 1024, // 16 GiB default
            max_prompt_checkpoints: 8,
            max_anchors: 16,
            anchor_stride: 4096,
        }
    }
}

/// Identifies the model/quant/runtime semantics so snapshots never alias across incompatible runs.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheContextFingerprint {
    pub model_hash: u64,
    pub vision_hash: Option<u64>,
    pub numerics_hash: u64,
}

impl CacheContextFingerprint {
    pub fn build(model_id: &str, model_path: Option<&Path>, has_vision: bool, spec_tag: &str) -> Self {
        let mut h = fnv_init(b"q4x-model-v1");
        fnv_bytes(&mut h, model_id.as_bytes());
        if let Some(p) = model_path {
            fnv_bytes(&mut h, p.to_string_lossy().as_bytes());
            if let Ok(meta) = std::fs::metadata(p) {
                fnv_u64(&mut h, meta.len());
            }
        }
        let vision_hash = has_vision.then(|| fnv_init(b"q4x-vision-v1"));
        let mut num = fnv_init(b"q4x-numerics-v1");
        fnv_bytes(&mut num, spec_tag.as_bytes());
        Self {
            model_hash: h,
            vision_hash,
            numerics_hash: num,
        }
    }

    pub fn mock() -> Self {
        Self::build("mock-qwen4", None, false, "none")
    }

    pub fn with_overlay_tag(&self, tag: &str) -> Self {
        if tag.is_empty() {
            return self.clone();
        }
        let mut h = self.numerics_hash;
        fnv_bytes(&mut h, b"|ov:");
        fnv_bytes(&mut h, tag.as_bytes());
        Self {
            model_hash: self.model_hash,
            vision_hash: self.vision_hash,
            numerics_hash: h,
        }
    }
}

fn fnv_init(seed: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    fnv_bytes(&mut h, seed);
    h
}

fn fnv_bytes(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn fnv_u64(h: &mut u64, v: u64) {
    fnv_bytes(h, &v.to_le_bytes());
}

/// Which cached state kind served an incoming prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum StateKind {
    Live,
    PromptCheckpoint,
    PrefixAnchor,
    Cold,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RewindPoint {
    pub pos: usize,
    pub kind: StateKind,
    pub has_logits: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineageAction {
    /// Continue/mutate the matched session in place.
    Mutate,
    /// Fork a new session from a shared prefix anchor / checkpoint so the original session stays intact.
    NewFromPrefix,
    /// Start a brand new session from token 0.
    ColdStart,
}

/// Result of `PrefixCacheManager::prepare_prompt`.
#[derive(Debug)]
pub struct PreparePlan {
    pub session_id: SessionId,
    /// Number of prompt tokens already absorbed into live engine state.
    pub start_pos: usize,
    /// If `start_pos == prompt.len()` and saved boundary logits exist, prefill is skipped completely!
    pub saved_logits: Option<Vec<f32>>,
    pub state_kind: StateKind,
    pub lineage_action: LineageAction,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PrefixCacheStats {
    pub hits: usize,
    pub exact_retries: usize,
    pub misses: usize,
    pub total_cached_tokens: usize,
    pub evictions: usize,
    pub session_switches: usize,
    pub sessions_retained: usize,
    pub used_bytes: usize,
    pub budget_bytes: usize,
}

struct SessionEntry {
    id: SessionId,
    fingerprint: CacheContextFingerprint,
    /// Token lineage currently represented by this session.
    tokens: Vec<u32>,
    /// Full backing state when this session is parked in host RAM (`None` if currently live on GPU).
    parked_state: Option<EngineSnapshot>,
    /// Prompt-boundary checkpoints (ordered ascending by `pos`, carry boundary logits).
    prompt_checkpoints: Vec<EngineSnapshot>,
    /// Periodic prefix anchors (ordered ascending by `pos`, no logits).
    anchors: Vec<EngineSnapshot>,
    last_used: u64,
}

impl SessionEntry {
    fn total_bytes(&self) -> usize {
        let parked = self.parked_state.as_ref().map_or(0, EngineSnapshot::byte_size);
        let cps: usize = self
            .prompt_checkpoints
            .iter()
            .map(EngineSnapshot::byte_size)
            .sum();
        let ans: usize = self.anchors.iter().map(EngineSnapshot::byte_size).sum();
        let toks = self.tokens.len() * std::mem::size_of::<u32>();
        parked + cps + ans + toks
    }
}

/// Pure policy: compute longest common prefix length between two token slices.
pub fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Pure policy: select best usable rewind point inside a single session lineage.
pub fn best_rewind_point(
    prompt_len: usize,
    cached_len: usize,
    raw_lcp: usize,
    full_state_pos: Option<usize>,
    prompt_checkpoints: &[usize],
    anchors: &[usize],
) -> RewindPoint {
    // Continuing from the full backing state at cached_len wins when raw_lcp == cached_len
    // AND either we have more tokens to prefill OR this exact state carries boundary logits.
    if let Some(fpos) = full_state_pos {
        if cached_len > 0 && fpos == cached_len && raw_lcp == cached_len {
            if prompt_len > cached_len {
                return RewindPoint {
                    pos: cached_len,
                    kind: StateKind::Live,
                    has_logits: false,
                };
            }
            // Exact match at full state end: valid only if we also have logits (handled by caller/checkpoint).
            if prompt_checkpoints.contains(&cached_len) {
                return RewindPoint {
                    pos: cached_len,
                    kind: StateKind::PromptCheckpoint,
                    has_logits: true,
                };
            }
        }
    }

    // Newest prompt checkpoint <= raw_lcp. (A checkpoint carries logits, so pos == prompt_len is valid!)
    let best_cp = prompt_checkpoints
        .iter()
        .copied()
        .filter(|&p| p > 0 && p <= raw_lcp)
        .max();

    // Newest anchor strictly < prompt_len (anchors have no boundary logits, so at least 1 token must be prefilled).
    let best_an = anchors
        .iter()
        .copied()
        .filter(|&p| p > 0 && p <= raw_lcp && p < prompt_len)
        .max();

    match (best_cp, best_an) {
        (Some(cp), Some(an)) => {
            if cp >= an {
                RewindPoint {
                    pos: cp,
                    kind: StateKind::PromptCheckpoint,
                    has_logits: cp == prompt_len,
                }
            } else {
                RewindPoint {
                    pos: an,
                    kind: StateKind::PrefixAnchor,
                    has_logits: false,
                }
            }
        }
        (Some(cp), None) => RewindPoint {
            pos: cp,
            kind: StateKind::PromptCheckpoint,
            has_logits: cp == prompt_len,
        },
        (None, Some(an)) => RewindPoint {
            pos: an,
            kind: StateKind::PrefixAnchor,
            has_logits: false,
        },
        (None, None) => RewindPoint {
            pos: 0,
            kind: StateKind::Cold,
            has_logits: false,
        },
    }
}

/// Pure policy: classify whether a rewind point mutates the session or forks a new lineage.
pub fn classify_lineage(point: RewindPoint, raw_lcp: usize, cached_len: usize) -> LineageAction {
    match point.kind {
        StateKind::Cold => LineageAction::ColdStart,
        StateKind::Live => LineageAction::Mutate,
        StateKind::PromptCheckpoint => {
            if point.has_logits || raw_lcp == cached_len {
                LineageAction::Mutate
            } else {
                // Branching off an earlier turn or tool-call boundary: mutate if same conversation,
                // or fork if shared prefix with substantial divergent history.
                LineageAction::Mutate
            }
        }
        StateKind::PrefixAnchor => LineageAction::NewFromPrefix,
    }
}

pub struct PrefixCacheManager {
    cfg: PrefixCacheConfig,
    base_fingerprint: CacheContextFingerprint,
    fingerprint: CacheContextFingerprint,
    sessions: Vec<SessionEntry>,
    active_id: Option<SessionId>,
    next_id: SessionId,
    clock: u64,
    stats: PrefixCacheStats,
}

impl PrefixCacheManager {
    pub fn new(cfg: PrefixCacheConfig, fingerprint: CacheContextFingerprint) -> Self {
        let budget = cfg.budget_bytes;
        Self {
            cfg,
            base_fingerprint: fingerprint.clone(),
            fingerprint,
            sessions: Vec::new(),
            active_id: None,
            next_id: 1,
            clock: 0,
            stats: PrefixCacheStats {
                budget_bytes: budget,
                ..Default::default()
            },
        }
    }

    /// Scope subsequent lookups/inserts to the active overlay combination so different overlays
    /// retain independent warm prefix caches without ever cross-contaminating KV/GDN states.
    pub fn set_overlay_tag(&mut self, tag: &str) {
        self.fingerprint = self.base_fingerprint.with_overlay_tag(tag);
    }

    pub fn enabled(&self) -> bool {
        self.cfg.max_sessions > 0 && self.cfg.budget_bytes > 0
    }

    pub fn anchor_stride(&self) -> usize {
        self.cfg.anchor_stride
    }

    pub fn used_bytes(&self) -> usize {
        self.sessions.iter().map(SessionEntry::total_bytes).sum()
    }

    pub fn stats(&self) -> PrefixCacheStats {
        let mut s = self.stats.clone();
        s.sessions_retained = self.sessions.len();
        s.used_bytes = self.used_bytes();
        s.budget_bytes = self.cfg.budget_bytes;
        s
    }

    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }

    /// Select the best cached session / rewind point for `prompt`, park the previously active
    /// session into host RAM if switching lineages, and restore the chosen snapshot onto `engine`.
    pub fn prepare_prompt<E: InferenceEngine>(
        &mut self,
        engine: &mut E,
        prompt: &[u32],
    ) -> Result<PreparePlan> {
        let now = self.tick();

        // Evaluate every compatible session.
        let mut best: Option<(usize, SessionId, RewindPoint, usize, bool, u64)> = None;
        for (idx, s) in self.sessions.iter().enumerate() {
            if s.fingerprint != self.fingerprint {
                continue;
            }
            let lcp = longest_common_prefix(&s.tokens, prompt);
            let is_active = self.active_id == Some(s.id);
            let full_pos = if is_active || s.parked_state.is_some() {
                Some(s.tokens.len())
            } else {
                None
            };
            let cp_pos: Vec<usize> = s.prompt_checkpoints.iter().map(|c| c.pos).collect();
            let an_pos: Vec<usize> = s.anchors.iter().map(|a| a.pos).collect();
            let pt = best_rewind_point(
                prompt.len(),
                s.tokens.len(),
                lcp,
                full_pos,
                &cp_pos,
                &an_pos,
            );
            if pt.kind == StateKind::Cold {
                continue;
            }
            let cand = (idx, s.id, pt, lcp, is_active, s.last_used);
            let better = match best {
                None => true,
                Some((_, bid, bpt, _, b_active, b_used)) => {
                    (pt.pos, pt.has_logits, is_active, s.last_used, std::cmp::Reverse(s.id))
                        > (bpt.pos, bpt.has_logits, b_active, b_used, std::cmp::Reverse(bid))
                }
            };
            if better {
                best = Some(cand);
            }
        }

        let Some((match_idx, match_id, point, raw_lcp, is_active, _)) = best else {
            // Cold start: park current active session (if any), reset GPU, create new lineage.
            self.park_active_if_needed(engine, None)?;
            engine.reset()?;
            let sid = self.create_session(now);
            self.active_id = Some(sid);
            self.stats.misses += 1;
            return Ok(PreparePlan {
                session_id: sid,
                start_pos: 0,
                saved_logits: None,
                state_kind: StateKind::Cold,
                lineage_action: LineageAction::ColdStart,
            });
        };

        let cached_len = self.sessions[match_idx].tokens.len();
        let action = classify_lineage(point, raw_lcp, cached_len);
        self.stats.hits += 1;
        self.stats.total_cached_tokens += point.pos;
        if point.has_logits && point.pos == prompt.len() {
            self.stats.exact_retries += 1;
        }

        // Fast path: matched session is already live on GPU at exact end (`StateKind::Live`).
        if is_active && point.kind == StateKind::Live {
            self.sessions[match_idx].last_used = now;
            return Ok(PreparePlan {
                session_id: match_id,
                start_pos: point.pos,
                saved_logits: None,
                state_kind: StateKind::Live,
                lineage_action: LineageAction::Mutate,
            });
        }

        // If switching away from a different active session, park its live state into host RAM first.
        if !is_active {
            self.park_active_if_needed(engine, Some(match_id))?;
            self.stats.session_switches += 1;
        }

        // Re-locate `match_id` in case parking evicted other sessions.
        let idx = self
            .sessions
            .iter()
            .position(|s| s.id == match_id)
            .ok_or_else(|| anyhow::anyhow!("matched session disappeared during parking"))?;

        match action {
            LineageAction::Mutate => {
                let snap = match point.kind {
                    StateKind::Live => self.sessions[idx]
                        .parked_state
                        .take()
                        .ok_or_else(|| anyhow::anyhow!("missing parked state for live restore"))?,
                    StateKind::PromptCheckpoint => self.sessions[idx]
                        .prompt_checkpoints
                        .iter()
                        .find(|c| c.pos == point.pos)
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("missing checkpoint at {}", point.pos))?,
                    StateKind::PrefixAnchor => self.sessions[idx]
                        .anchors
                        .iter()
                        .find(|a| a.pos == point.pos)
                        .cloned()
                        .ok_or_else(|| anyhow::anyhow!("missing anchor at {}", point.pos))?,
                    StateKind::Cold => unreachable!(),
                };
                let restored_logits = engine.restore_state(&snap)?;
                // Drop checkpoints/anchors beyond divergence point.
                self.sessions[idx]
                    .prompt_checkpoints
                    .retain(|c| c.pos <= point.pos);
                self.sessions[idx].anchors.retain(|a| a.pos <= point.pos);
                self.sessions[idx].tokens.truncate(point.pos);
                self.sessions[idx].parked_state = None;
                self.sessions[idx].last_used = now;
                self.active_id = Some(match_id);

                let saved_logits = if point.has_logits && point.pos == prompt.len() {
                    restored_logits
                } else {
                    None
                };

                Ok(PreparePlan {
                    session_id: match_id,
                    start_pos: point.pos,
                    saved_logits,
                    state_kind: point.kind,
                    lineage_action: LineageAction::Mutate,
                })
            }
            LineageAction::NewFromPrefix => {
                // Fork a new session from the shared prefix anchor while preserving the source session!
                let snap = self.sessions[idx]
                    .anchors
                    .iter()
                    .find(|a| a.pos == point.pos)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("missing anchor at {}", point.pos))?;
                let prefix_tokens = self.sessions[idx].tokens[..point.pos].to_vec();
                self.sessions[idx].last_used = now;
                let _ = engine.restore_state(&snap)?;

                let new_sid = self.create_session(now);
                if let Some(entry) = self.sessions.iter_mut().find(|s| s.id == new_sid) {
                    entry.tokens = prefix_tokens;
                    entry.anchors.push(snap);
                }
                self.active_id = Some(new_sid);

                Ok(PreparePlan {
                    session_id: new_sid,
                    start_pos: point.pos,
                    saved_logits: None,
                    state_kind: StateKind::PrefixAnchor,
                    lineage_action: LineageAction::NewFromPrefix,
                })
            }
            LineageAction::ColdStart => unreachable!(),
        }
    }

    /// Capture a prompt-boundary checkpoint (GDN FP16 state + QSA KV/Indexer K + boundary logits).
    pub fn record_prompt_checkpoint<E: InferenceEngine>(
        &mut self,
        engine: &mut E,
        session_id: SessionId,
        prompt: &[u32],
        logits: Vec<f32>,
    ) -> Result<()> {
        if !self.enabled() || self.cfg.max_prompt_checkpoints == 0 {
            return Ok(());
        }
        let mut snap = engine.snapshot_state(false)?;
        snap.pos = prompt.len();
        snap.logits = Some(logits);
        let needed = snap.byte_size();
        if !self.ensure_budget(needed, Some(session_id)) {
            return Ok(());
        }
        if let Some(entry) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            entry.tokens = prompt.to_vec();
            if entry
                .prompt_checkpoints
                .last()
                .is_some_and(|c| c.pos == snap.pos)
            {
                entry.prompt_checkpoints.pop();
            }
            entry.prompt_checkpoints.push(snap);
            while entry.prompt_checkpoints.len() > self.cfg.max_prompt_checkpoints {
                entry.prompt_checkpoints.remove(0);
            }
        }
        Ok(())
    }

    /// Capture a lightweight periodic prefix anchor (no logits) at block boundary `pos`.
    pub fn record_anchor<E: InferenceEngine>(
        &mut self,
        engine: &mut E,
        session_id: SessionId,
        pos: usize,
    ) -> Result<()> {
        if !self.enabled() || self.cfg.max_anchors == 0 {
            return Ok(());
        }
        let can_add = self
            .sessions
            .iter()
            .find(|s| s.id == session_id)
            .is_some_and(|s| {
                s.anchors.len() < self.cfg.max_anchors && !s.anchors.iter().any(|a| a.pos == pos)
            });
        if !can_add {
            return Ok(());
        }
        let mut snap = engine.snapshot_state(false)?;
        snap.pos = pos;
        snap.logits = None;
        if !self.ensure_budget(snap.byte_size(), Some(session_id)) {
            return Ok(());
        }
        if let Some(entry) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            entry.anchors.push(snap);
        }
        Ok(())
    }

    /// Update the active session's full token sequence after decoding completes.
    pub fn finish_active_session(&mut self, session_id: SessionId, full_tokens: Vec<u32>) {
        let now = self.tick();
        if let Some(entry) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            entry.tokens = full_tokens;
            entry.last_used = now;
        }
    }

    fn park_active_if_needed<E: InferenceEngine>(
        &mut self,
        engine: &mut E,
        protected: Option<SessionId>,
    ) -> Result<()> {
        let Some(active_id) = self.active_id else {
            return Ok(());
        };
        let has_tokens = self
            .sessions
            .iter()
            .find(|s| s.id == active_id)
            .is_some_and(|s| !s.tokens.is_empty());
        if !has_tokens {
            return Ok(());
        }
        let snap = engine.snapshot_state(false)?;
        let needed = snap.byte_size();
        if self.ensure_budget(needed, protected.or(Some(active_id))) {
            if let Some(entry) = self.sessions.iter_mut().find(|s| s.id == active_id) {
                entry.parked_state = Some(snap);
            }
        }
        Ok(())
    }

    fn create_session(&mut self, now: u64) -> SessionId {
        // Evict LRU non-active session if at session count limit.
        while self.sessions.len() >= self.cfg.max_sessions {
            if !self.evict_one_lru(None) {
                break;
            }
        }
        let id = self.next_id;
        self.next_id += 1;
        self.sessions.push(SessionEntry {
            id,
            fingerprint: self.fingerprint.clone(),
            tokens: Vec::new(),
            parked_state: None,
            prompt_checkpoints: Vec::new(),
            anchors: Vec::new(),
            last_used: now,
        });
        id
    }

    /// Ensure `extra_bytes` fits inside `cfg.budget_bytes`, evicting LRU non-protected sessions.
    fn ensure_budget(&mut self, extra_bytes: usize, protected: Option<SessionId>) -> bool {
        if extra_bytes > self.cfg.budget_bytes {
            return false;
        }
        while self.used_bytes().saturating_add(extra_bytes) > self.cfg.budget_bytes {
            if !self.evict_one_lru(protected) {
                // Also try dropping oldest checkpoints on non-protected or protected session if needed.
                if let Some(pid) = protected {
                    if let Some(e) = self.sessions.iter_mut().find(|s| s.id == pid) {
                        if e.prompt_checkpoints.len() > 1 {
                            e.prompt_checkpoints.remove(0);
                            continue;
                        }
                    }
                }
                return false;
            }
        }
        true
    }

    fn evict_one_lru(&mut self, protected: Option<SessionId>) -> bool {
        let victim = self
            .sessions
            .iter()
            .enumerate()
            .filter(|(_, s)| Some(s.id) != protected && Some(s.id) != self.active_id)
            .min_by_key(|(_, s)| (s.last_used, s.id))
            .map(|(idx, _)| idx);

        let Some(idx) = victim else {
            return false;
        };
        let evicted = self.sessions.remove(idx);
        self.stats.evictions += 1;
        tracing::debug!(
            session_id = evicted.id,
            freed_bytes = evicted.total_bytes(),
            "evicted LRU prefix cache session"
        );
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockEngine, MockEngineConfig};

    fn test_engine() -> MockEngine {
        MockEngine::new(MockEngineConfig {
            vocab_size: 256,
            gdn_state_bytes: 256,
            qsa_bytes_per_token: 8,
            ..Default::default()
        })
    }

    #[test]
    fn multi_turn_and_exact_retry_reuse_cached_prefix() {
        let mut eng = test_engine();
        let cfg = PrefixCacheConfig {
            max_sessions: 4,
            budget_bytes: 1024 * 1024,
            max_prompt_checkpoints: 4,
            max_anchors: 4,
            anchor_stride: 16,
        };
        let mut cache = PrefixCacheManager::new(cfg, CacheContextFingerprint::mock());

        // Turn 1: cold start
        let p1: Vec<u32> = (1..=32).collect();
        let plan1 = cache.prepare_prompt(&mut eng, &p1).unwrap();
        assert_eq!(plan1.start_pos, 0);
        assert_eq!(plan1.state_kind, StateKind::Cold);
        let logits1 = eng.prefill(&p1, &[]).unwrap();
        cache
            .record_prompt_checkpoint(&mut eng, plan1.session_id, &p1, logits1.clone())
            .unwrap();
        let mut seq1 = p1.clone();
        let _ = eng.decode(99).unwrap();
        seq1.push(99);
        cache.finish_active_session(plan1.session_id, seq1.clone());

        // Exact retry of Turn 1 prompt: restores prompt checkpoint with boundary logits -> 0 prefill!
        let retry = cache.prepare_prompt(&mut eng, &p1).unwrap();
        assert_eq!(retry.start_pos, p1.len());
        assert_eq!(retry.state_kind, StateKind::PromptCheckpoint);
        assert_eq!(retry.saved_logits.as_deref(), Some(logits1.as_slice()));
        assert_eq!(cache.stats().exact_retries, 1);

        // Turn 2 extending Turn 1: continues from live/checkpoint without re-prefilling p1
        let mut p2 = p1.clone();
        p2.extend_from_slice(&[50, 51, 52]);
        let plan2 = cache.prepare_prompt(&mut eng, &p2).unwrap();
        assert_eq!(plan2.start_pos, p1.len());
    }

    #[test]
    fn multi_session_a_b_a_parks_and_restores_cleanly() {
        let mut eng = test_engine();
        let cfg = PrefixCacheConfig {
            max_sessions: 3,
            budget_bytes: 1024 * 1024,
            max_prompt_checkpoints: 4,
            max_anchors: 4,
            anchor_stride: 8,
        };
        let mut cache = PrefixCacheManager::new(cfg, CacheContextFingerprint::mock());

        // Session A
        let pa: Vec<u32> = (10..30).collect();
        let plan_a = cache.prepare_prompt(&mut eng, &pa).unwrap();
        let la = eng.prefill(&pa, &[]).unwrap();
        cache
            .record_prompt_checkpoint(&mut eng, plan_a.session_id, &pa, la)
            .unwrap();
        cache.finish_active_session(plan_a.session_id, pa.clone());

        // Session B (completely disjoint prompt) -> parks Session A in host RAM
        let pb: Vec<u32> = (100..120).collect();
        let plan_b = cache.prepare_prompt(&mut eng, &pb).unwrap();
        assert_eq!(plan_b.start_pos, 0);
        assert_ne!(plan_b.session_id, plan_a.session_id);
        let lb = eng.prefill(&pb, &[]).unwrap();
        cache
            .record_prompt_checkpoint(&mut eng, plan_b.session_id, &pb, lb)
            .unwrap();
        cache.finish_active_session(plan_b.session_id, pb.clone());

        // Return to Session A (extended) -> restores parked Session A from host RAM!
        let mut pa2 = pa.clone();
        pa2.extend_from_slice(&[31, 32, 33]);
        let plan_a2 = cache.prepare_prompt(&mut eng, &pa2).unwrap();
        assert_eq!(plan_a2.session_id, plan_a.session_id);
        assert_eq!(plan_a2.start_pos, pa.len());
        assert_eq!(plan_a2.state_kind, StateKind::Live);
        assert!(cache.stats().session_switches >= 1);
    }

    #[test]
    fn shared_prefix_anchor_serves_independent_agent_without_clobbering_original() {
        let mut eng = test_engine();
        let cfg = PrefixCacheConfig {
            max_sessions: 4,
            budget_bytes: 1024 * 1024,
            max_prompt_checkpoints: 4,
            max_anchors: 8,
            anchor_stride: 16,
        };
        let mut cache = PrefixCacheManager::new(cfg, CacheContextFingerprint::mock());

        // Agent 1: shared 20-token system prefix + agent1 tail; anchor saved at pos=16.
        let mut p1: Vec<u32> = (1..=20).collect();
        p1.extend_from_slice(&[201, 202, 203, 204]);
        let plan1 = cache.prepare_prompt(&mut eng, &p1).unwrap();
        let _ = eng.prefill(&p1[..16], &[]).unwrap();
        cache.record_anchor(&mut eng, plan1.session_id, 16).unwrap();
        let l1 = eng.prefill(&p1[16..], &[]).unwrap();
        cache
            .record_prompt_checkpoint(&mut eng, plan1.session_id, &p1, l1)
            .unwrap();
        cache.finish_active_session(plan1.session_id, p1.clone());

        // Agent 2: shares first 20 tokens, diverges at 21 -> hits anchor at pos=16 and forks!
        let mut p2: Vec<u32> = (1..=20).collect();
        p2.extend_from_slice(&[250, 251, 252, 253]);
        let plan2 = cache.prepare_prompt(&mut eng, &p2).unwrap();
        assert_eq!(plan2.start_pos, 16);
        assert_eq!(plan2.state_kind, StateKind::PrefixAnchor);
        assert_eq!(plan2.lineage_action, LineageAction::NewFromPrefix);
        assert_ne!(plan2.session_id, plan1.session_id);
        assert_eq!(cache.stats().sessions_retained, 2);
    }

    #[test]
    fn lru_evicts_when_session_limit_or_budget_reached() {
        let mut eng = test_engine();
        let cfg = PrefixCacheConfig {
            max_sessions: 2,
            budget_bytes: 64 * 1024,
            max_prompt_checkpoints: 2,
            max_anchors: 2,
            anchor_stride: 0,
        };
        let mut cache = PrefixCacheManager::new(cfg, CacheContextFingerprint::mock());

        for base in [10u32, 50, 90] {
            let p: Vec<u32> = (base..base + 10).collect();
            let plan = cache.prepare_prompt(&mut eng, &p).unwrap();
            let l = eng.prefill(&p, &[]).unwrap();
            cache
                .record_prompt_checkpoint(&mut eng, plan.session_id, &p, l)
                .unwrap();
            cache.finish_active_session(plan.session_id, p);
        }
        assert_eq!(cache.stats().sessions_retained, 2);
        assert_eq!(cache.stats().evictions, 1);
    }
}
