//! Deterministic `MockEngine` implementing `InferenceEngine` for fast CPU-only testing of
//! HTTP routes, streaming SSE, tool calls, reasoning split, prefix cache, eval, and bench.

use std::collections::VecDeque;

use anyhow::Result;

use crate::engine::{EngineSnapshot, EngineStats, ImageInput, InferenceEngine, SpecMode, SpecStepOut};
use crate::sample::Sampler;

/// Configuration for `MockEngine`.
#[derive(Debug, Clone)]
pub struct MockEngineConfig {
    pub vocab_size: usize,
    pub context_limit: usize,
    pub supports_vision: bool,
    pub spec_mode: SpecMode,
    /// Simulated GDN FP16 state size per snapshot (bytes). Small default for fast unit tests.
    pub gdn_state_bytes: usize,
    /// Simulated QSA KV+Indexer state bytes per token in context.
    pub qsa_bytes_per_token: usize,
    /// Scripted replies popped in FIFO order when non-empty. Each reply is a sequence of token IDs
    /// emitted deterministically on successive decode steps.
    pub scripted_replies: VecDeque<Vec<u32>>,
    /// Simulated per-step draft acceptance count when `spec_mode != None`.
    pub mock_spec_accept: usize,
}

impl Default for MockEngineConfig {
    fn default() -> Self {
        Self {
            vocab_size: 4096,
            context_limit: 262_144,
            supports_vision: false,
            spec_mode: SpecMode::None,
            gdn_state_bytes: 1024,
            qsa_bytes_per_token: 32,
            scripted_replies: VecDeque::new(),
            mock_spec_accept: 3,
        }
    }
}

/// Deterministic stateful mock engine that maintains exact token history, simulates GDN + QSA
/// state snapshots/restores, and produces reproducible logits.
pub struct MockEngine {
    cfg: MockEngineConfig,
    /// Tokens currently absorbed into the engine's live state.
    history: Vec<u32>,
    /// Current rolling hash representing live GDN+QSA state.
    state_hash: u64,
    /// Last computed logits (matching `history.len()`).
    last_logits: Option<Vec<f32>>,
    /// Active scripted token sequence for the current response (if any).
    active_script: Vec<u32>,
    script_cursor: usize,
    /// True once at least one `decode` has run under the current `active_script`.
    in_decode: bool,
    /// Counters for verification & telemetry.
    pub total_prefill_calls: usize,
    pub total_prefill_tokens: usize,
    pub total_decode_calls: usize,
    pub total_snapshots: usize,
    pub total_restores: usize,
    stats: EngineStats,
}

impl MockEngine {
    pub fn new(cfg: MockEngineConfig) -> Self {
        let max_ctx = cfg.context_limit;
        Self {
            cfg,
            history: Vec::new(),
            state_hash: 0xcbf2_9ce4_8422_2325,
            last_logits: None,
            active_script: Vec::new(),
            script_cursor: 0,
            in_decode: false,
            total_prefill_calls: 0,
            total_prefill_tokens: 0,
            total_decode_calls: 0,
            total_snapshots: 0,
            total_restores: 0,
            stats: EngineStats {
                max_ctx,
                gpu0_vram_used_mb: 12_400.0,
                gpu1_vram_used_mb: 11_800.0,
                ..Default::default()
            },
        }
    }

    pub fn with_scripted_replies(replies: Vec<Vec<u32>>) -> Self {
        let mut cfg = MockEngineConfig::default();
        cfg.scripted_replies = replies.into();
        Self::new(cfg)
    }

    /// Push another scripted reply (useful in tests).
    pub fn push_reply(&mut self, tokens: Vec<u32>) {
        self.cfg.scripted_replies.push_back(tokens);
    }

    fn absorb(&mut self, token: u32) {
        self.history.push(token);
        self.state_hash ^= token as u64;
        self.state_hash = self.state_hash.wrapping_mul(0x0000_0100_0000_01b3);
        self.stats.kv_pos = self.history.len();
    }

    /// Build deterministic logits given the current `state_hash` (or active scripted token).
    fn compute_logits(&mut self) -> Vec<f32> {
        let vocab = self.cfg.vocab_size;
        let mut logits = vec![-6.0f32; vocab];

        if self.script_cursor < self.active_script.len() {
            let target = (self.active_script[self.script_cursor] as usize).min(vocab - 1);
            // Make target overwhelmingly top-1 while keeping nearby tokens plausible.
            logits[target] = 12.0;
            logits[(target + 1) % vocab] = 1.0;
            logits[(target + 2) % vocab] = 0.0;
            self.last_logits = Some(logits.clone());
            return logits;
        }

        // Deterministic hash-derived distribution over non-special token IDs [16 .. vocab.min(2048)).
        let span = vocab.min(2048).saturating_sub(16).max(1);
        let h = self.state_hash;
        let top0 = 16 + ((h as usize) % span);
        let top1 = 16 + (((h >> 17) as usize) % span);
        let top2 = 16 + (((h >> 33) as usize) % span);
        let top3 = 16 + (((h >> 49) as usize) % span);
        logits[top0] = 6.0;
        logits[top1] = 4.2;
        logits[top2] = 2.8;
        logits[top3] = 1.5;
        self.last_logits = Some(logits.clone());
        logits
    }

    fn begin_next_script_if_needed(&mut self) {
        if self.active_script.is_empty() || self.in_decode {
            if let Some(next) = self.cfg.scripted_replies.pop_front() {
                self.active_script = next;
                self.script_cursor = 0;
                self.in_decode = false;
            } else if self.in_decode {
                self.active_script.clear();
                self.script_cursor = 0;
                self.in_decode = false;
            }
        }
    }
}

impl InferenceEngine for MockEngine {
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    fn context_limit(&self) -> usize {
        self.cfg.context_limit
    }

    fn supports_vision(&self) -> bool {
        self.cfg.supports_vision
    }

    fn spec_mode(&self) -> SpecMode {
        self.cfg.spec_mode
    }

    fn reset(&mut self) -> Result<()> {
        self.history.clear();
        self.state_hash = 0xcbf2_9ce4_8422_2325;
        self.last_logits = None;
        self.stats.kv_pos = 0;
        Ok(())
    }

    fn prefill(&mut self, tokens: &[u32], images: &[ImageInput]) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            anyhow::bail!("MockEngine::prefill requires at least one token");
        }
        if !images.is_empty() && !self.cfg.supports_vision {
            anyhow::bail!("vision encoder is not loaded");
        }
        if self.history.len() + tokens.len() > self.cfg.context_limit {
            anyhow::bail!(
                "prompt length {} exceeds context limit {}",
                self.history.len() + tokens.len(),
                self.cfg.context_limit
            );
        }
        let t0 = std::time::Instant::now();
        for img in images {
            let encoded = self.encode_image(img)?;
            for &b in encoded.iter().take(16) {
                self.state_hash ^= b as u64;
                self.state_hash = self.state_hash.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        for &tok in tokens {
            self.absorb(tok);
        }
        self.total_prefill_calls += 1;
        self.total_prefill_tokens += tokens.len();
        self.stats.prefill_tokens += tokens.len();
        self.begin_next_script_if_needed();
        let logits = self.compute_logits();
        self.stats.prefill_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(logits)
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        if self.history.len() + 1 > self.cfg.context_limit {
            anyhow::bail!("context limit {} exceeded", self.cfg.context_limit);
        }
        let t0 = std::time::Instant::now();
        self.absorb(token);
        if !self.active_script.is_empty() {
            self.in_decode = true;
            self.script_cursor = self.script_cursor.saturating_add(1);
        }
        self.total_decode_calls += 1;
        self.stats.decode_tokens += 1;
        let logits = self.compute_logits();
        self.stats.decode_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(logits)
    }

    fn spec_step(
        &mut self,
        last_token: u32,
        max_draft: usize,
        sampler: &mut Sampler,
    ) -> Result<SpecStepOut> {
        let t0 = std::time::Instant::now();
        let draft_k = max_draft.max(1);
        let accepted_draft = if self.cfg.spec_mode == SpecMode::None {
            0
        } else {
            self.cfg.mock_spec_accept.min(draft_k.saturating_sub(1))
        };
        let emit_count = (accepted_draft + 1).min(draft_k);

        let mut tokens = Vec::with_capacity(emit_count);
        let mut cur = last_token;
        for _ in 0..emit_count {
            let logits = self.decode(cur)?;
            let next = sampler.sample(&logits);
            tokens.push(next);
            cur = next;
        }

        let gpu0_wait_us = 24.2 * 40.0 * 0.15;
        let gpu1_wait_us = 24.2 * 40.0 * 0.10;
        self.stats.spec_steps += 1;
        self.stats.spec_drafted += draft_k;
        self.stats.spec_accepted_draft += accepted_draft;
        self.stats.gpu0_wait_us += gpu0_wait_us;
        self.stats.gpu1_wait_us += gpu1_wait_us;
        self.stats.decode_ms += t0.elapsed().as_secs_f64() * 1e3;

        Ok(SpecStepOut {
            tokens,
            drafted: draft_k,
            accepted_draft,
            gpu0_wait_us,
            gpu1_wait_us,
        })
    }

    fn snapshot_state(&mut self, include_logits: bool) -> Result<EngineSnapshot> {
        self.total_snapshots += 1;
        let mut gdn_state = vec![0u8; self.cfg.gdn_state_bytes.max(16)];
        gdn_state[0..8].copy_from_slice(&self.state_hash.to_le_bytes());
        gdn_state[8..16].copy_from_slice(&(self.history.len() as u64).to_le_bytes());

        let qsa_len = (self.history.len() * self.cfg.qsa_bytes_per_token).max(8);
        let mut qsa_kv_state = vec![0u8; qsa_len];
        for (i, &tok) in self.history.iter().enumerate() {
            let off = i * 4;
            if off + 4 <= qsa_kv_state.len() {
                qsa_kv_state[off..off + 4].copy_from_slice(&tok.to_le_bytes());
            }
        }

        Ok(EngineSnapshot {
            pos: self.history.len(),
            gdn_state,
            qsa_kv_state,
            logits: if include_logits {
                self.last_logits.clone()
            } else {
                None
            },
        })
    }

    fn restore_state(&mut self, snap: &EngineSnapshot) -> Result<Option<Vec<f32>>> {
        if snap.gdn_state.len() < 16 {
            anyhow::bail!("corrupted mock GDN state snapshot");
        }
        self.total_restores += 1;
        self.state_hash = u64::from_le_bytes(snap.gdn_state[0..8].try_into().unwrap());
        let saved_pos = u64::from_le_bytes(snap.gdn_state[8..16].try_into().unwrap()) as usize;
        if saved_pos != snap.pos {
            anyhow::bail!("mock snapshot pos mismatch: {saved_pos} vs {}", snap.pos);
        }
        self.history.clear();
        for i in 0..snap.pos {
            let off = i * 4;
            let tok = if off + 4 <= snap.qsa_kv_state.len() {
                u32::from_le_bytes(snap.qsa_kv_state[off..off + 4].try_into().unwrap())
            } else {
                0
            };
            self.history.push(tok);
        }
        self.stats.kv_pos = self.history.len();
        self.last_logits = snap.logits.clone();
        if snap.logits.is_some() {
            self.begin_next_script_if_needed();
        }
        Ok(snap.logits.clone())
    }

    fn encode_image(&mut self, image: &ImageInput) -> Result<Vec<u8>> {
        if !self.cfg.supports_vision {
            anyhow::bail!("vision encoder is not loaded");
        }
        // Return a deterministic 32-byte digest representing encoded visual patch embeddings.
        let mut h = 0x811c_9dc5u64;
        for &b in &image.bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0100_0193);
        }
        let mut out = vec![0u8; 32];
        for chunk in out.chunks_mut(8) {
            chunk.copy_from_slice(&h.to_le_bytes());
            h = h.rotate_left(13) ^ 0x9e37_79b9_7f4a_7c15;
        }
        Ok(out)
    }

    fn image_pad_token_id(&self) -> u32 {
        265
    }

    fn stats(&self) -> EngineStats {
        self.stats.clone()
    }
}
