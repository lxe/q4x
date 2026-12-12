//! Clean engine abstraction (`InferenceEngine`) and single-OS-thread engine worker (`EngineHandle`).
//!
//! GPU contexts are thread-bound; `EngineHandle` runs the engine and its multi-session hybrid
//! prefix cache on one dedicated OS thread while HTTP handlers submit jobs over a channel.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc as std_mpsc;
use std::time::{Duration, Instant};

use anyhow::Result;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::prefix_cache::{CacheContextFingerprint, PrefixCacheConfig, PrefixCacheManager};
use crate::sample::{Sampler, SamplingParams};

/// Raw image payload passed into `InferenceEngine::encode_image` / `prefill`.
#[derive(Debug, Clone)]
pub struct ImageInput {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    /// Optional placeholder token offset in the prompt where this image's visual embeddings bind.
    pub token_offset: Option<usize>,
}

/// Hybrid GDN + QSA KV/Indexer state snapshot owned in host RAM for prefix caching.
#[derive(Debug, Clone, Default)]
pub struct EngineSnapshot {
    /// Sequence position (number of tokens absorbed into this snapshot).
    pub pos: usize,
    /// FP16 Gated DeltaNet recurrent + conv1d state across the 30 linear attention layers (~32.9 MB).
    pub gdn_state: Vec<u8>,
    /// Qwen Sparse Attention KV cache + 4-head MQA Indexer K across the 10 full attention layers.
    pub qsa_kv_state: Vec<u8>,
    /// Optional boundary logits (present on prompt checkpoints & live state for 0-prefill exact retries).
    pub logits: Option<Vec<f32>>,
}

impl EngineSnapshot {
    pub fn byte_size(&self) -> usize {
        self.gdn_state.len()
            + self.qsa_kv_state.len()
            + self
                .logits
                .as_ref()
                .map_or(0, |v| v.len() * std::mem::size_of::<f32>())
    }
}

/// Output of one speculative decoding step (`InferenceEngine::spec_step`).
#[derive(Debug, Clone, Default)]
pub struct SpecStepOut {
    /// Accepted tokens emitted by this step (always >= 1 unless error/empty).
    pub tokens: Vec<u32>,
    /// Number of draft tokens proposed in this step.
    pub drafted: usize,
    /// Number of draft tokens accepted (excluding the bonus/resampled token).
    pub accepted_draft: usize,
    /// Optional per-step GPU0 / GPU1 wait breakdown in microseconds.
    pub gpu0_wait_us: f64,
    pub gpu1_wait_us: f64,
}

/// Speculative decoding backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SpecMode {
    None,
    Dflash2,
    Mtp,
    Lookup,
}

impl SpecMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Dflash2 => "dflash2",
            Self::Mtp => "mtp",
            Self::Lookup => "lookup",
        }
    }
}

/// Dual-GPU or single-GPU execution topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Topology {
    ExpertSplit,
    Pp2,
    Single,
}

impl Topology {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ExpertSplit => "expert-split",
            Self::Pp2 => "pp2",
            Self::Single => "single",
        }
    }
}

/// Telemetry reported by an `InferenceEngine`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineStats {
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub decode_tokens: usize,
    pub decode_ms: f64,
    pub spec_steps: usize,
    pub spec_drafted: usize,
    pub spec_accepted_draft: usize,
    pub burst_steps: usize,
    pub burst_drafted: usize,
    pub burst_accepted: usize,
    pub gpu0_wait_us: f64,
    pub gpu1_wait_us: f64,
    pub gpu0_vram_used_mb: f64,
    pub gpu1_vram_used_mb: f64,
    pub kv_pos: usize,
    pub max_ctx: usize,
}

impl EngineStats {
    pub fn mean_accepted_per_step(&self) -> f64 {
        if self.spec_steps == 0 {
            1.0
        } else {
            (self.spec_accepted_draft + self.spec_steps) as f64 / self.spec_steps as f64
        }
    }

    pub fn draft_acceptance_rate(&self) -> f64 {
        if self.spec_drafted == 0 {
            0.0
        } else {
            self.spec_accepted_draft as f64 / self.spec_drafted as f64
        }
    }
}

/// Core inference engine contract implemented by `MockEngine` and bridged to `q4x-cuda::Q4xEngine`.
pub trait InferenceEngine: Send {
    /// Vocabulary size (248,320 for Qwen4-35B-A3B).
    fn vocab_size(&self) -> usize;

    /// Maximum supported context window.
    fn context_limit(&self) -> usize;

    /// Whether the vision encoder is available.
    fn supports_vision(&self) -> bool {
        false
    }

    /// Active speculative decoding mode configured on the engine.
    fn spec_mode(&self) -> SpecMode {
        SpecMode::None
    }

    /// Clear live GDN + QSA KV + Indexer state to position 0.
    fn reset(&mut self) -> Result<()>;

    /// Prefill `tokens` starting from the current live position and return logits for the last token.
    /// When `tokens` is empty, implementations should return an error.
    fn prefill(&mut self, tokens: &[u32], images: &[ImageInput]) -> Result<Vec<f32>>;

    /// Advance the live sequence by a single token and return next-token logits.
    fn decode(&mut self, token: u32) -> Result<Vec<f32>>;

    /// Fast greedy single-token decode (avoids 1 MB/tok D2H logit copy on GPU when sampling greedily).
    fn decode_greedy(&mut self, token: u32) -> Result<u32> {
        let logits = self.decode(token)?;
        Ok(crate::sample::argmax(&logits))
    }

    /// Run one speculative decode step starting from `last_token` (which has already been sampled
    /// from the prior logits, or is fed as the current token). Default implementation falls back to
    /// single-token `decode` + CPU `sampler.sample`.
    fn spec_step(
        &mut self,
        last_token: u32,
        _max_draft: usize,
        sampler: &mut Sampler,
    ) -> Result<SpecStepOut> {
        let logits = self.decode(last_token)?;
        let next = sampler.sample(&logits);
        Ok(SpecStepOut {
            tokens: vec![next],
            drafted: 0,
            accepted_draft: 0,
            gpu0_wait_us: 0.0,
            gpu1_wait_us: 0.0,
        })
    }

    /// Teacher-forced evaluation over `tokens`, invoking `on_pos(pos, logits)` for each position
    /// `0..tokens.len()` without materializing all `[seq_len, vocab]` logits in RAM at once.
    fn eval_logits_cb(
        &mut self,
        tokens: &[u32],
        on_pos: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        self.reset()?;
        for (pos, &tok) in tokens.iter().enumerate() {
            let logits = self.decode(tok)?;
            on_pos(pos, &logits)?;
        }
        Ok(())
    }

    /// Convenience wrapper collecting all per-position logits into a Vec (for small sequences / tests).
    fn eval_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        self.eval_logits_cb(tokens, &mut |_pos, logits| {
            out.push(logits.to_vec());
            Ok(())
        })?;
        Ok(out)
    }

    /// Snapshot live GDN FP16 recurrent+conv1d state + QSA KV+Indexer K into host RAM.
    fn snapshot_state(&mut self, include_logits: bool) -> Result<EngineSnapshot>;

    /// Restore a previously snapshotted state onto the device. Returns saved boundary logits if present.
    fn restore_state(&mut self, snap: &EngineSnapshot) -> Result<Option<Vec<f32>>>;

    /// Encode an image lazily (e.g. CPU-offloaded vision tower promoted to GPU0 on demand).
    fn encode_image(&mut self, _image: &ImageInput) -> Result<Vec<u8>> {
        anyhow::bail!("vision encoder is not loaded")
    }

    /// Return the expanded visual token count for each attached image (warming any vision cache).
    fn image_token_counts(&mut self, images: &[ImageInput]) -> Result<Vec<usize>> {
        Ok(vec![1; images.len()])
    }

    /// Token ID used as `<|image_pad|>` placeholder in prompts (248_056 for Qwen4).
    fn image_pad_token_id(&self) -> u32 {
        248_056
    }

    /// Update active runtime control-vector scale (`None` = server default, `Some(0.0)` = disabled).
    fn set_cvec_scale(&mut self, _scale: Option<f32>) -> Result<()> {
        Ok(())
    }

    /// Select active dense attention, `lm_head`, and/or writer-projection overlays for subsequent steps.
    fn set_overlays(
        &mut self,
        _attn: Option<&str>,
        _lm_head: Option<&str>,
        _writer: Option<&str>,
        _writer_scale: Option<f32>,
    ) -> Result<()> {
        Ok(())
    }

    /// Enable or disable Burst Speculative Editing for the active request (`None` = server default).
    fn set_burst_edit(&mut self, _enabled: Option<bool>) -> Result<()> {
        Ok(())
    }

    /// Install (or clear) an explicit per-request OpenAI `prediction` token buffer.
    fn set_prediction(&mut self, _tokens: Option<&[u32]>) -> Result<()> {
        Ok(())
    }

    /// Current engine telemetry & timing breakdown.
    fn stats(&self) -> EngineStats;
}

/// Active per-request overlay selection (dense attention + `lm_head` + writer-projection overlays).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct OverlaySelection {
    pub attn: Option<String>,
    pub lm_head: Option<String>,
    pub writer: Option<String>,
    pub writer_scale: Option<f32>,
}

impl OverlaySelection {
    pub fn cache_tag(&self) -> String {
        if self.attn.is_none() && self.lm_head.is_none() && self.writer.is_none() {
            return String::new();
        }
        let at = self.attn.as_deref().unwrap_or("");
        let lm = self.lm_head.as_deref().unwrap_or("");
        let wr = self.writer.as_deref().unwrap_or("");
        match self.writer_scale {
            Some(sc) => format!("at={at};lm={lm};wr={wr}:{sc:.4}"),
            None => format!("at={at};lm={lm};wr={wr}"),
        }
    }
}

/// Parameters for one generation request submitted to `EngineHandle`.
#[derive(Debug, Clone)]
pub struct GenParams {
    pub max_new: usize,
    pub sampling: SamplingParams,
    /// Token IDs that immediately stop generation (never emitted to the caller).
    pub stop_token_ids: Vec<u32>,
    /// Images attached to this prompt, in order.
    pub images: Arc<Vec<ImageInput>>,
    /// Max speculative draft tokens per step (0 = auto / disabled if engine spec_mode == None).
    pub max_draft: usize,
    /// Optional per-request runtime control-vector scale override (`None` = server default, `Some(0.0)` = off).
    pub cvec_scale: Option<f32>,
    /// Optional per-request `lm_head` + writer-projection overlays.
    pub overlays: OverlaySelection,
    /// Optional per-request Burst Speculative Editing toggle (`None` = server CLI default).
    pub burst_edit: Option<bool>,
    /// Optional per-request OpenAI `prediction` token buffer (sentinel-separated by `u32::MAX`).
    pub prediction: Option<Vec<u32>>,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            max_new: 4096,
            sampling: SamplingParams::qwen4_thinking(),
            stop_token_ids: Vec::new(),
            images: Arc::new(Vec::new()),
            max_draft: 127,
            cvec_scale: None,
            overlays: OverlaySelection::default(),
            burst_edit: None,
            prediction: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

/// Events streamed from the engine worker thread back to an async HTTP handler.
#[derive(Debug)]
pub enum EngineEvent {
    /// Prompt prefill finished; `cached_prompt_tokens` came from the hybrid prefix cache.
    Prefilled {
        cached_prompt_tokens: usize,
        prefill_ms: f64,
    },
    Token(u32),
    Done {
        finish: FinishReason,
        stats: EngineStats,
    },
    Error(String),
}

struct Job {
    id: String,
    prompt: Vec<u32>,
    params: GenParams,
    tx: mpsc::UnboundedSender<EngineEvent>,
    queued: Instant,
}

struct ReplicaSlot {
    tx: std_mpsc::Sender<Job>,
    pending: Arc<AtomicUsize>,
    last_prefix_hash: std::sync::Mutex<u64>,
}

/// Fast FNV-1a hash of the leading 64 prompt tokens for prefix-cache affinity routing.
#[inline]
fn prompt_prefix_hash(prompt: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &t in prompt.iter().take(64) {
        h ^= t as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Cloneable handle to one or more independent engine worker threads (single-instance or
/// `--replicas N --gpus 0,1` multi-replica serving with slot-aware + prefix-affinity routing).
#[derive(Clone)]
pub struct EngineHandle {
    replicas: Arc<Vec<ReplicaSlot>>,
    rr: Arc<AtomicUsize>,
    max_ctx: usize,
    vision: bool,
    spec_mode: SpecMode,
}

impl EngineHandle {
    /// Spawn a single dedicated engine OS thread. `make` constructs the engine on that thread.
    pub fn spawn<E, F>(
        make: F,
        cache_cfg: PrefixCacheConfig,
        fingerprint: CacheContextFingerprint,
    ) -> Result<Self>
    where
        E: InferenceEngine + 'static,
        F: FnOnce() -> Result<E> + Send + 'static,
    {
        Self::spawn_replicas(vec![make], cache_cfg, fingerprint)
    }

    /// Spawn `N >= 1` independent engine replicas in parallel (e.g. 1 replica per RTX 3090).
    /// Incoming requests route to the least-loaded replica, breaking ties by prefix-cache affinity!
    pub fn spawn_replicas<E, F>(
        makers: Vec<F>,
        cache_cfg: PrefixCacheConfig,
        fingerprint: CacheContextFingerprint,
    ) -> Result<Self>
    where
        E: InferenceEngine + 'static,
        F: FnOnce() -> Result<E> + Send + 'static,
    {
        if makers.is_empty() {
            anyhow::bail!("spawn_replicas requires at least one replica");
        }
        let n_rep = makers.len();
        let mut init_rxs = Vec::with_capacity(n_rep);
        let mut replicas = Vec::with_capacity(n_rep);

        for (idx, make) in makers.into_iter().enumerate() {
            let (init_tx, init_rx) = std_mpsc::sync_channel::<Result<(usize, bool, SpecMode)>>(1);
            let (job_tx, job_rx) = std_mpsc::channel::<Job>();
            let pending = Arc::new(AtomicUsize::new(0));
            let pend_bg = pending.clone();
            let ccfg = cache_cfg.clone();
            let fp = fingerprint.clone();

            std::thread::Builder::new()
                .name(format!("q4x-engine-r{idx}"))
                .spawn(move || match make() {
                    Ok(mut engine) => {
                        let meta = (
                            engine.context_limit(),
                            engine.supports_vision(),
                            engine.spec_mode(),
                        );
                        let _ = init_tx.send(Ok(meta));
                        run_worker(&mut engine, job_rx, pend_bg, ccfg, fp);
                    }
                    Err(e) => {
                        let _ = init_tx.send(Err(e));
                    }
                })?;

            init_rxs.push(init_rx);
            replicas.push(ReplicaSlot {
                tx: job_tx,
                pending,
                last_prefix_hash: std::sync::Mutex::new(0),
            });
        }

        let mut max_ctx = usize::MAX;
        let mut vision = true;
        let mut spec_mode = SpecMode::None;
        for (idx, rx) in init_rxs.into_iter().enumerate() {
            let (c, v, sm) = rx
                .recv()
                .map_err(|_| anyhow::anyhow!("engine replica {idx} exited during initialization"))??;
            if idx == 0 {
                max_ctx = c;
                vision = v;
                spec_mode = sm;
            } else {
                max_ctx = max_ctx.min(c);
                vision &= v;
            }
        }

        Ok(Self {
            replicas: Arc::new(replicas),
            rr: Arc::new(AtomicUsize::new(0)),
            max_ctx,
            vision,
            spec_mode,
        })
    }

    pub fn submit(
        &self,
        id: String,
        prompt: Vec<u32>,
        params: GenParams,
    ) -> Result<mpsc::UnboundedReceiver<EngineEvent>> {
        let (tx, rx) = mpsc::unbounded_channel();
        let ph = prompt_prefix_hash(&prompt);

        // Slot-aware + prefix-affinity selection:
        // 1. Find minimum pending count across all replicas (eliminates long-prefix load skew!).
        // 2. Among least-loaded replicas, prefer one whose last prefix hash matches `ph`.
        // 3. Otherwise round-robin cleanly across least-loaded replicas.
        let n = self.replicas.len();
        let chosen_idx = if n == 1 {
            0
        } else {
            let mut min_p = usize::MAX;
            for r in self.replicas.iter() {
                min_p = min_p.min(r.pending.load(Ordering::SeqCst));
            }
            let start = self.rr.fetch_add(1, Ordering::Relaxed) % n;
            let mut affinity_hit = None;
            let mut first_min = None;
            for off in 0..n {
                let idx = (start + off) % n;
                let r = &self.replicas[idx];
                if r.pending.load(Ordering::SeqCst) == min_p {
                    if first_min.is_none() {
                        first_min = Some(idx);
                    }
                    if ph != 0
                        && r.last_prefix_hash
                            .lock()
                            .map(|g| *g == ph)
                            .unwrap_or(false)
                    {
                        affinity_hit = Some(idx);
                        break;
                    }
                }
            }
            affinity_hit.or(first_min).unwrap_or(0)
        };

        let slot = &self.replicas[chosen_idx];
        slot.pending.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut g) = slot.last_prefix_hash.lock() {
            *g = ph;
        }
        let job = Job {
            id,
            prompt,
            params,
            tx,
            queued: Instant::now(),
        };
        if slot.tx.send(job).is_err() {
            slot.pending.fetch_sub(1, Ordering::SeqCst);
            anyhow::bail!("engine worker replica {chosen_idx} is gone");
        }
        Ok(rx)
    }

    pub fn pending(&self) -> usize {
        self.replicas
            .iter()
            .map(|r| r.pending.load(Ordering::SeqCst))
            .sum()
    }

    pub fn replica_count(&self) -> usize {
        self.replicas.len()
    }

    pub fn context_limit(&self) -> usize {
        self.max_ctx
    }

    pub fn supports_vision(&self) -> bool {
        self.vision
    }

    pub fn spec_mode(&self) -> SpecMode {
        self.spec_mode
    }
}

fn run_worker<E: InferenceEngine>(
    engine: &mut E,
    rx: std_mpsc::Receiver<Job>,
    pending: Arc<AtomicUsize>,
    cache_cfg: PrefixCacheConfig,
    fingerprint: CacheContextFingerprint,
) {
    let mut cache = PrefixCacheManager::new(cache_cfg, fingerprint);

    while let Ok(job) = rx.recv() {
        if job.tx.is_closed() {
            tracing::info!(id = %job.id, "request cancelled while queued");
            pending.fetch_sub(1, Ordering::SeqCst);
            continue;
        }
        let started = Instant::now();
        let queue_ms = (started - job.queued).as_millis() as u64;
        let res = execute_job(engine, &mut cache, &job);
        pending.fetch_sub(1, Ordering::SeqCst);

        match res {
            Ok((finish, cached, generated, prefill_ms, decode_ms)) => {
                let tps = if generated > 1 && decode_ms > 0.0 {
                    (generated - 1) as f64 / (decode_ms / 1e3)
                } else {
                    0.0
                };
                tracing::info!(
                    id = %job.id,
                    prompt_tokens = job.prompt.len(),
                    cached_prompt_tokens = cached,
                    generated,
                    queue_ms,
                    prefill_ms = format!("{prefill_ms:.1}"),
                    decode_ms = format!("{decode_ms:.1}"),
                    decode_tps = format!("{tps:.1}"),
                    finish = ?finish,
                    "request finished"
                );
                let _ = job.tx.send(EngineEvent::Done {
                    finish,
                    stats: engine.stats(),
                });
            }
            Err(e) => {
                tracing::error!(id = %job.id, "engine error: {e:#}");
                let _ = job.tx.send(EngineEvent::Error(format!("{e:#}")));
            }
        }
    }
}

fn execute_job<E: InferenceEngine>(
    engine: &mut E,
    cache: &mut PrefixCacheManager,
    job: &Job,
) -> Result<(FinishReason, usize, usize, f64, f64)> {
    if job.prompt.is_empty() {
        anyhow::bail!("empty prompt");
    }
    if job.params.max_new == 0 {
        let _ = job.tx.send(EngineEvent::Prefilled {
            cached_prompt_tokens: 0,
            prefill_ms: 0.0,
        });
        return Ok((FinishReason::Length, 0, 0, 0.0, 0.0));
    }

    let t_prefill = Instant::now();
    engine.set_cvec_scale(job.params.cvec_scale)?;
    engine.set_burst_edit(job.params.burst_edit)?;
    engine.set_overlays(
        job.params.overlays.attn.as_deref(),
        job.params.overlays.lm_head.as_deref(),
        job.params.overlays.writer.as_deref(),
        job.params.overlays.writer_scale,
    )?;
    cache.set_overlay_tag(&job.params.overlays.cache_tag());
    // Per-request control-vector overrides bypass prefix caching so KV states are never aliased.
    // Multimodal vision requests ARE prefix-cached by expanding each `<|image_pad|>` into image-hash-keyed
    // synthetic tokens (high bit set) matching the exact expanded KV position!
    let use_cache = cache.enabled() && job.params.cvec_scale.is_none();

    let (mut use_cache, cache_prompt, raw_spans): (
        bool,
        Vec<u32>,
        Option<Vec<(usize, usize, Option<usize>)>>,
    ) = if use_cache && !job.params.images.is_empty() {
        let image_pad_id = engine.image_pad_token_id();
        let img_counts = engine.image_token_counts(&job.params.images)?;
        let img_tags: Vec<u32> = job
            .params
            .images
            .iter()
            .map(|img| {
                let mut h = 0xcbf2_9ce4_8422_2325u64;
                for &b in &img.bytes {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                }
                h ^= (img.bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                0x8000_0000u32 | ((h as u32 ^ (h >> 32) as u32) & 0x7fff_ffffu32)
            })
            .collect();
        let est = job.prompt.len() + img_counts.iter().sum::<usize>();
        let mut cp = Vec::with_capacity(est);
        let mut spans = Vec::with_capacity(job.prompt.len());
        let mut img_idx = 0usize;
        for &tok in &job.prompt {
            let s = cp.len();
            if tok == image_pad_id && img_idx < img_counts.len() {
                let n = img_counts[img_idx];
                let tag = img_tags[img_idx];
                cp.resize(s + n, tag);
                spans.push((s, s + n, Some(img_idx)));
                img_idx += 1;
            } else {
                cp.push(tok);
                spans.push((s, s + 1, None));
            }
        }
        if img_idx == job.params.images.len() {
            (true, cp, Some(spans))
        } else {
            tracing::warn!(
                id = %job.id,
                matched = img_idx,
                expected = job.params.images.len(),
                "image placeholder mismatch; bypassing prefix cache for safety"
            );
            (false, job.prompt.clone(), None)
        }
    } else {
        (use_cache, job.prompt.clone(), None)
    };
    let _ = &mut use_cache;

    let (session_id, cached_tokens, mut logits) = if use_cache {
        let plan = cache.prepare_prompt(engine, &cache_prompt)?;
        let logits = if let Some(saved) = plan.saved_logits {
            saved
        } else if let Some(ref spans) = raw_spans {
            // Map expanded `plan.start_pos` back to exact raw prompt tail + remaining tail images.
            if let Some(raw_start) = spans.iter().position(|&(s, _, _)| s == plan.start_pos) {
                let img_start = spans[..raw_start]
                    .iter()
                    .filter(|&&(_, _, oi)| oi.is_some())
                    .count();
                let tail_imgs = &job.params.images[img_start..];
                if tail_imgs.is_empty() {
                    prefill_with_anchors(engine, cache, plan.session_id, &cache_prompt, plan.start_pos)?
                } else {
                    engine.prefill(&job.prompt[raw_start..], tail_imgs)?
                }
            } else {
                // Fallback if start_pos somehow landed mid-image span: cold prefill.
                engine.reset()?;
                engine.prefill(&job.prompt, &job.params.images)?
            }
        } else {
            let tail = &cache_prompt[plan.start_pos..];
            if tail.is_empty() {
                anyhow::bail!("prefix cache plan had empty tail without saved logits");
            }
            prefill_with_anchors(engine, cache, plan.session_id, &cache_prompt, plan.start_pos)?
        };
        // Save prompt-boundary checkpoint (with boundary logits) for fast exact retry / tool rewind.
        if let Err(e) = cache.record_prompt_checkpoint(
            engine,
            plan.session_id,
            &cache_prompt,
            logits.clone(),
        ) {
            tracing::warn!(id = %job.id, "prompt checkpoint skipped: {e:#}");
        }
        (Some(plan.session_id), plan.start_pos, logits)
    } else {
        engine.reset()?;
        let logits = engine.prefill(&job.prompt, &job.params.images)?;
        (None, 0, logits)
    };

    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
    // Install per-request OpenAI `prediction` buffer AFTER prefill/reset so `reset()` cannot clear it.
    engine.set_prediction(job.params.prediction.as_deref())?;
    if job
        .tx
        .send(EngineEvent::Prefilled {
            cached_prompt_tokens: cached_tokens,
            prefill_ms,
        })
        .is_err()
    {
        return Ok((FinishReason::Cancelled, cached_tokens, 0, prefill_ms, 0.0));
    }

    let mut sampler = Sampler::new(job.params.sampling.clone());
    sampler.observe_slice(&job.prompt);

    let mut generated_tokens: Vec<u32> = Vec::new();
    let t_decode = Instant::now();
    let mut finish = FinishReason::Length;

    // Sample the first token from prefill logits.
    let first = sampler.sample(&logits);
    if job.params.stop_token_ids.contains(&first) {
        finish = FinishReason::Stop;
    } else {
        generated_tokens.push(first);
        if job.tx.send(EngineEvent::Token(first)).is_err() {
            finish = FinishReason::Cancelled;
        }
    }

    let use_spec = engine.spec_mode() != SpecMode::None && job.params.max_draft > 0;

    if finish == FinishReason::Length && generated_tokens.len() < job.params.max_new {
        let mut last_tok = *generated_tokens.last().unwrap();
        while generated_tokens.len() < job.params.max_new {
            if job.tx.is_closed() {
                finish = FinishReason::Cancelled;
                break;
            }
            let emitted: Vec<u32> = if use_spec {
                let remaining = job.params.max_new - generated_tokens.len();
                let draft_k = job.params.max_draft.min(remaining);
                let out = engine.spec_step(last_tok, draft_k, &mut sampler)?;
                out.tokens
            } else if sampler.is_greedy()
                && sampler.params.presence_penalty == 0.0
                && (sampler.params.repetition_penalty - 1.0).abs() <= 1e-6
            {
                let next = engine.decode_greedy(last_tok)?;
                sampler.observe(next);
                vec![next]
            } else {
                logits = engine.decode(last_tok)?;
                vec![sampler.sample(&logits)]
            };

            let mut stopped = false;
            for tok in emitted {
                if job.params.stop_token_ids.contains(&tok) {
                    finish = FinishReason::Stop;
                    stopped = true;
                    break;
                }
                generated_tokens.push(tok);
                last_tok = tok;
                if job.tx.send(EngineEvent::Token(tok)).is_err() {
                    finish = FinishReason::Cancelled;
                    stopped = true;
                    break;
                }
                if generated_tokens.len() >= job.params.max_new {
                    finish = FinishReason::Length;
                    stopped = true;
                    break;
                }
            }
            if stopped {
                break;
            }
        }
    }

    // Update the active session's cached lineage with the tokens actually processed into KV/GDN.
    if let Some(sid) = session_id {
        let mut full_seq = Vec::with_capacity(cache_prompt.len() + generated_tokens.len());
        full_seq.extend_from_slice(&cache_prompt);
        // Note: the last generated token was emitted from logits after processing up to
        // `generated_tokens.len() - 1` (unless speculative step advanced further).
        // Record the live sequence length matching the engine's actual `stats().kv_pos`.
        let kv_pos = engine.stats().kv_pos;
        if kv_pos > cache_prompt.len() {
            let extra = (kv_pos - cache_prompt.len()).min(generated_tokens.len());
            full_seq.extend_from_slice(&generated_tokens[..extra]);
        }
        cache.finish_active_session(sid, full_seq);
    }

    let decode_ms = t_decode.elapsed().as_secs_f64() * 1e3;
    Ok((
        finish,
        cached_tokens,
        generated_tokens.len(),
        prefill_ms,
        decode_ms,
    ))
}

/// Prefill `prompt[start_pos..]` in chunks aligned to `anchor_stride` so periodic prefix anchors
/// are captured at block boundaries for cross-agent prefix sharing.
fn prefill_with_anchors<E: InferenceEngine>(
    engine: &mut E,
    cache: &mut PrefixCacheManager,
    session_id: u64,
    prompt: &[u32],
    start_pos: usize,
) -> Result<Vec<f32>> {
    let stride = cache.anchor_stride();
    if stride == 0 {
        return engine.prefill(&prompt[start_pos..], &[]);
    }
    let mut pos = start_pos;
    let mut last_logits = Vec::new();
    while pos < prompt.len() {
        let next_boundary = ((pos / stride) + 1) * stride;
        let end = next_boundary.min(prompt.len());
        last_logits = engine.prefill(&prompt[pos..end], &[])?;
        pos = end;
        if pos < prompt.len() && pos % stride == 0 {
            if let Err(e) = cache.record_anchor(engine, session_id, pos) {
                tracing::debug!("prefix anchor at {pos} skipped: {e:#}");
            }
        }
    }
    Ok(last_logits)
}

static REQ_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Generate a unique request ID (`prefix` + unix timestamp hex + atomic counter).
pub fn request_id(prefix: &str) -> String {
    let n = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{prefix}{t:x}{n:04x}")
}

/// Helper to keep idle intervals consistent.
pub const DEFAULT_KEEPALIVE: Duration = Duration::from_secs(10);
