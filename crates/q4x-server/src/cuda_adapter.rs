//! `#[cfg(feature = "cuda")]` adapter bridging `q4x-cuda::Q4xEngine` to `q4x-server::InferenceEngine`.

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;

use crate::engine::{
    EngineSnapshot, EngineStats, ImageInput, InferenceEngine, SpecMode, SpecStepOut, Topology,
};
use crate::sample::Sampler;

pub use q4x_cuda::{
    AttnOverlaySpec, CvecMode, KvMode, LmHeadOverlaySpec, WriterOverlaySpec,
    parse_attn_overlay_spec, parse_lm_head_overlay_spec, parse_writer_overlay_spec,
};

/// Configuration for constructing a CUDA-backed `CudaEngine`.
#[derive(Debug, Clone)]
pub struct CudaEngineOptions {
    pub model_path: PathBuf,
    pub ple_dir: Option<PathBuf>,
    pub dflash2_path: Option<PathBuf>,
    pub dflash2_config_dir: Option<PathBuf>,
    pub mtp_path: Option<PathBuf>,
    pub draft_vocab_path: Option<PathBuf>,
    pub expert_rank_path: Option<PathBuf>,
    pub expert_weights_from: Option<PathBuf>,
    pub topology: Topology,
    pub spec_mode: SpecMode,
    pub moe_top_k: usize,
    pub kv_mode: KvMode,
    pub max_ctx: usize,
    pub load_mtp: bool,
    pub gpu0_device: usize,
    pub gpu0_expert_frac: Option<f32>,
    pub loop_dir: Option<PathBuf>,
    pub loop_depth: Option<usize>,
    pub loop_cd_omega: Option<f32>,
    pub control_vector: Option<String>,
    pub cvec_mode: CvecMode,
    pub cvec_layer_start: usize,
    pub cvec_layer_end: usize,
    pub attn_overlays: Vec<AttnOverlaySpec>,
    pub lm_head_overlays: Vec<LmHeadOverlaySpec>,
    pub writer_overlays: Vec<WriterOverlaySpec>,
    pub tokenizer: Option<Arc<q4x_core::tokenizer::Qwen4Tokenizer>>,
    pub burst_edit: bool,
    pub vision_tower_path: Option<PathBuf>,
}

/// Thin adapter implementing `InferenceEngine` over `q4x_cuda::Q4xEngine`.
pub struct CudaEngine {
    inner: q4x_cuda::Q4xEngine,
    max_ctx: usize,
    spec_mode: SpecMode,
}

impl CudaEngine {
    pub fn load(opts: CudaEngineOptions) -> Result<Self> {
        let cuda_topo = match opts.topology {
            Topology::ExpertSplit => q4x_cuda::Topology::ExpertSplit,
            Topology::Pp2 => q4x_cuda::Topology::Pp2,
            Topology::Single => q4x_cuda::Topology::SingleGpu,
        };
        let gpu0_expert_frac = match opts.topology {
            Topology::Single => Some(1.0),
            _ => opts.gpu0_expert_frac,
        };
        let load_mtp = match opts.topology {
            Topology::Single => opts.spec_mode == SpecMode::Mtp,
            _ => opts.load_mtp || opts.spec_mode == SpecMode::Mtp,
        };
        let cuda_spec = match opts.spec_mode {
            SpecMode::None => q4x_cuda::SpecMode::None,
            SpecMode::Dflash2 => q4x_cuda::SpecMode::Dflash2,
            SpecMode::Mtp => q4x_cuda::SpecMode::Mtp,
            SpecMode::Lookup => q4x_cuda::SpecMode::Lookup,
        };
        let cfg = q4x_cuda::Q4xEngineConfig {
            model_path: opts.model_path,
            source_dir: opts.ple_dir,
            dflash2_path: opts.dflash2_path,
            dflash2_config_dir: opts.dflash2_config_dir,
            mtp_path: opts.mtp_path,
            draft_vocab_path: opts.draft_vocab_path,
            expert_rank_path: opts.expert_rank_path,
            expert_weights_from: opts.expert_weights_from,
            topology: cuda_topo,
            spec_mode: cuda_spec,
            moe_top_k: opts.moe_top_k,
            kv_mode: opts.kv_mode,
            max_ctx: opts.max_ctx,
            load_mtp,
            gpu0_device: opts.gpu0_device,
            gpu0_expert_frac,
            loop_dir: opts.loop_dir,
            loop_depth: opts.loop_depth,
            loop_cd_omega: opts.loop_cd_omega,
            control_vector: opts.control_vector,
            cvec_mode: opts.cvec_mode,
            cvec_layer_start: opts.cvec_layer_start,
            cvec_layer_end: opts.cvec_layer_end,
            attn_overlays: opts.attn_overlays,
            lm_head_overlays: opts.lm_head_overlays,
            writer_overlays: opts.writer_overlays,
            tokenizer: opts.tokenizer,
            burst_edit: opts.burst_edit,
            vision_tower_path: opts.vision_tower_path,
        };
        let inner = q4x_cuda::Q4xEngine::load(cfg)?;
        Ok(Self {
            inner,
            max_ctx: opts.max_ctx,
            spec_mode: opts.spec_mode,
        })
    }
}

impl InferenceEngine for CudaEngine {
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn context_limit(&self) -> usize {
        self.max_ctx
    }

    fn supports_vision(&self) -> bool {
        self.inner.supports_vision()
    }

    fn spec_mode(&self) -> SpecMode {
        self.spec_mode
    }

    fn reset(&mut self) -> Result<()> {
        self.inner.reset()
    }

    fn set_cvec_scale(&mut self, scale: Option<f32>) -> Result<()> {
        self.inner.set_cvec_scale(scale)
    }

    fn set_overlays(
        &mut self,
        attn: Option<&str>,
        lm_head: Option<&str>,
        writer: Option<&str>,
        writer_scale: Option<f32>,
    ) -> Result<()> {
        self.inner.set_overlays(attn, lm_head, writer, writer_scale)
    }

    fn set_burst_edit(&mut self, enabled: Option<bool>) -> Result<()> {
        self.inner.set_burst_edit(enabled);
        Ok(())
    }

    fn set_prediction(&mut self, tokens: Option<&[u32]>) -> Result<()> {
        self.inner.set_prediction(tokens);
        Ok(())
    }

    fn prefill(&mut self, tokens: &[u32], images: &[ImageInput]) -> Result<Vec<f32>> {
        let cuda_imgs: Vec<q4x_cuda::ImageInput> = images
            .iter()
            .map(|i| q4x_cuda::ImageInput {
                bytes: i.bytes.clone(),
                mime_type: i.mime_type.clone(),
                token_offset: i.token_offset,
            })
            .collect();
        self.inner.prefill(tokens, &cuda_imgs)
    }

    fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        self.inner.decode(token)
    }

    fn decode_greedy(&mut self, token: u32) -> Result<u32> {
        self.inner.decode_greedy(token)
    }

    fn spec_step(
        &mut self,
        last_token: u32,
        max_draft: usize,
        sampler: &mut Sampler,
    ) -> Result<SpecStepOut> {
        let mut rng_state = sampler
            .params
            .seed
            .unwrap_or_else(|| (sampler.uniform_draw() * (u64::MAX as f64)) as u64)
            ^ 0x9e37_79b9_7f4a_7c15;
        let cp = q4x_cuda::SamplerParams {
            temperature: sampler.params.temperature,
            top_p: sampler.params.top_p,
            top_k: sampler.params.top_k,
            presence_penalty: sampler.params.presence_penalty,
            seed: rng_state,
        };
        let out = self.inner.spec_step(last_token, max_draft, &cp, &mut rng_state)?;
        for &tok in &out.tokens {
            sampler.observe(tok);
        }
        Ok(SpecStepOut {
            tokens: out.tokens,
            drafted: out.drafted,
            accepted_draft: out.accepted_draft,
            gpu0_wait_us: out.gpu0_wait_us,
            gpu1_wait_us: out.gpu1_wait_us,
        })
    }

    fn eval_logits_cb(
        &mut self,
        tokens: &[u32],
        on_pos: &mut dyn FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        self.inner.eval_logits_cb(tokens, |pos, logits| on_pos(pos, logits))
    }

    fn snapshot_state(&mut self, include_logits: bool) -> Result<EngineSnapshot> {
        let s = self.inner.snapshot_state(include_logits)?;
        Ok(EngineSnapshot {
            pos: s.pos,
            gdn_state: s.gdn_state,
            qsa_kv_state: s.qsa_kv_state,
            logits: s.logits,
        })
    }

    fn restore_state(&mut self, snap: &EngineSnapshot) -> Result<Option<Vec<f32>>> {
        let cs = q4x_cuda::EngineSnapshot {
            pos: snap.pos,
            gdn_state: snap.gdn_state.clone(),
            qsa_kv_state: snap.qsa_kv_state.clone(),
            logits: snap.logits.clone(),
        };
        self.inner.restore_state(&cs)
    }

    fn encode_image(&mut self, image: &ImageInput) -> Result<Vec<u8>> {
        let ci = q4x_cuda::ImageInput {
            bytes: image.bytes.clone(),
            mime_type: image.mime_type.clone(),
            token_offset: image.token_offset,
        };
        self.inner.encode_image(&ci)
    }

    fn image_token_counts(&mut self, images: &[ImageInput]) -> Result<Vec<usize>> {
        let cuda_imgs: Vec<q4x_cuda::ImageInput> = images
            .iter()
            .map(|i| q4x_cuda::ImageInput {
                bytes: i.bytes.clone(),
                mime_type: i.mime_type.clone(),
                token_offset: i.token_offset,
            })
            .collect();
        self.inner.image_token_counts(&cuda_imgs)
    }

    fn stats(&self) -> EngineStats {
        let s = self.inner.stats();
        EngineStats {
            prefill_tokens: s.total_prefill_tokens as usize,
            prefill_ms: s.total_prefill_ms,
            decode_tokens: s.total_decode_tokens as usize,
            decode_ms: s.total_decode_ms,
            spec_steps: s.spec_steps as usize,
            spec_drafted: s.spec_drafted as usize,
            spec_accepted_draft: s.spec_accepted as usize,
            burst_steps: s.burst_steps as usize,
            burst_drafted: s.burst_drafted as usize,
            burst_accepted: s.burst_accepted as usize,
            gpu0_wait_us: s.last_gpu0_wait_us,
            gpu1_wait_us: s.last_gpu1_wait_us,
            gpu0_vram_used_mb: s.gpu0_weight_mb + s.kv_vram_mb,
            gpu1_vram_used_mb: s.gpu1_weight_mb,
            kv_pos: s.kv_pos,
            max_ctx: s.max_ctx,
        }
    }
}
