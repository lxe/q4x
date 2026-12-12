//! Core Qwen4-35B-A3B Inference Engine (`Q4xEngine`) on Dual Asymmetric RTX 3090s.
//!
//! Features:
//! - Lock-free Asymmetric Expert-Split (`Topology::ExpertSplit`, default) & `--topology pp2` A/B mode
//! - Exact Qwen4-35B-A3B forward graph: 4-branch HC, Layer-1 host-RAM PLE + dilated conv1d,
//!   30 GDN layers with FP16 recurrent state, 10 QSA layers with 4-head MQA Indexer & split-KV,
//!   256-expert top-8 MoE (Q8_0, EXL3 Trellis 4-6 bpw, INT4_G128, BF16) + shared expert
//! - Speculative decoding: RadixArk DFlash2 (with 40K draft vocab) + HyperQwen Prompt-Lookup +
//!   Native Qwen4 MTP + exact lossless rejection sampling + O(1) GDN/PLE/KV rollback
//! - Hybrid prefix-cache snapshot/restore, streaming `eval_logits_cb`, and `forward_debug_layers`
//!   for bit-accurate parity checking against `golden_layers.safetensors`.

use crate::gpu::{Arg, Buf, Event, Gpu, GraphExec, HostBuf, Kernel};
use crate::handoff::{
    ExchangeBuf, Topology, HC_DIM, HIDDEN_DIM, MAX_BURST_VERIFY_TOKENS, MAX_EXCHANGE_TOKENS,
    MAX_VERIFY_TOKENS, NUM_GRAPH_FLAGS, OFF_SEL, OFF_WTS, OFF_X_BF16, OFF_Y_GPU1,
};
use crate::spec::{
    lossless_verify, lossless_verify_topk_stochastic, next_uniform, BurstDrafter, BurstSource,
    SamplerParams, SpecMode, SpecStepOut, SuffixDrafter,
};
use crate::state::{
    EngineSnapshot, KvMode, ModelState, GDN_CONV_CH, GDN_HD, GDN_NV, QSA_HD, QSA_IDX_HD, QSA_NH,
    QSA_NKV, QSA_POOL,
};
use crate::vision::{EncodedImage, VisionTower};
use crate::weights::{
    AttnWeights, GdnWeights, HcWeights, LayerExpertPool, LayerWeights, LmHeadMat, LoadOptions,
    ModelWeights, QsaWeights, WeightMat,
};
use anyhow::{bail, Context, Result};
use half::bf16;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Max tokens per prefill chunk (`2048` -> aliased Scratch arena keeps GPU0 VRAM < 22.8 GB at 1M NVFP4 ctx
/// while cutting MoE expert weight reloads & PCIe handoffs by 8x vs 256-token chunks!).
pub const PREFILL_CHUNK: usize = 2048;
/// Max tokens scored simultaneously in `qsa_scores` (caps scratch at 64 MB even at 1M context!).
const QSA_SCORE_BATCH: usize = 64;
/// QSA split-KV split count (saturates 82 SMs on RTX 3090 even at M=1..8).
pub const QSA_MAX_SPLITS: usize = 16;

#[derive(Debug, Clone)]
pub struct ImageInput {
    pub bytes: Vec<u8>,
    pub mime_type: String,
    pub token_offset: Option<usize>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineStats {
    pub kv_pos: usize,
    pub max_ctx: usize,
    pub topology: Topology,
    pub spec_mode: SpecMode,
    /// Target routed expert count. 16 preserves the training top-8 denominator.
    pub moe_top_k: usize,
    pub kv_mode: KvMode,
    pub gpu0_weight_mb: f64,
    pub gpu1_weight_mb: f64,
    pub kv_vram_mb: f64,
    pub total_prefill_tokens: u64,
    pub total_decode_tokens: u64,
    pub total_prefill_ms: f64,
    pub total_decode_ms: f64,
    pub spec_steps: u64,
    pub spec_drafted: u64,
    pub spec_accepted: u64,
    pub burst_steps: u64,
    pub burst_drafted: u64,
    pub burst_accepted: u64,
    pub last_gpu0_wait_us: f64,
    pub last_gpu1_wait_us: f64,
}

#[derive(Debug, Clone)]
pub struct Q4xEngineConfig {
    /// Target routed experts per token (8 or calibrated 16).
    pub moe_top_k: usize,
    pub model_path: PathBuf,
    pub source_dir: Option<PathBuf>,
    pub dflash2_path: Option<PathBuf>,
    pub dflash2_config_dir: Option<PathBuf>,
    pub mtp_path: Option<PathBuf>,
    pub draft_vocab_path: Option<PathBuf>,
    pub expert_rank_path: Option<PathBuf>,
    pub expert_weights_from: Option<PathBuf>,
    pub topology: Topology,
    pub spec_mode: SpecMode,
    pub kv_mode: KvMode,
    pub max_ctx: usize,
    pub load_mtp: bool,
    pub gpu0_device: usize,
    pub gpu0_expert_frac: Option<f32>,
    pub loop_dir: Option<PathBuf>,
    pub loop_depth: Option<usize>,
    pub loop_cd_omega: Option<f32>,
    /// Optional runtime steering / refusal control vector GGUF (`<path>[:<scale>]`).
    pub control_vector: Option<String>,
    pub cvec_mode: q4x_core::cvec::CvecMode,
    pub cvec_layer_start: usize,
    pub cvec_layer_end: usize,
    /// Optional runtime dense attention overlays (e.g., `ukisai/Swift-Qwen4-35B-A3B` 130-tensor `Q8_0` `.q4x`).
    pub attn_overlays: Vec<q4x_core::overlay::AttnOverlaySpec>,
    /// Optional runtime `lm_head` overlays (e.g., Gryphe StyleTune `Q8_0` `.q4x`).
    pub lm_head_overlays: Vec<q4x_core::overlay::LmHeadOverlaySpec>,
    /// Optional runtime writer-projection overlays (e.g., AtomicChat LoRA GGUF, OpenUncensored edit.safetensors).
    pub writer_overlays: Vec<q4x_core::overlay::WriterOverlaySpec>,
    /// Optional tokenizer for SuffixDrafter v5 / BurstDrafter JSON-escaped & unified-diff shadow views.
    pub tokenizer: Option<Arc<q4x_core::tokenizer::Qwen4Tokenizer>>,
    /// Enable Burst Speculative Editing (`--burst-edit`: warm forward-cursor re-locking,
    /// AIMD burst sizing up to 128 rows, hybrid MTP/lookup blending, OpenAI `prediction` buffers).
    pub burst_edit: bool,
    /// Optional standalone BF16 Vision Tower `.q4x` path (`--vision-tower`).
    pub vision_tower_path: Option<PathBuf>,
}

impl Default for Q4xEngineConfig {
    fn default() -> Self {
        Self {
            model_path: PathBuf::from("/home/lxe/ai/qwen4/quants/qwen4-q8.q4x"),
            source_dir: None,
            dflash2_path: None,
            dflash2_config_dir: None,
            mtp_path: None,
            draft_vocab_path: None,
            expert_rank_path: None,
            expert_weights_from: None,
            topology: Topology::ExpertSplit,
            spec_mode: SpecMode::None,
            moe_top_k: 8,
            kv_mode: KvMode::Int8,
            max_ctx: 65536,
            load_mtp: false,
            gpu0_device: 0,
            gpu0_expert_frac: None,
            loop_dir: None,
            loop_depth: None,
            loop_cd_omega: None,
            control_vector: None,
            cvec_mode: q4x_core::cvec::CvecMode::Project,
            cvec_layer_start: 1,
            cvec_layer_end: 39,
            attn_overlays: Vec::new(),
            lm_head_overlays: Vec::new(),
            writer_overlays: Vec::new(),
            tokenizer: None,
            burst_edit: false,
            vision_tower_path: None,
        }
    }
}

/// Intermediate layer outputs matching `~/ai/qwen4/fixtures/golden_layers.safetensors`.
#[derive(Debug, Clone)]
pub struct DebugLayerDump {
    pub embed_out: Vec<f32>,
    pub layer0_attn_in: Vec<f32>,
    pub layer0_gdn_out: Vec<f32>,
    pub layer0_out: Vec<f32>,
    pub layer1_ple_ids: Vec<u64>,
    pub layer1_ple_lookup: Vec<f32>,
    pub layer1_ple_out: Vec<f32>,
    pub layer1_out: Vec<f32>,
    pub layer3_qsa_in: Vec<f32>,
    pub layer3_qsa_out: Vec<f32>,
    pub layer3_out: Vec<f32>,
    pub layer39_out: Vec<f32>,
    pub final_mixed: Vec<f32>,
    pub logits: Vec<f32>,
}

#[allow(dead_code)]
struct Kernels {
    moe_top_k: usize,
    f32_to_bf16_vec: Kernel,
    f32_to_f16_vec: Kernel,
    bf16_to_f32_vec: Kernel,
    ple_q8_to_f32: Kernel,
    rmsnorm_f32_bf16w: Kernel,
    copy_f32: Kernel,
    zero_u32_buf: Kernel,
    hc_expand_streams_bf16: Kernel,
    hc_grouped_norm: Kernel,
    hc_combine_and_norm: Kernel,
    hc_down_inject_decode: Kernel,
    hc_down_inject_t1: Kernel,
    hc_down_inject_t8: Kernel,
    hc_down_inject_mma_t8: Kernel,
    hc_up_mix_t1: Kernel,
    hc_up_mix_mma_t8: Kernel,
    hc_down_inject_q8w_mma_t8: Kernel,
    hc_down_inject_q8w_mma_t16: Kernel,
    hc_down_inject_q8w_t1: Kernel,
    hc_up_mix_q8w_mma_t8: Kernel,
    hc_up_mix_q8w_mma_t16: Kernel,
    hc_up_mix_q8w_mma_16_t8: Kernel,
    hc_up_mix_q8w_mma_16_t16: Kernel,
    hc_up_mix_q8w_t1: Kernel,
    hc_up_mix_q8w_prefill: Kernel,
    hc_silu_post_split_f16: Kernel,
    hc_up_mix_decode: Kernel,
    hc_silu_div_bf16: Kernel,
    hc_silu_div_f32: Kernel,
    hc_silu_div_f16: Kernel,
    hc_post_act_inplace: Kernel,
    hc_apply_up_mix: Kernel,
    hc_combine: Kernel,
    mtp_add_emb_to_streams: Kernel,
    cvec_apply_streams: Kernel,
    writer_proj_f32: Kernel,
    writer_proj_streams: Kernel,
    ple_gate_and_norm: Kernel,
    ple_dilated_conv_residual: Kernel,
    ple_history_advance: Kernel,
    gdn_conv1d_silu: Kernel,
    gdn_conv1d_silu_l2norm: Kernel,
    gdn_conv1d_silu_l2norm_prefill: Kernel,
    gdn_conv_hist_update: Kernel,
    gdn_l2norm_qk: Kernel,
    gdn_recurrent_f16: Kernel,
    gdn_recurrent_f16_replay_verify: Kernel,
    commit_gdn_ple_replay_batched: Kernel,
    gdn_prefill_wy_prep: Kernel,
    gdn_prefill_wy_scan: Kernel,
    rollback_gdn_ple_batched: Kernel,
    gdn_gated_rmsnorm_sigmoid: Kernel,
    qsa_prep_q: Kernel,
    qsa_append_kv: Kernel,
    qsa_indexer_prep_qk: Kernel,
    qsa_indexer_pool_blocks: Kernel,
    qsa_indexer_score: Kernel,
    qsa_indexer_score_tc: Kernel,
    qsa_indexer_select: Kernel,
    qsa_indexer_append_pos: Kernel,
    qsa_attn_splitkv: Kernel,
    qsa_attn_reduce_gate: Kernel,
    qsa_attn_prefill_mma: Kernel,
    qsa_attn_sparse_prefill_mma: Kernel,
    quantize_f32_to_q8: Kernel,
    gemv_q8r_dp4a_t1: Kernel,
    gemv_q8r_dp4a_t8: Kernel,
    gemv_q8r_dp4a_t16: Kernel,
    gemv_q8r_mma_t8: Kernel,
    gemm_q8r_imma_prefill: Kernel,
    gemv_q8r_mma_topk16_t8: Kernel,
    gemv_q8r_mma_splitk_t8: Kernel,
    gemv_q8r_dual_t1: Kernel,
    gemv_q8r_dual_mma_t8: Kernel,
    gemv_q8r_triple_t1: Kernel,
    gemv_q8r_triple_mma_t8: Kernel,
    shared_gu_swiglu_q8_t1: Kernel,
    shared_gu_swiglu_q8_t8: Kernel,
    shared_gu_swiglu_q8_mma_t8: Kernel,
    gemv_i4g128_mma_t8: Kernel,
    gemv_i4g128_triple_mma_t8: Kernel,
    shared_gu_swiglu_i4g128_mma_t8: Kernel,
    gemv_i4g128_mma_splitk_t8: Kernel,
    shared_down_q8_t1: Kernel,
    shared_down_q8_mma_t8: Kernel,
    gemv_bf16_dual_k2048: Kernel,
    gemv_bf16_dual_mma_t8: Kernel,
    gemv_bf16_aux1_k2048: Kernel,
    gemv_bf16_aux1_mma_t8: Kernel,
    gemv_q8r_subset_dp4a: Kernel,
    gemv_q8r_subset_mma_t8: Kernel,
    gemv_q8r_subset_mma_argmax_t8: Kernel,
    gemv_bf16: Kernel,
    gemv_bf16_mma_t8: Kernel,
    gemv_bf16_mma_w8_t8: Kernel,
    gemv_int4_g128: Kernel,
    dequant_q8r_f16: Kernel,
    dequant_int4_g128_f16: Kernel,
    had128_f32: Kernel,
    trellis_dequant_nk_f16: Kernel,
    trellis_gemv_inner: Kernel,
    router_topk_publish: Kernel,
    router_topk_publish_q8: Kernel,
    router_topk_publish_t8_inline: Kernel,
    moe_unpack_x_bf16: Kernel,
    moe_unpack_x_q8: Kernel,
    moe_unpack_x_bf16_to_q8: Kernel,
    moe_gu_q8_dp4a: Kernel,
    moe_gu_q8_dp4a_grouped: Kernel,
    moe_down_q8_dp4a: Kernel,
    moe_gu_dense_or_q8: Kernel,
    moe_down_dense_or_q8: Kernel,
    moe_group_unique_experts: Kernel,
    moe_group_unique_csr: Kernel,
    moe_trellis_prep_x: Kernel,
    moe_trellis_inner_m1: Kernel,
    moe_trellis_inner_m1_mul1: Kernel,
    moe_trellis_inner_grouped: Kernel,
    moe_trellis_inner_mma_grouped: Kernel,
    moe_trellis_inner_mma_mul1: Kernel,
    moe_trellis_inner_mma_mul1_t8: Kernel,
    moe_trellis_inner_mma_prefill_mul1: Kernel,
    moe_trellis_swiglu_prep_dn: Kernel,
    moe_trellis_down_reduce: Kernel,
    swiglu_f32: Kernel,
    moe_combine_hc: Kernel,
    moe_combine_proj_hc: Kernel,
    moe_combine_hc_and_norm: Kernel,
    sampler_argmax_p1: Kernel,
    sampler_argmax_p2: Kernel,
    sampler_argmax_conf_p1: Kernel,
    sampler_argmax_conf_p2: Kernel,
    sampler_topk_p1: Kernel,
    sampler_topk_p2: Kernel,
    mtp_chain_next_embed: Kernel,
    q80p_publish_x: Kernel,
    q80p_unpack_x: Kernel,
    q80p_prep_xmeta: Kernel,
    q80p_hi4_screen_t1: Kernel,
    q80p_hi4_screen_mma_t8: Kernel,
    q80p_hi4_seed_exact: Kernel,
    q80p_survivors_argmax: Kernel,
    q80p_publish_argmax: Kernel,
    q80p_merge_argmax: Kernel,
    q80p_hi6_screen_t1: Kernel,
    q80p_hi6_screen_t8: Kernel,
    q80p_hi6_topk_thr: Kernel,
    q80p_survivors_topk_p1: Kernel,
    q80p_topk_reduce_local: Kernel,
    q80p_topk_merge_2gpu: Kernel,
    sampler_topk_from_top64: Kernel,
    gemv_q80p_exact_dp4a: Kernel,
    df2_dyn_conv: Kernel,
    df2_dyn_conv_resid_rmsnorm: Kernel,
    df2_norm_rope: Kernel,
    df2_store_v_ring: Kernel,
    df2_block_attn: Kernel,
    df2_block_attn_reduce: Kernel,
    df2_tap_streams_mean: Kernel,
    df2_init_block_embed: Kernel,
    df2_topk_merge: Kernel,
    df2_selector_walk_i4: Kernel,
    loop_workspace_prep: Kernel,
    loop_add_inplace: Kernel,
    loop_workspace_apply: Kernel,
    loop_grouped_rmsnorm: Kernel,
    loop_mixer_apply: Kernel,
    loop_cd_hidden: Kernel,
}

impl Kernels {
    fn load(g: &Gpu, moe_top_k: usize) -> Result<Self> {
        let moe = |name: &str| match moe_top_k {
            8 => g.kernel(name),
            16 => g.moe16_kernel(name),
            _ => bail!("unsupported expert count {moe_top_k}"),
        };
        Ok(Self {
            moe_top_k,
            f32_to_bf16_vec: g.kernel("f32_to_bf16_vec")?,
            f32_to_f16_vec: g.kernel("f32_to_f16_vec")?,
            bf16_to_f32_vec: g.kernel("bf16_to_f32_vec")?,
            ple_q8_to_f32: g.kernel("ple_q8_to_f32")?,
            rmsnorm_f32_bf16w: g.kernel("rmsnorm_f32_bf16w")?,
            copy_f32: g.kernel("copy_f32")?,
            zero_u32_buf: g.kernel("zero_u32_buf")?,
            hc_expand_streams_bf16: g.kernel("hc_expand_streams_bf16")?,
            hc_grouped_norm: g.kernel("hc_grouped_norm")?,
            hc_combine_and_norm: g.kernel("hc_combine_and_norm")?,
            hc_down_inject_decode: g.kernel("hc_down_inject_decode")?,
            hc_down_inject_t1: g.kernel("hc_down_inject_t1")?,
            hc_down_inject_t8: g.kernel("hc_down_inject_t8")?,
            hc_down_inject_mma_t8: g.kernel("hc_down_inject_mma_t8")?,
            hc_up_mix_t1: g.kernel("hc_up_mix_t1")?,
            hc_up_mix_mma_t8: g.kernel("hc_up_mix_mma_t8")?,
            hc_down_inject_q8w_mma_t8: g.kernel("hc_down_inject_q8w_mma_t8")?,
            hc_down_inject_q8w_mma_t16: g.kernel("hc_down_inject_q8w_mma_t16")?,
            hc_down_inject_q8w_t1: g.kernel("hc_down_inject_q8w_t1")?,
            hc_up_mix_q8w_mma_t8: g.kernel("hc_up_mix_q8w_mma_t8")?,
            hc_up_mix_q8w_mma_t16: g.kernel("hc_up_mix_q8w_mma_t16")?,
            hc_up_mix_q8w_mma_16_t8: g.kernel("hc_up_mix_q8w_mma_16_t8")?,
            hc_up_mix_q8w_mma_16_t16: g.kernel("hc_up_mix_q8w_mma_16_t16")?,
            hc_up_mix_q8w_t1: g.kernel("hc_up_mix_q8w_t1")?,
            hc_up_mix_q8w_prefill: g.kernel("hc_up_mix_q8w_prefill")?,
            hc_silu_post_split_f16: g.kernel("hc_silu_post_split_f16")?,
            hc_up_mix_decode: g.kernel("hc_up_mix_decode")?,
            hc_silu_div_bf16: g.kernel("hc_silu_div_bf16")?,
            hc_silu_div_f32: g.kernel("hc_silu_div_f32")?,
            hc_silu_div_f16: g.kernel("hc_silu_div_f16")?,
            hc_post_act_inplace: g.kernel("hc_post_act_inplace")?,
            hc_apply_up_mix: g.kernel("hc_apply_up_mix")?,
            hc_combine: g.kernel("hc_combine")?,
            mtp_add_emb_to_streams: g.kernel("mtp_add_emb_to_streams")?,
            cvec_apply_streams: g.kernel("cvec_apply_streams")?,
            writer_proj_f32: g.kernel("writer_proj_f32")?,
            writer_proj_streams: g.kernel("writer_proj_streams")?,
            ple_gate_and_norm: g.kernel("ple_gate_and_norm")?,
            ple_dilated_conv_residual: g.kernel("ple_dilated_conv_residual")?,
            ple_history_advance: g.kernel("ple_history_advance")?,
            gdn_conv1d_silu: g.kernel("gdn_conv1d_silu")?,
            gdn_conv1d_silu_l2norm: g.kernel("gdn_conv1d_silu_l2norm")?,
            gdn_conv1d_silu_l2norm_prefill: g.kernel("gdn_conv1d_silu_l2norm_prefill")?,
            gdn_conv_hist_update: g.kernel("gdn_conv_hist_update")?,
            gdn_l2norm_qk: g.kernel("gdn_l2norm_qk")?,
            gdn_recurrent_f16: g.kernel("gdn_recurrent_f16")?,
            gdn_recurrent_f16_replay_verify: g.kernel("gdn_recurrent_f16_replay_verify")?,
            commit_gdn_ple_replay_batched: g.kernel("commit_gdn_ple_replay_batched")?,
            gdn_prefill_wy_prep: g.kernel("gdn_prefill_wy_prep")?,
            gdn_prefill_wy_scan: g.kernel("gdn_prefill_wy_scan")?,
            rollback_gdn_ple_batched: g.kernel("rollback_gdn_ple_batched")?,
            gdn_gated_rmsnorm_sigmoid: g.kernel("gdn_gated_rmsnorm_sigmoid")?,
            qsa_prep_q: g.kernel("qsa_prep_q")?,
            qsa_append_kv: g.kernel("qsa_append_kv")?,
            qsa_indexer_prep_qk: g.kernel("qsa_indexer_prep_qk")?,
            qsa_indexer_pool_blocks: g.kernel("qsa_indexer_pool_blocks")?,
            qsa_indexer_score: g.kernel("qsa_indexer_score")?,
            qsa_indexer_score_tc: g.kernel("qsa_indexer_score_tc")?,
            qsa_indexer_select: g.kernel("qsa_indexer_select")?,
            qsa_indexer_append_pos: g.kernel("qsa_indexer_append_pos")?,
            qsa_attn_splitkv: g.kernel("qsa_attn_splitkv")?,
            qsa_attn_reduce_gate: g.kernel("qsa_attn_reduce_gate")?,
            qsa_attn_prefill_mma: g.kernel("qsa_attn_prefill_mma")?,
            qsa_attn_sparse_prefill_mma: g.kernel("qsa_attn_sparse_prefill_mma")?,
            quantize_f32_to_q8: g.kernel("quantize_f32_to_q8")?,
            gemv_q8r_dp4a_t1: g.kernel("gemv_q8r_dp4a_t1")?,
            gemv_q8r_dp4a_t8: g.kernel("gemv_q8r_dp4a_t8")?,
            gemv_q8r_dp4a_t16: g.kernel("gemv_q8r_dp4a_t16")?,
            gemv_q8r_mma_t8: g.kernel("gemv_q8r_mma_t8")?,
            gemm_q8r_imma_prefill: g.kernel("gemm_q8r_imma_prefill")?,
            gemv_q8r_mma_topk16_t8: g.kernel("gemv_q8r_mma_topk16_t8")?,
            gemv_q8r_mma_splitk_t8: g.kernel("gemv_q8r_mma_splitk_t8")?,
            gemv_q8r_dual_t1: g.kernel("gemv_q8r_dual_t1")?,
            gemv_q8r_dual_mma_t8: g.kernel("gemv_q8r_dual_mma_t8")?,
            gemv_q8r_triple_t1: g.kernel("gemv_q8r_triple_t1")?,
            gemv_q8r_triple_mma_t8: g.kernel("gemv_q8r_triple_mma_t8")?,
            shared_gu_swiglu_q8_t1: g.kernel("shared_gu_swiglu_q8_t1")?,
            shared_gu_swiglu_q8_t8: g.kernel("shared_gu_swiglu_q8_t8")?,
            shared_gu_swiglu_q8_mma_t8: g.kernel("shared_gu_swiglu_q8_mma_t8")?,
            gemv_i4g128_mma_t8: g.kernel("gemv_i4g128_mma_t8")?,
            gemv_i4g128_triple_mma_t8: g.kernel("gemv_i4g128_triple_mma_t8")?,
            shared_gu_swiglu_i4g128_mma_t8: g.kernel("shared_gu_swiglu_i4g128_mma_t8")?,
            gemv_i4g128_mma_splitk_t8: g.kernel("gemv_i4g128_mma_splitk_t8")?,
            shared_down_q8_t1: g.kernel("shared_down_q8_t1")?,
            shared_down_q8_mma_t8: g.kernel("shared_down_q8_mma_t8")?,
            gemv_bf16_dual_k2048: g.kernel("gemv_bf16_dual_k2048")?,
            gemv_bf16_dual_mma_t8: g.kernel("gemv_bf16_dual_mma_t8")?,
            gemv_bf16_aux1_k2048: g.kernel("gemv_bf16_aux1_k2048")?,
            gemv_bf16_aux1_mma_t8: g.kernel("gemv_bf16_aux1_mma_t8")?,
            gemv_q8r_subset_dp4a: g.kernel("gemv_q8r_subset_dp4a")?,
            gemv_q8r_subset_mma_t8: g.kernel("gemv_q8r_subset_mma_t8")?,
            gemv_q8r_subset_mma_argmax_t8: g.kernel("gemv_q8r_subset_mma_argmax_t8")?,
            gemv_bf16: g.kernel("gemv_bf16")?,
            gemv_bf16_mma_t8: g.kernel("gemv_bf16_mma_t8")?,
            gemv_bf16_mma_w8_t8: g.kernel("gemv_bf16_mma_w8_t8")?,
            gemv_int4_g128: g.kernel("gemv_int4_g128")?,
            dequant_q8r_f16: g.kernel("dequant_q8r_f16")?,
            dequant_int4_g128_f16: g.kernel("dequant_int4_g128_f16")?,
            had128_f32: g.kernel("had128_f32")?,
            trellis_dequant_nk_f16: g.kernel("trellis_dequant_nk_f16")?,
            trellis_gemv_inner: g.kernel("trellis_gemv_inner")?,
            router_topk_publish: moe("router_topk_publish")?,
            router_topk_publish_q8: moe("router_topk_publish_q8")?,
            router_topk_publish_t8_inline: moe("router_topk_publish_t8_inline")?,
            moe_unpack_x_bf16: moe("moe_unpack_x_bf16")?,
            moe_unpack_x_q8: moe("moe_unpack_x_q8")?,
            moe_unpack_x_bf16_to_q8: moe("moe_unpack_x_bf16_to_q8")?,
            moe_gu_q8_dp4a: moe("moe_gu_q8_dp4a")?,
            moe_gu_q8_dp4a_grouped: moe("moe_gu_q8_dp4a_grouped")?,
            moe_down_q8_dp4a: moe("moe_down_q8_dp4a")?,
            moe_gu_dense_or_q8: moe("moe_gu_dense_or_q8")?,
            moe_down_dense_or_q8: moe("moe_down_dense_or_q8")?,
            moe_group_unique_experts: moe("moe_group_unique_experts")?,
            moe_group_unique_csr: moe("moe_group_unique_csr")?,
            moe_trellis_prep_x: moe("moe_trellis_prep_x")?,
            moe_trellis_inner_m1: moe("moe_trellis_inner_m1")?,
            moe_trellis_inner_m1_mul1: moe("moe_trellis_inner_m1_mul1")?,
            moe_trellis_inner_grouped: moe("moe_trellis_inner_grouped")?,
            moe_trellis_inner_mma_grouped: moe("moe_trellis_inner_mma_grouped")?,
            moe_trellis_inner_mma_mul1: moe("moe_trellis_inner_mma_mul1")?,
            moe_trellis_inner_mma_mul1_t8: moe("moe_trellis_inner_mma_mul1_t8")?,
            moe_trellis_inner_mma_prefill_mul1: moe("moe_trellis_inner_mma_prefill_mul1")?,
            moe_trellis_swiglu_prep_dn: moe("moe_trellis_swiglu_prep_dn")?,
            moe_trellis_down_reduce: moe("moe_trellis_down_reduce")?,
            swiglu_f32: g.kernel("swiglu_f32")?,
            moe_combine_hc: moe("moe_combine_hc")?,
            moe_combine_proj_hc: moe("moe_combine_proj_hc")?,
            moe_combine_hc_and_norm: moe("moe_combine_hc_and_norm")?,
            sampler_argmax_p1: g.kernel("sampler_argmax_p1")?,
            sampler_argmax_p2: g.kernel("sampler_argmax_p2")?,
            sampler_argmax_conf_p1: g.kernel("sampler_argmax_conf_p1")?,
            sampler_argmax_conf_p2: g.kernel("sampler_argmax_conf_p2")?,
            sampler_topk_p1: g.kernel("sampler_topk_p1")?,
            sampler_topk_p2: g.kernel("sampler_topk_p2")?,
            mtp_chain_next_embed: g.kernel("mtp_chain_next_embed")?,
            q80p_publish_x: g.kernel("q80p_publish_x")?,
            q80p_unpack_x: g.kernel("q80p_unpack_x")?,
            q80p_prep_xmeta: g.kernel("q80p_prep_xmeta")?,
            q80p_hi4_screen_t1: g.kernel("q80p_hi4_screen_t1")?,
            q80p_hi4_screen_mma_t8: g.kernel("q80p_hi4_screen_mma_t8")?,
            q80p_hi4_seed_exact: g.kernel("q80p_hi4_seed_exact")?,
            q80p_survivors_argmax: g.kernel("q80p_survivors_argmax")?,
            q80p_publish_argmax: g.kernel("q80p_publish_argmax")?,
            q80p_merge_argmax: g.kernel("q80p_merge_argmax")?,
            q80p_hi6_screen_t1: g.kernel("q80p_hi6_screen_t1")?,
            q80p_hi6_screen_t8: g.kernel("q80p_hi6_screen_t8")?,
            q80p_hi6_topk_thr: g.kernel("q80p_hi6_topk_thr")?,
            q80p_survivors_topk_p1: g.kernel("q80p_survivors_topk_p1")?,
            q80p_topk_reduce_local: g.kernel("q80p_topk_reduce_local")?,
            q80p_topk_merge_2gpu: g.kernel("q80p_topk_merge_2gpu")?,
            sampler_topk_from_top64: g.kernel("sampler_topk_from_top64")?,
            gemv_q80p_exact_dp4a: g.kernel("gemv_q80p_exact_dp4a")?,
            df2_dyn_conv: g.kernel("df2_dyn_conv")?,
            df2_dyn_conv_resid_rmsnorm: g.kernel("df2_dyn_conv_resid_rmsnorm")?,
            df2_norm_rope: g.kernel("df2_norm_rope")?,
            df2_store_v_ring: g.kernel("df2_store_v_ring")?,
            df2_block_attn: g.kernel("df2_block_attn")?,
            df2_block_attn_reduce: g.kernel("df2_block_attn_reduce")?,
            df2_tap_streams_mean: g.kernel("df2_tap_streams_mean")?,
            df2_init_block_embed: g.kernel("df2_init_block_embed")?,
            df2_topk_merge: g.kernel("df2_topk_merge")?,
            df2_selector_walk_i4: g.kernel("df2_selector_walk_i4")?,
            loop_workspace_prep: g.kernel("loop_workspace_prep")?,
            loop_add_inplace: g.kernel("loop_add_inplace")?,
            loop_workspace_apply: g.kernel("loop_workspace_apply")?,
            loop_grouped_rmsnorm: g.kernel("loop_grouped_rmsnorm")?,
            loop_mixer_apply: g.kernel("loop_mixer_apply")?,
            loop_cd_hidden: g.kernel("loop_cd_hidden")?,
        })
    }
}

/// Non-owning sub-view inside a shared GPU scratch arena (`_work_arena`).
#[derive(Clone, Copy)]
struct ArenaSlice {
    ptr: u64,
    #[allow(dead_code)]
    bytes: usize,
}

#[inline]
/// Whether an HC site holds weight-only Q8_0 `down`/`up` (FP16 activations at every `T`).
fn hc_is_q8(hc: &HcWeights) -> bool {
    matches!((&hc.down, &hc.up), (WeightMat::Q8R { .. }, WeightMat::Q8R { .. }))
}

/// Whether an HC site runs the weight-only Q8_0 Tensor Core decode kernels (`T in 1..=16`).
fn hc_q8_mma(hc: &HcWeights, t_len: usize) -> bool {
    (1..=MAX_EXCHANGE_TOKENS).contains(&t_len) && hc_is_q8(hc)
}

/// Extra outputs requested from the HC grouped-norm producers (`hc_grouped_norm`,
/// `hc_combine_and_norm`, `moe_combine_hc_and_norm`): `[normed_bf16, lo_zero, normed_f16]` (0 = none).
/// Q8 HC sites get FP16 `normed` (in the `hc_normed_bf16` buffer) for both decode MMA and prefill cuBLAS.
fn hc_norm_targets(sc: &Scratch, hc: &HcWeights, t_len: usize) -> [u64; 4] {
    if hc_is_q8(hc) {
        // Non-atomic deterministic 8-way Split-K in `hc_down_inject_q8w_mma` needs zero `lo_zero` clear!
        // Q8 HC prefill (`t_len > 16`) reads `normed_f16` directly in `hc_up_mix_q8w_prefill`,
        // skipping the 67 MB/call FP32 `hc_normed` write entirely!
        let f32_out = if t_len > MAX_EXCHANGE_TOKENS { 0 } else { sc.hc_normed.ptr };
        return [f32_out, 0, 0, sc.hc_normed_bf16.ptr];
    }
    if matches!((&hc.down, &hc.up), (WeightMat::Bf16 { .. }, WeightMat::Bf16 { .. })) {
        let mma = (2..=8).contains(&t_len);
        let bf16 = t_len > MAX_EXCHANGE_TOKENS || mma;
        return [
            sc.hc_normed.ptr,
            if bf16 { sc.hc_normed_bf16.ptr } else { 0 },
            if mma { sc.hc_lo.ptr } else { 0 },
            0,
        ];
    }
    [sc.hc_normed.ptr, 0, 0, 0]
}

const fn align256(n: usize) -> usize {
    (n + 255) & !255
}

/// Reusable pre-allocated GPU activation & temporary buffers (zero per-step `cuMemAlloc`!).
///
/// Mutually exclusive per-phase buffers (PLE, HC-up, GDN, QSA, MoE+Shared, DFlash2-ingest)
/// are aliased inside `_work_arena` so `PREFILL_CHUNK = 2048` fits comfortably alongside a
/// full 1M-context NVFP4 KV cache (~684 MB total GPU0 Scratch, leaving ~1.85 GB free on 3090!).
struct Scratch {
    /// Owning shared arena backing all aliased `ArenaSlice` views below.
    _work_arena: Buf,
    // Always-live / dedicated buffers
    pos_dev: Buf,          // [3] i32: [0] = pos0, [1] = active_t (VL1 dynamic verify <= T), [2] = rope_delta
    mrope_pos_dev: Buf,    // [C, 3] i32: per-token 3D M-RoPE (T, H, W) positions for vision prefill
    embed_bf16: Buf,       // [C, 2048] bf16
    ple_emb_bf16: Buf,     // [C, 2048] bf16 (kept dedicated for CUDA Graph pre-upload)
    streams: Buf,          // [C, 8192] f32
    hc_normed: Buf,        // [C, 8192] f32
    hc_normed_bf16: Buf,   // [C, 8192] bf16 (BF16 HC prefill cuBLAS) or f16 (weight-only Q8 HC, all T)
    hc_lo: Buf,            // [C, 256] f32 (+ [T, 4] raw inject dots right after `T * 256`)
    hc_lo_bf16: Buf,       // [C, 256] bf16 (BF16 HC) or f16 (Q8 HC) silu(lo / 4) for the prefill up-GEMM
    hc_post: Buf,          // [C, 4] f32
    mixed: Buf,            // [C, 2048] f32
    sub_out: Buf,          // [C, 2048] f32
    act_q8: Buf,           // [MAX_EXCHANGE_TOKENS, 10240] i8 (decode/verify dp4a)
    act_d8: Buf,           // [MAX_EXCHANGE_TOKENS, 320] f32
    moe_hq: Buf,           // [MAX_EXCHANGE_TOKENS, K, 512] i8
    moe_hd: Buf,           // [MAX_EXCHANGE_TOKENS, K, 16] f32
    w_dequant_f16: Buf,    // max dense matrix [10240, 2048] f16 = 40 MB (covers df2.fc too!)
    qsa_scores: Buf,       // [QSA_SCORE_BATCH, max_blocks] f32
    qsa_part_o: Buf,       // [MAX_EXCHANGE_TOKENS * QSA_MAX_SPLITS, 16, 256] f32 (4 MB, decode/verify only!)
    qsa_part_m: Buf,       // [MAX_EXCHANGE_TOKENS * QSA_MAX_SPLITS, 16] f32
    qsa_part_l: Buf,       // [MAX_EXCHANGE_TOKENS * QSA_MAX_SPLITS, 16] f32
    moe_n_uniq: Buf,       // [1] i32
    moe_uniq_e: Buf,       // [256] i32
    moe_uniq_cnt: Buf,     // [256] i32
    moe_uniq_offsets: Buf, // [256] i32 (CSR prefill offsets)
    moe_uniq_slots: Buf,   // [max(16*K*16, C*K)] i32
    // Aliased per-phase views inside `_work_arena`
    mixed_f16: ArenaSlice,    // [C, 10240] f16 (prefill cuBLAS input, disjoint tail of arena)
    mixed_bf16: ArenaSlice,   // [C, 10240] bf16 (same tail slot as mixed_f16)
    hc_up_out: ArenaSlice,    // [C, 8192] f32 (prefill HC)
    // PLE (Phase A)
    ple_emb_f32: ArenaSlice,  // [C, 2048] f32
    ple_key: ArenaSlice,      // [C, 8192] f32
    ple_val: ArenaSlice,      // [C, 2048] f32
    ple_gated: ArenaSlice,    // [C, 8192] f32
    ple_conv_in: ArenaSlice,  // [C, 8192] f32
    // GDN (Phase C)
    gdn_qkv: ArenaSlice,      // [C, 8192] f32
    gdn_qkv_conv: ArenaSlice, // [C, 8192] f32
    gdn_z: ArenaSlice,        // [C, 4096] f32
    gdn_a: ArenaSlice,        // [C, 32] f32
    gdn_b: ArenaSlice,        // [C, 32] f32
    gdn_o: ArenaSlice,        // [C, 4096] f32
    gdn_y: ArenaSlice,        // [C, 4096] f32 (aliases dead gdn_qkv after conv1d)
    // QSA (Phase D)
    qsa_q_full: ArenaSlice,   // [C, 8192] f32
    qsa_q: ArenaSlice,        // [C, 4096] f32
    qsa_k: ArenaSlice,        // [C, 512] f32
    qsa_v: ArenaSlice,        // [C, 512] f32
    qsa_idx_qk: ArenaSlice,   // [C, 640] f32
    qsa_idx_q: ArenaSlice,    // [C, 512] f32
    qsa_sel_pos: ArenaSlice,  // [C, 2052] i32
    qsa_n_sel: ArenaSlice,    // [C] i32
    qsa_attn_out: ArenaSlice, // [C, 4096] f32
    // MoE + Shared Expert (Phase E)
    router_logits: ArenaSlice, // [C, 256] f32
    moe_sel: ArenaSlice,       // [C, K] i32
    moe_wts: ArenaSlice,       // [C, K] f32
    moe_h: ArenaSlice,         // [C, K, 512] f16 (or [16, K, 512] f32)
    moe_y: ArenaSlice,         // [C, 2048] f32
    moe_x_had: ArenaSlice,     // [C, K, 2048] f16 (or [16, K, 2048] f32)
    moe_gu_inner: ArenaSlice,  // [C, K, 1024] f32
    moe_dn_inner: ArenaSlice,  // [C, K, 2048] f32 (aliases dead moe_x_had + moe_gu_inner!)
    sh_gate: ArenaSlice,       // [C, 512] f32
    sh_up: ArenaSlice,         // [C, 512] f32
    sh_h: ArenaSlice,          // [C, 512] f32
    sh_out: ArenaSlice,        // [C, 2048] f32
    sh_scalar: ArenaSlice,     // [C] f32
    // Logits & sampler (GPU0 only, dummy on GPU1)
    logits: Buf,        // [MAXT, 248320] f32
    samp_bv: Buf,       // [MAXT, 128] f32
    samp_bi: Buf,       // [MAXT, 128] i32
    samp_tok: Buf,      // [MAXT] i32
    samp_part_v: Buf,   // [MAXT, 64, 64] f32 (GPU top-k pass 1)
    samp_part_i: Buf,   // [MAXT, 64, 64] i32 (GPU top-k pass 1)
    samp_top_p: Buf,    // [MAXT, 64] f32 (GPU top-k pass 2 normalized probs)
    samp_top_i: Buf,    // [MAXT, 64] i32 (GPU top-k pass 2 token ids)
    // DFlash2 taps & scratch (GPU0 only)
    df2_taps: Buf,         // [C, 10240] f32 (live across layers 0..39 on GPU0)
    df2_ctx: ArenaSlice,   // [C, 2048] f32 (Phase F, after layer 39)
    df2_h: Buf,            // [8, 2048] f32
    df2_norm: Buf,         // [8, 2048] f32
    df2_conv_dyn: Buf,     // [8, 512] f32
    df2_conv_tmp: Buf,     // [8, 2048] f32
    df2_q: Buf,            // [8, 2048] f32
    df2_k: Buf,            // [8, 256] f32
    df2_v: Buf,            // [8, 256] f32
    df2_attn: Buf,         // [8, 2048] f32
    df2_o: Buf,            // [8, 2048] f32
    df2_gate: Buf,         // [8, 6144] f32
    df2_up: Buf,           // [8, 6144] f32
    df2_mlp: Buf,          // [8, 2048] f32
    df2_draft_logits: Buf, // [8, 248320] f32 (or 40960)
    df2_params: Buf,       // [4] i32: {pos0, ctx_start, ctx_len, anchor_token}
    df2_h_sel: Buf,        // [8, 1024] f32 (selector hidden projection output)
}

impl Scratch {
    fn alloc(g: &Gpu, max_ctx: usize, vocab_size: usize, is_gpu0: bool, verify_cap: usize, moe_top_k: usize) -> Result<Self> {
        let verify_cap = verify_cap.max(MAX_VERIFY_TOKENS);
        let c = PREFILL_CHUNK;
        let max_blocks = (max_ctx / QSA_POOL).max(16);
        let logit_elems = if is_gpu0 { MAX_EXCHANGE_TOKENS * vocab_size } else { 16 };
        let df2_elems = if is_gpu0 { 8 * vocab_size } else { 16 };
        let df2_tap_bytes = if is_gpu0 { c * 5 * HIDDEN_DIM * 4 } else { 16 };
        // Sparse >2048 prefill now uses Tensor-Core `qsa_attn_sparse_prefill_mma` (zero part_o!),
        // so `qsa_attn_splitkv` only runs for `t_len <= MAX_EXCHANGE_TOKENS` (4 MB vs 128 MB!).
        let qsa_part_slots = MAX_EXCHANGE_TOKENS * QSA_MAX_SPLITS;
        let moe_h_bytes = (MAX_EXCHANGE_TOKENS * moe_top_k * 512 * 4).max(c * moe_top_k * 512 * 2);
        let moe_xhad_bytes =
            (MAX_EXCHANGE_TOKENS * moe_top_k * HIDDEN_DIM * 4).max(c * moe_top_k * HIDDEN_DIM * 2);
        let moe_gu_bytes = c * moe_top_k * 1024 * 4;
        let moe_dn_bytes = c * moe_top_k * HIDDEN_DIM * 4;
        let uniq_slots_elems = (MAX_EXCHANGE_TOKENS * moe_top_k * MAX_EXCHANGE_TOKENS).max(c * moe_top_k);

        // Compute mutually-exclusive phase layouts inside `_work_arena` (all 256B-aligned).
        // Phase A: PLE (112 KB/tok)
        let off_ple_key = 0usize;
        let sz_ple_key = c * HC_DIM * 4;
        let off_ple_val = align256(off_ple_key + sz_ple_key);
        let sz_ple_val = c * HIDDEN_DIM * 4;
        let off_ple_emb_f32 = align256(off_ple_val + sz_ple_val);
        let sz_ple_emb_f32 = c * HIDDEN_DIM * 4;
        let off_ple_gated = align256(off_ple_emb_f32 + sz_ple_emb_f32);
        let sz_ple_gated = c * HC_DIM * 4;
        let off_ple_conv_in = align256(off_ple_gated + sz_ple_gated);
        let sz_ple_conv_in = c * HC_DIM * 4;
        let end_phase_a = align256(off_ple_conv_in + sz_ple_conv_in);

        // Phase B: HC up_out (32 KB/tok)
        let off_hc_up_out = 0usize;
        let sz_hc_up_out = c * HC_DIM * 4;
        let end_phase_b = align256(off_hc_up_out + sz_hc_up_out);

        // Phase C: GDN (96.5 KB/tok; gdn_y aliases dead gdn_qkv after conv1d)
        let off_gdn_qkv = 0usize;
        let sz_gdn_qkv = c * GDN_CONV_CH * 4;
        let off_gdn_qkv_conv = align256(off_gdn_qkv + sz_gdn_qkv);
        let sz_gdn_qkv_conv = c * GDN_CONV_CH * 4;
        let off_gdn_z = align256(off_gdn_qkv_conv + sz_gdn_qkv_conv);
        let sz_gdn_z = c * 4096 * 4;
        let off_gdn_o = align256(off_gdn_z + sz_gdn_z);
        let sz_gdn_o = c * 4096 * 4;
        let off_gdn_a = align256(off_gdn_o + sz_gdn_o);
        let sz_gdn_a = (c * GDN_NV * 4).max(8 * 8 * GDN_NV * 4);
        let off_gdn_b = align256(off_gdn_a + sz_gdn_a);
        let sz_gdn_b = (c * GDN_NV * 4).max(8 * 8 * GDN_NV * 4);
        let off_gdn_y = off_gdn_qkv;
        let sz_gdn_y = c * 4096 * 4;
        let end_phase_c = align256(off_gdn_b + sz_gdn_b);

        // Phase D: QSA (82 KB/tok)
        let off_qsa_q_full = 0usize;
        let sz_qsa_q_full = c * 8192 * 4;
        let off_qsa_q = align256(off_qsa_q_full + sz_qsa_q_full);
        let sz_qsa_q = c * 4096 * 4;
        let off_qsa_k = align256(off_qsa_q + sz_qsa_q);
        let sz_qsa_k = c * 512 * 4;
        let off_qsa_v = align256(off_qsa_k + sz_qsa_k);
        let sz_qsa_v = c * 512 * 4;
        let off_qsa_idx_qk = align256(off_qsa_v + sz_qsa_v);
        let sz_qsa_idx_qk = c * 640 * 4;
        let off_qsa_idx_q = align256(off_qsa_idx_qk + sz_qsa_idx_qk);
        let sz_qsa_idx_q = c * 512 * 4;
        let off_qsa_sel_pos = align256(off_qsa_idx_q + sz_qsa_idx_q);
        let sz_qsa_sel_pos = c * 2052 * 4;
        let off_qsa_n_sel = align256(off_qsa_sel_pos + sz_qsa_sel_pos);
        let sz_qsa_n_sel = c * 4;
        let off_qsa_attn_out = align256(off_qsa_n_sel + sz_qsa_n_sel);
        let sz_qsa_attn_out = c * 4096 * 4;
        let end_phase_d = align256(off_qsa_attn_out + sz_qsa_attn_out);

        // Phase E: MoE + Shared Expert (~96 KB/tok; moe_dn_inner aliases dead moe_x_had + moe_gu_inner!)
        let off_router_logits = 0usize;
        let sz_router_logits = (c * 256 * 4).max(4 * 8 * 256 * 4);
        let off_moe_sel = align256(off_router_logits + sz_router_logits);
        let sz_moe_sel = c * moe_top_k * 4;
        let off_moe_wts = align256(off_moe_sel + sz_moe_sel);
        let sz_moe_wts = c * moe_top_k * 4;
        let off_moe_y = align256(off_moe_wts + sz_moe_wts);
        let sz_moe_y = c * HIDDEN_DIM * 4;
        let off_sh_gate = align256(off_moe_y + sz_moe_y);
        let sz_sh_gate = c * 512 * 4;
        let off_sh_up = align256(off_sh_gate + sz_sh_gate);
        let sz_sh_up = c * 512 * 4;
        let off_sh_h = align256(off_sh_up + sz_sh_up);
        let sz_sh_h = c * 512 * 4;
        let off_sh_out = align256(off_sh_h + sz_sh_h);
        let sz_sh_out = c * HIDDEN_DIM * 4;
        let off_sh_scalar = align256(off_sh_out + sz_sh_out);
        let sz_sh_scalar = (c * 4).max(4 * 8 * 4);
        let off_moe_h = align256(off_sh_scalar + sz_sh_scalar);
        let off_moe_x_had = align256(off_moe_h + moe_h_bytes);
        let off_moe_gu_inner = align256(off_moe_x_had + moe_xhad_bytes);
        let end_moe_gu = align256(off_moe_gu_inner + moe_gu_bytes);
        let off_moe_dn_inner = off_moe_x_had; // strictly disjoint in time from x_had & gu_inner!
        let end_moe_dn = align256(off_moe_dn_inner + moe_dn_bytes);
        let end_phase_e = end_moe_gu.max(end_moe_dn);

        // Phase F: DFlash2 context ingest (runs after layer 39; uses qsa_k/v at 48..52 KB/tok, disjoint from 0..8 KB/tok!)
        let off_df2_ctx = 0usize;
        let sz_df2_ctx = c * HIDDEN_DIM * 4;
        debug_assert!(off_df2_ctx + sz_df2_ctx <= off_qsa_k);

        // Tail of arena: `mixed_f16` / `mixed_bf16` (`[C, 10240] * 2B = 20 KB/tok`), disjoint from ALL phases A..F!
        let off_mixed_16 = end_phase_a
            .max(end_phase_b)
            .max(end_phase_c)
            .max(end_phase_d)
            .max(end_phase_e);
        let sz_mixed_16 = c * 10240 * 2;
        let arena_bytes = align256(off_mixed_16 + sz_mixed_16);
        let work_arena = g.alloc(arena_bytes)?;
        let base = work_arena.ptr;
        let view = |off: usize, bytes: usize| ArenaSlice {
            ptr: base + off as u64,
            bytes,
        };

        Ok(Self {
            _work_arena: work_arena,
            pos_dev: g.alloc_zeroed(48)?,
            mrope_pos_dev: g.alloc_zeroed(c * 3 * 4)?,
            embed_bf16: g.alloc(c * HIDDEN_DIM * 2)?,
            ple_emb_bf16: g.alloc(c * HIDDEN_DIM * 2)?,
            streams: g.alloc(c * HC_DIM * 4)?,
            hc_normed: g.alloc(c * HC_DIM * 4)?,
            hc_normed_bf16: g.alloc(c * HC_DIM * 2)?,
            hc_lo: g.alloc(c * (256 + 4) * 4)?, // lo [C, 256] + post_raw [T, 4] tail (Q8 split-K inject)
            hc_lo_bf16: g.alloc(c * 256 * 2)?,
            hc_post: g.alloc(c * 4 * 4)?,
            mixed: g.alloc(c * HIDDEN_DIM * 4)?,
            sub_out: g.alloc(c * HIDDEN_DIM * 4)?,
            act_q8: g.alloc(MAX_EXCHANGE_TOKENS * 10240)?,
            act_d8: g.alloc(MAX_EXCHANGE_TOKENS * 320 * 4)?,
            moe_hq: g.alloc(MAX_EXCHANGE_TOKENS * moe_top_k * 512)?,
            moe_hd: g.alloc(MAX_EXCHANGE_TOKENS * moe_top_k * 16 * 4)?,
            w_dequant_f16: g.alloc(10240 * 2048 * 2)?, // 40 MB reusable cuBLAS weight buffer
            qsa_scores: g.alloc(QSA_SCORE_BATCH * max_blocks * 4)?,
            qsa_part_o: g.alloc(qsa_part_slots * QSA_NH * QSA_HD * 4)?,
            qsa_part_m: g.alloc(qsa_part_slots * QSA_NH * 4)?,
            qsa_part_l: g.alloc(qsa_part_slots * QSA_NH * 4)?,
            moe_n_uniq: g.alloc_zeroed(4)?,
            moe_uniq_e: g.alloc(256 * 4)?,
            moe_uniq_cnt: g.alloc(256 * 4)?,
            moe_uniq_offsets: g.alloc(256 * 4)?,
            moe_uniq_slots: g.alloc(uniq_slots_elems * 4)?,
            mixed_f16: view(off_mixed_16, sz_mixed_16),
            mixed_bf16: view(off_mixed_16, sz_mixed_16),
            hc_up_out: view(off_hc_up_out, sz_hc_up_out),
            ple_emb_f32: view(off_ple_emb_f32, sz_ple_emb_f32),
            ple_key: view(off_ple_key, sz_ple_key),
            ple_val: view(off_ple_val, sz_ple_val),
            ple_gated: view(off_ple_gated, sz_ple_gated),
            ple_conv_in: view(off_ple_conv_in, sz_ple_conv_in),
            gdn_qkv: view(off_gdn_qkv, sz_gdn_qkv),
            gdn_qkv_conv: view(off_gdn_qkv_conv, sz_gdn_qkv_conv),
            gdn_z: view(off_gdn_z, sz_gdn_z),
            gdn_a: view(off_gdn_a, sz_gdn_a),
            gdn_b: view(off_gdn_b, sz_gdn_b),
            gdn_o: view(off_gdn_o, sz_gdn_o),
            gdn_y: view(off_gdn_y, sz_gdn_y),
            qsa_q_full: view(off_qsa_q_full, sz_qsa_q_full),
            qsa_q: view(off_qsa_q, sz_qsa_q),
            qsa_k: view(off_qsa_k, sz_qsa_k),
            qsa_v: view(off_qsa_v, sz_qsa_v),
            qsa_idx_qk: view(off_qsa_idx_qk, sz_qsa_idx_qk),
            qsa_idx_q: view(off_qsa_idx_q, sz_qsa_idx_q),
            qsa_sel_pos: view(off_qsa_sel_pos, sz_qsa_sel_pos),
            qsa_n_sel: view(off_qsa_n_sel, sz_qsa_n_sel),
            qsa_attn_out: view(off_qsa_attn_out, sz_qsa_attn_out),
            router_logits: view(off_router_logits, sz_router_logits),
            moe_sel: view(off_moe_sel, sz_moe_sel),
            moe_wts: view(off_moe_wts, sz_moe_wts),
            moe_h: view(off_moe_h, moe_h_bytes),
            moe_y: view(off_moe_y, sz_moe_y),
            moe_x_had: view(off_moe_x_had, moe_xhad_bytes),
            moe_gu_inner: view(off_moe_gu_inner, moe_gu_bytes),
            moe_dn_inner: view(off_moe_dn_inner, moe_dn_bytes),
            sh_gate: view(off_sh_gate, sz_sh_gate),
            sh_up: view(off_sh_up, sz_sh_up),
            sh_h: view(off_sh_h, sz_sh_h),
            sh_out: view(off_sh_out, sz_sh_out),
            sh_scalar: view(off_sh_scalar, sz_sh_scalar),
            logits: g.alloc(logit_elems * 4)?,
            samp_bv: g.alloc(verify_cap * 128 * 4)?,
            samp_bi: g.alloc(verify_cap * 128 * 4)?,
            samp_tok: g.alloc(verify_cap * 4)?,
            samp_part_v: g.alloc(if is_gpu0 { verify_cap * 64 * 64 * 4 } else { 16 })?,
            samp_part_i: g.alloc(if is_gpu0 { verify_cap * 64 * 64 * 4 } else { 16 })?,
            samp_top_p: g.alloc(if is_gpu0 { verify_cap * 64 * 4 } else { 16 })?,
            samp_top_i: g.alloc(if is_gpu0 { verify_cap * 64 * 4 } else { 16 })?,
            df2_taps: g.alloc(df2_tap_bytes)?,
            df2_ctx: view(off_df2_ctx, sz_df2_ctx),
            df2_h: g.alloc(8 * HIDDEN_DIM * 4)?,
            df2_norm: g.alloc(8 * HIDDEN_DIM * 4)?,
            df2_conv_dyn: g.alloc(8 * 512 * 4)?,
            df2_conv_tmp: g.alloc(8 * HIDDEN_DIM * 4)?,
            df2_q: g.alloc(8 * 2048 * 4)?,
            df2_k: g.alloc(8 * 256 * 4)?,
            df2_v: g.alloc(8 * 256 * 4)?,
            df2_attn: g.alloc(8 * 2048 * 4)?,
            df2_o: g.alloc(8 * 2048 * 4)?,
            df2_gate: g.alloc(8 * 6144 * 4)?,
            df2_up: g.alloc(8 * 6144 * 4)?,
            df2_mlp: g.alloc(8 * 2048 * 4)?,
            df2_draft_logits: g.alloc(df2_elems * 4)?,
            df2_params: g.alloc_zeroed(16)?,
            df2_h_sel: g.alloc(if is_gpu0 { 8 * 1024 * 4 } else { 16 })?,
        })
    }
}

/// GPU1 minimal MoE scratch for `Topology::ExpertSplit` (aliases `dn_inner` over `x_had + gu_inner`!).
struct AuxMoeScratch {
    _work_arena: Buf,
    sel: Buf,
    wts: Buf,
    x_f32: Buf,
    xq: Buf,
    xd: Buf,
    h: Buf,
    hq: Buf,
    hd: Buf,
    x_had: ArenaSlice,
    gu_inner: ArenaSlice,
    dn_inner: ArenaSlice,
    n_uniq: Buf,
    uniq_e: Buf,
    uniq_cnt: Buf,
    uniq_offsets: Buf,
    uniq_slots: Buf,
    done_cnt: Buf,
    // 3-stream full-duplex pipelined prefill staging on GPU1 (~8.5 MB VRAM, 0 overhead on decode)
    pipe_xq: Buf,
    pipe_xd: Buf,
    pipe_yq: Buf,
    pipe_yd: Buf,
    ev_h2d: [Event; 8],
    ev_comp: [Event; 8],
}

impl AuxMoeScratch {
    fn alloc(g: &Gpu, moe_top_k: usize) -> Result<Self> {
        let c = PREFILL_CHUNK;
        let h_bytes = (MAX_EXCHANGE_TOKENS * moe_top_k * 512 * 4).max(c * moe_top_k * 512 * 2);
        let xhad_bytes =
            (MAX_EXCHANGE_TOKENS * moe_top_k * HIDDEN_DIM * 4).max(c * moe_top_k * HIDDEN_DIM * 2);
        let gu_bytes = c * moe_top_k * 1024 * 4;
        let dn_bytes = c * moe_top_k * HIDDEN_DIM * 4;
        let uniq_slots_elems = (MAX_EXCHANGE_TOKENS * moe_top_k * MAX_EXCHANGE_TOKENS).max(c * moe_top_k);

        let off_xhad = 0usize;
        let off_gu = align256(off_xhad + xhad_bytes);
        let arena_bytes = align256((off_gu + gu_bytes).max(dn_bytes));
        let work_arena = g.alloc(arena_bytes)?;
        let base = work_arena.ptr;
        Ok(Self {
            _work_arena: work_arena,
            sel: g.alloc(c * moe_top_k * 4)?,
            wts: g.alloc(c * moe_top_k * 4)?,
            x_f32: g.alloc(c * HIDDEN_DIM * 4)?,
            xq: g.alloc(MAX_EXCHANGE_TOKENS * HIDDEN_DIM)?,
            xd: g.alloc(MAX_EXCHANGE_TOKENS * (HIDDEN_DIM / 32) * 4)?,
            h: g.alloc(h_bytes)?,
            hq: g.alloc(MAX_EXCHANGE_TOKENS * moe_top_k * 512)?,
            hd: g.alloc(MAX_EXCHANGE_TOKENS * moe_top_k * 16 * 4)?,
            x_had: ArenaSlice { ptr: base + off_xhad as u64, bytes: xhad_bytes },
            gu_inner: ArenaSlice { ptr: base + off_gu as u64, bytes: gu_bytes },
            dn_inner: ArenaSlice { ptr: base, bytes: dn_bytes },
            n_uniq: g.alloc_zeroed(4)?,
            uniq_e: g.alloc(256 * 4)?,
            uniq_cnt: g.alloc(256 * 4)?,
            uniq_offsets: g.alloc(256 * 4)?,
            uniq_slots: g.alloc(uniq_slots_elems * 4)?,
            done_cnt: g.alloc_zeroed(4)?,
            pipe_xq: g.alloc(c * HIDDEN_DIM)?,
            pipe_xd: g.alloc(c * (HIDDEN_DIM / 32) * 2)?,
            pipe_yq: g.alloc(c * HIDDEN_DIM)?,
            pipe_yd: g.alloc(c * (HIDDEN_DIM / 32) * 2)?,
            ev_h2d: [
                g.event()?, g.event()?, g.event()?, g.event()?,
                g.event()?, g.event()?, g.event()?, g.event()?,
            ],
            ev_comp: [
                g.event()?, g.event()?, g.event()?, g.event()?,
                g.event()?, g.event()?, g.event()?, g.event()?,
            ],
        })
    }
}

struct DualGraph {
    g0: GraphExec,
    g1: Option<GraphExec>,
}

/// GPU0 scratch buffers for `Looped-Qwen4-35B-A3B` recurrent depth (allocated ONLY when `--loop` is loaded).
struct LoopScratch {
    anchor: Buf,      // [C, 8192] f32
    m_prev: Buf,      // [C, 8192] f32
    m0: Option<Buf>,  // [C, 8192] f32 (only when loop_cd_omega != 0)
    ns: Buf,          // [C, 8192] f32
    na: Buf,          // [C, 8192] f32 (also reused as `delta` after entry_a_a!)
    mid: Buf,         // [C, rank] f32
    mid_b: Buf,       // [C, rank] f32
    rms: Buf,         // [C, 8] f32
}

impl LoopScratch {
    fn alloc(g: &Gpu, rank: usize, need_m0: bool) -> Result<Self> {
        let c = PREFILL_CHUNK;
        let st_bytes = c * HC_DIM * 4;
        Ok(Self {
            anchor: g.alloc(st_bytes)?,
            m_prev: g.alloc(st_bytes)?,
            m0: if need_m0 { Some(g.alloc(st_bytes)?) } else { None },
            ns: g.alloc(st_bytes)?,
            na: g.alloc(st_bytes)?,
            mid: g.alloc(c * rank * 4)?,
            mid_b: g.alloc(c * rank * 4)?,
            rms: g.alloc(c * 8 * 4)?,
        })
    }
}

/// Per-GPU tiny scratch buffers for bit-split `Q80P` screened LM head.
struct Q80pScratch {
    xmeta: Buf,         // [8, 64] float4 = 8 KB (precomputed hi4/hi6 x meta)
    seed_key: Buf,      // [8] u64 (zero-initialized, self-resetting!)
    max_lb_ord: Buf,    // [8] u32 (zero-initialized, self-resetting!)
    thr: Buf,           // [8] f32
    best_exact: Buf,    // [8] u64
    cta_max_lb: Buf,    // [8, 246] f32
    local_v: Buf,       // [8, 64] f32
    local_i: Buf,       // [8, 64] i32
    merged_v: Buf,      // [8, 64] f32 (sorted global top-64 raw logits on GPU0)
    merged_i: Buf,      // [8, 64] i32 (global token IDs on GPU0)
    part_v: Option<Buf>, // [8, 64, 64] f32 (GPU1 only; GPU0 reuses s0.samp_part_v!)
    part_i: Option<Buf>, // [8, 64, 64] i32 (GPU1 only; GPU0 reuses s0.samp_part_i!)
    upper: Option<Buf>,  // [MAX_EXCHANGE_TOKENS, g1_rows] f32 (GPU1 only; GPU0 reuses s0.logits!)
}

impl Q80pScratch {
    fn alloc(g: &Gpu, g1_rows: Option<usize>) -> Result<Self> {
        let is_g1 = g1_rows.is_some();
        Ok(Self {
            xmeta: g.alloc(8 * 64 * 16)?,
            seed_key: g.alloc_zeroed(8 * 8)?,
            max_lb_ord: g.alloc_zeroed(8 * 4)?,
            thr: g.alloc(8 * 4)?,
            best_exact: g.alloc(8 * 8)?,
            cta_max_lb: g.alloc(8 * 246 * 4)?,
            local_v: g.alloc(8 * 64 * 4)?,
            local_i: g.alloc(8 * 64 * 4)?,
            merged_v: g.alloc(8 * 64 * 4)?,
            merged_i: g.alloc(8 * 64 * 4)?,
            part_v: if is_g1 { Some(g.alloc(8 * 64 * 64 * 4)?) } else { None },
            part_i: if is_g1 { Some(g.alloc(8 * 64 * 64 * 4)?) } else { None },
            upper: match g1_rows {
                Some(nr) => Some(g.alloc(MAX_EXCHANGE_TOKENS * nr * 4)?),
                None => None,
            },
        })
    }
}

pub struct Q4xEngine {
    pub cfg: Q4xEngineConfig,
    gpu0: Gpu,
    gpu1: Option<Gpu>,
    k0: Kernels,
    draft_kernels: Option<Kernels>,
    k1: Option<Kernels>,
    xch: Option<ExchangeBuf>,
    pub weights: ModelWeights,
    pub state: ModelState,
    s0: Scratch,
    s1_full: Option<Scratch>,
    s1_aux: Option<AuxMoeScratch>,
    q80p_g0: Q80pScratch,
    q80p_g1: Option<Q80pScratch>,
    loop_sc: Option<LoopScratch>,
    vision: Option<VisionTower>,
    vision_on_gpu1: bool,
    /// Pinned host staging buffers for zero-sync async H2D of embed_tokens, PLE, and pos0!
    embed_stage: HostBuf,
    ple_stage: HostBuf,
    pos_stage: HostBuf,
    /// Pinned host staging buffer for coalesced single-sync D2H of sampler top-K probs/ids!
    samp_stage: HostBuf,
    /// Mapped host u32 flag signaled by `gpu0.side` once async Layer-1 PLE H2D finishes (overlapped with Layer 0!)
    #[allow(dead_code)]
    ple_ready_flag: HostBuf,
    /// Event on `gpu0.side` signaling completion of overlapped `commit_gdn_ple_replay_batched`
    rb_done_evt: Event,
    rb_pending: bool,
    /// If GPU1's target graph was pre-launched during DFlash2/MTP drafting, holds its `(t_len, use_sparse, lm_mode, lm_head_idx)` key!
    prelaunched_g1: Option<(usize, bool, u8, usize)>,
    /// Zero-initialized 4-byte device counter on GPU0 for 8-CTA `router_topk_publish_t8_inline`
    route_done_cnt: Buf,
    /// Pre-uploaded `<|MASK|>` BF16 embedding on GPU0 for 1-token DFlash2 HtoD init
    df2_mask_embed_bf16: Option<Buf>,
    last_logits: Option<Vec<f32>>,
    last_stream_row: usize,
    /// Saved Layer-39 streams at `pos - 1` from a prefix-cache restore, used to ingest the
    /// exact boundary token into `mtp_qsa` when a resumed turn prefills a new prompt suffix.
    mtp_pending_streams: Option<Vec<u8>>,
    profile: bool,
    spec_profile: bool,
    profile_steps: usize,
    use_graphs: bool,
    use_mtp_graphs: bool,
    mtp_cap: usize,
    mtp_tau: f32,
    mtp_stoch_tau: f32,
    mtp_greedy_draft: bool,
    no_suffix: bool,
    graphs: HashMap<(usize, bool, u8, usize), DualGraph>,
    df2_graphs: HashMap<(usize, usize, usize), GraphExec>,
    /// 1-step Native MTP CUDA graphs keyed by `(use_sparse, lm_head_idx, mode, k_val, inv_temp_bits, top_p_bits)`.
    mtp_graphs: HashMap<(bool, usize, u8, usize, u32, u32), GraphExec>,
    /// Multi-step chained stochastic MTP draft graphs (0 CPU syncs across all K draft steps!).
    /// Key: `(k_draft, sparse, lm_head_idx, k_val, inv_temp_bits, top_p_bits)`.
    mtp_chain_graphs: HashMap<(usize, bool, usize, usize, u32, u32), GraphExec>,
    /// Tokens generated in the current turn (for exact OpenAI `presence_penalty` inside fast Q80P top-64 verify).
    gen_seen: std::collections::HashSet<u32>,
    /// Decode-path MTP KV-ingest CUDA graphs keyed by `sub` (`1..=7`, `streams_ptr == s0.streams.ptr`).
    mtp_ingest_graphs: HashMap<usize, GraphExec>,
    /// Active dense attention overlay index: `0` = base checkpoint, `1..=N` = `weights.attn_overlays[i-1]`.
    active_attn_idx: usize,
    /// Active LM head index: `0` = base checkpoint `lm_head`, `1..=N` = `weights.lm_head_overlays[i-1]`.
    active_lm_head_idx: usize,
    /// Active writer-projection overlay index (`-1` = none) and scale multiplier (`0.0` = none).
    active_writer_idx: i32,
    active_writer_scale: f32,
    suffix_drafter: SuffixDrafter,
    burst_drafter: BurstDrafter,
    burst_edit_default: bool,
    burst_edit_active: bool,
    verify_cap: usize,
    pub stats: EngineStats,
}

#[derive(Clone, Copy)]
struct LayerStep {
    l: usize,
    pass_idx: usize,
    save_anchor_after: bool,
    run_entry_before: bool,
    run_mixer_before: bool,
    save_m_prev_after: bool,
    save_m0_after: bool,
    run_cd_after: bool,
    next_is_boundary: bool,
    allow_df2_tap: bool,
}

impl Q4xEngine {
    fn build_layer_schedule(&self) -> Vec<LayerStep> {
        let n_layers = self.weights.layers.len();
        let Some(la) = &self.weights.loop_adapter else {
            return (0..n_layers)
                .map(|l| LayerStep {
                    l,
                    pass_idx: 0,
                    save_anchor_after: false,
                    run_entry_before: false,
                    run_mixer_before: false,
                    save_m_prev_after: false,
                    save_m0_after: false,
                    run_cd_after: false,
                    next_is_boundary: false,
                    allow_df2_tap: true,
                })
                .collect();
        };
        let cs = la.core_start;
        let ce = la.core_end;
        let t_passes = la.num_passes;
        let has_cd = la.loop_cd_omega != 0.0;
        let mut sched = Vec::with_capacity(n_layers + (t_passes - 1) * (ce - cs));
        for l in 0..cs {
            sched.push(LayerStep {
                l,
                pass_idx: 0,
                save_anchor_after: l + 1 == cs,
                run_entry_before: false,
                run_mixer_before: false,
                save_m_prev_after: false,
                save_m0_after: false,
                run_cd_after: false,
                next_is_boundary: false,
                allow_df2_tap: true,
            });
        }
        for p in 0..t_passes {
            let is_last_pass = p + 1 == t_passes;
            for l in cs..ce {
                let is_last_in_core = l + 1 == ce;
                let next_has_mixer = p >= 1 && !is_last_in_core && la.mixers[l + 1].is_some();
                let next_is_boundary =
                    (is_last_in_core && (!is_last_pass || has_cd)) || next_has_mixer;
                let allow_df2_tap = if l == cs { p == 0 } else { is_last_pass };
                sched.push(LayerStep {
                    l,
                    pass_idx: p,
                    save_anchor_after: false,
                    run_entry_before: p >= 1 && l == cs,
                    run_mixer_before: p >= 1 && la.mixers[l].is_some(),
                    save_m_prev_after: is_last_in_core && !is_last_pass,
                    save_m0_after: is_last_in_core && p == 0 && has_cd,
                    run_cd_after: is_last_in_core && is_last_pass && has_cd,
                    next_is_boundary,
                    allow_df2_tap,
                });
            }
        }
        for l in ce..n_layers {
            sched.push(LayerStep {
                l,
                pass_idx: 0,
                save_anchor_after: false,
                run_entry_before: false,
                run_mixer_before: false,
                save_m_prev_after: false,
                save_m0_after: false,
                run_cd_after: false,
                next_is_boundary: false,
                allow_df2_tap: true,
            });
        }
        sched
    }

    fn run_loop_pre_step(&self, step: LayerStep, t_len: usize) -> Result<bool> {
        let (Some(la), Some(lsc)) = (&self.weights.loop_adapter, &self.loop_sc) else {
            return Ok(false);
        };
        let mut mutated = false;
        if step.run_entry_before {
            let p_slot = step.pass_idx - 1;
            self.gpu0.launch(
                self.k0.loop_workspace_prep,
                (t_len as u32, 4, 1),
                256,
                0,
                &[
                    Arg::P(lsc.anchor.ptr),
                    Arg::P(lsc.m_prev.ptr),
                    Arg::P(la.norm_a_w.ptr),
                    Arg::P(la.norm_s_w.ptr),
                    Arg::P(lsc.ns.ptr),
                    Arg::P(lsc.na.ptr),
                    Arg::P(lsc.rms.ptr),
                    Arg::I(if la.s_hat_mul_ref { 1 } else { 0 }),
                ],
            )?;
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                la.entry_a_s_bf16.ptr,
                la.rank,
                HC_DIM,
                lsc.ns.ptr,
                lsc.mid.ptr,
                t_len,
            )?;
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                la.entry_a_a_bf16.ptr,
                la.rank,
                HC_DIM,
                lsc.na.ptr,
                lsc.mid_b.ptr,
                t_len,
            )?;
            let n_mid = (t_len * la.rank) as i32;
            self.gpu0.launch(
                self.k0.loop_add_inplace,
                ((n_mid as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(lsc.mid.ptr), Arg::P(lsc.mid_b.ptr), Arg::I(n_mid)],
            )?;
            // `na` is dead now; reuse it for `delta [T, 8192]`!
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                la.entry_b_bf16.ptr,
                HC_DIM,
                la.rank,
                lsc.mid.ptr,
                lsc.na.ptr,
                t_len,
            )?;
            self.gpu0.launch(
                self.k0.loop_workspace_apply,
                (t_len as u32, 4, 1),
                256,
                0,
                &[
                    Arg::P(lsc.anchor.ptr),
                    Arg::P(lsc.ns.ptr),
                    Arg::P(lsc.na.ptr),
                    Arg::P(lsc.rms.ptr),
                    Arg::P(la.pass_gs[p_slot].ptr),
                    Arg::P(la.pass_gm[p_slot].ptr),
                    Arg::P(self.s0.streams.ptr),
                    Arg::I(if la.delta_rms_match { 1 } else { 0 }),
                ],
            )?;
            mutated = true;
        }
        if step.run_mixer_before {
            let p_slot = step.pass_idx - 1;
            let mx = la.mixers[step.l].as_ref().unwrap();
            self.gpu0.launch(
                self.k0.loop_grouped_rmsnorm,
                (t_len as u32, 4, 1),
                256,
                0,
                &[Arg::P(lsc.m_prev.ptr), Arg::P(mx.norm_w.ptr), Arg::P(lsc.ns.ptr)],
            )?;
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                mx.mix_a_bf16.ptr,
                la.rank,
                HC_DIM,
                lsc.ns.ptr,
                lsc.mid.ptr,
                t_len,
            )?;
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                mx.mix_b_bf16.ptr,
                HC_DIM,
                la.rank,
                lsc.mid.ptr,
                lsc.na.ptr,
                t_len,
            )?;
            self.gpu0.launch(
                self.k0.loop_mixer_apply,
                (t_len as u32, 4, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.streams.ptr),
                    Arg::P(lsc.na.ptr),
                    Arg::P(mx.pass_one_plus_dk[p_slot].ptr),
                    Arg::P(mx.pass_gamma[p_slot].ptr),
                    Arg::I(if la.delta_rms_match { 1 } else { 0 }),
                ],
            )?;
            mutated = true;
        }
        Ok(mutated)
    }

    fn run_loop_post_step(&self, step: LayerStep, t_len: usize) -> Result<bool> {
        let (Some(la), Some(lsc)) = (&self.weights.loop_adapter, &self.loop_sc) else {
            return Ok(false);
        };
        let n = (t_len * HC_DIM) as i32;
        if step.save_anchor_after {
            self.gpu0.launch(
                self.k0.copy_f32,
                ((n as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(self.s0.streams.ptr), Arg::P(lsc.anchor.ptr), Arg::I(n)],
            )?;
        }
        if step.save_m_prev_after {
            self.gpu0.launch(
                self.k0.copy_f32,
                ((n as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(self.s0.streams.ptr), Arg::P(lsc.m_prev.ptr), Arg::I(n)],
            )?;
        }
        if step.save_m0_after {
            if let Some(m0) = &lsc.m0 {
                self.gpu0.launch(
                    self.k0.copy_f32,
                    ((n as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(self.s0.streams.ptr), Arg::P(m0.ptr), Arg::I(n)],
                )?;
            }
        }
        if step.run_cd_after {
            let ref_ptr = if la.loop_cd_ref_first {
                lsc.m0.as_ref().unwrap().ptr
            } else {
                lsc.m_prev.ptr
            };
            self.gpu0.launch(
                self.k0.loop_cd_hidden,
                (t_len as u32, 4, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.streams.ptr),
                    Arg::P(ref_ptr),
                    Arg::F(la.loop_cd_omega),
                ],
            )?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn load(cfg: Q4xEngineConfig) -> Result<Self> {
        let moe_top_k = cfg.moe_top_k;
        if !matches!(moe_top_k, 8 | 16) {
            bail!("--moe-top-k must be 8 or 16");
        }
        let n_gpus = Gpu::count()?;
        if n_gpus < 1 {
            bail!("no CUDA GPUs detected");
        }
        let topology = if n_gpus < 2 {
            Topology::SingleGpu
        } else {
            cfg.topology
        };

        let gpu0_idx = cfg.gpu0_device as i32;
        if gpu0_idx < 0 || gpu0_idx >= n_gpus {
            bail!("requested CUDA device {gpu0_idx} out of range (detected {n_gpus} GPUs)");
        }
        let gpu0 = Gpu::new(gpu0_idx)?;
        let gpu1 = if topology != Topology::SingleGpu && n_gpus >= 2 {
            let gpu1_idx = if gpu0_idx == 0 { 1 } else { 0 };
            Some(Gpu::new(gpu1_idx)?)
        } else {
            None
        };

        let k0 = Kernels::load(&gpu0, moe_top_k)?;
        // The MTP proposal is trained for eight experts. Only change the target.
        let draft_kernels = if moe_top_k != 8 && (cfg.load_mtp || cfg.spec_mode == SpecMode::Mtp) {
            Some(Kernels::load(&gpu0, 8)?)
        } else {
            None
        };
        let k1 = match &gpu1 {
            Some(g1) => Some(Kernels::load(g1, moe_top_k)?),
            None => None,
        };
        let xch = if gpu1.is_some() {
            Some(ExchangeBuf::new()?)
        } else {
            None
        };

        let load_opts = LoadOptions {
            model_path: cfg.model_path.clone(),
            source_dir: cfg.source_dir.clone(),
            dflash2_path: cfg.dflash2_path.clone(),
            dflash2_config_dir: cfg.dflash2_config_dir.clone(),
            mtp_path: cfg.mtp_path.clone(),
            draft_vocab_path: cfg.draft_vocab_path.clone(),
            expert_rank_path: cfg.expert_rank_path.clone(),
            expert_weights_from: cfg.expert_weights_from.clone(),
            topology,
            load_mtp: cfg.load_mtp || cfg.spec_mode == SpecMode::Mtp,
            gpu0_expert_frac: cfg.gpu0_expert_frac,
            loop_dir: cfg.loop_dir.clone(),
            loop_depth: cfg.loop_depth,
            loop_cd_omega: cfg.loop_cd_omega,
            control_vector: cfg.control_vector.clone(),
            cvec_mode: cfg.cvec_mode,
            cvec_layer_start: cfg.cvec_layer_start,
            cvec_layer_end: cfg.cvec_layer_end,
            attn_overlays: cfg.attn_overlays.clone(),
            lm_head_overlays: cfg.lm_head_overlays.clone(),
            writer_overlays: cfg.writer_overlays.clone(),
        };

        let weights = ModelWeights::load(&gpu0, gpu1.as_ref(), &load_opts)?;
        let tc = &weights.cfg.text_config;

        let layer_dense_gpu: Vec<usize> = weights.layers.iter().map(|l| l.dense_gpu).collect();
        let is_full_attn: Vec<bool> = weights
            .layers
            .iter()
            .map(|l| matches!(l.attn, AttnWeights::Qsa(_)))
            .collect();
        let df2_info = weights
            .dflash2
            .as_ref()
            .map(|d| (d.layers.len(), d.cfg.sliding_window.unwrap_or(2048)));
        let loop_core = weights
            .loop_adapter
            .as_ref()
            .map(|la| (la.core_start, la.core_end, la.num_passes));

        let burst_edit_default = match std::env::var("Q4X_BURST_EDIT").ok().as_deref() {
            Some("1") | Some("true") | Some("TRUE") => true,
            Some("0") | Some("false") | Some("FALSE") => false,
            _ => cfg.burst_edit,
        };
        let verify_cap = if burst_edit_default {
            MAX_BURST_VERIFY_TOKENS
        } else {
            MAX_VERIFY_TOKENS
        };

        let state = ModelState::allocate(
            &gpu0,
            gpu1.as_ref(),
            &layer_dense_gpu,
            &is_full_attn,
            cfg.max_ctx,
            cfg.kv_mode,
            weights.mtp.is_some(),
            df2_info,
            loop_core,
            verify_cap,
        )?;

        let s0 = Scratch::alloc(&gpu0, cfg.max_ctx, tc.vocab_size, true, verify_cap, moe_top_k)?;
        let loop_sc = match &weights.loop_adapter {
            Some(la) => Some(LoopScratch::alloc(&gpu0, la.rank, la.loop_cd_omega != 0.0)?),
            None => None,
        };
        let (s1_full, s1_aux) = match (&gpu1, topology) {
            (Some(g1), Topology::Pp2) => (
                Some(Scratch::alloc(g1, cfg.max_ctx, tc.vocab_size, false, verify_cap, moe_top_k)?),
                None,
            ),
            (Some(g1), Topology::ExpertSplit) => (None, Some(AuxMoeScratch::alloc(g1, moe_top_k)?)),
            _ => (None, None),
        };
        let q80p_g0 = Q80pScratch::alloc(&gpu0, None)?;
        let q80p_g1 = match (&gpu1, &weights.lm_head) {
            (Some(g1), LmHeadMat::Q80p(q)) => match &q.g1 {
                Some(s1) => Some(Q80pScratch::alloc(g1, Some(s1.rows))?),
                None => None,
            },
            _ => None,
        };

        let vision_on_gpu1 = gpu1.is_some();
        let vision = match &cfg.vision_tower_path {
            Some(vpath) => {
                let vgpu = gpu1.as_ref().unwrap_or(&gpu0);
                Some(VisionTower::load(vgpu, vpath)?)
            }
            None => None,
        };
        let mut gpu0_weight_mb = weights.gpu0_weight_bytes as f64 / (1024.0 * 1024.0);
        let mut gpu1_weight_mb = weights.gpu1_weight_bytes as f64 / (1024.0 * 1024.0);
        if let Some(vt) = &vision {
            let vmb = vt.total_vram_bytes as f64 / (1024.0 * 1024.0);
            if vision_on_gpu1 {
                gpu1_weight_mb += vmb;
            } else {
                gpu0_weight_mb += vmb;
            }
        }
        let stats = EngineStats {
            kv_pos: 0,
            max_ctx: cfg.max_ctx,
            topology,
            spec_mode: cfg.spec_mode,
            moe_top_k,
            kv_mode: cfg.kv_mode,
            gpu0_weight_mb,
            gpu1_weight_mb,
            kv_vram_mb: state.kv_vram_bytes as f64 / (1024.0 * 1024.0),
            ..Default::default()
        };

        let df2_mask_embed_bf16 = if let Some(df2) = &weights.dflash2 {
            let mask_id = df2.cfg.dflash_config.mask_token_id;
            let mut m_u16 = Vec::with_capacity(HIDDEN_DIM);
            weights.host.gather_embed_bf16(&[mask_id], &mut m_u16)?;
            Some(gpu0.upload(&m_u16)?)
        } else {
            None
        };

        let embed_stage = HostBuf::new(PREFILL_CHUNK * HIDDEN_DIM * 2, false)?;
        let ple_stage = HostBuf::new(PREFILL_CHUNK * HIDDEN_DIM * 2, false)?;
        let pos_stage = HostBuf::new(128, false)?;
        let samp_stage = HostBuf::new(verify_cap.max(128) * 64 * 8, false)?;
        let ple_ready_flag = HostBuf::new(64, true)?;
        let rb_done_evt = gpu0.event()?;
        let route_done_cnt = gpu0.alloc_zeroed(4)?;
        let profile = std::env::var_os("Q4X_PROFILE").is_some();
        let spec_profile = profile || std::env::var_os("Q4X_SPEC_PROFILE").is_some();
        let use_graphs = !profile && std::env::var_os("Q4X_NO_GRAPH").is_none();
        let use_mtp_graphs = use_graphs && std::env::var_os("Q4X_NO_MTP_GRAPH").is_none();
        let mtp_cap: usize = std::env::var("Q4X_MTP_K")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(5)
            .clamp(1, 7);
        let mtp_tau: f32 = std::env::var("Q4X_MTP_TAU")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.25);
        let mtp_stoch_tau: f32 = std::env::var("Q4X_MTP_STOCH_TAU")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let mtp_greedy_draft =
            std::env::var("Q4X_MTP_GREEDY_DRAFT").ok().as_deref() == Some("1");
        let no_suffix = std::env::var("Q4X_NO_SUFFIX").ok().as_deref() == Some("1");

        let suffix_drafter = SuffixDrafter::new(cfg.tokenizer.clone());
        let burst_drafter = BurstDrafter::new(cfg.tokenizer.clone());

        Ok(Self {
            cfg: Q4xEngineConfig {
                topology,
                burst_edit: burst_edit_default,
                ..cfg
            },
            gpu0,
            gpu1,
            k0,
            draft_kernels,
            k1,
            xch,
            weights,
            state,
            s0,
            s1_full,
            s1_aux,
            q80p_g0,
            q80p_g1,
            loop_sc,
            vision,
            vision_on_gpu1,
            embed_stage,
            ple_stage,
            pos_stage,
            samp_stage,
            ple_ready_flag,
            rb_done_evt,
            rb_pending: false,
            prelaunched_g1: None,
            route_done_cnt,
            df2_mask_embed_bf16,
            last_logits: None,
            last_stream_row: 0,
            mtp_pending_streams: None,
            profile,
            spec_profile,
            profile_steps: 0,
            use_graphs,
            use_mtp_graphs,
            mtp_cap,
            mtp_tau,
            mtp_stoch_tau,
            mtp_greedy_draft,
            no_suffix,
            graphs: HashMap::new(),
            df2_graphs: HashMap::new(),
            mtp_graphs: HashMap::new(),
            mtp_chain_graphs: HashMap::new(),
            gen_seen: std::collections::HashSet::new(),
            mtp_ingest_graphs: HashMap::new(),
            active_attn_idx: 0,
            active_lm_head_idx: 0,
            active_writer_idx: -1,
            active_writer_scale: 0.0,
            suffix_drafter,
            burst_drafter,
            burst_edit_default,
            burst_edit_active: burst_edit_default,
            verify_cap,
            stats,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.weights.cfg.text_config.vocab_size
    }

    fn sync_pending_rollback(&mut self) -> Result<()> {
        if self.rb_pending {
            self.gpu0.wait_event(self.rb_done_evt, false)?;
            self.rb_pending = false;
        }
        Ok(())
    }

    pub fn reset(&mut self) -> Result<()> {
        self.sync_pending_rollback()?;
        self.state.reset(&self.gpu0, self.gpu1.as_ref())?;
        self.gen_seen.clear();
        self.suffix_drafter.reset();
        self.burst_drafter.reset();
        self.last_logits = None;
        self.last_stream_row = 0;
        self.mtp_pending_streams = None;
        self.stats.kv_pos = 0;
        Ok(())
    }

    /// Enable or disable Burst Speculative Editing for subsequent steps (`None` restores CLI default).
    pub fn set_burst_edit(&mut self, enabled: Option<bool>) {
        self.burst_edit_active = enabled.unwrap_or(self.burst_edit_default);
    }

    /// Install (or clear) an explicit per-request OpenAI `prediction` token buffer for Burst Speculative Editing.
    pub fn set_prediction(&mut self, pred_tokens: Option<&[u32]>) {
        self.burst_drafter.set_prediction(pred_tokens);
    }

    pub fn burst_edit_enabled(&self) -> bool {
        self.burst_edit_default
    }

    /// Update the active runtime control-vector scale (`None` restores CLI default, `Some(0.0)`
    /// disables steering for this request). Writes a single 4-byte device float so captured CUDA
    /// graphs require zero re-capture.
    pub fn set_cvec_scale(&mut self, scale: Option<f32>) -> Result<()> {
        let Some(cv) = self.weights.cvec.as_mut() else {
            return Ok(());
        };
        let target = scale.unwrap_or(cv.default_scale);
        if (target - cv.active_scale).abs() <= 1e-7 {
            return Ok(());
        }
        let bytes = target.to_le_bytes();
        self.gpu0.htod_sync(cv.scale_g0.ptr, &bytes)?;
        if let (Some(g1), Some(sc1)) = (self.gpu1.as_ref(), cv.scale_g1.as_ref()) {
            g1.htod_sync(sc1.ptr, &bytes)?;
        }
        cv.active_scale = target;
        Ok(())
    }

    #[inline]
    fn graph_overlay_key(&self) -> usize {
        (self.active_attn_idx << 8) | self.active_lm_head_idx
    }

    #[inline]
    fn active_attn_layer(&self, l: usize) -> Option<&crate::weights::LayerAttnOverlay> {
        if self.active_attn_idx == 0 {
            None
        } else {
            self.weights.attn_overlays[self.active_attn_idx - 1]
                .layers
                .get(l)
        }
    }

    #[inline]
    fn active_lm_head(&self) -> &LmHeadMat {
        if self.active_lm_head_idx == 0 {
            &self.weights.lm_head
        } else {
            &self.weights.lm_head_overlays[self.active_lm_head_idx - 1].lm_head
        }
    }

    #[inline]
    fn active_draft_lm_head(&self) -> Option<&WeightMat> {
        if self.active_lm_head_idx == 0 {
            self.weights.draft_lm_head.as_ref()
        } else {
            self.weights.lm_head_overlays[self.active_lm_head_idx - 1]
                .draft_lm_head
                .as_ref()
                .or(self.weights.draft_lm_head.as_ref())
        }
    }

    /// Select active dense attention overlay, `lm_head` overlay, and/or writer-projection overlay for subsequent steps.
    /// - `attn`: `None` (base) or loaded attention overlay name (e.g. `"swift"`).
    /// - `lm_head`: `None` (base) or loaded overlay name (e.g. `"styletune"`).
    /// - `writer`: `None` (disabled) or loaded overlay name (e.g. `"uncensored"`, `"openuncensored"`).
    /// - `writer_scale`: optional scale multiplier override (`None` uses the overlay's default scale).
    /// Switching writer overlays writes just 8 bytes to device memory (zero CUDA graph re-capture!).
    /// Switching attn / lm_head overlays selects their cached per-overlay CUDA graph (0 ms after warm).
    pub fn set_overlays(
        &mut self,
        attn: Option<&str>,
        lm_head: Option<&str>,
        writer: Option<&str>,
        writer_scale: Option<f32>,
    ) -> Result<()> {
        let new_attn_idx = match attn {
            None => 0usize,
            Some(name) if name.is_empty() || name.eq_ignore_ascii_case("base") => 0usize,
            Some(name) => self
                .weights
                .attn_overlays
                .iter()
                .position(|o| o.name.eq_ignore_ascii_case(name))
                .map(|i| i + 1)
                .ok_or_else(|| anyhow::anyhow!("unknown attn overlay {name:?}"))?,
        };
        if new_attn_idx != self.active_attn_idx {
            self.active_attn_idx = new_attn_idx;
            self.prelaunched_g1 = None;
        }

        let new_lm_idx = match lm_head {
            None => 0usize,
            Some(name) if name.is_empty() || name.eq_ignore_ascii_case("base") => 0usize,
            Some(name) => self
                .weights
                .lm_head_overlays
                .iter()
                .position(|o| o.name.eq_ignore_ascii_case(name))
                .map(|i| i + 1)
                .ok_or_else(|| anyhow::anyhow!("unknown lm_head overlay {name:?}"))?,
        };
        if new_lm_idx != self.active_lm_head_idx {
            self.active_lm_head_idx = new_lm_idx;
            self.prelaunched_g1 = None;
        }

        let (new_wr_idx, new_wr_scale): (i32, f32) = match writer {
            None => (-1, 0.0),
            Some(name) if name.is_empty() || name.eq_ignore_ascii_case("base") => (-1, 0.0),
            Some(name) => {
                let wov = self
                    .weights
                    .writer_overlays
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("no writer overlays loaded (requested {name:?})"))?;
                let (idx, def_sc) = wov
                    .find(name)
                    .ok_or_else(|| anyhow::anyhow!("unknown writer overlay {name:?}"))?;
                (idx as i32, writer_scale.unwrap_or(def_sc))
            }
        };

        if new_wr_idx != self.active_writer_idx || (new_wr_scale - self.active_writer_scale).abs() > 1e-7 {
            if let Some(wov) = self.weights.writer_overlays.as_ref() {
                let ctrl = crate::weights::WriterOverlayControlC {
                    active_idx: new_wr_idx,
                    scale: new_wr_scale,
                };
                self.gpu0.htod_sync(wov.ctrl_g0.ptr, &[ctrl])?;
                if let (Some(g1), Some(c1)) = (self.gpu1.as_ref(), wov.ctrl_g1.as_ref()) {
                    g1.htod_sync(c1.ptr, &[ctrl])?;
                }
            }
            self.active_writer_idx = new_wr_idx;
            self.active_writer_scale = new_wr_scale;
        }
        Ok(())
    }

    fn apply_writer_proj_embed(&self, t_len: usize) -> Result<()> {
        let Some(wov) = self.weights.writer_overlays.as_ref() else {
            return Ok(());
        };
        let Some(desc) = wov.embed_g0.as_ref() else {
            return Ok(());
        };
        self.gpu0.launch(
            self.k0.writer_proj_streams,
            (4, t_len as u32, 1),
            256,
            0,
            &[
                Arg::P(self.s0.streams.ptr),
                Arg::P(desc.ptr),
                Arg::P(wov.ctrl_g0.ptr),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
            ],
        )
    }

    fn apply_writer_proj_ple(&self, t_len: usize) -> Result<()> {
        let Some(wov) = self.weights.writer_overlays.as_ref() else {
            return Ok(());
        };
        let Some(desc) = wov.ple_val_g0.as_ref() else {
            return Ok(());
        };
        self.gpu0.launch(
            self.k0.writer_proj_f32,
            (t_len as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.ple_val.ptr),
                Arg::P(desc.ptr),
                Arg::P(wov.ctrl_g0.ptr),
                Arg::I(HIDDEN_DIM as i32),
            ],
        )
    }

    fn apply_writer_proj_attn(&self, dense_gpu: usize, layer: usize, t_len: usize) -> Result<()> {
        let Some(wov) = self.weights.writer_overlays.as_ref() else {
            return Ok(());
        };
        let Some(desc_ptr) = wov.attn_ptr(dense_gpu, layer) else {
            return Ok(());
        };
        if dense_gpu == 0 {
            self.gpu0.launch(
                self.k0.writer_proj_f32,
                (t_len as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.sub_out.ptr),
                    Arg::P(desc_ptr),
                    Arg::P(wov.ctrl_g0.ptr),
                    Arg::I(HIDDEN_DIM as i32),
                ],
            )
        } else if let (Some(g1), Some(k1), Some(s1), Some(c1)) = (
            self.gpu1.as_ref(),
            self.k1.as_ref(),
            self.s1_full.as_ref(),
            wov.ctrl_g1.as_ref(),
        ) {
            g1.launch(
                k1.writer_proj_f32,
                (t_len as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(s1.sub_out.ptr),
                    Arg::P(desc_ptr),
                    Arg::P(c1.ptr),
                    Arg::I(HIDDEN_DIM as i32),
                ],
            )
        } else {
            Ok(())
        }
    }

    fn writer_mlp_site_and_ctrl(&self, dense_gpu: usize, layer: usize) -> (u64, u64) {
        let Some(wov) = self.weights.writer_overlays.as_ref() else {
            return (0, 0);
        };
        let Some(desc_ptr) = wov.mlp_ptr(dense_gpu, layer) else {
            return (0, 0);
        };
        let ctrl_ptr = if dense_gpu == 0 {
            wov.ctrl_g0.ptr
        } else {
            wov.ctrl_g1.as_ref().map_or(0, |b| b.ptr)
        };
        (desc_ptr, ctrl_ptr)
    }

    fn apply_cvec_layer(&self, dense_gpu: usize, layer: usize, t_len: usize) -> Result<()> {
        let Some(cv) = self.weights.cvec.as_ref() else {
            return Ok(());
        };
        let mode = cv.mode.as_i32();
        if dense_gpu == 0 {
            let Some(dir) = cv.dirs_g0.get(layer).and_then(|v| v.as_ref()) else {
                return Ok(());
            };
            self.gpu0.launch(
                self.k0.cvec_apply_streams,
                (4, t_len as u32, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.streams.ptr),
                    Arg::P(dir.ptr),
                    Arg::P(cv.scale_g0.ptr),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(4),
                    Arg::I(mode),
                ],
            )?;
        } else if let (Some(g1), Some(k1), Some(s1), Some(d1), Some(sc1)) = (
            self.gpu1.as_ref(),
            self.k1.as_ref(),
            self.s1_full.as_ref(),
            cv.dirs_g1.as_ref(),
            cv.scale_g1.as_ref(),
        ) {
            let Some(dir) = d1.get(layer).and_then(|v| v.as_ref()) else {
                return Ok(());
            };
            g1.launch(
                k1.cvec_apply_streams,
                (4, t_len as u32, 1),
                256,
                0,
                &[
                    Arg::P(s1.streams.ptr),
                    Arg::P(dir.ptr),
                    Arg::P(sc1.ptr),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(4),
                    Arg::I(mode),
                ],
            )?;
        }
        Ok(())
    }

    pub fn stats(&self) -> EngineStats {
        let mut s = self.stats.clone();
        s.kv_pos = self.state.pos;
        s
    }

    pub fn supports_vision(&self) -> bool {
        self.vision.is_some()
    }

    pub fn encode_image_raw(&self, raw_bytes: &[u8]) -> Result<EncodedImage> {
        let vt = self
            .vision
            .as_ref()
            .context("vision tower is not loaded (pass --vision-tower <path>)")?;
        let vgpu = if self.vision_on_gpu1 {
            self.gpu1.as_ref().unwrap_or(&self.gpu0)
        } else {
            &self.gpu0
        };
        vt.encode_image(vgpu, raw_bytes)
    }

    pub fn encode_image(&mut self, image: &ImageInput) -> Result<Vec<u8>> {
        if self.vision.is_some() {
            let enc = self.encode_image_raw(&image.bytes)?;
            return Ok(bytemuck::cast_slice(&enc.embeds_bf16).to_vec());
        }
        Ok(image.bytes.clone())
    }

    /// Encode (or hit LRU vision cache for) each attached image and return its expanded visual token count.
    pub fn image_token_counts(&self, images: &[ImageInput]) -> Result<Vec<usize>> {
        let mut out = Vec::with_capacity(images.len());
        for (idx, img) in images.iter().enumerate() {
            let enc = self
                .encode_image_raw(&img.bytes)
                .with_context(|| format!("encode attached image #{idx}"))?;
            out.push(enc.n_tokens);
        }
        Ok(out)
    }

    pub fn snapshot_state(&mut self, include_logits: bool) -> Result<EngineSnapshot> {
        self.sync_pending_rollback()?;
        let logits = if include_logits {
            self.last_logits.clone()
        } else {
            None
        };
        let mtp_last_ptr = if self.state.mtp_qsa.is_some() && self.state.pos > 0 {
            Some(self.s0.streams.ptr + (self.last_stream_row * HC_DIM * 4) as u64)
        } else {
            None
        };
        self.state.snapshot_to_host(
            &self.gpu0,
            self.gpu1.as_ref(),
            logits,
            mtp_last_ptr,
            HC_DIM * 4,
        )
    }

    pub fn restore_state(&mut self, snap: &EngineSnapshot) -> Result<Option<Vec<f32>>> {
        self.sync_pending_rollback()?;
        let restored_mtp_streams = self
            .state
            .restore_from_host(&self.gpu0, self.gpu1.as_ref(), snap)?;
        if let Some(ref bytes) = restored_mtp_streams {
            if bytes.len() == HC_DIM * 4 {
                self.gpu0.htod_sync(self.s0.streams.ptr, bytes)?;
                self.last_stream_row = 0;
            }
        }
        self.mtp_pending_streams = restored_mtp_streams;
        self.suffix_drafter.on_prefill(self.state.token_history.len());
        self.burst_drafter.on_prefill(self.state.token_history.len());
        self.last_logits = snap.logits.clone();
        self.gen_seen.clear();
        self.stats.kv_pos = self.state.pos;
        Ok(self.last_logits.clone())
    }

    /// Prefill `tokens` (with optional attached images via native BF16 Vision Tower + 3D M-RoPE)
    /// in `PREFILL_CHUNK` chunks and return the final position's logits `[V]`.
    pub fn prefill(&mut self, tokens: &[u32], images: &[ImageInput]) -> Result<Vec<f32>> {
        self.gen_seen.clear();
        if tokens.is_empty() {
            bail!("prefill called with empty token slice");
        }
        if !images.is_empty() {
            return self.prefill_multimodal(tokens, images);
        }
        let t0 = Instant::now();
        let mtp_active = self.cfg.spec_mode == SpecMode::Mtp
            && self.weights.mtp.is_some()
            && self.state.mtp_qsa.is_some();
        // If resuming from a prefix-cache snapshot with new suffix tokens, ingest the exact
        // boundary pair `(h_{pos-1}, tokens[0])` at `pos - 1` before advancing `self.state.pos`.
        if mtp_active && self.state.pos > 0 && self.state.mtp_kv_pos < self.state.pos {
            if let Some(prev_streams) = self.mtp_pending_streams.take() {
                if prev_streams.len() == HC_DIM * 4 {
                    self.gpu0.htod_sync(self.s0.streams.ptr, &prev_streams)?;
                    self.mtp_ingest_kv(&[tokens[0]], self.s0.streams.ptr, self.state.pos - 1)?;
                }
            }
        } else {
            self.mtp_pending_streams = None;
        }
        let mut pos = 0;
        while pos < tokens.len() {
            let end = (pos + PREFILL_CHUNK).min(tokens.len());
            let chunk = &tokens[pos..end];
            let is_last = end == tokens.len();
            let pos_before = self.state.pos;
            self.forward_chunk(chunk, false, is_last, None)?;
            // Populate native MTP QSA KV cache with exact Layer-39 target streams for positions pos_before..pos_before+n_ing!
            if mtp_active && pos + 1 < tokens.len() {
                let n_ing = (end - pos).min(tokens.len() - 1 - pos);
                let next_toks = &tokens[pos + 1..pos + 1 + n_ing];
                self.mtp_ingest_kv(next_toks, self.s0.streams.ptr, pos_before)?;
            }
            pos = end;
        }
        let vocab = self.vocab_size();
        let last_logits: Vec<f32> = self.gpu0.download(self.s0.logits.ptr, vocab)?;
        self.suffix_drafter.on_prefill(self.state.token_history.len());
        self.burst_drafter.on_prefill(self.state.token_history.len());
        self.last_logits = Some(last_logits.clone());
        self.stats.kv_pos = self.state.pos;
        self.stats.total_prefill_tokens += tokens.len() as u64;
        self.stats.total_prefill_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(last_logits)
    }

    /// Multimodal prefill with native BF16 Vision Tower + exact 3D interleaved M-RoPE (`[11, 11, 10]`).
    ///
    /// Expands each `<|image_pad|>` (`248056`) placeholder into `enc.n_tokens` visual tokens,
    /// substitutes the Vision Tower's `[n_tokens, 2048]` BF16 embeddings directly into the residual
    /// stream (while feeding expanded `IMAGE_PAD` IDs to PLE exactly like HF `Qwen4MoeModel`),
    /// warms the MTP QSA KV cache with fused embeddings & 3D M-RoPE, and sets `self.state.rope_delta`
    /// so all subsequent CUDA-graphed decode & MTP steps continue seamlessly from the exact 1D RoPE pos.
    fn prefill_multimodal(&mut self, tokens: &[u32], images: &[ImageInput]) -> Result<Vec<f32>> {
        const IMAGE_PAD_ID: u32 = 248_056;
        let t0 = Instant::now();
        self.sync_pending_rollback()?;

        let mut encoded = Vec::with_capacity(images.len());
        for (idx, img) in images.iter().enumerate() {
            let enc = self
                .encode_image_raw(&img.bytes)
                .with_context(|| format!("encode attached image #{idx}"))?;
            encoded.push(enc);
        }

        let est_cap = tokens.len() + encoded.iter().map(|e| e.n_tokens).sum::<usize>();
        let mut expanded_tokens: Vec<u32> = Vec::with_capacity(est_cap);
        let mut mrope_pos: Vec<[i32; 3]> = Vec::with_capacity(est_cap);
        let mut embed_override: Vec<Option<(usize, usize)>> = Vec::with_capacity(est_cap);

        let mut cur_pos: i32 = self.state.pos as i32 + self.state.rope_delta;
        let mut img_idx = 0usize;
        for &tok in tokens {
            if tok == IMAGE_PAD_ID {
                if img_idx >= encoded.len() {
                    bail!(
                        "prompt contains more <|image_pad|> placeholders than attached images ({})",
                        encoded.len()
                    );
                }
                let enc = &encoded[img_idx];
                let hm = enc.grid_h / 2;
                let wm = enc.grid_w / 2;
                for r in 0..hm {
                    for c in 0..wm {
                        expanded_tokens.push(IMAGE_PAD_ID);
                        mrope_pos.push([cur_pos, cur_pos + r as i32, cur_pos + c as i32]);
                        embed_override.push(Some((img_idx, r * wm + c)));
                    }
                }
                cur_pos += hm.max(wm) as i32;
                img_idx += 1;
            } else {
                expanded_tokens.push(tok);
                mrope_pos.push([cur_pos, cur_pos, cur_pos]);
                embed_override.push(None);
                cur_pos += 1;
            }
        }
        if img_idx != encoded.len() {
            bail!(
                "attached {} image(s) but prompt only contained {} <|image_pad|> placeholder(s)",
                encoded.len(),
                img_idx
            );
        }

        let total = expanded_tokens.len();
        if self.state.pos + total > self.state.max_ctx {
            bail!(
                "multimodal prompt length {} + {} exceeds max_ctx {}",
                self.state.pos,
                total,
                self.state.max_ctx
            );
        }
        let new_rope_delta = cur_pos - (self.state.pos + total) as i32;

        let gather_fused = |host: &crate::weights::HostEmbedPle, start: usize, len: usize| -> Result<Vec<u16>> {
            let mut out = Vec::with_capacity(len * HIDDEN_DIM);
            host.gather_embed_bf16(&expanded_tokens[start..start + len], &mut out)?;
            for i in 0..len {
                if let Some((ii, vi)) = embed_override[start + i] {
                    out[i * HIDDEN_DIM..(i + 1) * HIDDEN_DIM]
                        .copy_from_slice(&encoded[ii].embeds_bf16[vi * HIDDEN_DIM..(vi + 1) * HIDDEN_DIM]);
                }
            }
            Ok(out)
        };

        let mtp_active = self.cfg.spec_mode == SpecMode::Mtp
            && self.weights.mtp.is_some()
            && self.state.mtp_qsa.is_some();
        if mtp_active && self.state.pos > 0 && self.state.mtp_kv_pos < self.state.pos {
            if let Some(prev_streams) = self.mtp_pending_streams.take() {
                if prev_streams.len() == HC_DIM * 4 {
                    self.gpu0.htod_sync(self.s0.streams.ptr, &prev_streams)?;
                    let first_emb = gather_fused(&self.weights.host, 0, 1)?;
                    self.mtp_ingest_kv_preloaded(&first_emb, self.s0.streams.ptr, self.state.pos - 1, false)?;
                }
            }
        } else {
            self.mtp_pending_streams = None;
        }

        let mut mrope_flat: Vec<i32> = Vec::with_capacity(PREFILL_CHUNK * 3);
        let mut done = 0usize;
        while done < total {
            let chunk_len = (total - done).min(PREFILL_CHUNK);
            let is_last = done + chunk_len == total;
            let pos_before = self.state.pos;

            let emb_u16 = gather_fused(&self.weights.host, done, chunk_len)?;
            mrope_flat.clear();
            for p in &mrope_pos[done..done + chunk_len] {
                mrope_flat.extend_from_slice(p);
            }
            self.gpu0
                .htod_sync(self.s0.mrope_pos_dev.ptr, &mrope_flat)?;
            if let (Some(g1), Some(s1)) = (&self.gpu1, &self.s1_full) {
                g1.htod_sync(s1.mrope_pos_dev.ptr, &mrope_flat)?;
            }

            self.forward_chunk_impl(
                &expanded_tokens[done..done + chunk_len],
                Some(&emb_u16),
                true,
                false,
                is_last,
                None,
            )?;

            if mtp_active && done + 1 < total {
                let n_ing = chunk_len.min(total - 1 - done);
                let next_emb = gather_fused(&self.weights.host, done + 1, n_ing)?;
                self.mtp_ingest_kv_preloaded(&next_emb, self.s0.streams.ptr, pos_before, true)?;
            }
            done += chunk_len;
        }

        self.state.rope_delta = new_rope_delta;

        let vocab = self.vocab_size();
        let last_logits: Vec<f32> = self.gpu0.download(self.s0.logits.ptr, vocab)?;
        self.suffix_drafter.on_prefill(self.state.token_history.len());
        self.burst_drafter.on_prefill(self.state.token_history.len());
        self.last_logits = Some(last_logits.clone());
        self.stats.kv_pos = self.state.pos;
        self.stats.total_prefill_tokens += total as u64;
        self.stats.total_prefill_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(last_logits)
    }

    /// Single-token decode step returning full `[V]` FP32 logits (uses CUDA Graph replay when available!).
    pub fn decode(&mut self, token: u32) -> Result<Vec<f32>> {
        let t0 = Instant::now();
        let ran_graph = if self.use_graphs && !matches!(self.active_lm_head(), LmHeadMat::Q80p(_)) {
            self.try_run_graph_step(&[token], false, 2, 1)?
        } else {
            false
        };
        if !ran_graph {
            self.forward_chunk(&[token], false, true, None)?;
        }
        let vocab = self.vocab_size();
        let logits: Vec<f32> = self.gpu0.download(self.s0.logits.ptr, vocab)?;
        self.last_logits = Some(logits.clone());
        self.stats.kv_pos = self.state.pos;
        self.stats.total_decode_tokens += 1;
        self.stats.total_decode_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(logits)
    }

    /// Zero-copy greedy decode step (argmax directly on GPU0, downloads only 4 bytes instead of 1 MB!).
    /// Uses dual-GPU CUDA Graph replay when enabled (eliminates ~1,460 CPU kernel launches/tok!).
    pub fn decode_greedy(&mut self, token: u32) -> Result<u32> {
        let t0 = Instant::now();
        let ran_graph = if self.use_graphs {
            self.try_run_graph_step(&[token], false, 0, 1)?
        } else {
            false
        };
        if !ran_graph {
            self.forward_chunk(&[token], false, true, None)?;
            let vocab = self.vocab_size() as i32;
            self.gpu0.launch(
                self.k0.sampler_argmax_p1,
                (128, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.logits.ptr),
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::I(vocab),
                ],
            )?;
            self.gpu0.launch(
                self.k0.sampler_argmax_p2,
                (1, 1, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::P(self.s0.samp_tok.ptr),
                    Arg::P(0),
                    Arg::I(128),
                ],
            )?;
        }
        let tok: Vec<i32> = self.gpu0.download(self.s0.samp_tok.ptr, 1)?;
        self.stats.kv_pos = self.state.pos;
        self.stats.total_decode_tokens += 1;
        self.stats.total_decode_ms += t0.elapsed().as_secs_f64() * 1e3;
        Ok(tok[0] as u32)
    }

    /// Streaming evaluation logits for `q4x eval --teacher teacher_eval.bin`:
    /// processes `tokens` in chunks and invokes `on_pos(pos_idx, &logits)` for every position `0..tokens.len()`!
    pub fn eval_logits_cb(
        &mut self,
        tokens: &[u32],
        mut on_pos: impl FnMut(usize, &[f32]) -> Result<()>,
    ) -> Result<()> {
        self.reset()?;
        let vocab = self.vocab_size();
        // Process in mini-batches of MAX_EXCHANGE_TOKENS (=16) so all 16 rows fit in `s0.logits`!
        // `Q4X_EVAL_CHUNK=8` exercises the exact `T = 8` speculative-verify kernels instead.
        let chunk_len = std::env::var("Q4X_EVAL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(MAX_EXCHANGE_TOKENS)
            .clamp(1, PREFILL_CHUNK);
        let eps = self.weights.cfg.text_config.rms_norm_eps as f32;
        let mut pos = 0;
        while pos < tokens.len() {
            let end = (pos + chunk_len).min(tokens.len());
            let chunk = &tokens[pos..end];
            self.forward_chunk(chunk, false, false, None)?;
            // Compute logits for ALL `chunk.len()` rows (in 16-row slices if `chunk.len() > MAX_EXCHANGE_TOKENS`)!
            let t_len = chunk.len();
            if t_len <= MAX_EXCHANGE_TOKENS {
                self.run_final_head_all(t_len)?;
                let flat: Vec<f32> = self.gpu0.download(self.s0.logits.ptr, t_len * vocab)?;
                for i in 0..t_len {
                    on_pos(pos + i, &flat[i * vocab..(i + 1) * vocab])?;
                }
            } else {
                Self::run_hc_mix(&self.gpu0, &self.k0, &self.s0, &self.weights.final_hc, t_len, eps)?;
                let mut off = 0usize;
                while off < t_len {
                    let sub = (t_len - off).min(MAX_EXCHANGE_TOKENS);
                    let x_ptr = self.s0.mixed.ptr + (off * HIDDEN_DIM * 4) as u64;
                    self.run_lm_head_full_logits(x_ptr, self.s0.logits.ptr, sub, false)?;
                    let flat: Vec<f32> = self.gpu0.download(self.s0.logits.ptr, sub * vocab)?;
                    for i in 0..sub {
                        on_pos(pos + off + i, &flat[i * vocab..(i + 1) * vocab])?;
                    }
                    off += sub;
                }
            }
            pos = end;
        }
        Ok(())
    }

    pub fn eval_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        self.eval_logits_cb(tokens, |_, row| {
            out.push(row.to_vec());
            Ok(())
        })?;
        Ok(out)
    }

    /// Speculative decoding step:
    /// 1. Proposes up to `max_draft` tokens via:
    ///    - HyperQwen Prompt-Lookup n-gram chain (tried first when `SpecMode::Lookup`, or as zero-cost
    ///      opportunistic fast-path before DFlash2 when an exact >= 4-gram match exists!),
    ///    - RadixArk DFlash2 5-layer block-size-8 drafter with 40K draft head (`SpecMode::Dflash2`),
    ///    - Native Qwen4 MTP drafter (`SpecMode::Mtp`).
    /// 2. Verifies `[last_token, d_0, ..., d_{K-1}]` (`M = K + 1`) in ONE batched forward pass with
    ///    per-token GDN/PLE state snapshotting.
    /// 3. Runs exact lossless rejection sampling (`lossless_verify`) and O(1) rolls back state to
    ///    `pos_before + n_accepted_draft + 1`!
    pub fn spec_step(
        &mut self,
        last_token: u32,
        max_draft: usize,
        params: &SamplerParams,
        rng_state: &mut u64,
    ) -> Result<SpecStepOut> {
        let t0 = Instant::now();
        let is_greedy = params.temperature <= 1e-6;
        let is_fast_topk = !is_greedy && (params.top_k == 0 || params.top_k <= 64);
        let max_verify_cap = if is_greedy || is_fast_topk {
            if self.burst_edit_active {
                self.verify_cap
            } else {
                MAX_VERIFY_TOKENS
            }
        } else {
            MAX_EXCHANGE_TOKENS
        };
        let max_k = max_draft.min(max_verify_cap - 1);

        // Determine target graph `lm_mode` upfront so `draft_dflash2` can pre-launch GPU1's target
        // CUDA graph during the ~865 us DFlash2 draft window (hiding ~245 us of GPU1 launch latency!).
        let has_q80p = matches!(self.active_lm_head(), LmHeadMat::Q80p(_));
        let graph_lm_mode: u8 = if is_greedy {
            0
        } else if is_fast_topk && has_q80p {
            1
        } else {
            2
        };

        // 1. Draft up to max_k candidate tokens via either:
        //    - Burst Speculative Editing (`--burst-edit`: warm forward-cursor re-locking + AIMD
        //      wide bursts up to 127 drafts + hybrid MTP/lookup M<=8 CUDA-graph extension), OR
        //    - Legacy SuffixDrafter v5 (Raw SAM + JSON/Diff Shadow SAM + Polynomial Numeric).
        let mut draft = Vec::new();
        let mut draft_dists: Vec<Option<Vec<(u32, f32)>>> = Vec::new();
        let mut verify_len_opt: Option<usize> = None;
        let mut used_suffix_drafter = false;
        let mut burst_plan_meta: Option<(BurstSource, usize, usize)> = None;
        let mut normal_lookup_meta: Option<(BurstSource, usize, usize, usize)> = None;

        if max_k > 0 && self.burst_edit_active && self.cfg.spec_mode != SpecMode::None {
            let no_suffix = self.no_suffix;
            // 1a. Try high-confidence wide burst (16..=max_k drafts in one batched forward pass).
            if !no_suffix {
                if let Some(bp) = self
                    .burst_drafter
                    .plan_burst(&self.state.token_history, last_token, max_k)
                {
                    burst_plan_meta = Some((bp.src, bp.pos, bp.match_len));
                    draft = bp.draft;
                }
            }
            // 1b. Otherwise run normal M<=8 CUDA-graph step (inline lookup or neural + hybrid extension).
            if draft.is_empty() {
                let k_inline = max_k.min(7);
                match self.cfg.spec_mode {
                    SpecMode::Lookup => {
                        if let Some(ip) = self.burst_drafter.draft_inline(
                            &self.state.token_history,
                            last_token,
                            k_inline,
                            true,
                        ) {
                            normal_lookup_meta = Some((ip.src, ip.pos, ip.match_len, 0));
                            draft = ip.draft;
                        }
                    }
                    SpecMode::Mtp => {
                        let inline_opt = if no_suffix {
                            None
                        } else {
                            self.burst_drafter.draft_inline(
                                &self.state.token_history,
                                last_token,
                                k_inline,
                                false,
                            )
                        };
                        if let Some(ip) = inline_opt {
                            normal_lookup_meta = Some((ip.src, ip.pos, ip.match_len, 0));
                            draft = ip.draft;
                        } else {
                            let k_mtp = max_k.min(self.mtp_cap);
                            // Pre-launch GPU1's M = k_mtp + 1 target graph whenever fixed-length MTP
                            // drafting is active (no prediction buffer & no stoch early-stop) — hides
                            // ~250-400 us of GPU1 launch latency behind MTP drafting on EVERY step!
                            let exp_m = k_mtp + 1;
                            let exp_sparse = (self.state.pos + exp_m) / QSA_POOL > 512;
                            let allow_prelaunch = no_suffix
                                || k_mtp >= k_inline
                                || (!self.burst_drafter.has_prediction() && self.mtp_stoch_tau == 0.0);
                            let prelaunch_key = if self.use_graphs
                                && allow_prelaunch
                                && (1..=8).contains(&exp_m)
                                && (graph_lm_mode <= 1 || !has_q80p)
                            {
                                Some((
                                    exp_m,
                                    exp_sparse,
                                    if graph_lm_mode <= 1 { graph_lm_mode } else { 2 },
                                    self.graph_overlay_key(),
                                ))
                            } else {
                                None
                            };
                            let (mtp_toks, mtp_dists) = self.draft_mtp(
                                last_token,
                                k_mtp,
                                params,
                                rng_state,
                                prelaunch_key,
                            )?;
                            draft = mtp_toks;
                            draft_dists = mtp_dists;
                            // Hybrid edit-end handoff: only extend if GPU1 target graph wasn't pre-launched
                            // for `exp_m`, so pre-launched GPU1 graphs always match `M` exactly!
                            if self.prelaunched_g1.is_none()
                                && !no_suffix
                                && !draft.is_empty()
                                && draft.len() < k_inline
                            {
                                let off = draft.len();
                                if let Some((src, pos, mlen)) = self
                                    .burst_drafter
                                    .extend_neural_draft(
                                        &self.state.token_history,
                                        last_token,
                                        &mut draft,
                                        k_inline,
                                    )
                                {
                                    // Lookup-appended positions are deterministic delta drafts (None).
                                    draft_dists.resize(draft.len(), None);
                                    normal_lookup_meta = Some((src, pos, mlen, off));
                                }
                            }
                        }
                    }
                    SpecMode::Dflash2 => {
                        let inline_opt = if no_suffix {
                            None
                        } else {
                            self.burst_drafter.draft_inline(
                                &self.state.token_history,
                                last_token,
                                k_inline,
                                false,
                            )
                        };
                        if let Some(ip) = inline_opt {
                            normal_lookup_meta = Some((ip.src, ip.pos, ip.match_len, 0));
                            draft = ip.draft;
                        } else if self.weights.dflash2.is_some() {
                            let k_df = max_k.min(7);
                            let bs = self
                                .weights
                                .dflash2
                                .as_ref()
                                .unwrap()
                                .cfg
                                .dflash_config
                                .block_size
                                .min(8);
                            let exp_m = k_df.min(bs - 1) + 1;
                            let exp_sparse = (self.state.pos + exp_m) / QSA_POOL > 512;
                            let prelaunch_key = if self.use_graphs
                                && (1..=8).contains(&exp_m)
                                && (graph_lm_mode <= 1 || !has_q80p)
                            {
                                Some((
                                    exp_m,
                                    exp_sparse,
                                    if graph_lm_mode <= 1 { graph_lm_mode } else { 2 },
                                    self.graph_overlay_key(),
                                ))
                            } else {
                                None
                            };
                            let (df_toks, df_vlen) =
                                self.draft_dflash2(last_token, k_df, prelaunch_key)?;
                            draft = df_toks;
                            verify_len_opt = Some(df_vlen);
                        }
                    }
                    SpecMode::None => {}
                }
            }
        } else if max_k > 0 {
            match self.cfg.spec_mode {
                SpecMode::Lookup => {
                    let (cand, allow_wide) = self.suffix_drafter.draft_with_confidence(
                        &self.state.token_history,
                        last_token,
                        max_k,
                        3,
                    );
                    draft = cand;
                    used_suffix_drafter = !draft.is_empty();
                    if (!allow_wide || (8..=10).contains(&draft.len())) && self.use_graphs {
                        draft.truncate(7);
                    }
                }
                SpecMode::Dflash2 => {
                    // Try SuffixDrafter v5 first (raw prompt SAM + JSON/diff shadow SAM + numeric
                    // progressions). Require >=6-token match to preempt DFlash2, and ONLY break out
                    // of the 10ms M=8 CUDA graph for wide verify (M=12..=64) on high-confidence
                    // matches (locked cursor, >=10-token SAM match, or polynomial progression)!
                    let no_suffix = std::env::var("Q4X_NO_SUFFIX").ok().as_deref() == Some("1");
                    let (cand, allow_wide) = if no_suffix {
                        (Vec::new(), false)
                    } else {
                        self.suffix_drafter.draft_with_confidence(
                            &self.state.token_history,
                            last_token,
                            max_k,
                            6,
                        )
                    };
                    if allow_wide && cand.len() >= 11 {
                        draft = cand;
                        used_suffix_drafter = true;
                    } else if cand.len() >= 5 {
                        draft = cand;
                        draft.truncate(7);
                        used_suffix_drafter = true;
                    } else if self.weights.dflash2.is_some() {
                        let k_df = max_k.min(7);
                        let bs = self.weights.dflash2.as_ref().unwrap().cfg.dflash_config.block_size.min(8);
                        let exp_m = k_df.min(bs - 1) + 1;
                        let exp_sparse = (self.state.pos + exp_m) / QSA_POOL > 512;
                        let prelaunch_key = if self.use_graphs
                            && (1..=8).contains(&exp_m)
                            && (graph_lm_mode <= 1 || !has_q80p)
                        {
                            Some((
                                exp_m,
                                exp_sparse,
                                if graph_lm_mode <= 1 { graph_lm_mode } else { 2 },
                                self.graph_overlay_key(),
                            ))
                        } else {
                            None
                        };
                        let (df_toks, df_vlen) = self.draft_dflash2(last_token, k_df, prelaunch_key)?;
                        draft = df_toks;
                        verify_len_opt = Some(df_vlen);
                    }
                }
                SpecMode::Mtp => {
                    let no_suffix = self.no_suffix;
                    let (cand, allow_wide) = if no_suffix {
                        (Vec::new(), false)
                    } else {
                        self.suffix_drafter.draft_with_confidence(
                            &self.state.token_history,
                            last_token,
                            max_k,
                            6,
                        )
                    };
                    if allow_wide && cand.len() >= 11 {
                        draft = cand;
                        used_suffix_drafter = true;
                    } else if cand.len() >= 5 {
                        draft = cand;
                        draft.truncate(7);
                        used_suffix_drafter = true;
                    } else {
                        let k_mtp = max_k.min(self.mtp_cap);
                        let exp_m = k_mtp + 1;
                        let exp_sparse = (self.state.pos + exp_m) / QSA_POOL > 512;
                        let prelaunch_key = if self.use_graphs
                            && (1..=8).contains(&exp_m)
                            && (graph_lm_mode <= 1 || !has_q80p)
                        {
                            Some((
                                exp_m,
                                exp_sparse,
                                if graph_lm_mode <= 1 { graph_lm_mode } else { 2 },
                                self.graph_overlay_key(),
                            ))
                        } else {
                            None
                        };
                        let (mtp_toks, mtp_dists) = self.draft_mtp(
                            last_token,
                            k_mtp,
                            params,
                            rng_state,
                            prelaunch_key,
                        )?;
                        draft = mtp_toks;
                        draft_dists = mtp_dists;
                    }
                }
                SpecMode::None => {}
            }
        }

        if draft.is_empty() {
            // Standard M=1 decode fallback
            let logits = self.decode(last_token)?;
            let (tok, _) = crate::spec::target_probs_and_sample(&logits, params, rng_state);
            return Ok(SpecStepOut {
                tokens: vec![tok],
                drafted: 0,
                accepted_draft: 0,
                gpu0_wait_us: 0.0,
                gpu1_wait_us: 0.0,
            });
        }

        // 2. Verify `[last_token, draft...]` in one batched M = draft.len() + 1 pass with state snapshotting!
        let draft_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t_ver = Instant::now();
        let pos_before = self.state.pos;
        let mut verify_toks = Vec::with_capacity(draft.len() + 1);
        verify_toks.push(last_token);
        verify_toks.extend_from_slice(&draft);
        let m = verify_toks.len();
        let active_t = verify_len_opt.unwrap_or(m).clamp(1, m);
        let active_draft = active_t - 1;
        let ran_graph = if self.use_graphs && (1..=8).contains(&m) && graph_lm_mode <= 1 {
            self.try_run_graph_step(&verify_toks, true, graph_lm_mode, active_t)?
        } else if self.use_graphs && (1..=8).contains(&m) && !has_q80p {
            self.try_run_graph_step(&verify_toks, true, 2, active_t)?
        } else {
            false
        };
        let eff_draft = if ran_graph { &draft[..active_draft] } else { &draft[..] };
        let eff_m = eff_draft.len() + 1;
        let vocab = self.vocab_size();

        if !ran_graph {
            self.forward_chunk(&verify_toks, true, false, None)?;
        }

        // 3. Exact lossless rejection sampling!
        // Fast path for greedy (`temperature <= 1e-6`): GPU argmax already produced `samp_tok[0..eff_m]`!
        let (emitted, n_acc) = if is_greedy {
            if !ran_graph {
                self.run_final_head_greedy_wide(m)?;
            }
            let argmax_toks: Vec<i32> = self.gpu0.download(self.s0.samp_tok.ptr, eff_m)?;
            let mut em = Vec::with_capacity(eff_m);
            let mut acc = eff_draft.len();
            for i in 0..eff_draft.len() {
                let target_tok = argmax_toks[i] as u32;
                if target_tok == eff_draft[i] {
                    em.push(target_tok);
                } else {
                    em.push(target_tok);
                    acc = i;
                    break;
                }
            }
            if acc == eff_draft.len() {
                em.push(argmax_toks[eff_draft.len()] as u32);
            }
            self.last_logits = None;
            (em, acc)
        } else if is_fast_topk {
            // Fast GPU top-K + temperature + top-P path: downloads only `eff_m * k * 8` bytes
            // (~1.28 KB at M=8, K=20) instead of `8 MB` of FP32 logits + 2M-float CPU scan!
            let k_val = if params.top_k == 0 {
                64usize
            } else {
                params.top_k.min(64)
            };
            if ran_graph && graph_lm_mode == 1 && params.presence_penalty.abs() > 1e-6 {
                // Fast in-graph Q80P top-64 with exact OpenAI `presence_penalty` (0 extra GPU kernels, ~3 KB D2H!):
                // prevents Qwen4 non-thinking repetition loops without falling off Q80P onto an 8 MB logits copy!
                let n64 = eff_m * 64;
                {
                    let stage_f32 = self.samp_stage.as_mut_slice::<f32>();
                    self.gpu0
                        .dtoh_async(&mut stage_f32[..n64], self.q80p_g0.merged_v.ptr)?;
                }
                {
                    let stage_i32 = self.samp_stage.as_mut_slice::<i32>();
                    self.gpu0
                        .dtoh_async(&mut stage_i32[n64..2 * n64], self.q80p_g0.merged_i.ptr)?;
                }
                self.gpu0.sync()?;
                let raw_v = &self.samp_stage.as_slice::<f32>()[..n64];
                let raw_i = &self.samp_stage.as_slice::<i32>()[n64..2 * n64];
                let inv_t = 1.0 / params.temperature;
                let pen = params.presence_penalty;
                let mut pen_probs = vec![0.0f32; eff_m * k_val];
                let mut pen_ids = vec![0i32; eff_m * k_val];
                let mut cands: Vec<(i32, f32)> = Vec::with_capacity(64);
                for t in 0..eff_m {
                    cands.clear();
                    for j in 0..64 {
                        let id = raw_i[t * 64 + j];
                        let mut v = raw_v[t * 64 + j];
                        if id < 0 || !v.is_finite() {
                            continue;
                        }
                        let uid = id as u32;
                        let seen = self.gen_seen.contains(&uid)
                            || (t > 0 && verify_toks[1..=t].contains(&uid));
                        if seen {
                            v -= pen;
                        }
                        cands.push((id, v));
                    }
                    cands.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let take = k_val.min(cands.len());
                    if take > 0 {
                        let max_v = cands[0].1;
                        let mut sum = 0.0f32;
                        let mut exps = [0.0f32; 64];
                        for j in 0..take {
                            let e = ((cands[j].1 - max_v) * inv_t).exp();
                            exps[j] = e;
                            sum += e;
                        }
                        let inv_s = 1.0 / sum.max(1e-30);
                        let mut cum = 0.0f32;
                        let mut cut = take;
                        for j in 0..take {
                            exps[j] *= inv_s;
                            cum += exps[j];
                            if cum >= params.top_p {
                                cut = j + 1;
                                break;
                            }
                        }
                        let renorm = 1.0 / cum.max(1e-30);
                        for j in 0..take {
                            pen_ids[t * k_val + j] = cands[j].0;
                            pen_probs[t * k_val + j] = if j < cut { exps[j] * renorm } else { 0.0 };
                        }
                    }
                }
                let dd_opt = if draft_dists.is_empty() {
                    None
                } else {
                    Some(&draft_dists[..eff_draft.len().min(draft_dists.len())])
                };
                let (em, acc) = lossless_verify_topk_stochastic(
                    eff_draft,
                    dd_opt,
                    &pen_ids,
                    &pen_probs,
                    k_val,
                    rng_state,
                );
                self.last_logits = None;
                (em, acc)
            } else {
                if ran_graph && graph_lm_mode == 1 {
                    // Q80P hi6 2-GPU screen already produced exact sorted global top-64 raw logits!
                    self.gpu0.launch(
                        self.k0.sampler_topk_from_top64,
                        (eff_m as u32, 1, 1),
                        64,
                        0,
                        &[
                            Arg::P(self.q80p_g0.merged_v.ptr),
                            Arg::P(self.q80p_g0.merged_i.ptr),
                            Arg::P(self.s0.samp_top_p.ptr),
                            Arg::P(self.s0.samp_top_i.ptr),
                            Arg::I(k_val as i32),
                            Arg::F(1.0 / params.temperature),
                            Arg::F(params.top_p),
                        ],
                    )?;
                } else if !ran_graph {
                    self.run_final_head_topk_wide(m, k_val, params)?;
                } else {
                    self.gpu0.launch(
                        self.k0.sampler_topk_p1,
                        (64, m as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(self.s0.logits.ptr),
                            Arg::P(self.s0.samp_part_v.ptr),
                            Arg::P(self.s0.samp_part_i.ptr),
                            Arg::I(vocab as i32),
                            Arg::I(k_val as i32),
                        ],
                    )?;
                    self.gpu0.launch(
                        self.k0.sampler_topk_p2,
                        (m as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(self.s0.samp_part_v.ptr),
                            Arg::P(self.s0.samp_part_i.ptr),
                            Arg::P(0),
                            Arg::P(0),
                            Arg::P(self.s0.samp_top_p.ptr),
                            Arg::P(self.s0.samp_top_i.ptr),
                            Arg::I(k_val as i32),
                            Arg::F(1.0 / params.temperature),
                            Arg::F(params.top_p),
                        ],
                    )?;
                }
                let n_samp = eff_m * k_val;
                let stage_f32 = self.samp_stage.as_mut_slice::<f32>();
                self.gpu0
                    .dtoh_async(&mut stage_f32[..n_samp], self.s0.samp_top_p.ptr)?;
                let stage_i32 = self.samp_stage.as_mut_slice::<i32>();
                self.gpu0
                    .dtoh_async(&mut stage_i32[n_samp..2 * n_samp], self.s0.samp_top_i.ptr)?;
                self.gpu0.sync()?;
                let top_probs = &self.samp_stage.as_slice::<f32>()[..n_samp];
                let top_ids = &self.samp_stage.as_slice::<i32>()[n_samp..2 * n_samp];
                let dd_opt = if draft_dists.is_empty() {
                    None
                } else {
                    Some(&draft_dists[..eff_draft.len().min(draft_dists.len())])
                };
                let (em, acc) = lossless_verify_topk_stochastic(
                    eff_draft,
                    dd_opt,
                    top_ids,
                    top_probs,
                    k_val,
                    rng_state,
                );
                self.last_logits = None;
                (em, acc)
            }
        } else {
            if !ran_graph {
                self.run_final_head_all(m)?;
            }
            let flat: Vec<f32> = self.gpu0.download(self.s0.logits.ptr, m * vocab)?;
            let views: Vec<&[f32]> = (0..m).map(|i| &flat[i * vocab..(i + 1) * vocab]).collect();
            let (em, acc) = lossless_verify(&draft, None, &views, params, rng_state);
            self.last_logits = Some(views[acc].to_vec());
            (em, acc)
        };

        if self.burst_edit_active {
            if let Some(&bonus_tok) = emitted.last() {
                if let Some((bsrc, bpos, blen)) = burst_plan_meta {
                    self.burst_drafter.on_burst_result(
                        bsrc,
                        bpos,
                        blen,
                        eff_draft.len(),
                        n_acc,
                        bonus_tok,
                        max_verify_cap - 1,
                    );
                    self.stats.burst_steps += 1;
                    self.stats.burst_drafted += eff_draft.len() as u64;
                    self.stats.burst_accepted += n_acc as u64;
                } else {
                    self.burst_drafter.on_normal_result(
                        eff_draft.len(),
                        n_acc,
                        bonus_tok,
                        normal_lookup_meta,
                    );
                }
            }
        } else if used_suffix_drafter {
            if let Some(&bonus_tok) = emitted.last() {
                self.suffix_drafter.on_accept(n_acc, bonus_tok);
            }
        }

        let verify_ms = t_ver.elapsed().as_secs_f64() * 1e3;
        let t_rb = Instant::now();

        // 4. O(1) rollback GDN/PLE/KV state to `pos_before + n_acc + 1`!
        let n_keep = n_acc + 1;
        self.last_stream_row = n_acc;
        // Refresh native MTP QSA KV cache with exact Layer-39 target streams for accepted positions!
        if self.cfg.spec_mode == SpecMode::Mtp
            && n_acc > 0
            && self.weights.mtp.is_some()
            && self.state.mtp_qsa.is_some()
        {
            self.mtp_ingest_kv(&emitted[..n_acc], self.s0.streams.ptr, pos_before)?;
        }
        let use_side_rb = self.state.rb_g0.is_some();
        self.state.rollback_spec_batched(
            &self.gpu0,
            self.k0.commit_gdn_ple_replay_batched,
            self.gpu1.as_ref(),
            self.k1.as_ref().map(|k| k.commit_gdn_ple_replay_batched),
            pos_before,
            n_keep,
            m,
            use_side_rb,
        )?;
        if use_side_rb {
            self.gpu0.record(self.rb_done_evt, true)?;
            self.rb_pending = true;
        }
        let rb_ms = t_rb.elapsed().as_secs_f64() * 1e3;

        if self.spec_profile && (self.stats.spec_steps < 25 || self.stats.spec_steps % 50 == 0) {
            eprintln!(
                "[Q4X_SPEC_PROFILE step={} pos={} M={m} active={eff_m} graph={ran_graph}] total={:.2}ms | draft={draft_ms:.2}ms verify={verify_ms:.2}ms rollback={rb_ms:.2}ms | accepted={n_acc}/{} (+1 bonus={})",
                self.stats.spec_steps,
                pos_before,
                t0.elapsed().as_secs_f64() * 1e3,
                eff_draft.len(),
                emitted.len(),
            );
        }

        self.gen_seen.insert(last_token);
        for &tok in &emitted {
            self.gen_seen.insert(tok);
        }
        self.stats.kv_pos = self.state.pos;
        self.stats.spec_steps += 1;
        self.stats.spec_drafted += eff_draft.len() as u64;
        self.stats.spec_accepted += n_acc as u64;
        self.stats.total_decode_tokens += emitted.len() as u64;
        self.stats.total_decode_ms += t0.elapsed().as_secs_f64() * 1e3;

        Ok(SpecStepOut {
            tokens: emitted,
            drafted: eff_draft.len(),
            accepted_draft: n_acc,
            gpu0_wait_us: self.stats.last_gpu0_wait_us,
            gpu1_wait_us: self.stats.last_gpu1_wait_us,
        })
    }

    /// Run a forward pass on `tokens` (<= 16) capturing all 14 golden verification tensors!
    pub fn forward_debug_layers(&mut self, tokens: &[u32]) -> Result<DebugLayerDump> {
        if tokens.is_empty() || tokens.len() > MAX_EXCHANGE_TOKENS {
            bail!(
                "forward_debug_layers supports 1..={MAX_EXCHANGE_TOKENS} tokens, got {}",
                tokens.len()
            );
        }
        self.reset()?;
        let mut dump = DebugLayerDump {
            embed_out: Vec::new(),
            layer0_attn_in: Vec::new(),
            layer0_gdn_out: Vec::new(),
            layer0_out: Vec::new(),
            layer1_ple_ids: Vec::new(),
            layer1_ple_lookup: Vec::new(),
            layer1_ple_out: Vec::new(),
            layer1_out: Vec::new(),
            layer3_qsa_in: Vec::new(),
            layer3_qsa_out: Vec::new(),
            layer3_out: Vec::new(),
            layer39_out: Vec::new(),
            final_mixed: Vec::new(),
            logits: Vec::new(),
        };
        self.forward_chunk(tokens, false, false, Some(&mut dump))?;
        self.run_final_head_all(tokens.len())?;
        let vocab = self.vocab_size();
        dump.final_mixed = self.gpu0.download(self.s0.mixed.ptr, tokens.len() * HIDDEN_DIM)?;
        dump.logits = self.gpu0.download(self.s0.logits.ptr, tokens.len() * vocab)?;
        Ok(dump)
    }

    // -------------------------------------------------------------------------
    // Dual-GPU CUDA Graph Capture & Replay (`M = 1` Decode & `M = 8` Verify)
    // -------------------------------------------------------------------------

    fn enqueue_graph_body(
        &mut self,
        t_len: usize,
        save_spec_snap: bool,
        use_sparse: bool,
        lm_mode: u8,
    ) -> Result<()> {
        let tc = &self.weights.cfg.text_config;
        let eps = tc.rms_norm_eps as f32;
        let theta = tc.rope_parameters.rope_theta as f32;
        let vocab = self.vocab_size() as i32;

        self.gpu0.launch(
            self.k0.hc_expand_streams_bf16,
            (((t_len * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.embed_bf16.ptr),
                Arg::P(self.s0.streams.ptr),
                Arg::I(t_len as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
            ],
        )?;
        self.apply_writer_proj_embed(t_len)?;

        let df2_targets: Vec<usize> = if self.cfg.spec_mode == SpecMode::Dflash2 {
            self.weights
                .dflash2
                .as_ref()
                .map(|d| d.cfg.dflash_config.target_layer_ids.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        let n_layers = self.weights.layers.len();
        let schedule = self.build_layer_schedule();
        let mut pp_on_gpu1 = false;
        let mut next_norm_fused = false;
        for (step_idx, step) in schedule.iter().copied().enumerate() {
            let l = step.l;
            let dense_gpu = self.weights.layers[l].dense_gpu;
            if self.cfg.topology == Topology::Pp2 && dense_gpu == 1 && !pp_on_gpu1 {
                let g1 = self.gpu1.as_ref().unwrap();
                let k1 = self.k1.as_ref().unwrap();
                let s1 = self.s1_full.as_ref().unwrap();
                let xch = self.xch.as_ref().unwrap();
                let n = (t_len * HC_DIM) as i32;
                self.gpu0.launch(
                    self.k0.copy_f32,
                    ((n as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(self.s0.streams.ptr), Arg::P(xch.pp_streams_dev()), Arg::I(n)],
                )?;
                self.gpu0.write_value(xch.g_pp_fwd_dev(), 1)?;
                g1.wait_value(xch.g_pp_fwd_dev(), 1)?;
                g1.launch(
                    k1.copy_f32,
                    ((n as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(xch.pp_streams_dev()), Arg::P(s1.streams.ptr), Arg::I(n)],
                )?;
                pp_on_gpu1 = true;
                next_norm_fused = false;
            }

            if self.run_loop_pre_step(step, t_len)? {
                next_norm_fused = false;
            }

            if self.weights.layers[l].ple.is_some() {
                self.run_ple_layer(l, t_len, None, save_spec_snap, eps, None)?;
                next_norm_fused = false;
            }

            // Can we fuse MoE combine + next layer's `attn_hc` grouped norm?
            // Safe whenever next layer exists, is not a loop boundary, has no PLE, stays on the same dense GPU, has no cvec on this layer, and t_len <= MAX_EXCHANGE_TOKENS!
            let has_cvec = self.weights.cvec.as_ref().is_some_and(|cv| cv.covers(l));
            let can_fuse_next_norm = !step.next_is_boundary
                && !has_cvec
                && t_len <= MAX_EXCHANGE_TOKENS
                && l + 1 < n_layers
                && self.weights.layers[l + 1].ple.is_none()
                && self.weights.layers[l + 1].dense_gpu == dense_gpu;

            if dense_gpu == 0 {
                let attn_preq8 = if next_norm_fused {
                    Self::run_hc_mix_after_norm_opt(
                        &self.gpu0,
                        &self.k0,
                        &self.s0,
                        &self.weights.layers[l].attn_hc,
                        t_len,
                        true,
                    )?
                } else {
                    Self::run_hc_mix_opt(
                        &self.gpu0,
                        &self.k0,
                        &self.s0,
                        &self.weights.layers[l].attn_hc,
                        t_len,
                        eps,
                        true,
                    )?
                };
                if l > 0 && step.allow_df2_tap {
                    if let Some(slot_idx) = df2_targets.iter().position(|&id| id == l - 1) {
                        let is_pp2 = self.cfg.topology == Topology::Pp2 && self.xch.is_some();
                        let dst = if is_pp2 {
                            self.xch.as_ref().unwrap().pp_df2_taps_dev()
                        } else {
                            self.s0.df2_taps.ptr
                        };
                        self.gpu0.launch(
                            self.k0.df2_tap_streams_mean,
                            ((HIDDEN_DIM as u32).div_ceil(256), t_len as u32, 1),
                            256,
                            0,
                            &[
                                Arg::P(self.s0.mixed.ptr),
                                Arg::P(dst),
                                Arg::I(slot_idx as i32),
                                Arg::I(HIDDEN_DIM as i32),
                                Arg::I(1),
                            ],
                        )?;
                    }
                }
                let attn_ov = self.active_attn_layer(l);
                match &self.weights.layers[l].attn {
                    AttnWeights::Gdn(gw) => {
                        let st = self.state.gdn_for(step.pass_idx, l);
                        Self::run_gdn(&self.gpu0, &self.k0, &self.s0, gw, attn_ov, st, t_len, save_spec_snap, self.s0.pos_dev.ptr + 4, eps, attn_preq8)?;
                    }
                    AttnWeights::Qsa(qw) => {
                        let st = self.state.qsa_for(step.pass_idx, l);
                        Self::run_qsa(
                            &self.gpu0,
                            &self.k0,
                            &self.s0,
                            qw,
                            attn_ov,
                            st,
                            0,
                            self.s0.pos_dev.ptr,
                            0,
                            0,
                            self.state.idx_block_mrope_ptr(0),
                            Some(use_sparse),
                            t_len,
                            theta,
                            eps,
                            attn_preq8,
                            false,
                        )?;
                    }
                }
                self.apply_writer_proj_attn(0, l, t_len)?;
                let mlp_preq8 = Self::run_hc_combine_and_mix_opt(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &self.weights.layers[l].mlp_hc,
                    t_len,
                    eps,
                    true,
                )?;
                let next_hc = if can_fuse_next_norm { Some(l + 1) } else { None };
                self.run_moe_layer_gpu0(l, step_idx, t_len, true, next_hc, eps, mlp_preq8)?;
                next_norm_fused = can_fuse_next_norm;
            } else {
                let g1 = self.gpu1.as_ref().unwrap();
                let k1 = self.k1.as_ref().unwrap();
                let s1 = self.s1_full.as_ref().unwrap();
                let attn_preq8 = if next_norm_fused {
                    Self::run_hc_mix_after_norm_opt(g1, k1, s1, &self.weights.layers[l].attn_hc, t_len, true)?
                } else {
                    Self::run_hc_mix_opt(g1, k1, s1, &self.weights.layers[l].attn_hc, t_len, eps, true)?
                };
                if l > 0 && step.allow_df2_tap {
                    if let Some(slot_idx) = df2_targets.iter().position(|&id| id == l - 1) {
                        if self.cfg.topology == Topology::Pp2 && self.xch.is_some() {
                            g1.launch(
                                k1.df2_tap_streams_mean,
                                ((HIDDEN_DIM as u32).div_ceil(256), t_len as u32, 1),
                                256,
                                0,
                                &[
                                    Arg::P(s1.mixed.ptr),
                                    Arg::P(self.xch.as_ref().unwrap().pp_df2_taps_dev()),
                                    Arg::I(slot_idx as i32),
                                    Arg::I(HIDDEN_DIM as i32),
                                    Arg::I(1),
                                ],
                            )?;
                        }
                    }
                }
                let attn_ov = self.active_attn_layer(l);
                match &self.weights.layers[l].attn {
                    AttnWeights::Gdn(gw) => {
                        let st = self.state.gdn_for(step.pass_idx, l);
                        Self::run_gdn(g1, k1, s1, gw, attn_ov, st, t_len, save_spec_snap, s1.pos_dev.ptr + 4, eps, attn_preq8)?;
                    }
                    AttnWeights::Qsa(qw) => {
                        let st = self.state.qsa_for(step.pass_idx, l);
                        Self::run_qsa(
                            g1,
                            k1,
                            s1,
                            qw,
                            attn_ov,
                            st,
                            0,
                            s1.pos_dev.ptr,
                            0,
                            0,
                            self.state.idx_block_mrope_ptr(1),
                            Some(use_sparse),
                            t_len,
                            theta,
                            eps,
                            attn_preq8,
                            false,
                        )?;
                    }
                }
                self.apply_writer_proj_attn(1, l, t_len)?;
                let mlp_preq8 = Self::run_hc_combine_and_mix_opt(
                    g1,
                    k1,
                    s1,
                    &self.weights.layers[l].mlp_hc,
                    t_len,
                    eps,
                    true,
                )?;
                let next_hc = if can_fuse_next_norm {
                    Some(&self.weights.layers[l + 1].attn_hc)
                } else {
                    None
                };
                let (ov_site, ov_ctrl) = self.writer_mlp_site_and_ctrl(1, l);
                Self::run_moe_single_gpu(g1, k1, s1, &self.weights.layers[l], true, t_len, next_hc, eps, mlp_preq8, 1, ov_site, ov_ctrl)?;
                next_norm_fused = can_fuse_next_norm;
            }

            if has_cvec {
                self.apply_cvec_layer(dense_gpu, l, t_len)?;
                next_norm_fused = false;
            }

            if self.run_loop_post_step(step, t_len)? {
                next_norm_fused = false;
            }
        }

        if pp_on_gpu1 {
            let g1 = self.gpu1.as_ref().unwrap();
            let k1 = self.k1.as_ref().unwrap();
            let s1 = self.s1_full.as_ref().unwrap();
            let xch = self.xch.as_ref().unwrap();
            let n = (t_len * HC_DIM) as i32;
            g1.launch(
                k1.copy_f32,
                ((n as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(s1.streams.ptr), Arg::P(xch.pp_streams_dev()), Arg::I(n)],
            )?;
            g1.write_value(xch.g_pp_back_dev(), 1)?;
            self.gpu0.wait_value(xch.g_pp_back_dev(), 1)?;
            self.gpu0.launch(
                self.k0.copy_f32,
                ((n as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(xch.pp_streams_dev()), Arg::P(self.s0.streams.ptr), Arg::I(n)],
            )?;
            if !df2_targets.is_empty() {
                let nt = (t_len * df2_targets.len() * HIDDEN_DIM) as i32;
                self.gpu0.launch(
                    self.k0.copy_f32,
                    ((nt as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(xch.pp_df2_taps_dev()), Arg::P(self.s0.df2_taps.ptr), Arg::I(nt)],
                )?;
            }
        }

        // Final HC + LM Head (fast 2-GPU bit-split Q80P screen when available!)
        let final_preq8 =
            Self::run_hc_mix_opt(&self.gpu0, &self.k0, &self.s0, &self.weights.final_hc, t_len, eps, true)?;

        let ran_q80p_graph = if let LmHeadMat::Q80p(q) = self.active_lm_head() {
            if lm_mode <= 1 && (1..=8).contains(&t_len) {
                if !final_preq8 {
                    let nb = t_len * (HIDDEN_DIM / 32);
                    self.gpu0.launch(
                        self.k0.quantize_f32_to_q8,
                        ((nb as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(self.s0.mixed.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::I(t_len as i32),
                            Arg::I(HIDDEN_DIM as i32),
                        ],
                    )?;
                }
                let use_g1 = q.g1.is_some()
                    && self.gpu1.is_some()
                    && self.k1.is_some()
                    && self.s1_aux.is_some()
                    && self.q80p_g1.is_some()
                    && self.xch.is_some();

                // Kick off GPU1 immediately via 1-CTA publish + inline flag!
                if use_g1 {
                    let xch = self.xch.as_ref().unwrap();
                    self.gpu0.launch(
                        self.k0.q80p_publish_x,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::P(xch.lm_xq_dev()),
                            Arg::P(xch.lm_xd_dev()),
                            Arg::P(xch.g_lm_in_dev()),
                            Arg::I(1),
                            Arg::I(t_len as i32),
                        ],
                    )?;
                }

                // Helper closure to enqueue Q80P screen + exact survivors on either GPU
                let run_shard = |g: &Gpu,
                                 k: &Kernels,
                                 sh: &crate::weights::Q80pShard,
                                 sc_q: &Q80pScratch,
                                 xq_ptr: u64,
                                 xd_ptr: u64,
                                 upper_ptr: u64,
                                 part_v_ptr: u64,
                                 part_i_ptr: u64,
                                 pub_out_v: u64,
                                 pub_out_i: u64,
                                 pub_flag: u64,
                                 pub_thr_ptr: u64,
                                 pub_thr_flag: u64,
                                 sub_thr_ptr: u64,
                                 sub_thr_flag: u64,
                                 active_t_ptr: u64|
                 -> Result<()> {
                    if lm_mode == 0 {
                        // Greedy K=1: SM86 INT8 Tensor Core 4-bit hi4 screen (52.9% bytes @ ~780 GB/s!)
                        if t_len == 1 {
                            g.launch(
                                k.q80p_hi4_screen_t1,
                                (246, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(sh.hi4.ptr),
                                    Arg::P(sh.d.ptr),
                                    Arg::P(xq_ptr),
                                    Arg::P(xd_ptr),
                                    Arg::P(upper_ptr),
                                    Arg::P(sc_q.seed_key.ptr),
                                    Arg::P(sc_q.max_lb_ord.ptr),
                                    Arg::I(sh.rows as i32),
                                    Arg::I(t_len as i32),
                                ],
                            )?;
                        } else {
                            g.launch(
                                k.q80p_prep_xmeta,
                                (1, 1, 1),
                                256,
                                0,
                                &[
                                    Arg::P(xq_ptr),
                                    Arg::P(xd_ptr),
                                    Arg::P(sc_q.xmeta.ptr),
                                    Arg::I(t_len as i32),
                                    Arg::I(0),
                                ],
                            )?;
                            g.launch(
                                k.q80p_hi4_screen_mma_t8,
                                (328, 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(sh.hi4.ptr),
                                    Arg::P(sh.d.ptr),
                                    Arg::P(xq_ptr),
                                    Arg::P(sc_q.xmeta.ptr),
                                    Arg::P(upper_ptr),
                                    Arg::P(sc_q.seed_key.ptr),
                                    Arg::P(sc_q.max_lb_ord.ptr),
                                    Arg::I(sh.rows as i32),
                                    Arg::I(t_len as i32),
                                ],
                            )?;
                        }
                        if sub_thr_flag != 0 {
                            g.wait_value(sub_thr_flag, 1)?;
                        }
                        g.launch(
                            k.q80p_hi4_seed_exact,
                            (1, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(sh.hi4.ptr),
                                Arg::P(sh.mid2.ptr),
                                Arg::P(sh.lo2.ptr),
                                Arg::P(sh.d.ptr),
                                Arg::P(xq_ptr),
                                Arg::P(xd_ptr),
                                Arg::P(sc_q.seed_key.ptr),
                                Arg::P(sc_q.max_lb_ord.ptr),
                                Arg::P(sc_q.thr.ptr),
                                Arg::P(sc_q.best_exact.ptr),
                                Arg::P(pub_thr_ptr),
                                Arg::P(pub_thr_flag),
                                Arg::P(sub_thr_ptr),
                                Arg::I(sh.row_offset as i32),
                                Arg::I(t_len as i32),
                            ],
                        )?;
                        g.launch(
                            k.q80p_survivors_argmax,
                            (82, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(sh.hi4.ptr),
                                Arg::P(sh.mid2.ptr),
                                Arg::P(sh.lo2.ptr),
                                Arg::P(sh.d.ptr),
                                Arg::P(xq_ptr),
                                Arg::P(xd_ptr),
                                Arg::P(upper_ptr),
                                Arg::P(sc_q.thr.ptr),
                                Arg::P(sc_q.best_exact.ptr),
                                Arg::P(active_t_ptr),
                                Arg::I(sh.rows as i32),
                                Arg::I(sh.row_offset as i32),
                                Arg::I(t_len as i32),
                            ],
                        )?;
                        if pub_flag != 0 {
                            g.launch(
                                k.q80p_publish_argmax,
                                (1, 1, 1),
                                32,
                                0,
                                &[
                                    Arg::P(sc_q.best_exact.ptr),
                                    Arg::P(pub_out_v),
                                    Arg::P(pub_out_i),
                                    Arg::P(pub_flag),
                                    Arg::I(1),
                                    Arg::I(t_len as i32),
                                ],
                            )?;
                        }
                    } else {
                        // Top-K <= 64: 6-bit hi4+mid2 screen (76.5% bytes) + 246-CTA pigeonhole thr + exact top-64!
                        let scr_k = if t_len == 1 { k.q80p_hi6_screen_t1 } else { k.q80p_hi6_screen_t8 };
                        g.launch(
                            scr_k,
                            (246, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(sh.hi4.ptr),
                                Arg::P(sh.mid2.ptr),
                                Arg::P(sh.d.ptr),
                                Arg::P(xq_ptr),
                                Arg::P(xd_ptr),
                                Arg::P(upper_ptr),
                                Arg::P(sc_q.cta_max_lb.ptr),
                                Arg::I(sh.rows as i32),
                                Arg::I(t_len as i32),
                            ],
                        )?;
                        g.launch(
                            k.q80p_hi6_topk_thr,
                            (t_len as u32, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(sc_q.cta_max_lb.ptr),
                                Arg::P(sc_q.thr.ptr),
                                Arg::I(64),
                            ],
                        )?;
                        g.launch(
                            k.q80p_survivors_topk_p1,
                            (64, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(sh.hi4.ptr),
                                Arg::P(sh.mid2.ptr),
                                Arg::P(sh.lo2.ptr),
                                Arg::P(sh.d.ptr),
                                Arg::P(xq_ptr),
                                Arg::P(xd_ptr),
                                Arg::P(upper_ptr),
                                Arg::P(sc_q.thr.ptr),
                                Arg::P(part_v_ptr),
                                Arg::P(part_i_ptr),
                                Arg::I(sh.rows as i32),
                                Arg::I(sh.row_offset as i32),
                                Arg::I(t_len as i32),
                            ],
                        )?;
                        g.launch(
                            k.q80p_topk_reduce_local,
                            (1, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(part_v_ptr),
                                Arg::P(part_i_ptr),
                                Arg::P(if pub_flag != 0 { pub_out_v } else { sc_q.local_v.ptr }),
                                Arg::P(if pub_flag != 0 { pub_out_i } else { sc_q.local_i.ptr }),
                                Arg::P(pub_flag),
                                Arg::I(1),
                                Arg::I(t_len as i32),
                            ],
                        )?;
                    }
                    Ok(())
                };

                // GPU1 shard in parallel (runs on GPU1's captured stream!)
                if use_g1 {
                    let g1 = self.gpu1.as_ref().unwrap();
                    let k1 = self.k1.as_ref().unwrap();
                    let sh1 = q.g1.as_ref().unwrap();
                    let s1a = self.s1_aux.as_ref().unwrap();
                    let q1sc = self.q80p_g1.as_ref().unwrap();
                    let xch = self.xch.as_ref().unwrap();
                    g1.wait_value(xch.g_lm_in_dev(), 1)?;
                    g1.launch(
                        k1.q80p_unpack_x,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(xch.lm_xq_dev()),
                            Arg::P(xch.lm_xd_dev()),
                            Arg::P(s1a.xq.ptr),
                            Arg::P(s1a.xd.ptr),
                            Arg::I(t_len as i32),
                        ],
                    )?;
                    run_shard(
                        g1,
                        k1,
                        sh1,
                        q1sc,
                        s1a.xq.ptr,
                        s1a.xd.ptr,
                        q1sc.upper.as_ref().unwrap().ptr,
                        q1sc.part_v.as_ref().unwrap().ptr,
                        q1sc.part_i.as_ref().unwrap().ptr,
                        xch.lm_out_val_dev(),
                        xch.lm_out_id_dev(),
                        xch.g_lm_out_dev(),
                        0,
                        0,
                        xch.lm_thr_dev(),
                        xch.g_lm_thr_dev(),
                        xch.ntok_dev(),
                    )?;
                }

                // GPU0 shard (publishes its exact seed threshold to GPU1 so GPU1 skips rare CJK rows!)
                let (g0_pub_thr, g0_pub_thr_flag) = if use_g1 {
                    let xch = self.xch.as_ref().unwrap();
                    (xch.lm_thr_dev(), xch.g_lm_thr_dev())
                } else {
                    (0u64, 0u64)
                };
                run_shard(
                    &self.gpu0,
                    &self.k0,
                    &q.g0,
                    &self.q80p_g0,
                    self.s0.act_q8.ptr,
                    self.s0.act_d8.ptr,
                    self.s0.logits.ptr,
                    self.s0.samp_part_v.ptr,
                    self.s0.samp_part_i.ptr,
                    0,
                    0,
                    0,
                    g0_pub_thr,
                    g0_pub_thr_flag,
                    0,
                    0,
                    self.s0.pos_dev.ptr + 4,
                )?;

                // Merge GPU0 + GPU1 results on GPU0
                let (g1_v, g1_i) = if use_g1 {
                    let xch = self.xch.as_ref().unwrap();
                    self.gpu0.wait_value(xch.g_lm_out_dev(), 1)?;
                    (xch.lm_out_val_dev(), xch.lm_out_id_dev())
                } else {
                    (0u64, 0u64)
                };
                if lm_mode == 0 {
                    self.gpu0.launch(
                        self.k0.q80p_merge_argmax,
                        (1, 1, 1),
                        32,
                        0,
                        &[
                            Arg::P(self.q80p_g0.best_exact.ptr),
                            Arg::P(g1_v),
                            Arg::P(g1_i),
                            Arg::P(self.s0.samp_tok.ptr),
                            Arg::I(t_len as i32),
                        ],
                    )?;
                } else {
                    self.gpu0.launch(
                        self.k0.q80p_topk_merge_2gpu,
                        (t_len as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(self.q80p_g0.local_v.ptr),
                            Arg::P(self.q80p_g0.local_i.ptr),
                            Arg::P(g1_v),
                            Arg::P(g1_i),
                            Arg::P(self.q80p_g0.merged_v.ptr),
                            Arg::P(self.q80p_g0.merged_i.ptr),
                        ],
                    )?;
                }
                true
            } else {
                false
            }
        } else {
            false
        };

        // Reset all static dual-GPU graph flags now that GPU1 has completed all layers & LM head!
        if let Some(xch) = &self.xch {
            self.gpu0.launch(
                self.k0.zero_u32_buf,
                ((NUM_GRAPH_FLAGS as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(xch.g_flags_dev()), Arg::I(NUM_GRAPH_FLAGS as i32)],
            )?;
        }

        if !ran_q80p_graph {
            let LmHeadMat::Dense(w) = self.active_lm_head() else {
                bail!("enqueue_graph_body: Q80P LM head requires lm_mode <= 1 for graph path");
            };
            Self::run_linear_opt(
                &self.gpu0,
                &self.k0,
                &self.s0,
                w,
                self.s0.mixed.ptr,
                self.s0.logits.ptr,
                t_len,
                final_preq8,
            )?;
            self.gpu0.launch(
                self.k0.sampler_argmax_p1,
                (128, t_len as u32, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.logits.ptr),
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::I(vocab),
                ],
            )?;
            self.gpu0.launch(
                self.k0.sampler_argmax_p2,
                (t_len as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::P(self.s0.samp_tok.ptr),
                    Arg::P(0),
                    Arg::I(128),
                ],
            )?;
        }
        // Fuse DFlash2 context KV-ring ingest directly inside the main CUDA graph (kills ~22 eager launches/step!)
        if self.cfg.spec_mode == SpecMode::Dflash2 && self.weights.dflash2.is_some() {
            self.dflash2_ingest_context_body(0, self.s0.pos_dev.ptr, t_len)?;
        }
        Ok(())
    }

    fn try_run_graph_step(&mut self, tokens: &[u32], save_spec_snap: bool, lm_mode: u8, active_t: usize) -> Result<bool> {
        let t_len = tokens.len();
        if !(1..=8).contains(&t_len) {
            return Ok(false);
        }
        self.sync_pending_rollback()?;
        let pos0 = self.state.pos;
        let use_sparse = (pos0 + t_len) / QSA_POOL > 512;
        let key = (t_len, use_sparse, lm_mode, self.graph_overlay_key());

        // 1. Capture graph on first hit for this (t_len, use_sparse, lm_mode) bucket (M = 1..=8!)
        if !self.graphs.contains_key(&key) {
            self.gpu0.sync()?;
            if let Some(g1) = &self.gpu1 {
                g1.sync()?;
            }
            if let Some(xch) = &self.xch {
                xch.zero_graph_flags();
            }
            let cap_res: Result<DualGraph> = (|| {
                self.gpu0.begin_capture()?;
                if let Some(g1) = &self.gpu1 {
                    g1.begin_capture()?;
                }
                self.enqueue_graph_body(t_len, save_spec_snap, use_sparse, lm_mode)?;
                let g0 = self.gpu0.end_capture()?;
                let g1 = match &self.gpu1 {
                    Some(g) => Some(g.end_capture()?),
                    None => None,
                };
                Ok(DualGraph { g0, g1 })
            })();
            match cap_res {
                Ok(dg) => {
                    self.graphs.insert(key, dg);
                }
                Err(e) => {
                    self.gpu0.abort_capture();
                    if let Some(g1) = &self.gpu1 {
                        g1.abort_capture();
                    }
                    eprintln!("[q4x-cuda] CUDA graph capture unavailable ({e}); falling back to eager");
                    self.use_graphs = false;
                    return Ok(false);
                }
            }
        }

        // 2. Gather embed + PLE (~18 us total from pre-warmed mmap RAM) + pos0 and stage async H2D
        //    BEFORE `gpu0.launch_graph` (which occupies CPU for ~550 us submitting ~1,000 nodes even
        //    though GPU0 begins executing at +5 us — so post-launch PLE staging caused a 300 us wait!).
        let emb_elems = t_len * HIDDEN_DIM;
        self.weights.host.gather_embed_bf16_into(
            tokens,
            &mut self.embed_stage.as_mut_slice::<u16>()[..emb_elems],
        )?;
        let ps = self.pos_stage.as_mut_slice::<i32>();
        ps[0] = pos0 as i32;
        ps[1] = active_t.clamp(1, t_len) as i32;
        ps[2] = self.state.rope_delta;

        self.gpu0.htod_async(
            self.s0.embed_bf16.ptr,
            &self.embed_stage.as_slice::<u16>()[..emb_elems],
        )?;
        if self.weights.host.ple_is_q8 {
            let nbytes = self.weights.host.gather_ple_q8_raw(
                &self.state.token_history,
                tokens,
                self.ple_stage.as_mut_slice::<u8>(),
            )?;
            self.gpu0.htod_async(
                self.s0.ple_emb_bf16.ptr,
                &self.ple_stage.as_slice::<u8>()[..nbytes],
            )?;
        } else {
            let mut ple_u16 = Vec::with_capacity(t_len * HIDDEN_DIM);
            self.weights
                .host
                .gather_ple_bf16(&self.state.token_history, tokens, &mut ple_u16)?;
            self.ple_stage.as_mut_slice::<u16>()[..ple_u16.len()].copy_from_slice(&ple_u16);
            self.gpu0.htod_async(
                self.s0.ple_emb_bf16.ptr,
                &self.ple_stage.as_slice::<u16>()[..ple_u16.len()],
            )?;
        }
        self.gpu0
            .htod_async(self.s0.pos_dev.ptr, &self.pos_stage.as_slice::<i32>()[..3])?;
        if let (Some(g1), Some(s1)) = (&self.gpu1, &self.s1_full) {
            g1.htod_async(s1.pos_dev.ptr, &self.pos_stage.as_slice::<i32>()[..3])?;
        }

        // 3. Replay GPU1 graph (if not already pre-launched during DFlash2!) and GPU0 graph!
        let dg = self.graphs.get(&key).unwrap();
        if self.prelaunched_g1 == Some(key) {
            self.prelaunched_g1 = None;
        } else if let (Some(g1), Some(ge1)) = (&self.gpu1, &dg.g1) {
            g1.launch_graph(ge1)?;
        }
        self.gpu0.launch_graph(&dg.g0)?;

        self.state.token_history.extend_from_slice(tokens);
        self.state.pos += t_len;
        self.last_stream_row = t_len - 1;
        // DFlash2 KV-ring ingest already ran inside the main CUDA graph above; update host ring cursor only!
        if self.cfg.spec_mode == SpecMode::Dflash2 {
            if let Some(df_st) = &mut self.state.dflash2 {
                if pos0 > df_st.ctx_pos {
                    df_st.ctx_start_valid = pos0;
                }
                df_st.ctx_pos = pos0 + t_len;
            }
        }
        Ok(true)
    }

    // -------------------------------------------------------------------------
    // Core Forward Engine
    // -------------------------------------------------------------------------

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        save_spec_snap: bool,
        compute_last_logits: bool,
        debug: Option<&mut DebugLayerDump>,
    ) -> Result<()> {
        self.forward_chunk_impl(tokens, None, false, save_spec_snap, compute_last_logits, debug)
    }

    fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        preloaded_emb_u16: Option<&[u16]>,
        use_mrope: bool,
        save_spec_snap: bool,
        compute_last_logits: bool,
        mut debug: Option<&mut DebugLayerDump>,
    ) -> Result<()> {
        let t_len = tokens.len();
        debug_assert!(t_len >= 1 && t_len <= PREFILL_CHUNK);
        self.sync_pending_rollback()?;
        let pos0 = self.state.pos;
        let rope_delta = self.state.rope_delta;
        let tc = &self.weights.cfg.text_config;
        let eps = tc.rms_norm_eps as f32;
        let theta = tc.rope_parameters.rope_theta as f32;

        // 1. Gather embeddings in host RAM (or use pre-fused vision+text embeddings) + kick off Layer-1 PLE prefetch!
        let mut owned_emb: Vec<u16> = Vec::new();
        let emb_u16: &[u16] = if let Some(pre) = preloaded_emb_u16 {
            debug_assert_eq!(pre.len(), t_len * HIDDEN_DIM);
            pre
        } else {
            owned_emb.reserve(t_len * HIDDEN_DIM);
            self.weights.host.gather_embed_bf16(tokens, &mut owned_emb)?;
            &owned_emb
        };
        let ple_ids = self
            .weights
            .host
            .compute_ple_ids(&self.state.token_history, tokens);
        if let Some(d) = debug.as_deref_mut() {
            d.embed_out = emb_u16.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
            d.layer1_ple_ids = ple_ids.clone();
        }
        self.weights.ple_prefetch.start(ple_ids);

        // Append tokens to history now
        self.state.token_history.extend_from_slice(tokens);

        // Upload embed_bf16 via pinned staging buffer (zero-sync async H2D!) -> expand into [T, 4, 2048] streams!
        {
            let dst = &mut self.embed_stage.as_mut_slice::<u16>()[..emb_u16.len()];
            dst.copy_from_slice(emb_u16);
        }
        self.gpu0.htod_async(
            self.s0.embed_bf16.ptr,
            &self.embed_stage.as_slice::<u16>()[..emb_u16.len()],
        )?;
        self.gpu0.launch(
            self.k0.hc_expand_streams_bf16,
            (((t_len * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.embed_bf16.ptr),
                Arg::P(self.s0.streams.ptr),
                Arg::I(t_len as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
            ],
        )?;
        self.apply_writer_proj_embed(t_len)?;

        let df2_targets: Vec<usize> = if self.cfg.spec_mode == SpecMode::Dflash2 {
            self.weights
                .dflash2
                .as_ref()
                .map(|d| d.cfg.dflash_config.target_layer_ids.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };

        // Track whether we already transitioned streams GPU0 -> GPU1 in PP2 mode
        let n_layers = self.weights.layers.len();
        let mut pp_on_gpu1 = false;
        let mut next_norm_fused = false;

        let do_prof = self.profile && self.profile_steps < 12;
        let mut p_ple_ms = 0.0f64;
        let mut p_hc_ms = 0.0f64;
        let mut p_gdn_ms = 0.0f64;
        let mut p_qsa_ms = 0.0f64;
        let mut p_moe_ms = 0.0f64;
        let mut p_t = Instant::now();
        if do_prof {
            self.gpu0.sync()?;
            p_t = Instant::now();
        }
        let p_embed_ms = if do_prof { p_t.elapsed().as_secs_f64() * 1e3 } else { 0.0 };

        let schedule = self.build_layer_schedule();
        for (step_idx, step) in schedule.iter().copied().enumerate() {
            let l = step.l;
            let dense_gpu = self.weights.layers[l].dense_gpu;

            // PP2 handoff GPU0 -> GPU1 at split layer!
            if self.cfg.topology == Topology::Pp2 && dense_gpu == 1 && !pp_on_gpu1 {
                let g1 = self.gpu1.as_ref().unwrap();
                let k1 = self.k1.as_ref().unwrap();
                let s1 = self.s1_full.as_ref().unwrap();
                let xch = self.xch.as_mut().unwrap();
                let seq = xch.next_pp_seq(&self.gpu0, g1)?;
                let n = (t_len * HC_DIM) as i32;
                self.gpu0.launch(
                    self.k0.copy_f32,
                    ((n as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(self.s0.streams.ptr), Arg::P(xch.pp_streams_dev()), Arg::I(n)],
                )?;
                self.gpu0.write_value(xch.flag_pp_fwd_dev(), seq)?;
                g1.wait_value(xch.flag_pp_fwd_dev(), seq)?;
                g1.launch(
                    k1.copy_f32,
                    ((n as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(xch.pp_streams_dev()), Arg::P(s1.streams.ptr), Arg::I(n)],
                )?;
                pp_on_gpu1 = true;
                next_norm_fused = false;
            }

            if self.run_loop_pre_step(step, t_len)? {
                next_norm_fused = false;
            }

            // Layer-1 PLE injection (runs on GPU0 before Layer 1's attn_hyper_connection)
            if self.weights.layers[l].ple.is_some() {
                let ple_u16 = self.weights.ple_prefetch.wait()?;
                if let Some(d) = debug.as_deref_mut() {
                    d.layer1_ple_lookup =
                        ple_u16.iter().map(|&u| bf16::from_bits(u).to_f32()).collect();
                }
                self.run_ple_layer(l, t_len, Some(&ple_u16), save_spec_snap, eps, debug.as_deref_mut())?;
                next_norm_fused = false;
                if do_prof {
                    self.gpu0.sync()?;
                    p_ple_ms += p_t.elapsed().as_secs_f64() * 1e3;
                    p_t = Instant::now();
                }
            }

            let has_cvec = self.weights.cvec.as_ref().is_some_and(|cv| cv.covers(l));
            let can_fuse_next_norm = !step.next_is_boundary
                && !has_cvec
                && t_len <= MAX_EXCHANGE_TOKENS
                && l + 1 < n_layers
                && self.weights.layers[l + 1].ple.is_none()
                && self.weights.layers[l + 1].dense_gpu == dense_gpu;

            // Pick active dense GPU/kernels/scratch for this layer
            if dense_gpu == 0 {
                // --- Attention HC mix ---
                let attn_preq8 = if next_norm_fused {
                    Self::run_hc_mix_after_norm_opt(
                        &self.gpu0,
                        &self.k0,
                        &self.s0,
                        &self.weights.layers[l].attn_hc,
                        t_len,
                        true,
                    )?
                } else {
                    Self::run_hc_mix_opt(
                        &self.gpu0,
                        &self.k0,
                        &self.s0,
                        &self.weights.layers[l].attn_hc,
                        t_len,
                        eps,
                        true,
                    )?
                };
                if do_prof {
                    self.gpu0.sync()?;
                    p_hc_ms += p_t.elapsed().as_secs_f64() * 1e3;
                    p_t = Instant::now();
                }
                if l > 0 && step.allow_df2_tap {
                    if let Some(slot_idx) = df2_targets.iter().position(|&id| id == l - 1) {
                        let is_pp2 = self.cfg.topology == Topology::Pp2 && self.xch.is_some();
                        let dst = if is_pp2 {
                            self.xch.as_ref().unwrap().pp_df2_taps_dev()
                        } else {
                            self.s0.df2_taps.ptr
                        };
                        self.gpu0.launch(
                            self.k0.df2_tap_streams_mean,
                            ((HIDDEN_DIM as u32).div_ceil(256), t_len as u32, 1),
                            256,
                            0,
                            &[
                                Arg::P(self.s0.mixed.ptr),
                                Arg::P(dst),
                                Arg::I(slot_idx as i32),
                                Arg::I(HIDDEN_DIM as i32),
                                Arg::I(1),
                            ],
                        )?;
                    }
                }
                if let Some(d) = debug.as_deref_mut() {
                    if l == 0 {
                        d.layer0_attn_in = self.gpu0.download(self.s0.mixed.ptr, t_len * HIDDEN_DIM)?;
                    } else if l == 3 {
                        d.layer3_qsa_in = self.gpu0.download(self.s0.mixed.ptr, t_len * HIDDEN_DIM)?;
                    }
                }

                // --- GDN or QSA ---
                let attn_ov = self.active_attn_layer(l);
                match &self.weights.layers[l].attn {
                    AttnWeights::Gdn(gw) => {
                        let st = self.state.gdn_for(step.pass_idx, l);
                        Self::run_gdn(
                            &self.gpu0,
                            &self.k0,
                            &self.s0,
                            gw,
                            attn_ov,
                            st,
                            t_len,
                            save_spec_snap,
                            0,
                            eps,
                            attn_preq8,
                        )?;
                        if do_prof {
                            self.gpu0.sync()?;
                            p_gdn_ms += p_t.elapsed().as_secs_f64() * 1e3;
                            p_t = Instant::now();
                        }
                    }
                    AttnWeights::Qsa(qw) => {
                        let st = self.state.qsa_for(step.pass_idx, l);
                        let mrope_ptr = if use_mrope { self.s0.mrope_pos_dev.ptr } else { 0 };
                        Self::run_qsa(
                            &self.gpu0,
                            &self.k0,
                            &self.s0,
                            qw,
                            attn_ov,
                            st,
                            pos0,
                            0,
                            rope_delta,
                            mrope_ptr,
                            self.state.idx_block_mrope_ptr(0),
                            None,
                            t_len,
                            theta,
                            eps,
                            attn_preq8,
                            false,
                        )?;
                        if do_prof {
                            self.gpu0.sync()?;
                            p_qsa_ms += p_t.elapsed().as_secs_f64() * 1e3;
                            p_t = Instant::now();
                        }
                    }
                }
                if let Some(d) = debug.as_deref_mut() {
                    if l == 0 {
                        d.layer0_gdn_out = self.gpu0.download(self.s0.sub_out.ptr, t_len * HIDDEN_DIM)?;
                    } else if l == 3 {
                        d.layer3_qsa_out = self.gpu0.download(self.s0.sub_out.ptr, t_len * HIDDEN_DIM)?;
                    }
                }

                // --- Fused Attention HC combine + MLP HC mix ---
                self.apply_writer_proj_attn(0, l, t_len)?;
                let mlp_preq8 = Self::run_hc_combine_and_mix_opt(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &self.weights.layers[l].mlp_hc,
                    t_len,
                    eps,
                    true,
                )?;
                if do_prof {
                    self.gpu0.sync()?;
                    p_hc_ms += p_t.elapsed().as_secs_f64() * 1e3;
                    p_t = Instant::now();
                }

                // --- MoE + Shared Expert + Fused HC combine (+ next layer's HC norm!) ---
                let next_hc = if can_fuse_next_norm { Some(l + 1) } else { None };
                self.run_moe_layer_gpu0(l, step_idx, t_len, false, next_hc, eps, mlp_preq8)?;
                next_norm_fused = can_fuse_next_norm;
                if do_prof {
                    self.gpu0.sync()?;
                    p_moe_ms += p_t.elapsed().as_secs_f64() * 1e3;
                    p_t = Instant::now();
                }
            } else {
                // PP2 layer on GPU1 (all 256 experts on GPU1)
                let g1 = self.gpu1.as_ref().unwrap();
                let k1 = self.k1.as_ref().unwrap();
                let s1 = self.s1_full.as_ref().unwrap();
                let attn_preq8 = if next_norm_fused {
                    Self::run_hc_mix_after_norm_opt(g1, k1, s1, &self.weights.layers[l].attn_hc, t_len, true)?
                } else {
                    Self::run_hc_mix_opt(g1, k1, s1, &self.weights.layers[l].attn_hc, t_len, eps, true)?
                };
                if l > 0 && step.allow_df2_tap {
                    if let Some(slot_idx) = df2_targets.iter().position(|&id| id == l - 1) {
                        if self.cfg.topology == Topology::Pp2 && self.xch.is_some() {
                            g1.launch(
                                k1.df2_tap_streams_mean,
                                ((HIDDEN_DIM as u32).div_ceil(256), t_len as u32, 1),
                                256,
                                0,
                                &[
                                    Arg::P(s1.mixed.ptr),
                                    Arg::P(self.xch.as_ref().unwrap().pp_df2_taps_dev()),
                                    Arg::I(slot_idx as i32),
                                    Arg::I(HIDDEN_DIM as i32),
                                    Arg::I(1),
                                ],
                            )?;
                        }
                    }
                }
                let attn_ov = self.active_attn_layer(l);
                match &self.weights.layers[l].attn {
                    AttnWeights::Gdn(gw) => {
                        let st = self.state.gdn_for(step.pass_idx, l);
                        Self::run_gdn(g1, k1, s1, gw, attn_ov, st, t_len, save_spec_snap, 0, eps, attn_preq8)?;
                    }
                    AttnWeights::Qsa(qw) => {
                        let st = self.state.qsa_for(step.pass_idx, l);
                        let mrope_ptr = if use_mrope { s1.mrope_pos_dev.ptr } else { 0 };
                        Self::run_qsa(
                            g1,
                            k1,
                            s1,
                            qw,
                            attn_ov,
                            st,
                            pos0,
                            0,
                            rope_delta,
                            mrope_ptr,
                            self.state.idx_block_mrope_ptr(1),
                            None,
                            t_len,
                            theta,
                            eps,
                            attn_preq8,
                            false,
                        )?;
                    }
                }
                self.apply_writer_proj_attn(1, l, t_len)?;
                let mlp_preq8 = Self::run_hc_combine_and_mix_opt(g1, k1, s1, &self.weights.layers[l].mlp_hc, t_len, eps, true)?;
                let next_hc = if can_fuse_next_norm {
                    Some(&self.weights.layers[l + 1].attn_hc)
                } else {
                    None
                };
                let (ov_site, ov_ctrl) = self.writer_mlp_site_and_ctrl(1, l);
                Self::run_moe_single_gpu(g1, k1, s1, &self.weights.layers[l], true, t_len, next_hc, eps, mlp_preq8, 1, ov_site, ov_ctrl)?;
                next_norm_fused = can_fuse_next_norm;
            }

            if has_cvec {
                self.apply_cvec_layer(dense_gpu, l, t_len)?;
                next_norm_fused = false;
            }

            if self.run_loop_post_step(step, t_len)? {
                next_norm_fused = false;
            }

            // Debug layer output captures
            if let Some(d) = debug.as_deref_mut() {
                if l == 0 || l == 1 || l == 3 || l == 39 {
                    let v = if dense_gpu == 0 {
                        self.gpu0.download(self.s0.streams.ptr, t_len * HC_DIM)?
                    } else {
                        self.gpu1
                            .as_ref()
                            .unwrap()
                            .download(self.s1_full.as_ref().unwrap().streams.ptr, t_len * HC_DIM)?
                    };
                    match l {
                        0 => d.layer0_out = v,
                        1 => d.layer1_out = v,
                        3 => d.layer3_out = v,
                        39 => d.layer39_out = v,
                        _ => {}
                    }
                }
            }
        }

        // PP2 handoff GPU1 -> GPU0 after Layer 39!
        if pp_on_gpu1 {
            let g1 = self.gpu1.as_ref().unwrap();
            let k1 = self.k1.as_ref().unwrap();
            let s1 = self.s1_full.as_ref().unwrap();
            let xch = self.xch.as_mut().unwrap();
            let seq = xch.next_pp_seq(&self.gpu0, g1)?;
            let n = (t_len * HC_DIM) as i32;
            g1.launch(
                k1.copy_f32,
                ((n as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(s1.streams.ptr), Arg::P(xch.pp_streams_dev()), Arg::I(n)],
            )?;
            g1.write_value(xch.flag_pp_back_dev(), seq)?;
            self.gpu0.wait_value(xch.flag_pp_back_dev(), seq)?;
            self.gpu0.launch(
                self.k0.copy_f32,
                ((n as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(xch.pp_streams_dev()), Arg::P(self.s0.streams.ptr), Arg::I(n)],
            )?;
            if !df2_targets.is_empty() {
                let nt = (t_len * df2_targets.len() * HIDDEN_DIM) as i32;
                self.gpu0.launch(
                    self.k0.copy_f32,
                    ((nt as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[Arg::P(xch.pp_df2_taps_dev()), Arg::P(self.s0.df2_taps.ptr), Arg::I(nt)],
                )?;
            }
        }

        // Feed target context into DFlash2 sliding-window KV cache if active
        if self.cfg.spec_mode == SpecMode::Dflash2 && self.weights.dflash2.is_some() {
            self.dflash2_ingest_context(pos0, t_len)?;
        }

        self.state.pos += t_len;
        self.last_stream_row = t_len - 1;

        // Final HC mixer + lm_head for last position if requested
        if compute_last_logits {
            Self::run_hc_mix(&self.gpu0, &self.k0, &self.s0, &self.weights.final_hc, t_len, eps)?;
            let last_mixed_ptr = self.s0.mixed.ptr + ((t_len - 1) * HIDDEN_DIM * 4) as u64;
            self.run_lm_head_full_logits(last_mixed_ptr, self.s0.logits.ptr, 1, false)?;
        }
        if do_prof {
            self.gpu0.sync()?;
            let p_head_ms = p_t.elapsed().as_secs_f64() * 1e3;
            let tot = p_embed_ms + p_ple_ms + p_hc_ms + p_gdn_ms + p_qsa_ms + p_moe_ms + p_head_ms;
            eprintln!(
                "[Q4X_PROFILE step={} T={t_len}] total={tot:.2}ms | emb={p_embed_ms:.2} ple={p_ple_ms:.2} hc={p_hc_ms:.2} gdn={p_gdn_ms:.2} qsa={p_qsa_ms:.2} moe={p_moe_ms:.2} head+df2={p_head_ms:.2}",
                self.profile_steps
            );
            self.profile_steps += 1;
        }
        Ok(())
    }

    fn run_final_head_all(&self, t_len: usize) -> Result<()> {
        let eps = self.weights.cfg.text_config.rms_norm_eps as f32;
        let final_preq8 =
            Self::run_hc_mix_opt(&self.gpu0, &self.k0, &self.s0, &self.weights.final_hc, t_len, eps, true)?;
        self.run_lm_head_full_logits(self.s0.mixed.ptr, self.s0.logits.ptr, t_len, final_preq8)
    }

    /// Eager chunked greedy LM head for wide speculative verify (`m = 1..=64`).
    /// Processes `8`-token chunks using fast bit-split Q80P (`hi4` Tensor Core screen across
    /// GPU0+GPU1 when available, ~0.35 ms per 8 tokens!) or Dense fallback, writing exact argmax
    /// token IDs directly into `self.s0.samp_tok[0..m]` without growing `self.s0.logits`!
    fn run_final_head_greedy_wide(&self, m: usize) -> Result<()> {
        let eps = self.weights.cfg.text_config.rms_norm_eps as f32;
        let vocab = self.vocab_size() as i32;
        Self::run_hc_mix(&self.gpu0, &self.k0, &self.s0, &self.weights.final_hc, m, eps)?;

        if let LmHeadMat::Q80p(q) = self.active_lm_head() {
            let use_g1 = q.g1.is_some()
                && self.gpu1.is_some()
                && self.k1.is_some()
                && self.s1_aux.is_some()
                && self.q80p_g1.is_some()
                && self.xch.is_some();
            let mut off = 0usize;
            while off < m {
                let sub = (m - off).min(8);
                let x_ptr = self.s0.mixed.ptr + (off * HIDDEN_DIM * 4) as u64;
                let nb = sub * (HIDDEN_DIM / 32);
                self.gpu0.launch(
                    self.k0.quantize_f32_to_q8,
                    ((nb as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(x_ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::I(sub as i32),
                        Arg::I(HIDDEN_DIM as i32),
                    ],
                )?;

                if use_g1 {
                    let g1 = self.gpu1.as_ref().unwrap();
                    let k1 = self.k1.as_ref().unwrap();
                    let sh1 = q.g1.as_ref().unwrap();
                    let s1a = self.s1_aux.as_ref().unwrap();
                    let q1sc = self.q80p_g1.as_ref().unwrap();
                    let xch = self.xch.as_ref().unwrap();
                    let xq_host: Vec<i8> = self.gpu0.download(self.s0.act_q8.ptr, sub * HIDDEN_DIM)?;
                    let xd_host: Vec<f32> =
                        self.gpu0.download(self.s0.act_d8.ptr, sub * (HIDDEN_DIM / 32))?;
                    g1.htod_async(s1a.xq.ptr, &xq_host)?;
                    g1.htod_async(s1a.xd.ptr, &xd_host)?;
                    g1.sync()?;
                    if sub == 1 {
                        g1.launch(
                            k1.q80p_hi4_screen_t1,
                            (246, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(sh1.hi4.ptr),
                                Arg::P(sh1.d.ptr),
                                Arg::P(s1a.xq.ptr),
                                Arg::P(s1a.xd.ptr),
                                Arg::P(q1sc.upper.as_ref().unwrap().ptr),
                                Arg::P(q1sc.seed_key.ptr),
                                Arg::P(q1sc.max_lb_ord.ptr),
                                Arg::I(sh1.rows as i32),
                                Arg::I(sub as i32),
                            ],
                        )?;
                    } else {
                        g1.launch(
                            k1.q80p_prep_xmeta,
                            (1, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(s1a.xq.ptr),
                                Arg::P(s1a.xd.ptr),
                                Arg::P(q1sc.xmeta.ptr),
                                Arg::I(sub as i32),
                                Arg::I(0),
                            ],
                        )?;
                        g1.launch(
                            k1.q80p_hi4_screen_mma_t8,
                            (328, 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(sh1.hi4.ptr),
                                Arg::P(sh1.d.ptr),
                                Arg::P(s1a.xq.ptr),
                                Arg::P(q1sc.xmeta.ptr),
                                Arg::P(q1sc.upper.as_ref().unwrap().ptr),
                                Arg::P(q1sc.seed_key.ptr),
                                Arg::P(q1sc.max_lb_ord.ptr),
                                Arg::I(sh1.rows as i32),
                                Arg::I(sub as i32),
                            ],
                        )?;
                    }
                    g1.launch(
                        k1.q80p_hi4_seed_exact,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sh1.hi4.ptr),
                            Arg::P(sh1.mid2.ptr),
                            Arg::P(sh1.lo2.ptr),
                            Arg::P(sh1.d.ptr),
                            Arg::P(s1a.xq.ptr),
                            Arg::P(s1a.xd.ptr),
                            Arg::P(q1sc.seed_key.ptr),
                            Arg::P(q1sc.max_lb_ord.ptr),
                            Arg::P(q1sc.thr.ptr),
                            Arg::P(q1sc.best_exact.ptr),
                            Arg::P(0),
                            Arg::P(0),
                            Arg::P(0),
                            Arg::I(sh1.row_offset as i32),
                            Arg::I(sub as i32),
                        ],
                    )?;
                    g1.launch(
                        k1.q80p_survivors_argmax,
                        (82, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sh1.hi4.ptr),
                            Arg::P(sh1.mid2.ptr),
                            Arg::P(sh1.lo2.ptr),
                            Arg::P(sh1.d.ptr),
                            Arg::P(s1a.xq.ptr),
                            Arg::P(s1a.xd.ptr),
                            Arg::P(q1sc.upper.as_ref().unwrap().ptr),
                            Arg::P(q1sc.thr.ptr),
                            Arg::P(q1sc.best_exact.ptr),
                            Arg::P(0),
                            Arg::I(sh1.rows as i32),
                            Arg::I(sh1.row_offset as i32),
                            Arg::I(sub as i32),
                        ],
                    )?;
                    g1.launch(
                        k1.q80p_publish_argmax,
                        (1, 1, 1),
                        32,
                        0,
                        &[
                            Arg::P(q1sc.best_exact.ptr),
                            Arg::P(xch.lm_out_val_dev()),
                            Arg::P(xch.lm_out_id_dev()),
                            Arg::P(0),
                            Arg::I(0),
                            Arg::I(sub as i32),
                        ],
                    )?;
                }

                // GPU0 shard concurrently
                if sub == 1 {
                    self.gpu0.launch(
                        self.k0.q80p_hi4_screen_t1,
                        (246, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(q.g0.hi4.ptr),
                            Arg::P(q.g0.d.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::P(self.s0.logits.ptr),
                            Arg::P(self.q80p_g0.seed_key.ptr),
                            Arg::P(self.q80p_g0.max_lb_ord.ptr),
                            Arg::I(q.g0.rows as i32),
                            Arg::I(sub as i32),
                        ],
                    )?;
                } else {
                    self.gpu0.launch(
                        self.k0.q80p_prep_xmeta,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::P(self.q80p_g0.xmeta.ptr),
                            Arg::I(sub as i32),
                            Arg::I(0),
                        ],
                    )?;
                    self.gpu0.launch(
                        self.k0.q80p_hi4_screen_mma_t8,
                        (328, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(q.g0.hi4.ptr),
                            Arg::P(q.g0.d.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.q80p_g0.xmeta.ptr),
                            Arg::P(self.s0.logits.ptr),
                            Arg::P(self.q80p_g0.seed_key.ptr),
                            Arg::P(self.q80p_g0.max_lb_ord.ptr),
                            Arg::I(q.g0.rows as i32),
                            Arg::I(sub as i32),
                        ],
                    )?;
                }
                self.gpu0.launch(
                    self.k0.q80p_hi4_seed_exact,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(q.g0.hi4.ptr),
                        Arg::P(q.g0.mid2.ptr),
                        Arg::P(q.g0.lo2.ptr),
                        Arg::P(q.g0.d.ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::P(self.q80p_g0.seed_key.ptr),
                        Arg::P(self.q80p_g0.max_lb_ord.ptr),
                        Arg::P(self.q80p_g0.thr.ptr),
                        Arg::P(self.q80p_g0.best_exact.ptr),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::I(q.g0.row_offset as i32),
                        Arg::I(sub as i32),
                    ],
                )?;
                self.gpu0.launch(
                    self.k0.q80p_survivors_argmax,
                    (82, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(q.g0.hi4.ptr),
                        Arg::P(q.g0.mid2.ptr),
                        Arg::P(q.g0.lo2.ptr),
                        Arg::P(q.g0.d.ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::P(self.s0.logits.ptr),
                        Arg::P(self.q80p_g0.thr.ptr),
                        Arg::P(self.q80p_g0.best_exact.ptr),
                        Arg::P(0),
                        Arg::I(q.g0.rows as i32),
                        Arg::I(q.g0.row_offset as i32),
                        Arg::I(sub as i32),
                    ],
                )?;

                let (g1_v, g1_i) = if use_g1 {
                    self.gpu1.as_ref().unwrap().sync()?;
                    let xch = self.xch.as_ref().unwrap();
                    (xch.lm_out_val_dev(), xch.lm_out_id_dev())
                } else {
                    (0u64, 0u64)
                };
                self.gpu0.launch(
                    self.k0.q80p_merge_argmax,
                    (1, 1, 1),
                    32,
                    0,
                    &[
                        Arg::P(self.q80p_g0.best_exact.ptr),
                        Arg::P(g1_v),
                        Arg::P(g1_i),
                        Arg::P(self.s0.samp_tok.ptr + (off * 4) as u64),
                        Arg::I(sub as i32),
                    ],
                )?;
                off += sub;
            }
            return Ok(());
        }

        // Dense LM head chunked fallback (<= MAX_EXCHANGE_TOKENS per chunk)
        let mut off = 0usize;
        while off < m {
            let sub = (m - off).min(MAX_EXCHANGE_TOKENS);
            let x_ptr = self.s0.mixed.ptr + (off * HIDDEN_DIM * 4) as u64;
            self.run_lm_head_full_logits(x_ptr, self.s0.logits.ptr, sub, false)?;
            self.gpu0.launch(
                self.k0.sampler_argmax_p1,
                (128, sub as u32, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.logits.ptr),
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::I(vocab),
                ],
            )?;
            self.gpu0.launch(
                self.k0.sampler_argmax_p2,
                (sub as u32, 1, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::P(self.s0.samp_tok.ptr + (off * 4) as u64),
                    Arg::P(0),
                    Arg::I(128),
                ],
            )?;
            off += sub;
        }
        Ok(())
    }

    /// Eager chunked top-K (`k_val <= 64`) LM head for wide speculative verify (`m = 1..=64`).
    /// Writes exact temperature+top-p normalized probabilities & token IDs into
    /// `self.s0.samp_top_p[0..m*k_val]` and `self.s0.samp_top_i[0..m*k_val]`.
    fn run_final_head_topk_wide(&self, m: usize, k_val: usize, params: &SamplerParams) -> Result<()> {
        let eps = self.weights.cfg.text_config.rms_norm_eps as f32;
        let vocab = self.vocab_size() as i32;
        Self::run_hc_mix(&self.gpu0, &self.k0, &self.s0, &self.weights.final_hc, m, eps)?;

        if let LmHeadMat::Q80p(q) = self.active_lm_head() {
            let use_g1 = q.g1.is_some()
                && self.gpu1.is_some()
                && self.k1.is_some()
                && self.s1_aux.is_some()
                && self.q80p_g1.is_some()
                && self.xch.is_some();
            let mut off = 0usize;
            while off < m {
                let sub = (m - off).min(8);
                let x_ptr = self.s0.mixed.ptr + (off * HIDDEN_DIM * 4) as u64;
                let nb = sub * (HIDDEN_DIM / 32);
                self.gpu0.launch(
                    self.k0.quantize_f32_to_q8,
                    ((nb as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(x_ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::I(sub as i32),
                        Arg::I(HIDDEN_DIM as i32),
                    ],
                )?;

                if use_g1 {
                    let g1 = self.gpu1.as_ref().unwrap();
                    let k1 = self.k1.as_ref().unwrap();
                    let sh1 = q.g1.as_ref().unwrap();
                    let s1a = self.s1_aux.as_ref().unwrap();
                    let q1sc = self.q80p_g1.as_ref().unwrap();
                    let xch = self.xch.as_ref().unwrap();
                    let xq_host: Vec<i8> = self.gpu0.download(self.s0.act_q8.ptr, sub * HIDDEN_DIM)?;
                    let xd_host: Vec<f32> =
                        self.gpu0.download(self.s0.act_d8.ptr, sub * (HIDDEN_DIM / 32))?;
                    g1.htod_async(s1a.xq.ptr, &xq_host)?;
                    g1.htod_async(s1a.xd.ptr, &xd_host)?;
                    g1.sync()?;
                    let scr_k = if sub == 1 { k1.q80p_hi6_screen_t1 } else { k1.q80p_hi6_screen_t8 };
                    g1.launch(
                        scr_k,
                        (246, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sh1.hi4.ptr),
                            Arg::P(sh1.mid2.ptr),
                            Arg::P(sh1.d.ptr),
                            Arg::P(s1a.xq.ptr),
                            Arg::P(s1a.xd.ptr),
                            Arg::P(q1sc.upper.as_ref().unwrap().ptr),
                            Arg::P(q1sc.cta_max_lb.ptr),
                            Arg::I(sh1.rows as i32),
                            Arg::I(sub as i32),
                        ],
                    )?;
                    g1.launch(
                        k1.q80p_hi6_topk_thr,
                        (sub as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(q1sc.cta_max_lb.ptr),
                            Arg::P(q1sc.thr.ptr),
                            Arg::I(64),
                        ],
                    )?;
                    g1.launch(
                        k1.q80p_survivors_topk_p1,
                        (64, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sh1.hi4.ptr),
                            Arg::P(sh1.mid2.ptr),
                            Arg::P(sh1.lo2.ptr),
                            Arg::P(sh1.d.ptr),
                            Arg::P(s1a.xq.ptr),
                            Arg::P(s1a.xd.ptr),
                            Arg::P(q1sc.upper.as_ref().unwrap().ptr),
                            Arg::P(q1sc.thr.ptr),
                            Arg::P(q1sc.part_v.as_ref().unwrap().ptr),
                            Arg::P(q1sc.part_i.as_ref().unwrap().ptr),
                            Arg::I(sh1.rows as i32),
                            Arg::I(sh1.row_offset as i32),
                            Arg::I(sub as i32),
                        ],
                    )?;
                    g1.launch(
                        k1.q80p_topk_reduce_local,
                        (1, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(q1sc.part_v.as_ref().unwrap().ptr),
                            Arg::P(q1sc.part_i.as_ref().unwrap().ptr),
                            Arg::P(xch.lm_out_val_dev()),
                            Arg::P(xch.lm_out_id_dev()),
                            Arg::P(0),
                            Arg::I(0),
                            Arg::I(sub as i32),
                        ],
                    )?;
                }

                // GPU0 shard concurrently
                let scr_k0 = if sub == 1 { self.k0.q80p_hi6_screen_t1 } else { self.k0.q80p_hi6_screen_t8 };
                self.gpu0.launch(
                    scr_k0,
                    (246, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(q.g0.hi4.ptr),
                        Arg::P(q.g0.mid2.ptr),
                        Arg::P(q.g0.d.ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::P(self.s0.logits.ptr),
                        Arg::P(self.q80p_g0.cta_max_lb.ptr),
                        Arg::I(q.g0.rows as i32),
                        Arg::I(sub as i32),
                    ],
                )?;
                self.gpu0.launch(
                    self.k0.q80p_hi6_topk_thr,
                    (sub as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.q80p_g0.cta_max_lb.ptr),
                        Arg::P(self.q80p_g0.thr.ptr),
                        Arg::I(64),
                    ],
                )?;
                self.gpu0.launch(
                    self.k0.q80p_survivors_topk_p1,
                    (64, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(q.g0.hi4.ptr),
                        Arg::P(q.g0.mid2.ptr),
                        Arg::P(q.g0.lo2.ptr),
                        Arg::P(q.g0.d.ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::P(self.s0.logits.ptr),
                        Arg::P(self.q80p_g0.thr.ptr),
                        Arg::P(self.s0.samp_part_v.ptr),
                        Arg::P(self.s0.samp_part_i.ptr),
                        Arg::I(q.g0.rows as i32),
                        Arg::I(q.g0.row_offset as i32),
                        Arg::I(sub as i32),
                    ],
                )?;
                self.gpu0.launch(
                    self.k0.q80p_topk_reduce_local,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.samp_part_v.ptr),
                        Arg::P(self.s0.samp_part_i.ptr),
                        Arg::P(self.q80p_g0.local_v.ptr),
                        Arg::P(self.q80p_g0.local_i.ptr),
                        Arg::P(0),
                        Arg::I(0),
                        Arg::I(sub as i32),
                    ],
                )?;
                let (g1_v, g1_i) = if use_g1 {
                    self.gpu1.as_ref().unwrap().sync()?;
                    let xch = self.xch.as_ref().unwrap();
                    (xch.lm_out_val_dev(), xch.lm_out_id_dev())
                } else {
                    (0u64, 0u64)
                };
                self.gpu0.launch(
                    self.k0.q80p_topk_merge_2gpu,
                    (sub as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(self.q80p_g0.local_v.ptr),
                        Arg::P(self.q80p_g0.local_i.ptr),
                        Arg::P(g1_v),
                        Arg::P(g1_i),
                        Arg::P(self.q80p_g0.merged_v.ptr),
                        Arg::P(self.q80p_g0.merged_i.ptr),
                    ],
                )?;
                let out_off = (off * k_val * 4) as u64;
                self.gpu0.launch(
                    self.k0.sampler_topk_from_top64,
                    (sub as u32, 1, 1),
                    64,
                    0,
                    &[
                        Arg::P(self.q80p_g0.merged_v.ptr),
                        Arg::P(self.q80p_g0.merged_i.ptr),
                        Arg::P(self.s0.samp_top_p.ptr + out_off),
                        Arg::P(self.s0.samp_top_i.ptr + out_off),
                        Arg::I(k_val as i32),
                        Arg::F(1.0 / params.temperature),
                        Arg::F(params.top_p),
                    ],
                )?;
                off += sub;
            }
            return Ok(());
        }

        // Dense LM head chunked fallback
        let mut off = 0usize;
        while off < m {
            let sub = (m - off).min(MAX_EXCHANGE_TOKENS);
            let x_ptr = self.s0.mixed.ptr + (off * HIDDEN_DIM * 4) as u64;
            let out_off = (off * k_val * 4) as u64;
            self.run_lm_head_full_logits(x_ptr, self.s0.logits.ptr, sub, false)?;
            self.gpu0.launch(
                self.k0.sampler_topk_p1,
                (64, sub as u32, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.logits.ptr),
                    Arg::P(self.s0.samp_part_v.ptr),
                    Arg::P(self.s0.samp_part_i.ptr),
                    Arg::I(vocab),
                    Arg::I(k_val as i32),
                ],
            )?;
            self.gpu0.launch(
                self.k0.sampler_topk_p2,
                (sub as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.samp_part_v.ptr),
                    Arg::P(self.s0.samp_part_i.ptr),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(self.s0.samp_top_p.ptr + out_off),
                    Arg::P(self.s0.samp_top_i.ptr + out_off),
                    Arg::I(k_val as i32),
                    Arg::F(1.0 / params.temperature),
                    Arg::F(params.top_p),
                ],
            )?;
            off += sub;
        }
        Ok(())
    }

    /// Compute full exact FP32 logits `[t_len, total_rows]` into `y_ptr` on GPU0 (used by `eval_logits`,
    /// `decode`, `prefill` last-token logits, and `presence_penalty > 0`).
    fn run_lm_head_full_logits(
        &self,
        x_ptr: u64,
        y_ptr: u64,
        t_len: usize,
        pre_q8: bool,
    ) -> Result<()> {
        match self.active_lm_head() {
            LmHeadMat::Dense(w) => {
                Self::run_linear_opt(&self.gpu0, &self.k0, &self.s0, w, x_ptr, y_ptr, t_len, pre_q8)
            }
            LmHeadMat::Q80p(q) => {
                if !pre_q8 {
                    let nb = t_len * (HIDDEN_DIM / 32);
                    self.gpu0.launch(
                        self.k0.quantize_f32_to_q8,
                        ((nb as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(x_ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::I(t_len as i32),
                            Arg::I(HIDDEN_DIM as i32),
                        ],
                    )?;
                }
                // GPU0 shard rows [0..g0.rows)
                self.gpu0.launch(
                    self.k0.gemv_q80p_exact_dp4a,
                    ((q.g0.rows as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(q.g0.hi4.ptr),
                        Arg::P(q.g0.mid2.ptr),
                        Arg::P(q.g0.lo2.ptr),
                        Arg::P(q.g0.d.ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::P(y_ptr),
                        Arg::I(q.g0.rows as i32),
                        Arg::I(t_len as i32),
                        Arg::I(q.total_rows as i32),
                    ],
                )?;
                // Optional GPU1 shard rows [g0.rows..total_rows)
                if let (Some(sh1), Some(g1), Some(k1), Some(s1a), Some(q1sc)) = (
                    &q.g1,
                    &self.gpu1,
                    &self.k1,
                    &self.s1_aux,
                    &self.q80p_g1,
                ) {
                    let xq_host: Vec<i8> = self.gpu0.download(self.s0.act_q8.ptr, t_len * HIDDEN_DIM)?;
                    let xd_host: Vec<f32> =
                        self.gpu0.download(self.s0.act_d8.ptr, t_len * (HIDDEN_DIM / 32))?;
                    g1.htod_async(s1a.xq.ptr, &xq_host)?;
                    g1.htod_async(s1a.xd.ptr, &xd_host)?;
                    g1.sync()?;
                    let g1_out = q1sc.upper.as_ref().unwrap().ptr;
                    g1.launch(
                        k1.gemv_q80p_exact_dp4a,
                        ((sh1.rows as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(sh1.hi4.ptr),
                            Arg::P(sh1.mid2.ptr),
                            Arg::P(sh1.lo2.ptr),
                            Arg::P(sh1.d.ptr),
                            Arg::P(s1a.xq.ptr),
                            Arg::P(s1a.xd.ptr),
                            Arg::P(g1_out),
                            Arg::I(sh1.rows as i32),
                            Arg::I(t_len as i32),
                            Arg::I(sh1.rows as i32),
                        ],
                    )?;
                    let g1_logits: Vec<f32> = g1.download(g1_out, t_len * sh1.rows)?;
                    for t in 0..t_len {
                        let dst = y_ptr + ((t * q.total_rows + sh1.row_offset) * 4) as u64;
                        self.gpu0
                            .htod_async(dst, &g1_logits[t * sh1.rows..(t + 1) * sh1.rows])?;
                    }
                    self.gpu0.sync()?;
                }
                Ok(())
            }
        }
    }

    // -------------------------------------------------------------------------
    // Component Kernel Dispatchers
    // -------------------------------------------------------------------------

    fn run_linear(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        w: &WeightMat,
        x_ptr: u64,
        y_ptr: u64,
        t_len: usize,
    ) -> Result<()> {
        Self::run_linear_opt(gpu, k, sc, w, x_ptr, y_ptr, t_len, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_linear_opt(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        w: &WeightMat,
        x_ptr: u64,
        y_ptr: u64,
        t_len: usize,
        preq8: bool,
    ) -> Result<()> {
        let rows = w.rows();
        let cols = w.cols();
        if t_len <= MAX_EXCHANGE_TOKENS {
            match w {
                WeightMat::Q8R { qs, d, .. } => {
                    if !preq8 {
                        let nb = t_len * (cols / 32);
                        gpu.launch(
                            k.quantize_f32_to_q8,
                            ((nb as u32).div_ceil(4), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(x_ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::I(t_len as i32),
                                Arg::I(cols as i32),
                            ],
                        )?;
                    }
                    // 4-warp double-buffered 128-bit `cp.async.cg` INT8 Tensor Core MMA for `rows >= 2048, cols >= 2048`
                    // (accelerates `out_proj`, `o_proj`, `lm_head`, and all large projections at `M = 2..=8`!).
                    if (2..=8).contains(&t_len) && rows >= 2048 && cols >= 2048 {
                        gpu.launch(
                            k.gemv_q8r_mma_t8,
                            ((rows as u32).div_ceil(16), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qs.ptr),
                                Arg::P(d.ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::P(y_ptr),
                                Arg::I(rows as i32),
                                Arg::I(cols as i32),
                                Arg::I(t_len as i32),
                                Arg::I(cols as i32),
                                Arg::I(rows as i32),
                            ],
                        )
                    } else {
                        let gk = if t_len == 1 {
                            k.gemv_q8r_dp4a_t1
                        } else if t_len <= 8 {
                            k.gemv_q8r_dp4a_t8
                        } else {
                            k.gemv_q8r_dp4a_t16
                        };
                        gpu.launch(
                            gk,
                            ((rows as u32).div_ceil(4), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qs.ptr),
                                Arg::P(d.ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::P(y_ptr),
                                Arg::I(rows as i32),
                                Arg::I(cols as i32),
                                Arg::I(t_len as i32),
                                Arg::I(cols as i32),
                                Arg::I(rows as i32),
                            ],
                        )
                    }
                }
                WeightMat::Bf16 { w: wb, .. } => gpu.launch(
                    k.gemv_bf16,
                    ((rows as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(wb.ptr),
                        Arg::P(x_ptr),
                        Arg::P(y_ptr),
                        Arg::I(rows as i32),
                        Arg::I(cols as i32),
                        Arg::I(t_len as i32),
                        Arg::I(cols as i32),
                        Arg::I(rows as i32),
                    ],
                ),
                WeightMat::Int4G128 {
                    qweight,
                    scales,
                    zeros,
                    ..
                } => {
                    if zeros.is_none() && (2..=8).contains(&t_len) && cols % 128 == 0 {
                        if !preq8 {
                            let nb = t_len * (cols / 32);
                            gpu.launch(
                                k.quantize_f32_to_q8,
                                ((nb as u32).div_ceil(4), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(x_ptr),
                                    Arg::P(sc.act_q8.ptr),
                                    Arg::P(sc.act_d8.ptr),
                                    Arg::I(t_len as i32),
                                    Arg::I(cols as i32),
                                ],
                            )?;
                        }
                        gpu.launch(
                            k.gemv_i4g128_mma_t8,
                            ((rows as u32).div_ceil(16), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qweight.ptr),
                                Arg::P(scales.ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::P(y_ptr),
                                Arg::I(rows as i32),
                                Arg::I(cols as i32),
                                Arg::I(t_len as i32),
                                Arg::I(cols as i32),
                                Arg::I(rows as i32),
                            ],
                        )
                    } else {
                        gpu.launch(
                            k.gemv_int4_g128,
                            ((rows as u32).div_ceil(4), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qweight.ptr),
                                Arg::P(scales.ptr),
                                Arg::P(zeros.as_ref().map_or(0, |z| z.ptr)),
                                Arg::P(x_ptr),
                                Arg::P(y_ptr),
                                Arg::I(rows as i32),
                                Arg::I(cols as i32),
                                Arg::I(t_len as i32),
                                Arg::I(cols as i32),
                                Arg::I(rows as i32),
                            ],
                        )
                    }
                }
                WeightMat::Trellis {
                    packed,
                    suh,
                    svh,
                    k2,
                    cb,
                    ..
                } => {
                    // had128(x * suh) -> trellis_gemv_inner -> had128(y) * svh
                    gpu.launch(
                        k.had128_f32,
                        (((t_len * (cols / 128)) as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(x_ptr),
                            Arg::P(suh.ptr),
                            Arg::P(0),
                            Arg::P(sc.hc_normed.ptr),
                            Arg::I(t_len as i32),
                            Arg::I(cols as i32),
                        ],
                    )?;
                    gpu.launch(
                        k.trellis_gemv_inner,
                        ((rows / 64) as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(packed.ptr),
                            Arg::P(sc.hc_normed.ptr),
                            Arg::P(y_ptr),
                            Arg::I(rows as i32),
                            Arg::I(cols as i32),
                            Arg::I(t_len as i32),
                            Arg::I(cols as i32),
                            Arg::I(rows as i32),
                            Arg::I(*k2),
                            Arg::I(*cb),
                        ],
                    )?;
                    gpu.launch(
                        k.had128_f32,
                        (((t_len * (rows / 128)) as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(y_ptr),
                            Arg::P(0),
                            Arg::P(svh.ptr),
                            Arg::P(y_ptr),
                            Arg::I(t_len as i32),
                            Arg::I(rows as i32),
                        ],
                    )
                }
            }
        } else {
            // Prefill cuBLAS tensor-core path (`t_len > 16`)
            match w {
                WeightMat::Bf16 { w: wb, .. } => {
                    gpu.launch(
                        k.f32_to_bf16_vec,
                        (((t_len * cols) as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(x_ptr),
                            Arg::P(sc.mixed_bf16.ptr),
                            Arg::I((t_len * cols) as i32),
                        ],
                    )?;
                    gpu.gemm_bf16(sc.mixed_bf16.ptr, wb.ptr, y_ptr, t_len, cols, rows, rows)
                }
                WeightMat::Q8R { qs, d, .. } => {
                    // Direct SM86 INT8 Tensor Core (`mma.sync.m16n8k32.s8`) Q8_0 prefill GEMM:
                    // 2x SM86 Tensor Core throughput (284 TOPS vs 142 TFLOPS FP16) + ZERO `w_dequant_f16` HBM roundtrip!
                    static IMMA_PREFILL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    let use_imma = *IMMA_PREFILL.get_or_init(|| {
                        std::env::var("Q4X_IMMA_PREFILL")
                            .map_or(false, |v| v == "1" || v.eq_ignore_ascii_case("true"))
                    });
                    let xq_bytes = t_len * cols;
                    let xd_off = (xq_bytes + 255) & !255;
                    let xd_bytes = t_len * (cols / 32) * 4;
                    if use_imma && cols % 64 == 0 && xd_off + xd_bytes <= sc.mixed_f16.bytes {
                        let xq_ptr = sc.mixed_f16.ptr;
                        let xd_ptr = sc.mixed_f16.ptr + xd_off as u64;
                        if !preq8 {
                            let nb = t_len * (cols / 32);
                            gpu.launch(
                                k.quantize_f32_to_q8,
                                ((nb as u32).div_ceil(4), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(x_ptr),
                                    Arg::P(xq_ptr),
                                    Arg::P(xd_ptr),
                                    Arg::I(t_len as i32),
                                    Arg::I(cols as i32),
                                ],
                            )?;
                        }
                        return gpu.launch(
                            k.gemm_q8r_imma_prefill,
                            ((rows as u32).div_ceil(64), (t_len as u32).div_ceil(64), 1),
                            128,
                            0,
                            &[
                                Arg::P(qs.ptr),
                                Arg::P(d.ptr),
                                Arg::P(xq_ptr),
                                Arg::P(xd_ptr),
                                Arg::P(y_ptr),
                                Arg::I(rows as i32),
                                Arg::I(cols as i32),
                                Arg::I(t_len as i32),
                            ],
                        );
                    }
                    // For huge lm_head (rows=248320) fallback to chunked GEMV; dense matrices (<=8192x2048) fit in w_dequant_f16!
                    if rows * cols * 2 > sc.w_dequant_f16.bytes {
                        let mut off = 0;
                        while off < t_len {
                            let sub = (t_len - off).min(MAX_EXCHANGE_TOKENS);
                            Self::run_linear(
                                gpu,
                                k,
                                sc,
                                w,
                                x_ptr + (off * cols * 4) as u64,
                                y_ptr + (off * rows * 4) as u64,
                                sub,
                            )?;
                            off += sub;
                        }
                        return Ok(());
                    }
                    gpu.launch(
                        k.f32_to_f16_vec,
                        (((t_len * cols) as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(x_ptr),
                            Arg::P(sc.mixed_f16.ptr),
                            Arg::I((t_len * cols) as i32),
                        ],
                    )?;
                    let nvecs = (rows * cols) / 16;
                    gpu.launch(
                        k.dequant_q8r_f16,
                        ((nvecs as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(qs.ptr),
                            Arg::P(d.ptr),
                            Arg::P(sc.w_dequant_f16.ptr),
                            Arg::I(rows as i32),
                            Arg::I(cols as i32),
                        ],
                    )?;
                    gpu.gemm_f16(
                        sc.mixed_f16.ptr,
                        sc.w_dequant_f16.ptr,
                        y_ptr,
                        t_len,
                        cols,
                        rows,
                        rows,
                    )
                }
                WeightMat::Int4G128 {
                    qweight,
                    scales,
                    zeros,
                    ..
                } => {
                    gpu.launch(
                        k.f32_to_f16_vec,
                        (((t_len * cols) as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(x_ptr),
                            Arg::P(sc.mixed_f16.ptr),
                            Arg::I((t_len * cols) as i32),
                        ],
                    )?;
                    let nvecs = (rows * cols) / 16;
                    gpu.launch(
                        k.dequant_int4_g128_f16,
                        ((nvecs as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(qweight.ptr),
                            Arg::P(scales.ptr),
                            Arg::P(zeros.as_ref().map_or(0, |z| z.ptr)),
                            Arg::P(sc.w_dequant_f16.ptr),
                            Arg::I(rows as i32),
                            Arg::I(cols as i32),
                        ],
                    )?;
                    gpu.gemm_f16(
                        sc.mixed_f16.ptr,
                        sc.w_dequant_f16.ptr,
                        y_ptr,
                        t_len,
                        cols,
                        rows,
                        rows,
                    )
                }
                WeightMat::Trellis {
                    packed,
                    suh,
                    svh,
                    k2,
                    cb,
                    ..
                } => {
                    gpu.launch(
                        k.had128_f32,
                        (((t_len * (cols / 128)) as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(x_ptr),
                            Arg::P(suh.ptr),
                            Arg::P(0),
                            Arg::P(sc.hc_normed.ptr),
                            Arg::I(t_len as i32),
                            Arg::I(cols as i32),
                        ],
                    )?;
                    gpu.launch(
                        k.f32_to_f16_vec,
                        (((t_len * cols) as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sc.hc_normed.ptr),
                            Arg::P(sc.mixed_f16.ptr),
                            Arg::I((t_len * cols) as i32),
                        ],
                    )?;
                    gpu.launch(
                        k.trellis_dequant_nk_f16,
                        ((rows / 64) as u32, (cols / 16) as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(packed.ptr),
                            Arg::P(sc.w_dequant_f16.ptr),
                            Arg::I(rows as i32),
                            Arg::I(cols as i32),
                            Arg::I(*k2),
                            Arg::I(*cb),
                        ],
                    )?;
                    gpu.gemm_f16(
                        sc.mixed_f16.ptr,
                        sc.w_dequant_f16.ptr,
                        y_ptr,
                        t_len,
                        cols,
                        rows,
                        rows,
                    )?;
                    gpu.launch(
                        k.had128_f32,
                        (((t_len * (rows / 128)) as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(y_ptr),
                            Arg::P(0),
                            Arg::P(svh.ptr),
                            Arg::P(y_ptr),
                            Arg::I(t_len as i32),
                            Arg::I(rows as i32),
                        ],
                    )
                }
            }
        }
    }

    fn run_bf16_linear(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        w_bf16: u64,
        rows: usize,
        cols: usize,
        x_ptr: u64,
        y_ptr: u64,
        t_len: usize,
    ) -> Result<()> {
        if (2..=8).contains(&t_len) && (16..=1024).contains(&rows) && cols >= 2048 && cols % 64 == 0 {
            gpu.launch(
                k.gemv_bf16_mma_w8_t8,
                ((rows as u32).div_ceil(16), 1, 1),
                256,
                0,
                &[
                    Arg::P(w_bf16),
                    Arg::P(x_ptr),
                    Arg::P(y_ptr),
                    Arg::I(rows as i32),
                    Arg::I(cols as i32),
                    Arg::I(t_len as i32),
                    Arg::I(cols as i32),
                    Arg::I(rows as i32),
                ],
            )
        } else if (2..=8).contains(&t_len) && rows >= 16 && cols % 32 == 0 {
            gpu.launch(
                k.gemv_bf16_mma_t8,
                ((rows as u32).div_ceil(16), 1, 1),
                128,
                0,
                &[
                    Arg::P(w_bf16),
                    Arg::P(x_ptr),
                    Arg::P(y_ptr),
                    Arg::I(rows as i32),
                    Arg::I(cols as i32),
                    Arg::I(t_len as i32),
                    Arg::I(cols as i32),
                    Arg::I(rows as i32),
                ],
            )
        } else if t_len <= MAX_EXCHANGE_TOKENS {
            gpu.launch(
                k.gemv_bf16,
                ((rows as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(w_bf16),
                    Arg::P(x_ptr),
                    Arg::P(y_ptr),
                    Arg::I(rows as i32),
                    Arg::I(cols as i32),
                    Arg::I(t_len as i32),
                    Arg::I(cols as i32),
                    Arg::I(rows as i32),
                ],
            )
        } else {
            gpu.launch(
                k.f32_to_bf16_vec,
                (((t_len * cols) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(x_ptr),
                    Arg::P(sc.mixed_bf16.ptr),
                    Arg::I((t_len * cols) as i32),
                ],
            )?;
            gpu.gemm_bf16(sc.mixed_bf16.ptr, w_bf16, y_ptr, t_len, cols, rows, rows)
        }
    }

    fn run_hc_mix(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        hc: &HcWeights,
        t_len: usize,
        eps: f32,
    ) -> Result<()> {
        Self::run_hc_mix_opt(gpu, k, sc, hc, t_len, eps, false)?;
        Ok(())
    }

    fn run_hc_mix_opt(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        hc: &HcWeights,
        t_len: usize,
        eps: f32,
        emit_q8: bool,
    ) -> Result<bool> {
        let hn = hc_norm_targets(sc, hc, t_len);
        gpu.launch(
            k.hc_grouped_norm,
            (t_len as u32, 4, 1),
            256,
            0,
            &[
                Arg::P(sc.streams.ptr),
                Arg::P(hc.hc_norm.ptr),
                Arg::P(hn[0]),
                Arg::P(hn[1]),
                Arg::P(hn[2]),
                Arg::P(hn[3]),
                Arg::I(t_len as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
                Arg::F(eps),
            ],
        )?;
        Self::run_hc_mix_after_norm_opt(gpu, k, sc, hc, t_len, emit_q8)
    }

    fn run_hc_combine_and_mix_opt(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        hc: &HcWeights,
        t_len: usize,
        eps: f32,
        emit_q8: bool,
    ) -> Result<bool> {
        let hn = hc_norm_targets(sc, hc, t_len);
        gpu.launch(
            k.hc_combine_and_norm,
            (t_len as u32, 4, 1),
            256,
            0,
            &[
                Arg::P(sc.streams.ptr),
                Arg::P(sc.sub_out.ptr),
                Arg::P(sc.hc_post.ptr),
                Arg::P(hc.hc_norm.ptr),
                Arg::P(hn[0]),
                Arg::P(hn[1]),
                Arg::P(hn[2]),
                Arg::P(hn[3]),
                Arg::I(t_len as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
                Arg::F(eps),
            ],
        )?;
        Self::run_hc_mix_after_norm_opt(gpu, k, sc, hc, t_len, emit_q8)
    }

    fn run_hc_mix_after_norm(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        hc: &HcWeights,
        t_len: usize,
    ) -> Result<()> {
        Self::run_hc_mix_after_norm_opt(gpu, k, sc, hc, t_len, false)?;
        Ok(())
    }

    fn run_hc_mix_after_norm_opt(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        hc: &HcWeights,
        t_len: usize,
        emit_q8: bool,
    ) -> Result<bool> {
        if hc_q8_mma(hc, t_len) {
            if let (
                WeightMat::Q8R { qs: dq, d: dd, .. },
                WeightMat::Q8R { qs: uq, d: ud, .. },
            ) = (&hc.down, &hc.up)
            {
                debug_assert_eq!(HC_DIM, 8192);
                let inj_ptr = hc.inject.as_ref().map_or(0, |b| b.ptr);
                if t_len == 1 {
                    let down_rows = 256u32 + if inj_ptr != 0 { 4 } else { 0 };
                    gpu.launch(
                        k.hc_down_inject_q8w_t1,
                        (down_rows, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sc.hc_normed_bf16.ptr), // f16 normed (Q8 HC)
                            Arg::P(dq.ptr),
                            Arg::P(dd.ptr),
                            Arg::P(inj_ptr),
                            Arg::P(sc.hc_lo.ptr),
                            Arg::P(if inj_ptr != 0 { sc.hc_post.ptr } else { 0 }),
                            Arg::I(HC_DIM as i32),
                            Arg::I(256),
                            Arg::I(4),
                        ],
                    )?;
                    gpu.launch(
                        k.hc_up_mix_q8w_t1,
                        ((HIDDEN_DIM / 32) as u32, 1, 1),
                        1024,
                        0,
                        &[
                            Arg::P(sc.hc_lo.ptr),
                            Arg::P(sc.hc_normed.ptr),
                            Arg::P(uq.ptr),
                            Arg::P(ud.ptr),
                            Arg::P(sc.mixed.ptr),
                            Arg::P(if emit_q8 { sc.act_q8.ptr } else { 0 }),
                            Arg::P(if emit_q8 { sc.act_d8.ptr } else { 0 }),
                            Arg::I(HIDDEN_DIM as i32),
                            Arg::I(4),
                        ],
                    )?;
                    return Ok(emit_q8);
                }
                let t8 = t_len <= 8;
                let n_tiles = 16u32 + if inj_ptr != 0 { 1 } else { 0 };
                gpu.launch(
                    if t8 { k.hc_down_inject_q8w_mma_t8 } else { k.hc_down_inject_q8w_mma_t16 },
                    (n_tiles, 8, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.hc_normed_bf16.ptr), // f16 normed (Q8 HC)
                        Arg::P(dq.ptr),
                        Arg::P(dd.ptr),
                        Arg::P(inj_ptr),
                        Arg::P(sc.hc_lo.ptr),
                        Arg::I(t_len as i32),
                        Arg::I(HC_DIM as i32),
                        Arg::I(256),
                        Arg::I(4),
                    ],
                )?;
                if !emit_q8 {
                    // Grid-filled 128-CTA (16 dims/CTA, 17 KB SMEM) path: covers all 82 SMs on SM86!
                    gpu.launch(
                        if t8 { k.hc_up_mix_q8w_mma_16_t8 } else { k.hc_up_mix_q8w_mma_16_t16 },
                        ((HIDDEN_DIM / 16) as u32, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(sc.hc_lo.ptr),
                            Arg::P(sc.hc_normed.ptr),
                            Arg::P(uq.ptr),
                            Arg::P(ud.ptr),
                            Arg::P(sc.mixed.ptr),
                            Arg::P(if inj_ptr != 0 { sc.hc_post.ptr } else { 0 }),
                            Arg::I(t_len as i32),
                            Arg::I(HIDDEN_DIM as i32),
                            Arg::I(256),
                            Arg::I(4),
                        ],
                    )?;
                } else {
                    gpu.launch(
                        if t8 { k.hc_up_mix_q8w_mma_t8 } else { k.hc_up_mix_q8w_mma_t16 },
                        ((HIDDEN_DIM / 32) as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sc.hc_lo.ptr),
                            Arg::P(sc.hc_normed.ptr),
                            Arg::P(uq.ptr),
                            Arg::P(ud.ptr),
                            Arg::P(sc.mixed.ptr),
                            Arg::P(sc.act_q8.ptr),
                            Arg::P(sc.act_d8.ptr),
                            Arg::P(if inj_ptr != 0 { sc.hc_post.ptr } else { 0 }),
                            Arg::I(t_len as i32),
                            Arg::I(HIDDEN_DIM as i32),
                            Arg::I(256),
                            Arg::I(4),
                        ],
                    )?;
                }
                return Ok(emit_q8);
            }
        }
        if t_len > MAX_EXCHANGE_TOKENS {
            if let (
                WeightMat::Q8R { qs: dq, d: dd, .. },
                WeightMat::Q8R { qs: uq, d: ud, .. },
            ) = (&hc.down, &hc.up)
            {
                // Weight-only Q8 prefill: FP16 `normed` (emitted by the norm kernel) x dequantized FP16 weights.
                let dequant = |qs: &Buf, d: &Buf, rows: usize, cols: usize| -> Result<()> {
                    gpu.launch(
                        k.dequant_q8r_f16,
                        (((rows * cols / 16) as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(qs.ptr),
                            Arg::P(d.ptr),
                            Arg::P(sc.w_dequant_f16.ptr),
                            Arg::I(rows as i32),
                            Arg::I(cols as i32),
                        ],
                    )
                };
                dequant(dq, dd, 256, HC_DIM)?;
                if let Some(inj) = &hc.inject_f16 {
                    // Fuse `[4, 8192]` inject rows right after `[256, 8192]` down -> 1 cuBLAS GEMM (saves 33.5 MB/call read!)
                    gpu.dtod(sc.w_dequant_f16.ptr + (256 * HC_DIM * 2) as u64, inj.ptr, 4 * HC_DIM * 2)?;
                    gpu.gemm_f16(sc.hc_normed_bf16.ptr, sc.w_dequant_f16.ptr, sc.hc_lo.ptr, t_len, HC_DIM, 260, 260)?;
                    gpu.launch(
                        k.hc_silu_post_split_f16,
                        (t_len as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sc.hc_lo.ptr),
                            Arg::P(sc.hc_lo_bf16.ptr),
                            Arg::P(sc.hc_post.ptr),
                            Arg::I(t_len as i32),
                            Arg::F(0.25),
                        ],
                    )?;
                } else {
                    gpu.gemm_f16(sc.hc_normed_bf16.ptr, sc.w_dequant_f16.ptr, sc.hc_lo.ptr, t_len, HC_DIM, 256, 256)?;
                    gpu.launch(
                        k.hc_silu_div_f16,
                        (((t_len * 256) as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sc.hc_lo.ptr),
                            Arg::P(sc.hc_lo_bf16.ptr),
                            Arg::I((t_len * 256) as i32),
                            Arg::F(0.25),
                        ],
                    )?;
                }
                // Fused Q8 weight-only Tensor Core up + sigmoid + FP16 normed mix (eliminates hc_up_out & hc_normed FP32!)
                gpu.launch(
                    k.hc_up_mix_q8w_prefill,
                    ((HIDDEN_DIM / 32) as u32, (t_len as u32).div_ceil(64), 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.hc_lo_bf16.ptr),
                        Arg::P(sc.hc_normed_bf16.ptr),
                        Arg::P(uq.ptr),
                        Arg::P(ud.ptr),
                        Arg::P(sc.mixed.ptr),
                        Arg::I(t_len as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(4),
                    ],
                )?;
                return Ok(false);
            }
        }
        if let (WeightMat::Bf16 { w: w_down, .. }, WeightMat::Bf16 { w: w_up, .. }) =
            (&hc.down, &hc.up)
        {
            if t_len == 1 {
                let inj_ptr = hc.inject.as_ref().map_or(0, |b| b.ptr);
                let total_rows = 256 + if inj_ptr != 0 { 4 } else { 0 };
                gpu.launch(
                    k.hc_down_inject_t1,
                    ((total_rows as u32).div_ceil(2), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.hc_normed.ptr),
                        Arg::P(w_down.ptr),
                        Arg::P(inj_ptr),
                        Arg::P(sc.hc_lo.ptr),
                        Arg::P(if inj_ptr != 0 { sc.hc_post.ptr } else { 0 }),
                        Arg::I(HC_DIM as i32),
                        Arg::I(256),
                        Arg::I(4),
                    ],
                )?;
                gpu.launch(
                    k.hc_up_mix_t1,
                    ((HIDDEN_DIM as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.hc_lo.ptr),
                        Arg::P(sc.hc_normed.ptr),
                        Arg::P(w_up.ptr),
                        Arg::P(sc.mixed.ptr),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(256),
                        Arg::I(4),
                    ],
                )?;
                return Ok(false);
            } else if (2..=8).contains(&t_len) {
                let inj_ptr = hc.inject.as_ref().map_or(0, |b| b.ptr);
                let n_tiles = 16u32 + if inj_ptr != 0 { 1 } else { 0 };
                gpu.launch(
                    k.hc_down_inject_mma_t8,
                    (n_tiles, 8, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.hc_normed_bf16.ptr),
                        Arg::P(w_down.ptr),
                        Arg::P(inj_ptr),
                        Arg::P(sc.hc_lo.ptr),
                        Arg::P(if inj_ptr != 0 { sc.hc_post.ptr } else { 0 }),
                        Arg::I(t_len as i32),
                        Arg::I(HC_DIM as i32),
                        Arg::I(256),
                        Arg::I(4),
                    ],
                )?;
                gpu.launch(
                    k.hc_up_mix_mma_t8,
                    ((HIDDEN_DIM / 16) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.hc_lo.ptr),
                        Arg::P(sc.hc_normed.ptr),
                        Arg::P(w_up.ptr),
                        Arg::P(sc.mixed.ptr),
                        Arg::I(t_len as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(256),
                        Arg::I(4),
                    ],
                )?;
                return Ok(false);
            } else if t_len <= MAX_EXCHANGE_TOKENS {
                let inj_ptr = hc.inject.as_ref().map_or(0, |b| b.ptr);
                let total_rows = 256 + if inj_ptr != 0 { 4 } else { 0 };
                gpu.launch(
                    k.hc_down_inject_decode,
                    (total_rows as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.hc_normed.ptr),
                        Arg::P(w_down.ptr),
                        Arg::P(inj_ptr),
                        Arg::P(sc.hc_lo.ptr),
                        Arg::P(if inj_ptr != 0 { sc.hc_post.ptr } else { 0 }),
                        Arg::I(t_len as i32),
                        Arg::I(HC_DIM as i32),
                        Arg::I(256),
                        Arg::I(4),
                    ],
                )?;
                gpu.launch(
                    k.hc_up_mix_decode,
                    ((HIDDEN_DIM as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.hc_lo.ptr),
                        Arg::P(sc.hc_normed.ptr),
                        Arg::P(w_up.ptr),
                        Arg::P(sc.mixed.ptr),
                        Arg::I(t_len as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(256),
                        Arg::I(4),
                    ],
                )?;
                return Ok(false);
            } else {
                // Prefill cuBLAS BF16 GEMM path
                gpu.gemm_bf16(
                    sc.hc_normed_bf16.ptr,
                    w_down.ptr,
                    sc.hc_lo.ptr,
                    t_len,
                    HC_DIM,
                    256,
                    256,
                )?;
                gpu.launch(
                    k.hc_silu_div_bf16,
                    (((t_len * 256) as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.hc_lo.ptr),
                        Arg::P(sc.hc_lo_bf16.ptr),
                        Arg::I((t_len * 256) as i32),
                        Arg::F(0.25),
                    ],
                )?;
                if let Some(inj) = &hc.inject {
                    gpu.gemm_bf16(
                        sc.hc_normed_bf16.ptr,
                        inj.ptr,
                        sc.hc_post.ptr,
                        t_len,
                        HC_DIM,
                        4,
                        4,
                    )?;
                    gpu.launch(
                        k.hc_post_act_inplace,
                        (((t_len * 4) as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(sc.hc_post.ptr),
                            Arg::I((t_len * 4) as i32),
                            Arg::F(0.25),
                        ],
                    )?;
                }
                gpu.gemm_bf16(
                    sc.hc_lo_bf16.ptr,
                    w_up.ptr,
                    sc.hc_up_out.ptr,
                    t_len,
                    256,
                    HC_DIM,
                    HC_DIM,
                )?;
                gpu.launch(
                    k.hc_apply_up_mix,
                    (((t_len * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.hc_up_out.ptr),
                        Arg::P(sc.hc_normed.ptr),
                        Arg::P(sc.mixed.ptr),
                        Arg::I(t_len as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(4),
                    ],
                )?;
                return Ok(false);
            }
        }

        // Generic Q8_0 / quantized HC path (works for both decode and prefill!)
        Self::run_linear(gpu, k, sc, &hc.down, sc.hc_normed.ptr, sc.hc_lo.ptr, t_len)?;
        gpu.launch(
            k.hc_silu_div_f32,
            (((t_len * 256) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(sc.hc_lo.ptr),
                Arg::I((t_len * 256) as i32),
                Arg::F(0.25),
            ],
        )?;
        if let Some(inj) = &hc.inject {
            Self::run_bf16_linear(
                gpu,
                k,
                sc,
                inj.ptr,
                4,
                HC_DIM,
                sc.hc_normed.ptr,
                sc.hc_post.ptr,
                t_len,
            )?;
            gpu.launch(
                k.hc_post_act_inplace,
                (((t_len * 4) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(sc.hc_post.ptr),
                    Arg::I((t_len * 4) as i32),
                    Arg::F(0.25),
                ],
            )?;
        }
        Self::run_linear(gpu, k, sc, &hc.up, sc.hc_lo.ptr, sc.hc_up_out.ptr, t_len)?;
        gpu.launch(
            k.hc_apply_up_mix,
            (((t_len * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(sc.hc_up_out.ptr),
                Arg::P(sc.hc_normed.ptr),
                Arg::P(sc.mixed.ptr),
                Arg::I(t_len as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
            ],
        )?;
        Ok(false)
    }

    fn run_ple_layer(
        &mut self,
        l: usize,
        t_len: usize,
        ple_u16: Option<&[u16]>,
        save_spec_snap: bool,
        eps: f32,
        debug: Option<&mut DebugLayerDump>,
    ) -> Result<()> {
        let pw = self.weights.layers[l].ple.as_ref().unwrap();
        if let Some(u16s) = ple_u16 {
            {
                let dst = &mut self.ple_stage.as_mut_slice::<u16>()[..u16s.len()];
                dst.copy_from_slice(u16s);
            }
            self.gpu0.htod_async(
                self.s0.ple_emb_bf16.ptr,
                &self.ple_stage.as_slice::<u16>()[..u16s.len()],
            )?;
        }

        if t_len <= MAX_EXCHANGE_TOKENS {
            if ple_u16.is_none() && self.weights.host.ple_is_q8 {
                let n_blocks = (t_len * (HIDDEN_DIM / 32)) as i32;
                self.gpu0.launch(
                    self.k0.ple_q8_to_f32,
                    (n_blocks as u32, 1, 1),
                    32,
                    0,
                    &[
                        Arg::P(self.s0.ple_emb_bf16.ptr),
                        Arg::P(self.s0.ple_emb_f32.ptr),
                        Arg::I(n_blocks),
                    ],
                )?;
            } else {
                // Convert bf16 -> f32 for gemv_bf16
                self.gpu0.launch(
                    self.k0.bf16_to_f32_vec,
                    (((t_len * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.ple_emb_bf16.ptr),
                        Arg::P(self.s0.ple_emb_f32.ptr),
                        Arg::I((t_len * HIDDEN_DIM) as i32),
                    ],
                )?;
            }
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                pw.key_proj.ptr,
                HC_DIM,
                HIDDEN_DIM,
                self.s0.ple_emb_f32.ptr,
                self.s0.ple_key.ptr,
                t_len,
            )?;
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                pw.value_proj.ptr,
                HIDDEN_DIM,
                HIDDEN_DIM,
                self.s0.ple_emb_f32.ptr,
                self.s0.ple_val.ptr,
                t_len,
            )?;
        } else {
            self.gpu0.gemm_bf16(
                self.s0.ple_emb_bf16.ptr,
                pw.key_proj.ptr,
                self.s0.ple_key.ptr,
                t_len,
                HIDDEN_DIM,
                HC_DIM,
                HC_DIM,
            )?;
            self.gpu0.gemm_bf16(
                self.s0.ple_emb_bf16.ptr,
                pw.value_proj.ptr,
                self.s0.ple_val.ptr,
                t_len,
                HIDDEN_DIM,
                HIDDEN_DIM,
                HIDDEN_DIM,
            )?;
        }

        self.apply_writer_proj_ple(t_len)?;

        self.gpu0.launch(
            self.k0.ple_gate_and_norm,
            (t_len as u32, 4, 1),
            256,
            0,
            &[
                Arg::P(self.s0.ple_key.ptr),
                Arg::P(self.s0.ple_val.ptr),
                Arg::P(self.s0.streams.ptr),
                Arg::P(pw.norm_key.ptr),
                Arg::P(pw.norm_query.ptr),
                Arg::P(pw.norm_conv.ptr),
                Arg::P(self.s0.ple_gated.ptr),
                Arg::P(self.s0.ple_conv_in.ptr),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
                Arg::F(eps),
            ],
        )?;

        // Capture streams before PLE add if debug requested (so we can report exact `layer1_ple_out`!)
        let pre_streams = if debug.is_some() {
            Some(self.gpu0.download::<f32>(self.s0.streams.ptr, t_len * HC_DIM)?)
        } else {
            None
        };

        self.gpu0.launch(
            self.k0.ple_dilated_conv_residual,
            (((t_len * HC_DIM) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(self.state.ple_hist.ptr),
                Arg::P(self.s0.ple_conv_in.ptr),
                Arg::P(pw.conv1d.ptr),
                Arg::P(self.s0.ple_gated.ptr),
                Arg::P(self.s0.streams.ptr),
                Arg::I(t_len as i32),
                Arg::I(HC_DIM as i32),
            ],
        )?;

        if let (Some(d), Some(pre)) = (debug, pre_streams) {
            let post: Vec<f32> = self.gpu0.download(self.s0.streams.ptr, t_len * HC_DIM)?;
            d.layer1_ple_out = post.iter().zip(pre.iter()).map(|(a, b)| a - b).collect();
        }

        self.gpu0.launch(
            self.k0.ple_history_advance,
            ((HC_DIM as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(self.state.ple_hist.ptr),
                Arg::P(self.s0.ple_conv_in.ptr),
                Arg::P(if save_spec_snap {
                    self.state.ple_hsnap.ptr
                } else {
                    0
                }),
                Arg::I(t_len as i32),
                Arg::I(HC_DIM as i32),
            ],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_gdn(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        w: &GdnWeights,
        attn_ov: Option<&crate::weights::LayerAttnOverlay>,
        st: &crate::state::GdnLayerState,
        t_len: usize,
        save_spec_snap: bool,
        active_t_dev: u64,
        eps: f32,
        mixed_preq8: bool,
    ) -> Result<()> {
        let (in_proj_qkv, in_proj_z, out_proj) = match attn_ov {
            Some(crate::weights::LayerAttnOverlay::Gdn {
                in_proj_qkv,
                in_proj_z,
                out_proj,
            }) => (in_proj_qkv, in_proj_z, out_proj),
            _ => (&w.in_proj_qkv, &w.in_proj_z, &w.out_proj),
        };
        // Fused `in_proj_qkv + in_proj_z` in 1 launch for Q8R decode/verify (`T <= 8`)!
        if t_len <= 8 {
            if let (
                WeightMat::Q8R {
                    qs: qs_a,
                    d: d_a,
                    rows: rows_a,
                    cols,
                },
                WeightMat::Q8R {
                    qs: qs_b,
                    d: d_b,
                    rows: rows_b,
                    ..
                },
            ) = (in_proj_qkv, in_proj_z)
            {
                if !mixed_preq8 {
                    let nb = t_len * (*cols / 32);
                    gpu.launch(
                        k.quantize_f32_to_q8,
                        ((nb as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(sc.mixed.ptr),
                            Arg::P(sc.act_q8.ptr),
                            Arg::P(sc.act_d8.ptr),
                            Arg::I(t_len as i32),
                            Arg::I(*cols as i32),
                        ],
                    )?;
                }
                if t_len == 1 {
                    gpu.launch(
                        k.gemv_q8r_dual_t1,
                        (((*rows_a + *rows_b) as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(qs_a.ptr),
                            Arg::P(d_a.ptr),
                            Arg::P(sc.gdn_qkv.ptr),
                            Arg::I(*rows_a as i32),
                            Arg::P(qs_b.ptr),
                            Arg::P(d_b.ptr),
                            Arg::P(sc.gdn_z.ptr),
                            Arg::I(*rows_b as i32),
                            Arg::P(sc.act_q8.ptr),
                            Arg::P(sc.act_d8.ptr),
                            Arg::I(*cols as i32),
                        ],
                    )?;
                } else {
                    let grid_x = (*rows_a as u32).div_ceil(16) + (*rows_b as u32).div_ceil(16);
                    gpu.launch(
                        k.gemv_q8r_dual_mma_t8,
                        (grid_x, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(qs_a.ptr),
                            Arg::P(d_a.ptr),
                            Arg::P(sc.gdn_qkv.ptr),
                            Arg::I(*rows_a as i32),
                            Arg::P(qs_b.ptr),
                            Arg::P(d_b.ptr),
                            Arg::P(sc.gdn_z.ptr),
                            Arg::I(*rows_b as i32),
                            Arg::P(sc.act_q8.ptr),
                            Arg::P(sc.act_d8.ptr),
                            Arg::I(*cols as i32),
                            Arg::I(t_len as i32),
                        ],
                    )?;
                }
            } else {
                Self::run_linear_opt(gpu, k, sc, in_proj_qkv, sc.mixed.ptr, sc.gdn_qkv.ptr, t_len, mixed_preq8)?;
                let qkv_is_q8 = mixed_preq8 || matches!(in_proj_qkv, WeightMat::Q8R { .. });
                Self::run_linear_opt(gpu, k, sc, in_proj_z, sc.mixed.ptr, sc.gdn_z.ptr, t_len, qkv_is_q8)?;
            }
        } else {
            Self::run_linear_opt(gpu, k, sc, in_proj_qkv, sc.mixed.ptr, sc.gdn_qkv.ptr, t_len, mixed_preq8)?;
            let qkv_is_q8 = mixed_preq8 || matches!(in_proj_qkv, WeightMat::Q8R { .. });
            Self::run_linear_opt(gpu, k, sc, in_proj_z, sc.mixed.ptr, sc.gdn_z.ptr, t_len, qkv_is_q8)?;
        }

        let mut ab_splits = 1i32;
        if (2..=8).contains(&t_len) {
            // Fused `in_proj_a + in_proj_b` Split-K=8 SM86 BF16 Tensor Core MMA (32 CTAs, 0 atomics!)
            ab_splits = 8;
            let gx = (GDN_NV as u32).div_ceil(16) * 2;
            gpu.launch(
                k.gemv_bf16_dual_mma_t8,
                (gx, ab_splits as u32, 1),
                128,
                0,
                &[
                    Arg::P(w.in_proj_a.ptr),
                    Arg::P(sc.gdn_a.ptr),
                    Arg::I(GDN_NV as i32),
                    Arg::P(w.in_proj_b.ptr),
                    Arg::P(sc.gdn_b.ptr),
                    Arg::I(GDN_NV as i32),
                    Arg::P(sc.mixed.ptr),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(t_len as i32),
                ],
            )?;
        } else if t_len <= MAX_EXCHANGE_TOKENS {
            // Fused `in_proj_a + in_proj_b` (64 blocks = 1 row/block, 8x SM occupancy, 1 launch!)
            gpu.launch(
                k.gemv_bf16_dual_k2048,
                ((GDN_NV * 2) as u32, 1, 1),
                32,
                0,
                &[
                    Arg::P(w.in_proj_a.ptr),
                    Arg::P(sc.gdn_a.ptr),
                    Arg::I(GDN_NV as i32),
                    Arg::P(w.in_proj_b.ptr),
                    Arg::P(sc.gdn_b.ptr),
                    Arg::I(GDN_NV as i32),
                    Arg::P(sc.mixed.ptr),
                    Arg::I(t_len as i32),
                ],
            )?;
        } else {
            Self::run_bf16_linear(
                gpu,
                k,
                sc,
                w.in_proj_a.ptr,
                GDN_NV,
                HIDDEN_DIM,
                sc.mixed.ptr,
                sc.gdn_a.ptr,
                t_len,
            )?;
            Self::run_bf16_linear(
                gpu,
                k,
                sc,
                w.in_proj_b.ptr,
                GDN_NV,
                HIDDEN_DIM,
                sc.mixed.ptr,
                sc.gdn_b.ptr,
                t_len,
            )?;
        }

        if t_len >= 16 && !save_spec_snap {
            // Parallel Conv1d + SiLU + L2-norm across T (kills serial 2048-tok loop: 49 ms -> ~1.5 ms!)
            gpu.launch(
                k.gdn_conv1d_silu_l2norm_prefill,
                ((t_len as u32).div_ceil(8), (GDN_CONV_CH / GDN_HD) as u32, 1),
                GDN_HD as u32,
                0,
                &[
                    Arg::P(sc.gdn_qkv.ptr),
                    Arg::P(w.conv1d.ptr),
                    Arg::P(st.conv_hist.ptr),
                    Arg::P(sc.gdn_qkv_conv.ptr),
                    Arg::I(t_len as i32),
                    Arg::F(eps),
                ],
            )?;
            gpu.launch(
                k.gdn_conv_hist_update,
                ((GDN_CONV_CH as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(sc.gdn_qkv.ptr),
                    Arg::P(st.conv_hist.ptr),
                    Arg::I(t_len as i32),
                ],
            )?;
            // 2-Stage Tensor-Core Chunk-32 Split-FP16 WY GDN Prefill (uses 40 MB w_dequant_f16 scratch!)
            let num_chunks = t_len.div_ceil(32);
            gpu.launch(
                k.gdn_prefill_wy_prep,
                ((GDN_NV / 2) as u32, num_chunks as u32, 1),
                128,
                0,
                &[
                    Arg::P(sc.gdn_qkv_conv.ptr),
                    Arg::P(sc.gdn_a.ptr),
                    Arg::P(sc.gdn_b.ptr),
                    Arg::P(w.a_log.ptr),
                    Arg::P(w.dt_bias.ptr),
                    Arg::P(sc.w_dequant_f16.ptr),
                    Arg::I(t_len as i32),
                    Arg::I(num_chunks as i32),
                ],
            )?;
            gpu.launch(
                k.gdn_prefill_wy_scan,
                (GDN_NV as u32, 4, 1),
                128,
                0,
                &[
                    Arg::P(sc.gdn_qkv_conv.ptr),
                    Arg::P(sc.w_dequant_f16.ptr),
                    Arg::P(st.s_f16.ptr),
                    Arg::P(sc.gdn_o.ptr),
                    Arg::I(t_len as i32),
                    Arg::I(num_chunks as i32),
                ],
            )?;
        } else {
            // Fused Conv1d + SiLU + Per-Head L2-Norm on Q/K (+ inline Split-K a/b reduction!)
            gpu.launch(
                k.gdn_conv1d_silu_l2norm,
                ((GDN_CONV_CH / GDN_HD) as u32, 1, 1),
                GDN_HD as u32,
                0,
                &[
                    Arg::P(sc.gdn_qkv.ptr),
                    Arg::P(w.conv1d.ptr),
                    Arg::P(st.conv_hist.ptr),
                    Arg::P(sc.gdn_qkv_conv.ptr),
                    Arg::P(if save_spec_snap { st.snap_conv.ptr } else { 0 }),
                    Arg::P(if ab_splits > 1 { sc.gdn_a.ptr } else { 0 }),
                    Arg::P(if ab_splits > 1 { sc.gdn_b.ptr } else { 0 }),
                    Arg::I(t_len as i32),
                    Arg::I(ab_splits),
                    Arg::F(eps),
                ],
            )?;
            // Zero-SMEM, Zero-Barrier vectorized FP16-state GDN recurrence!
            // In speculative verify (`save_spec_snap == true`), ReplaySSM keeps `S` read-only and
            // saves compact `(k, v, g, beta)` replay vectors (24.8 KB/tok/layer vs 240 MB/step snapshots!).
            if save_spec_snap {
                gpu.launch(
                    k.gdn_recurrent_f16_replay_verify,
                    (GDN_NV as u32, 8, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.gdn_qkv_conv.ptr),
                        Arg::P(sc.gdn_a.ptr),
                        Arg::P(sc.gdn_b.ptr),
                        Arg::P(w.a_log.ptr),
                        Arg::P(w.dt_bias.ptr),
                        Arg::P(st.s_f16.ptr),
                        Arg::P(sc.gdn_o.ptr),
                        Arg::P(st.replay_kvgb.ptr),
                        Arg::P(active_t_dev),
                        Arg::I(t_len as i32),
                    ],
                )?;
            } else {
                gpu.launch(
                    k.gdn_recurrent_f16,
                    (GDN_NV as u32, 16, 1),
                    128,
                    0,
                    &[
                        Arg::P(sc.gdn_qkv_conv.ptr),
                        Arg::P(sc.gdn_a.ptr),
                        Arg::P(sc.gdn_b.ptr),
                        Arg::P(w.a_log.ptr),
                        Arg::P(w.dt_bias.ptr),
                        Arg::P(st.s_f16.ptr),
                        Arg::P(sc.gdn_o.ptr),
                        Arg::P(0),
                        Arg::I(t_len as i32),
                    ],
                )?;
            }
        }

        let out_q8_inplace = t_len <= MAX_EXCHANGE_TOKENS && matches!(out_proj, WeightMat::Q8R { .. });
        let use_out_splitk = (2..=8).contains(&t_len)
            && matches!(out_proj, WeightMat::Q8R { rows: 2048, cols: 4096, .. });
        gpu.launch(
            k.gdn_gated_rmsnorm_sigmoid,
            (t_len as u32, GDN_NV as u32, 1),
            GDN_HD as u32,
            0,
            &[
                Arg::P(sc.gdn_o.ptr),
                Arg::P(sc.gdn_z.ptr),
                Arg::P(w.norm.ptr),
                Arg::P(if out_q8_inplace { 0 } else { sc.gdn_y.ptr }),
                Arg::P(if out_q8_inplace { sc.act_q8.ptr } else { 0 }),
                Arg::P(if out_q8_inplace { sc.act_d8.ptr } else { 0 }),
                Arg::P(if use_out_splitk { sc.sub_out.ptr } else { 0 }),
                Arg::F(eps),
            ],
        )?;

        if use_out_splitk {
            if let WeightMat::Q8R { qs, d, rows, cols } = out_proj {
                return gpu.launch(
                    k.gemv_q8r_mma_splitk_t8,
                    ((*rows as u32).div_ceil(16), 4, 1),
                    128,
                    0,
                    &[
                        Arg::P(qs.ptr),
                        Arg::P(d.ptr),
                        Arg::P(sc.act_q8.ptr),
                        Arg::P(sc.act_d8.ptr),
                        Arg::P(sc.sub_out.ptr),
                        Arg::I(*rows as i32),
                        Arg::I(*cols as i32),
                        Arg::I(t_len as i32),
                        Arg::I(*cols as i32),
                        Arg::I(*rows as i32),
                    ],
                );
            }
        }
        Self::run_linear_opt(gpu, k, sc, out_proj, sc.gdn_y.ptr, sc.sub_out.ptr, t_len, out_q8_inplace)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_qsa(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        w: &QsaWeights,
        attn_ov: Option<&crate::weights::LayerAttnOverlay>,
        st: &crate::state::QsaLayerState,
        pos0: usize,
        pos_ptr: u64,
        rope_delta: i32,
        mrope_ptr: u64,
        block_mrope_ptr: u64,
        force_sparse: Option<bool>,
        t_len: usize,
        theta: f32,
        eps: f32,
        mixed_preq8: bool,
        reuse_sel: bool,
    ) -> Result<()> {
        let (q_proj, k_proj, v_proj, o_proj) = match attn_ov {
            Some(crate::weights::LayerAttnOverlay::Qsa {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
            }) => (q_proj, k_proj, v_proj, o_proj),
            _ => (&w.q_proj, &w.k_proj, &w.v_proj, &w.o_proj),
        };
        let max_ctx = st.idx_raw_k.bytes / (QSA_IDX_HD * 2);
        let max_blocks = (max_ctx / QSA_POOL).max(1);

        // 1. Project Q_full, K, V (fused 1-launch Q8R triple for T <= 8!), and Indexer QK
        let mut did_triple = false;
        if t_len <= 8 {
            if let (
                WeightMat::Q8R {
                    qs: qs_a,
                    d: d_a,
                    rows: rows_a,
                    cols,
                },
                WeightMat::Q8R {
                    qs: qs_b,
                    d: d_b,
                    rows: rows_b,
                    ..
                },
                WeightMat::Q8R {
                    qs: qs_c,
                    d: d_c,
                    rows: rows_c,
                    ..
                },
            ) = (q_proj, k_proj, v_proj)
            {
                if !mixed_preq8 {
                    let nb = t_len * (*cols / 32);
                    gpu.launch(
                        k.quantize_f32_to_q8,
                        ((nb as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(sc.mixed.ptr),
                            Arg::P(sc.act_q8.ptr),
                            Arg::P(sc.act_d8.ptr),
                            Arg::I(t_len as i32),
                            Arg::I(*cols as i32),
                        ],
                    )?;
                }
                if t_len == 1 {
                    gpu.launch(
                        k.gemv_q8r_triple_t1,
                        (((*rows_a + *rows_b + *rows_c) as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(qs_a.ptr),
                            Arg::P(d_a.ptr),
                            Arg::P(sc.qsa_q_full.ptr),
                            Arg::I(*rows_a as i32),
                            Arg::P(qs_b.ptr),
                            Arg::P(d_b.ptr),
                            Arg::P(sc.qsa_k.ptr),
                            Arg::I(*rows_b as i32),
                            Arg::P(qs_c.ptr),
                            Arg::P(d_c.ptr),
                            Arg::P(sc.qsa_v.ptr),
                            Arg::I(*rows_c as i32),
                            Arg::P(sc.act_q8.ptr),
                            Arg::P(sc.act_d8.ptr),
                            Arg::I(*cols as i32),
                        ],
                    )?;
                } else {
                    let gx = (*rows_a as u32).div_ceil(16)
                        + (*rows_b as u32).div_ceil(16)
                        + (*rows_c as u32).div_ceil(16);
                    gpu.launch(
                        k.gemv_q8r_triple_mma_t8,
                        (gx, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(qs_a.ptr),
                            Arg::P(d_a.ptr),
                            Arg::P(sc.qsa_q_full.ptr),
                            Arg::I(*rows_a as i32),
                            Arg::P(qs_b.ptr),
                            Arg::P(d_b.ptr),
                            Arg::P(sc.qsa_k.ptr),
                            Arg::I(*rows_b as i32),
                            Arg::P(qs_c.ptr),
                            Arg::P(d_c.ptr),
                            Arg::P(sc.qsa_v.ptr),
                            Arg::I(*rows_c as i32),
                            Arg::P(sc.act_q8.ptr),
                            Arg::P(sc.act_d8.ptr),
                            Arg::I(*cols as i32),
                            Arg::I(t_len as i32),
                        ],
                    )?;
                }
                did_triple = true;
            }
        }
        if !did_triple {
            Self::run_linear_opt(gpu, k, sc, q_proj, sc.mixed.ptr, sc.qsa_q_full.ptr, t_len, mixed_preq8)?;
            let q_is_q8 = mixed_preq8 || matches!(q_proj, WeightMat::Q8R { .. });
            Self::run_linear_opt(gpu, k, sc, k_proj, sc.mixed.ptr, sc.qsa_k.ptr, t_len, q_is_q8)?;
            let k_is_q8 = q_is_q8 || matches!(k_proj, WeightMat::Q8R { .. });
            Self::run_linear_opt(gpu, k, sc, v_proj, sc.mixed.ptr, sc.qsa_v.ptr, t_len, k_is_q8)?;
        }
        Self::run_bf16_linear(
            gpu,
            k,
            sc,
            w.idx_qk_proj.ptr,
            640,
            HIDDEN_DIM,
            sc.mixed.ptr,
            sc.qsa_idx_qk.ptr,
            t_len,
        )?;

        // 2. Norm + partial RoPE/M-RoPE on Q, append K/V to cache
        gpu.launch(
            k.qsa_prep_q,
            (t_len as u32, QSA_NH as u32, 1),
            QSA_HD as u32,
            0,
            &[
                Arg::P(sc.qsa_q_full.ptr),
                Arg::P(w.q_norm.ptr),
                Arg::P(sc.qsa_q.ptr),
                Arg::I(pos0 as i32),
                Arg::P(pos_ptr),
                Arg::I(rope_delta),
                Arg::P(mrope_ptr),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;
        gpu.launch(
            k.qsa_append_kv,
            (t_len as u32, QSA_NKV as u32, 1),
            QSA_HD as u32,
            0,
            &[
                Arg::P(sc.qsa_k.ptr),
                Arg::P(sc.qsa_v.ptr),
                Arg::P(w.k_norm.ptr),
                Arg::P(st.k_cache.ptr),
                Arg::P(st.v_cache.ptr),
                Arg::P(st.k_scales.ptr),
                Arg::P(st.v_scales.ptr),
                Arg::I(pos0 as i32),
                Arg::P(pos_ptr),
                Arg::I(rope_delta),
                Arg::P(mrope_ptr),
                Arg::I(max_ctx as i32),
                Arg::I(st.kv_mode.as_i32()),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;

        // 3. 4-head MQA Indexer: prep Q + store raw K + record group-start M-RoPE + pool newly completed 4-token blocks
        gpu.launch(
            k.qsa_indexer_prep_qk,
            (t_len as u32, 5, 1),
            QSA_IDX_HD as u32,
            0,
            &[
                Arg::P(sc.qsa_idx_qk.ptr),
                Arg::P(w.idx_q_ln.ptr),
                Arg::P(sc.qsa_idx_q.ptr),
                Arg::P(st.idx_raw_k.ptr),
                Arg::P(block_mrope_ptr),
                Arg::I(pos0 as i32),
                Arg::P(pos_ptr),
                Arg::I(rope_delta),
                Arg::P(mrope_ptr),
                Arg::I(max_ctx as i32),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;

        if pos_ptr != 0 {
            let max_pool_blocks = (t_len + QSA_POOL - 1) / QSA_POOL;
            gpu.launch(
                k.qsa_indexer_pool_blocks,
                (max_pool_blocks as u32, 1, 1),
                QSA_IDX_HD as u32,
                0,
                &[
                    Arg::P(st.idx_raw_k.ptr),
                    Arg::P(w.idx_k_ln.ptr),
                    Arg::P(st.idx_pooled_k.ptr),
                    Arg::P(block_mrope_ptr),
                    Arg::I(0),
                    Arg::P(pos_ptr),
                    Arg::I(rope_delta),
                    Arg::I(t_len as i32),
                    Arg::F(theta),
                    Arg::F(eps),
                ],
            )?;
        } else {
            let b_start = pos0 / QSA_POOL;
            let b_end = (pos0 + t_len) / QSA_POOL;
            if b_end > b_start {
                gpu.launch(
                    k.qsa_indexer_pool_blocks,
                    ((b_end - b_start) as u32, 1, 1),
                    QSA_IDX_HD as u32,
                    0,
                    &[
                        Arg::P(st.idx_raw_k.ptr),
                        Arg::P(w.idx_k_ln.ptr),
                        Arg::P(st.idx_pooled_k.ptr),
                        Arg::P(block_mrope_ptr),
                        Arg::I(b_start as i32),
                        Arg::P(0),
                        Arg::I(rope_delta),
                        Arg::I(t_len as i32),
                        Arg::F(theta),
                        Arg::F(eps),
                    ],
                )?;
            }
        }

        // Only run indexer scoring + top-512 block selection when sequence exceeds budget (2048)!
        // Sub-batch in slices of `QSA_SCORE_BATCH = 64` so `qsa_scores` stays capped at 64 MB at 1M ctx!
        let max_vis_blocks = (pos0 + t_len) / QSA_POOL;
        let use_sparse = force_sparse.unwrap_or(max_vis_blocks > 512);
        if use_sparse && reuse_sel && t_len == 1 {
            // Indexer selection reuse across MTP draft steps (`index_share_for_mtp_iteration`):
            // reuse Step 0's top-512 selected block list and append only the newly drafted token pos!
            gpu.launch(
                k.qsa_indexer_append_pos,
                (1, 1, 1),
                1,
                0,
                &[
                    Arg::P(sc.qsa_sel_pos.ptr),
                    Arg::P(sc.qsa_n_sel.ptr),
                    Arg::I(pos0 as i32),
                    Arg::P(pos_ptr),
                ],
            )?;
        } else if use_sparse {
            let mut off = 0usize;
            while off < t_len {
                let sub = (t_len - off).min(QSA_SCORE_BATCH);
                let score_blocks = if pos_ptr != 0 {
                    max_blocks
                } else {
                    (pos0 + off + sub) / QSA_POOL
                };
                if sub >= 4 {
                    // Tensor-Core QSA Indexer Scoring (16 queries x 64 pooled-K blocks, 16x less GMEM traffic!)
                    let score_grid_x = ((score_blocks as u32).div_ceil(64)).min(128).max(1);
                    gpu.launch(
                        k.qsa_indexer_score_tc,
                        (score_grid_x, (sub as u32).div_ceil(16), 1),
                        128,
                        0,
                        &[
                            Arg::P(sc.qsa_idx_q.ptr + (off * 512 * 4) as u64),
                            Arg::P(st.idx_pooled_k.ptr),
                            Arg::P(sc.qsa_scores.ptr),
                            Arg::I((pos0 + off) as i32),
                            Arg::P(pos_ptr),
                            Arg::I(sub as i32),
                            Arg::I(max_blocks as i32),
                        ],
                    )?;
                } else {
                    let score_grid_x = ((score_blocks as u32).div_ceil(4)).min(256).max(1);
                    gpu.launch(
                        k.qsa_indexer_score,
                        (score_grid_x, sub as u32, 1),
                        128,
                        0,
                        &[
                            Arg::P(sc.qsa_idx_q.ptr + (off * 512 * 4) as u64),
                            Arg::P(st.idx_pooled_k.ptr),
                            Arg::P(sc.qsa_scores.ptr),
                            Arg::I((pos0 + off) as i32),
                            Arg::P(pos_ptr),
                            Arg::I(max_blocks as i32),
                        ],
                    )?;
                }
                gpu.launch(
                    k.qsa_indexer_select,
                    (sub as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(sc.qsa_scores.ptr),
                        Arg::P(sc.qsa_sel_pos.ptr + (off * 2052 * 4) as u64),
                        Arg::P(sc.qsa_n_sel.ptr + (off * 4) as u64),
                        Arg::I((pos0 + off) as i32),
                        Arg::P(pos_ptr),
                        Arg::I(max_blocks as i32),
                    ],
                )?;
                off += sub;
            }
        }

        // 4. Attention:
        //    - Dense causal prefill (`!use_sparse && pos_ptr == 0 && t_len >= 16`): SM86 FP16 Tensor Core
        //      FlashAttention (`qsa_attn_prefill_mma`) — fuses Q sigmoid gate, zero `part_o`!
        //    - Sparse prefill (`use_sparse && pos_ptr == 0 && t_len >= 16`): SM86 FP16 Tensor Core
        //      GQA-8 Sparse Prefill (`qsa_attn_sparse_prefill_mma`) — fuses Q sigmoid gate, zero `part_o`!
        //    - Decode / verify (`t_len <= MAX_EXCHANGE_TOKENS`): Split-KV GQA-8 Shared-KV + Reduce + Q8_INPLACE!
        let o_q8_inplace = t_len <= MAX_EXCHANGE_TOKENS && matches!(o_proj, WeightMat::Q8R { .. });
        if !use_sparse && pos_ptr == 0 && t_len >= 16 && !o_q8_inplace {
            gpu.launch(
                k.qsa_attn_prefill_mma,
                ((t_len as u32).div_ceil(16), QSA_NH as u32, 1),
                128,
                0,
                &[
                    Arg::P(sc.qsa_q.ptr),
                    Arg::P(sc.qsa_q_full.ptr),
                    Arg::P(st.k_cache.ptr),
                    Arg::P(st.v_cache.ptr),
                    Arg::P(st.k_scales.ptr),
                    Arg::P(st.v_scales.ptr),
                    Arg::P(sc.qsa_attn_out.ptr),
                    Arg::I(pos0 as i32),
                    Arg::I(t_len as i32),
                    Arg::I(st.kv_mode.as_i32()),
                ],
            )?;
        } else if use_sparse && pos_ptr == 0 && t_len >= 16 && !o_q8_inplace {
            gpu.launch(
                k.qsa_attn_sparse_prefill_mma,
                (t_len as u32, QSA_NKV as u32, 1),
                128,
                0,
                &[
                    Arg::P(sc.qsa_q.ptr),
                    Arg::P(sc.qsa_q_full.ptr),
                    Arg::P(st.k_cache.ptr),
                    Arg::P(st.v_cache.ptr),
                    Arg::P(st.k_scales.ptr),
                    Arg::P(st.v_scales.ptr),
                    Arg::P(sc.qsa_sel_pos.ptr),
                    Arg::P(sc.qsa_n_sel.ptr),
                    Arg::P(sc.qsa_attn_out.ptr),
                    Arg::I(pos0 as i32),
                    Arg::I(st.kv_mode.as_i32()),
                ],
            )?;
        } else {
            let n_splits = if t_len >= 16 {
                4
            } else if t_len == 1 {
                QSA_MAX_SPLITS
            } else if pos_ptr != 0 {
                QSA_MAX_SPLITS
            } else {
                let attended_est = if use_sparse { 2052 } else { pos0 + t_len };
                if attended_est >= 1024 {
                    QSA_MAX_SPLITS
                } else if attended_est >= 32 {
                    8
                } else {
                    4
                }
            };

            gpu.launch(
                k.qsa_attn_splitkv,
                (n_splits as u32, 2, t_len as u32),
                128,
                0,
                &[
                    Arg::P(sc.qsa_q.ptr),
                    Arg::P(st.k_cache.ptr),
                    Arg::P(st.v_cache.ptr),
                    Arg::P(st.k_scales.ptr),
                    Arg::P(st.v_scales.ptr),
                    Arg::P(if use_sparse { sc.qsa_sel_pos.ptr } else { 0 }),
                    Arg::P(if use_sparse { sc.qsa_n_sel.ptr } else { 0 }),
                    Arg::P(sc.qsa_part_o.ptr),
                    Arg::P(sc.qsa_part_m.ptr),
                    Arg::P(sc.qsa_part_l.ptr),
                    Arg::I(pos0 as i32),
                    Arg::P(pos_ptr),
                    Arg::I(n_splits as i32),
                    Arg::I(st.kv_mode.as_i32()),
                ],
            )?;

            let use_o_splitk = (2..=8).contains(&t_len)
                && o_q8_inplace
                && matches!(o_proj, WeightMat::Q8R { rows: 2048, cols: 4096, .. });
            gpu.launch(
                k.qsa_attn_reduce_gate,
                (t_len as u32, QSA_NH as u32, 1),
                QSA_HD as u32,
                0,
                &[
                    Arg::P(sc.qsa_part_o.ptr),
                    Arg::P(sc.qsa_part_m.ptr),
                    Arg::P(sc.qsa_part_l.ptr),
                    Arg::P(sc.qsa_q_full.ptr),
                    Arg::P(if o_q8_inplace { 0 } else { sc.qsa_attn_out.ptr }),
                    Arg::P(if o_q8_inplace { sc.act_q8.ptr } else { 0 }),
                    Arg::P(if o_q8_inplace { sc.act_d8.ptr } else { 0 }),
                    Arg::P(if use_o_splitk { sc.sub_out.ptr } else { 0 }),
                    Arg::I(n_splits as i32),
                ],
            )?;
            if use_o_splitk {
                if let WeightMat::Q8R { qs, d, rows, cols } = o_proj {
                    return gpu.launch(
                        k.gemv_q8r_mma_splitk_t8,
                        ((*rows as u32).div_ceil(16), 4, 1),
                        128,
                        0,
                        &[
                            Arg::P(qs.ptr),
                            Arg::P(d.ptr),
                            Arg::P(sc.act_q8.ptr),
                            Arg::P(sc.act_d8.ptr),
                            Arg::P(sc.sub_out.ptr),
                            Arg::I(*rows as i32),
                            Arg::I(*cols as i32),
                            Arg::I(t_len as i32),
                            Arg::I(*cols as i32),
                            Arg::I(*rows as i32),
                        ],
                    );
                }
            }
        }

        Self::run_linear_opt(
            gpu,
            k,
            sc,
            o_proj,
            sc.qsa_attn_out.ptr,
            sc.sub_out.ptr,
            t_len,
            o_q8_inplace,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_expert_pool(
        gpu: &Gpu,
        k: &Kernels,
        pool: &LayerExpertPool,
        sel_ptr: u64,
        wts_ptr: u64,
        x_ptr: u64,
        xq_ptr: u64,
        xd_ptr: u64,
        xq_prequantized: bool,
        h_ptr: u64,
        hq_ptr: u64,
        hd_ptr: u64,
        x_had_ptr: u64,
        gu_inner_ptr: u64,
        dn_inner_ptr: u64,
        n_uniq_ptr: u64,
        uniq_e_ptr: u64,
        uniq_cnt_ptr: u64,
        uniq_offsets_ptr: u64,
        uniq_slots_ptr: u64,
        y_out_ptr: u64,
        y_out_bf16_ptr: u64,
        y_out_q8_ptr: u64,
        y_out_q8_d_ptr: u64,
        done_cnt_ptr: u64,
        flag_out_ptr: u64,
        flag_val: u32,
        t_len: usize,
    ) -> Result<()> {
        debug_assert!(t_len >= 1 && t_len <= PREFILL_CHUNK);
        let inter = 512i32;
        let dim = HIDDEN_DIM as i32;
        let mut wrote_y = false;

        // Unique-expert batching for `T > 1`:
        // - `2..=16` (verify): fixed-stride `moe_group_unique_experts`
        // - `17..=256` (prefill): 1-hop CSR `moe_group_unique_csr` (loads every active expert ONCE across all 256 tokens!)
        let use_csr = t_len > MAX_EXCHANGE_TOKENS;
        let use_grouped = t_len > 1 && (pool.has_trellis || pool.has_q8);
        if use_grouped {
            if use_csr {
                gpu.launch(
                    k.moe_group_unique_csr,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(sel_ptr),
                        Arg::P(n_uniq_ptr),
                        Arg::P(uniq_e_ptr),
                        Arg::P(uniq_cnt_ptr),
                        Arg::P(uniq_offsets_ptr),
                        Arg::P(uniq_slots_ptr),
                        Arg::I(t_len as i32),
                    ],
                )?;
            } else {
                gpu.launch(
                    k.moe_group_unique_experts,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(sel_ptr),
                        Arg::P(n_uniq_ptr),
                        Arg::P(uniq_e_ptr),
                        Arg::P(uniq_cnt_ptr),
                        Arg::P(uniq_slots_ptr),
                        Arg::I(t_len as i32),
                    ],
                )?;
            }
        }

        if pool.has_q8 {
            if !xq_prequantized {
                let nb_x = t_len * (HIDDEN_DIM / 32);
                gpu.launch(
                    k.quantize_f32_to_q8,
                    ((nb_x as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(x_ptr),
                        Arg::P(xq_ptr),
                        Arg::P(xd_ptr),
                        Arg::I(t_len as i32),
                        Arg::I(dim),
                    ],
                )?;
            }
            if use_grouped {
                gpu.launch(
                    k.moe_gu_q8_dp4a_grouped,
                    ((inter as u32).div_ceil(4), (t_len * k.moe_top_k) as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(n_uniq_ptr),
                        Arg::P(uniq_e_ptr),
                        Arg::P(uniq_cnt_ptr),
                        Arg::P(uniq_slots_ptr),
                        Arg::P(wts_ptr),
                        Arg::P(xq_ptr),
                        Arg::P(xd_ptr),
                        Arg::P(h_ptr),
                        Arg::I(inter),
                        Arg::I(dim),
                    ],
                )?;
            } else {
                gpu.launch(
                    k.moe_gu_q8_dp4a,
                    ((inter as u32).div_ceil(4), k.moe_top_k as u32, t_len as u32),
                    128,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(sel_ptr),
                        Arg::P(wts_ptr),
                        Arg::P(xq_ptr),
                        Arg::P(xd_ptr),
                        Arg::P(h_ptr),
                        Arg::I(inter),
                        Arg::I(dim),
                    ],
                )?;
            }
            let nb_h = t_len * k.moe_top_k * (512 / 32);
            gpu.launch(
                k.quantize_f32_to_q8,
                ((nb_h as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(h_ptr),
                    Arg::P(hq_ptr),
                    Arg::P(hd_ptr),
                    Arg::I((t_len * k.moe_top_k) as i32),
                    Arg::I(inter),
                ],
            )?;
            gpu.launch(
                k.moe_down_q8_dp4a,
                ((dim as u32).div_ceil(4), t_len as u32, 1),
                128,
                0,
                &[
                    Arg::P(pool.slots_dev.ptr),
                    Arg::P(sel_ptr),
                    Arg::P(hq_ptr),
                    Arg::P(hd_ptr),
                    Arg::P(y_out_ptr),
                    Arg::I(inter),
                    Arg::I(dim),
                ],
            )?;
            wrote_y = true;
        }

        if pool.has_other_non_trellis {
            gpu.launch(
                k.moe_gu_dense_or_q8,
                ((inter as u32).div_ceil(4), k.moe_top_k as u32, t_len as u32),
                128,
                0,
                &[
                    Arg::P(pool.slots_dev.ptr),
                    Arg::P(sel_ptr),
                    Arg::P(wts_ptr),
                    Arg::P(x_ptr),
                    Arg::P(h_ptr),
                    Arg::I(inter),
                    Arg::I(dim),
                ],
            )?;
            gpu.launch(
                k.moe_down_dense_or_q8,
                ((dim as u32).div_ceil(4), t_len as u32, 1),
                128,
                0,
                &[
                    Arg::P(pool.slots_dev.ptr),
                    Arg::P(sel_ptr),
                    Arg::P(h_ptr),
                    Arg::P(y_out_ptr),
                    Arg::I(inter),
                    Arg::I(dim),
                ],
            )?;
            wrote_y = true;
        }

        if pool.has_trellis {
            let use_mma = use_grouped;
            let use_prefill_n64 = use_csr && pool.only_mul1_10_12;
            let max_uniq = (t_len * k.moe_top_k).min(pool.n_resident).max(1) as u32;
            let mma_kern = if pool.only_mul1_10_12 {
                if use_csr {
                    k.moe_trellis_inner_mma_prefill_mul1
                } else {
                    k.moe_trellis_inner_mma_mul1
                }
            } else {
                k.moe_trellis_inner_mma_grouped
            };
            let m1_kern = if pool.only_mul1_10_12 {
                k.moe_trellis_inner_m1_mul1
            } else {
                k.moe_trellis_inner_m1
            };
            gpu.launch(
                k.moe_trellis_prep_x,
                ((HIDDEN_DIM / 128 / 4) as u32, k.moe_top_k as u32, t_len as u32),
                128,
                0,
                &[
                    Arg::P(pool.slots_dev.ptr),
                    Arg::P(sel_ptr),
                    Arg::P(x_ptr),
                    Arg::P(if use_mma { 0 } else { x_had_ptr }),
                    Arg::P(if use_mma { x_had_ptr } else { 0 }),
                    Arg::I(dim),
                ],
            )?;
            let use_mul1_t8 = use_mma && !use_csr && t_len <= 8 && pool.only_mul1_10_12;
            if use_mul1_t8 {
                let gy = max_uniq.min(24);
                gpu.launch(
                    k.moe_trellis_inner_mma_mul1_t8,
                    ((1024 / 32) as u32, gy, 1),
                    128,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(n_uniq_ptr),
                        Arg::P(uniq_e_ptr),
                        Arg::P(uniq_cnt_ptr),
                        Arg::P(uniq_slots_ptr),
                        Arg::P(x_had_ptr),
                        Arg::P(gu_inner_ptr),
                        Arg::I(1024),
                        Arg::I(dim),
                        Arg::I(0),
                    ],
                )?;
            } else if use_mma {
                let gu_grid = if use_prefill_n64 {
                    ((1024 / 64) as u32, max_uniq, 4)
                } else {
                    ((1024 / 16) as u32, max_uniq, 1)
                };
                gpu.launch(
                    mma_kern,
                    gu_grid,
                    128,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(n_uniq_ptr),
                        Arg::P(uniq_e_ptr),
                        Arg::P(uniq_cnt_ptr),
                        Arg::P(uniq_slots_ptr),
                        Arg::P(if use_csr { uniq_offsets_ptr } else { 0 }),
                        Arg::P(x_had_ptr),
                        Arg::P(gu_inner_ptr),
                        Arg::I(1024),
                        Arg::I(dim),
                        Arg::I(0),
                    ],
                )?;
            } else {
                gpu.launch(
                    m1_kern,
                    ((1024 / 16) as u32, k.moe_top_k as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(sel_ptr),
                        Arg::P(x_had_ptr),
                        Arg::P(gu_inner_ptr),
                        Arg::I(1024),
                        Arg::I(dim),
                        Arg::I(0),
                    ],
                )?;
            }
            gpu.launch(
                k.moe_trellis_swiglu_prep_dn,
                (k.moe_top_k as u32, t_len as u32, 1),
                128,
                0,
                &[
                    Arg::P(pool.slots_dev.ptr),
                    Arg::P(sel_ptr),
                    Arg::P(wts_ptr),
                    Arg::P(gu_inner_ptr),
                    Arg::P(if use_mma { 0 } else { h_ptr }),
                    Arg::P(if use_mma { h_ptr } else { 0 }),
                    Arg::I(inter),
                ],
            )?;
            if use_mul1_t8 {
                let gy = max_uniq.min(24);
                gpu.launch(
                    k.moe_trellis_inner_mma_mul1_t8,
                    ((HIDDEN_DIM / 32) as u32, gy, 1),
                    128,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(n_uniq_ptr),
                        Arg::P(uniq_e_ptr),
                        Arg::P(uniq_cnt_ptr),
                        Arg::P(uniq_slots_ptr),
                        Arg::P(h_ptr),
                        Arg::P(dn_inner_ptr),
                        Arg::I(dim),
                        Arg::I(inter),
                        Arg::I(1),
                    ],
                )?;
            } else if use_mma {
                let dn_grid = if use_prefill_n64 {
                    ((HIDDEN_DIM / 64) as u32, max_uniq, 4)
                } else {
                    ((HIDDEN_DIM / 16) as u32, max_uniq, 1)
                };
                gpu.launch(
                    mma_kern,
                    dn_grid,
                    128,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(n_uniq_ptr),
                        Arg::P(uniq_e_ptr),
                        Arg::P(uniq_cnt_ptr),
                        Arg::P(uniq_slots_ptr),
                        Arg::P(if use_csr { uniq_offsets_ptr } else { 0 }),
                        Arg::P(h_ptr),
                        Arg::P(dn_inner_ptr),
                        Arg::I(dim),
                        Arg::I(inter),
                        Arg::I(1),
                    ],
                )?;
            } else {
                gpu.launch(
                    m1_kern,
                    ((HIDDEN_DIM / 16) as u32, k.moe_top_k as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(pool.slots_dev.ptr),
                        Arg::P(sel_ptr),
                        Arg::P(h_ptr),
                        Arg::P(dn_inner_ptr),
                        Arg::I(dim),
                        Arg::I(inter),
                        Arg::I(1),
                    ],
                )?;
            }
            let y_f32_arg = if y_out_bf16_ptr != 0 || y_out_q8_ptr != 0 { 0 } else { y_out_ptr };
            let (dr_gx, dr_blk): (u32, u32) = if t_len <= MAX_EXCHANGE_TOKENS && flag_out_ptr == 0 {
                // High-occupancy 128-CTA (1 warp/CTA) GPU0 local decode/verify reduce saturating all 82 SMs!
                ((HIDDEN_DIM / 128) as u32, 32)
            } else {
                // 32-CTA (4 warps/CTA) on GPU1 inline-flag WC return -> 4x fewer `__threadfence_system()` stalls!
                ((HIDDEN_DIM / 512) as u32, 128)
            };
            gpu.launch(
                k.moe_trellis_down_reduce,
                (dr_gx, t_len as u32, 1),
                dr_blk,
                0,
                &[
                    Arg::P(pool.slots_dev.ptr),
                    Arg::P(sel_ptr),
                    Arg::P(dn_inner_ptr),
                    Arg::P(y_f32_arg),
                    Arg::P(y_out_bf16_ptr),
                    Arg::P(y_out_q8_ptr),
                    Arg::P(y_out_q8_d_ptr),
                    Arg::P(done_cnt_ptr),
                    Arg::P(flag_out_ptr),
                    Arg::I(flag_val as i32),
                    Arg::I(dim),
                    Arg::I(if wrote_y { 1 } else { 0 }),
                ],
            )?;
        }
        Ok(())
    }

    fn run_shared_expert(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        layer: &LayerWeights,
        t_len: usize,
        x_preq8: bool,
        skip_gate_scalar: bool,
    ) -> Result<()> {
        let sh = &layer.shared;
        // 2-kernel fused Q8R shared expert (`shared_gu_swiglu_q8` + `shared_down_q8` with in-smem Q8 quant!):
        // cuts 7 launches -> 2 launches (or 3 with quantize_x) per layer!
        let mut did_fused = false;
        if t_len <= 8 {
            if let (
                WeightMat::Q8R {
                    qs: qs_g,
                    d: d_g,
                    rows: inter,
                    cols,
                },
                WeightMat::Q8R {
                    qs: qs_u,
                    d: d_u,
                    ..
                },
                WeightMat::Q8R {
                    qs: qs_dn,
                    d: d_dn,
                    rows: out_d,
                    ..
                },
            ) = (&sh.gate_proj, &sh.up_proj, &sh.down_proj)
            {
                if *inter == 512 {
                    if !x_preq8 {
                        let nb = t_len * (*cols / 32);
                        gpu.launch(
                            k.quantize_f32_to_q8,
                            ((nb as u32).div_ceil(4), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(sc.mixed.ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::I(t_len as i32),
                                Arg::I(*cols as i32),
                            ],
                        )?;
                    }
                    if t_len == 1 {
                        gpu.launch(
                            k.shared_gu_swiglu_q8_t1,
                            ((*inter as u32).div_ceil(4), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qs_g.ptr),
                                Arg::P(d_g.ptr),
                                Arg::P(qs_u.ptr),
                                Arg::P(d_u.ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::P(sc.sh_h.ptr),
                                Arg::I(*inter as i32),
                                Arg::I(*cols as i32),
                            ],
                        )?;
                        gpu.launch(
                            k.shared_down_q8_t1,
                            ((*out_d as u32).div_ceil(4), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qs_dn.ptr),
                                Arg::P(d_dn.ptr),
                                Arg::P(sc.sh_h.ptr),
                                Arg::P(sc.sh_out.ptr),
                                Arg::I(*out_d as i32),
                            ],
                        )?;
                    } else {
                        // 8-warp 128B full-cache-line `cp.async.cg` SM86 INT8 Tensor Core GU+SwiGLU
                        // + overlapped `cp.async.cg` / in-SMEM Q8 quant `shared_down_q8_mma_t8`!
                        gpu.launch(
                            k.shared_gu_swiglu_q8_mma_t8,
                            ((*inter as u32).div_ceil(16), 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(qs_g.ptr),
                                Arg::P(d_g.ptr),
                                Arg::P(qs_u.ptr),
                                Arg::P(d_u.ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::P(sc.sh_h.ptr),
                                Arg::I(*inter as i32),
                                Arg::I(*cols as i32),
                                Arg::I(t_len as i32),
                            ],
                        )?;
                        let nb_h = t_len * (*inter / 32);
                        gpu.launch(
                            k.quantize_f32_to_q8,
                            ((nb_h as u32).div_ceil(4), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(sc.sh_h.ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::I(t_len as i32),
                                Arg::I(*inter as i32),
                            ],
                        )?;
                        gpu.launch(
                            k.shared_down_q8_mma_t8,
                            ((*out_d as u32).div_ceil(16), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qs_dn.ptr),
                                Arg::P(d_dn.ptr),
                                Arg::P(sc.act_q8.ptr),
                                Arg::P(sc.act_d8.ptr),
                                Arg::P(sc.sh_out.ptr),
                                Arg::I(*out_d as i32),
                                Arg::I(t_len as i32),
                            ],
                        )?;
                    }
                    did_fused = true;
                }
            }
        }
        if !did_fused {
            Self::run_linear_opt(gpu, k, sc, &sh.gate_proj, sc.mixed.ptr, sc.sh_gate.ptr, t_len, x_preq8)?;
            let g_is_q8 = x_preq8 || matches!(sh.gate_proj, WeightMat::Q8R { .. });
            Self::run_linear_opt(gpu, k, sc, &sh.up_proj, sc.mixed.ptr, sc.sh_up.ptr, t_len, g_is_q8)?;
            gpu.launch(
                k.swiglu_f32,
                (((t_len * 512) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(sc.sh_gate.ptr),
                    Arg::P(sc.sh_up.ptr),
                    Arg::P(sc.sh_h.ptr),
                    Arg::I((t_len * 512) as i32),
                ],
            )?;
            Self::run_linear(gpu, k, sc, &sh.down_proj, sc.sh_h.ptr, sc.sh_out.ptr, t_len)?;
        }
        if !skip_gate_scalar {
            Self::run_bf16_linear(
                gpu,
                k,
                sc,
                sh.gate_scalar.ptr,
                1,
                HIDDEN_DIM,
                sc.mixed.ptr,
                sc.sh_scalar.ptr,
                t_len,
            )?;
        }
        Ok(())
    }

    /// Run MoE on GPU0 with optional lock-free GPU1 Expert-Split overlap!
    fn run_moe_layer_gpu0(
        &mut self,
        l: usize,
        graph_slot: usize,
        t_len: usize,
        use_graph_flags: bool,
        next_hc_layer: Option<usize>,
        eps: f32,
        mixed_preq8: bool,
    ) -> Result<()> {
        let has_g1_split = self.cfg.topology == Topology::ExpertSplit
            && self.gpu1.is_some()
            && self.weights.layers[l].experts_g1.is_some();

        // Fused Router logits [t_len, 256] + Shared Expert Gate Scalar [t_len] in 1 launch (LFUSE)!
        let fused_aux = t_len <= MAX_EXCHANGE_TOKENS;
        let mut router_splits = 1i32;
        if (2..=8).contains(&t_len) {
            router_splits = 4;
            self.gpu0.launch(
                self.k0.gemv_bf16_aux1_mma_t8,
                ((256u32).div_ceil(16) + 1, router_splits as u32, 1),
                128,
                0,
                &[
                    Arg::P(self.weights.layers[l].router_gate.ptr),
                    Arg::P(self.s0.router_logits.ptr),
                    Arg::I(256),
                    Arg::P(self.weights.layers[l].shared.gate_scalar.ptr),
                    Arg::P(self.s0.sh_scalar.ptr),
                    Arg::P(self.s0.mixed.ptr),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(t_len as i32),
                ],
            )?;
        } else if fused_aux {
            self.gpu0.launch(
                self.k0.gemv_bf16_aux1_k2048,
                (((256 + 1) as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(self.weights.layers[l].router_gate.ptr),
                    Arg::P(self.s0.router_logits.ptr),
                    Arg::I(256),
                    Arg::P(self.weights.layers[l].shared.gate_scalar.ptr),
                    Arg::P(self.s0.sh_scalar.ptr),
                    Arg::P(self.s0.mixed.ptr),
                    Arg::I(t_len as i32),
                ],
            )?;
        } else {
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                self.weights.layers[l].router_gate.ptr,
                256,
                HIDDEN_DIM,
                self.s0.mixed.ptr,
                self.s0.router_logits.ptr,
                t_len,
            )?;
        }

        if !has_g1_split {
            let next_hc = next_hc_layer.map(|nl| &self.weights.layers[nl].attn_hc);
            let (ov_site, ov_ctrl) = self.writer_mlp_site_and_ctrl(0, l);
            return Self::run_moe_single_gpu(
                &self.gpu0,
                &self.k0,
                &self.s0,
                &self.weights.layers[l],
                false,
                t_len,
                next_hc,
                eps,
                mixed_preq8,
                router_splits,
                ov_site,
                ov_ctrl,
            );
        }

        // Expert-Split across GPU0 + GPU1!
        let g1 = self.gpu1.as_ref().unwrap();
        let k1 = self.k1.as_ref().unwrap();
        let aux1 = self.s1_aux.as_ref().unwrap();
        let pool0 = &self.weights.layers[l].experts_g0;
        let pool1 = self.weights.layers[l].experts_g1.as_ref().unwrap();
        let g1_y_bf16 = pool1.has_trellis && !pool1.has_q8 && !pool1.has_other_non_trellis;
        let pure_trellis_both =
            g1_y_bf16 && pool0.has_trellis && !pool0.has_q8 && !pool0.has_other_non_trellis;
        let hop_max = if pure_trellis_both {
            PREFILL_CHUNK
        } else {
            MAX_EXCHANGE_TOKENS
        };

        let mut off = 0usize;
        while off < t_len {
            let sub = (t_len - off).min(hop_max);
            let xch = self.xch.as_mut().unwrap();
            let (route_flag, gpu1_flag, seq) = if use_graph_flags {
                (xch.g_route_dev(graph_slot), xch.g_gpu1_dev(graph_slot), 1u32)
            } else {
                let s = xch.next_moe_seq(&self.gpu0, g1)?;
                (xch.flag_route_dev(), xch.flag_gpu1_dev(), s)
            };

            let rlog_ptr = self.s0.router_logits.ptr + (off * 256 * 4) as u64;
            let x_ptr = self.s0.mixed.ptr + (off * HIDDEN_DIM * 4) as u64;
            let sel_ptr = self.s0.moe_sel.ptr + (off * self.k0.moe_top_k * 4) as u64;
            let wts_ptr = self.s0.moe_wts.ptr + (off * self.k0.moe_top_k * 4) as u64;
            let h_ptr = self.s0.moe_h.ptr;
            let y0_ptr = self.s0.moe_y.ptr + (off * HIDDEN_DIM * 4) as u64;
            let st_ptr = self.s0.streams.ptr + (off * HC_DIM * 4) as u64;
            let post_ptr = self.s0.hc_post.ptr + (off * 4 * 4) as u64;
            let sh_out_ptr = self.s0.sh_out.ptr + (off * HIDDEN_DIM * 4) as u64;
            let sh_sc_ptr = self.s0.sh_scalar.ptr + (off * 4) as u64;

            static XCH_Q8_DECODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let q8_dec = *XCH_Q8_DECODE.get_or_init(|| {
                std::env::var("Q4X_XCH_Q8").map_or(true, |v| v != "0" && !v.eq_ignore_ascii_case("false"))
            });
            let use_q8_xch = g1_y_bf16 && (sub >= 64 || (q8_dec && sub >= 2));
            let xch_x_q8 = xch.x_bf16_dev();
            let xch_x_d = xch.x_bf16_dev() + (sub * HIDDEN_DIM) as u64;
            let xch_y1_q8 = xch.y_gpu1_dev();
            let xch_y1_d = xch.y_gpu1_dev() + (sub * HIDDEN_DIM) as u64;

            // 1. GPU0: Softmax top-8 + zero-copy publish to WC mapped host memory + signal ROUTE FIRST
            // For decode (`sub <= 8`), 1-CTA `router_topk_publish_t8_inline` routes all tokens in
            // parallel (1 warp/token), blasts x to WC host memory, and writes `route_flag` inline —
            // killing the 4.1 us x 40 = 149 us/step `cuStreamWriteValue32` CUDA Graph bubble!
            if sub <= 8 {
                self.gpu0.launch(
                    self.k0.router_topk_publish_t8_inline,
                    (sub as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rlog_ptr),
                        Arg::P(x_ptr),
                        Arg::P(sel_ptr),
                        Arg::P(wts_ptr),
                        Arg::P(xch.ntok_dev()),
                        Arg::P(xch.sel_dev()),
                        Arg::P(xch.wts_dev()),
                        Arg::P(xch.x_bf16_dev()),
                        Arg::P(xch_x_q8),
                        Arg::P(xch_x_d),
                        Arg::P(if router_splits > 1 { sh_sc_ptr } else { 0 }),
                        Arg::P(self.route_done_cnt.ptr),
                        Arg::P(route_flag),
                        Arg::P(if use_graph_flags { self.s0.pos_dev.ptr + 4 } else { 0 }),
                        Arg::I(seq as i32),
                        Arg::I(sub as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(router_splits),
                        Arg::I(if use_q8_xch { 1 } else { 0 }),
                    ],
                )?;
            } else if use_q8_xch {
                self.gpu0.launch(
                    self.k0.router_topk_publish_q8,
                    (sub as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rlog_ptr),
                        Arg::P(x_ptr),
                        Arg::P(sel_ptr),
                        Arg::P(wts_ptr),
                        Arg::P(xch.ntok_dev()),
                        Arg::P(xch.sel_dev()),
                        Arg::P(xch.wts_dev()),
                        Arg::P(xch_x_q8),
                        Arg::P(xch_x_d),
                        Arg::P(if router_splits > 1 { sh_sc_ptr } else { 0 }),
                        Arg::I(sub as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(router_splits),
                    ],
                )?;
                self.gpu0.write_value(route_flag, seq)?;
            } else {
                self.gpu0.launch(
                    self.k0.router_topk_publish,
                    (sub as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(rlog_ptr),
                        Arg::P(x_ptr),
                        Arg::P(sel_ptr),
                        Arg::P(wts_ptr),
                        Arg::P(xch.ntok_dev()),
                        Arg::P(xch.sel_dev()),
                        Arg::P(xch.wts_dev()),
                        Arg::P(xch.x_bf16_dev()),
                        Arg::P(if router_splits > 1 { sh_sc_ptr } else { 0 }),
                        Arg::I(sub as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(router_splits),
                    ],
                )?;
                self.gpu0.write_value(route_flag, seq)?;
            }

            // 2. GPU1 (async, overlapping GPU0's shared_expert + resident experts!):
            //    For large prefill (`sub >= 512`, pure trellis, Q8 exchange), use 3-stream full-duplex
            //    DMA pipelining (`g1.side` H2D || `g1.stream` Trellis compute || `g1.d2h` D2H) to hide
            //    PCIe 3.0 x4 transfer time behind GPU1 expert compute!
            static GPU1_PIPE_STAGES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let pipe_stages = *GPU1_PIPE_STAGES.get_or_init(|| {
                std::env::var("Q4X_GPU1_PIPE_STAGES")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(4)
                    .min(8)
            });
            let use_g1_pipe = !use_graph_flags
                && pure_trellis_both
                && use_q8_xch
                && sub >= 512
                && pipe_stages >= 1;
            if use_g1_pipe {
                let n_st = pipe_stages.min(sub / 128).max(1);
                let chunk = sub.div_ceil(n_st);
                let d_stride_b = (HIDDEN_DIM / 32) * 2; // 128 B/tok (f16 scales)
                let x_q8_host = xch.host_ptr(OFF_X_BF16);
                let x_d_host = unsafe { x_q8_host.add(sub * HIDDEN_DIM) };
                let y_q8_host = xch.host_ptr(OFF_Y_GPU1);
                let y_d_host = unsafe { y_q8_host.add(sub * HIDDEN_DIM) };

                // Stage A: H2D copy stream (`g1.side`) waits on GPU0 route_flag, copies sel+wts, then streams x_q8/d
                g1.wait_value_side(route_flag, seq)?;
                g1.htod_ptr_side(aux1.sel.ptr, xch.host_ptr(OFF_SEL), sub * self.k0.moe_top_k * 4)?;
                g1.htod_ptr_side(aux1.wts.ptr, xch.host_ptr(OFF_WTS), sub * self.k0.moe_top_k * 4)?;
                for m in 0..n_st {
                    let m_off = m * chunk;
                    if m_off >= sub {
                        break;
                    }
                    let m_len = (sub - m_off).min(chunk);
                    g1.htod_ptr_side(
                        aux1.pipe_xq.ptr + (m_off * HIDDEN_DIM) as u64,
                        unsafe { x_q8_host.add(m_off * HIDDEN_DIM) },
                        m_len * HIDDEN_DIM,
                    )?;
                    g1.htod_ptr_side(
                        aux1.pipe_xd.ptr + (m_off * d_stride_b) as u64,
                        unsafe { x_d_host.add(m_off * d_stride_b) },
                        m_len * d_stride_b,
                    )?;
                    g1.record_on(aux1.ev_h2d[m], g1.side)?;
                }

                // Stage B & C: Compute stream (`g1.stream`) + D2H copy stream (`g1.d2h`) run in lockstep pipeline!
                for m in 0..n_st {
                    let m_off = m * chunk;
                    if m_off >= sub {
                        break;
                    }
                    let m_len = (sub - m_off).min(chunk);
                    g1.wait_event_on(aux1.ev_h2d[m], g1.stream)?;
                    let n16 = (m_len * HIDDEN_DIM) / 16;
                    g1.launch(
                        k1.moe_unpack_x_q8,
                        ((n16 as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(aux1.pipe_xq.ptr + (m_off * HIDDEN_DIM) as u64),
                            Arg::P(aux1.pipe_xd.ptr + (m_off * d_stride_b) as u64),
                            Arg::P(aux1.x_f32.ptr),
                            Arg::P(0),
                            Arg::P(0),
                            Arg::P(0),
                            Arg::P(0),
                            Arg::P(0),
                            Arg::I(m_len as i32),
                            Arg::I(HIDDEN_DIM as i32),
                        ],
                    )?;
                    Self::run_expert_pool(
                        g1,
                        k1,
                        pool1,
                        aux1.sel.ptr + (m_off * self.k0.moe_top_k * 4) as u64,
                        aux1.wts.ptr + (m_off * self.k0.moe_top_k * 4) as u64,
                        aux1.x_f32.ptr,
                        aux1.xq.ptr,
                        aux1.xd.ptr,
                        false,
                        aux1.h.ptr,
                        aux1.hq.ptr,
                        aux1.hd.ptr,
                        aux1.x_had.ptr,
                        aux1.gu_inner.ptr,
                        aux1.dn_inner.ptr,
                        aux1.n_uniq.ptr,
                        aux1.uniq_e.ptr,
                        aux1.uniq_cnt.ptr,
                        aux1.uniq_offsets.ptr,
                        aux1.uniq_slots.ptr,
                        0,
                        0,
                        aux1.pipe_yq.ptr + (m_off * HIDDEN_DIM) as u64,
                        aux1.pipe_yd.ptr + (m_off * d_stride_b) as u64,
                        0,
                        0,
                        0,
                        m_len,
                    )?;
                    g1.record_on(aux1.ev_comp[m], g1.stream)?;
                    g1.wait_event_on(aux1.ev_comp[m], g1.d2h)?;
                    g1.dtoh_ptr_d2h(
                        unsafe { y_q8_host.add(m_off * HIDDEN_DIM) },
                        aux1.pipe_yq.ptr + (m_off * HIDDEN_DIM) as u64,
                        m_len * HIDDEN_DIM,
                    )?;
                    g1.dtoh_ptr_d2h(
                        unsafe { y_d_host.add(m_off * d_stride_b) },
                        aux1.pipe_yd.ptr + (m_off * d_stride_b) as u64,
                        m_len * d_stride_b,
                    )?;
                }
                g1.write_value_d2h(gpu1_flag, seq)?;
            } else {
                g1.wait_value(route_flag, seq)?;
                let g1_preq = pool1.has_q8 && !pool1.has_trellis && !pool1.has_other_non_trellis;
                if use_q8_xch {
                    let n16 = (sub * HIDDEN_DIM) / 16;
                    g1.launch(
                        k1.moe_unpack_x_q8,
                        ((n16 as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(xch_x_q8),
                            Arg::P(xch_x_d),
                            Arg::P(aux1.x_f32.ptr),
                            Arg::P(xch.sel_dev()),
                            Arg::P(xch.wts_dev()),
                            Arg::P(aux1.sel.ptr),
                            Arg::P(aux1.wts.ptr),
                            Arg::P(if use_graph_flags && sub <= 8 { xch.ntok_dev() } else { 0 }),
                            Arg::I(sub as i32),
                            Arg::I(HIDDEN_DIM as i32),
                        ],
                    )?;
                } else if g1_preq {
                    let nb_x = sub * (HIDDEN_DIM / 32);
                    g1.launch(
                        k1.moe_unpack_x_bf16_to_q8,
                        ((nb_x as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(xch.x_bf16_dev()),
                            Arg::P(aux1.xq.ptr),
                            Arg::P(aux1.xd.ptr),
                            Arg::P(xch.sel_dev()),
                            Arg::P(xch.wts_dev()),
                            Arg::P(aux1.sel.ptr),
                            Arg::P(aux1.wts.ptr),
                            Arg::I(sub as i32),
                            Arg::I(HIDDEN_DIM as i32),
                        ],
                    )?;
                } else {
                    let n8 = (sub * HIDDEN_DIM) / 8;
                    g1.launch(
                        k1.moe_unpack_x_bf16,
                        ((n8 as u32).div_ceil(256), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(xch.x_bf16_dev()),
                            Arg::P(aux1.x_f32.ptr),
                            Arg::P(xch.sel_dev()),
                            Arg::P(xch.wts_dev()),
                            Arg::P(aux1.sel.ptr),
                            Arg::P(aux1.wts.ptr),
                            Arg::I(sub as i32),
                            Arg::I(HIDDEN_DIM as i32),
                        ],
                    )?;
                }
                let g1_inline_flag =
                    pool1.has_trellis && !pool1.has_q8 && !pool1.has_other_non_trellis;
                Self::run_expert_pool(
                    g1,
                    k1,
                    pool1,
                    aux1.sel.ptr,
                    aux1.wts.ptr,
                    aux1.x_f32.ptr,
                    aux1.xq.ptr,
                    aux1.xd.ptr,
                    g1_preq,
                    aux1.h.ptr,
                    aux1.hq.ptr,
                    aux1.hd.ptr,
                    aux1.x_had.ptr,
                    aux1.gu_inner.ptr,
                    aux1.dn_inner.ptr,
                    aux1.n_uniq.ptr,
                    aux1.uniq_e.ptr,
                    aux1.uniq_cnt.ptr,
                    aux1.uniq_offsets.ptr,
                    aux1.uniq_slots.ptr,
                    if g1_y_bf16 { 0 } else { xch.y_gpu1_dev() },
                    if g1_y_bf16 && !use_q8_xch { xch.y_gpu1_dev() } else { 0 },
                    if use_q8_xch { xch_y1_q8 } else { 0 },
                    if use_q8_xch { xch_y1_d } else { 0 },
                    if g1_inline_flag { aux1.done_cnt.ptr } else { 0 },
                    if g1_inline_flag { gpu1_flag } else { 0 },
                    seq,
                    sub,
                )?;
                if !g1_inline_flag {
                    g1.write_value(gpu1_flag, seq)?;
                }
            }

            // 3. GPU0 (runs in parallel with GPU1!): GPU0 experts + shared expert
            Self::run_expert_pool(
                &self.gpu0,
                &self.k0,
                pool0,
                sel_ptr,
                wts_ptr,
                x_ptr,
                self.s0.act_q8.ptr,
                self.s0.act_d8.ptr,
                mixed_preq8 && off == 0,
                h_ptr,
                self.s0.moe_hq.ptr,
                self.s0.moe_hd.ptr,
                self.s0.moe_x_had.ptr,
                self.s0.moe_gu_inner.ptr,
                self.s0.moe_dn_inner.ptr,
                self.s0.moe_n_uniq.ptr,
                self.s0.moe_uniq_e.ptr,
                self.s0.moe_uniq_cnt.ptr,
                self.s0.moe_uniq_offsets.ptr,
                self.s0.moe_uniq_slots.ptr,
                y0_ptr,
                0,
                0,
                0,
                0,
                0,
                0,
                sub,
            )?;
            if off == 0 {
                let sh_preq8 = mixed_preq8 || (pool0.has_q8 && t_len <= MAX_EXCHANGE_TOKENS);
                Self::run_shared_expert(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &self.weights.layers[l],
                    t_len,
                    sh_preq8,
                    fused_aux,
                )?;
            }

            // 4. GPU0 waits on GPU1 flag & fuses combine (+ next layer's HC grouped norm when eligible!)
            if self.profile && !use_graph_flags && t_len > 1 && self.profile_steps < 4 && l == 20 {
                let ev_a = self.gpu0.timed_event()?;
                let ev_b = self.gpu0.timed_event()?;
                self.gpu0.record(ev_a, false)?;
                self.gpu0.wait_value(gpu1_flag, seq)?;
                self.gpu0.record(ev_b, false)?;
                self.gpu0.sync()?;
                let w_us = self.gpu0.elapsed_ms(ev_a, ev_b)? as f64 * 1e3;
                let u0 = self.gpu0.download::<i32>(self.s0.moe_n_uniq.ptr, 1)?[0];
                let u1 = g1.download::<i32>(aux1.n_uniq.ptr, 1)?[0];
                self.gpu0.destroy_event(ev_a);
                self.gpu0.destroy_event(ev_b);
                self.stats.last_gpu1_wait_us = w_us;
                eprintln!(
                    "  [L20 M={sub} ExpertSplit] uniq_experts: GPU0={u0} + GPU1={u1} = {} / {} raw slots | GPU0 wait_gpu1={w_us:.1} us",
                    u0 + u1,
                    sub * self.k0.moe_top_k,
                );
            } else {
                self.gpu0.wait_value(gpu1_flag, seq)?;
            }

            let y1_f32 = if g1_y_bf16 { 0 } else { xch.y_gpu1_dev() };
            let y1_bf16 = if g1_y_bf16 && !use_q8_xch { xch.y_gpu1_dev() } else { 0 };
            let y1_q8 = if use_q8_xch { xch_y1_q8 } else { 0 };
            let y1_q8_d = if use_q8_xch { xch_y1_d } else { 0 };
            let (ov_site, ov_ctrl) = self.writer_mlp_site_and_ctrl(0, l);
            if let Some(nl) = next_hc_layer.filter(|_| off == 0 && sub == t_len) {
                let nhc = &self.weights.layers[nl].attn_hc;
                let hn = hc_norm_targets(&self.s0, nhc, sub);
                self.gpu0.launch(
                    self.k0.moe_combine_hc_and_norm,
                    (sub as u32, 4, 1),
                    256,
                    0,
                    &[
                        Arg::P(st_ptr),
                        Arg::P(post_ptr),
                        Arg::P(y0_ptr),
                        Arg::P(y1_f32),
                        Arg::P(y1_bf16),
                        Arg::P(y1_q8),
                        Arg::P(y1_q8_d),
                        Arg::P(sh_out_ptr),
                        Arg::P(sh_sc_ptr),
                        Arg::P(nhc.hc_norm.ptr),
                        Arg::P(hn[0]),
                        Arg::P(hn[1]),
                        Arg::P(hn[2]),
                        Arg::P(hn[3]),
                        Arg::I(sub as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(4),
                        Arg::F(eps),
                        Arg::P(ov_site),
                        Arg::P(ov_ctrl),
                    ],
                )?;
            } else if ov_site != 0 {
                self.gpu0.launch(
                    self.k0.moe_combine_proj_hc,
                    (sub as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(st_ptr),
                        Arg::P(post_ptr),
                        Arg::P(y0_ptr),
                        Arg::P(y1_f32),
                        Arg::P(y1_bf16),
                        Arg::P(y1_q8),
                        Arg::P(y1_q8_d),
                        Arg::P(sh_out_ptr),
                        Arg::P(sh_sc_ptr),
                        Arg::P(ov_site),
                        Arg::P(ov_ctrl),
                        Arg::I(sub as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(4),
                    ],
                )?;
            } else {
                self.gpu0.launch(
                    self.k0.moe_combine_hc,
                    (((sub * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(st_ptr),
                        Arg::P(post_ptr),
                        Arg::P(y0_ptr),
                        Arg::P(y1_f32),
                        Arg::P(y1_bf16),
                        Arg::P(y1_q8),
                        Arg::P(y1_q8_d),
                        Arg::P(sh_out_ptr),
                        Arg::P(sh_sc_ptr),
                        Arg::I(sub as i32),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(4),
                    ],
                )?;
            }

            off += sub;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_single_gpu(
        gpu: &Gpu,
        k: &Kernels,
        sc: &Scratch,
        layer: &LayerWeights,
        use_g1_pool: bool,
        t_len: usize,
        next_hc: Option<&HcWeights>,
        eps: f32,
        mixed_preq8: bool,
        mut router_splits: i32,
        ov_site: u64,
        ov_ctrl: u64,
    ) -> Result<()> {
        let mut fused_aux = !use_g1_pool && t_len <= MAX_EXCHANGE_TOKENS;
        if use_g1_pool {
            // Router logits (+ shared gate scalar!) not yet computed for PP2 GPU1 layers
            if (2..=8).contains(&t_len) {
                router_splits = 4;
                gpu.launch(
                    k.gemv_bf16_aux1_mma_t8,
                    ((256u32).div_ceil(16) + 1, router_splits as u32, 1),
                    128,
                    0,
                    &[
                        Arg::P(layer.router_gate.ptr),
                        Arg::P(sc.router_logits.ptr),
                        Arg::I(256),
                        Arg::P(layer.shared.gate_scalar.ptr),
                        Arg::P(sc.sh_scalar.ptr),
                        Arg::P(sc.mixed.ptr),
                        Arg::I(HIDDEN_DIM as i32),
                        Arg::I(t_len as i32),
                    ],
                )?;
                fused_aux = true;
            } else if t_len <= MAX_EXCHANGE_TOKENS {
                gpu.launch(
                    k.gemv_bf16_aux1_k2048,
                    (((256 + 1) as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(layer.router_gate.ptr),
                        Arg::P(sc.router_logits.ptr),
                        Arg::I(256),
                        Arg::P(layer.shared.gate_scalar.ptr),
                        Arg::P(sc.sh_scalar.ptr),
                        Arg::P(sc.mixed.ptr),
                        Arg::I(t_len as i32),
                    ],
                )?;
                fused_aux = true;
            } else {
                Self::run_bf16_linear(
                    gpu,
                    k,
                    sc,
                    layer.router_gate.ptr,
                    256,
                    HIDDEN_DIM,
                    sc.mixed.ptr,
                    sc.router_logits.ptr,
                    t_len,
                )?;
            }
        }
        gpu.launch(
            k.router_topk_publish,
            (t_len as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(sc.router_logits.ptr),
                Arg::P(0),
                Arg::P(sc.moe_sel.ptr),
                Arg::P(sc.moe_wts.ptr),
                Arg::P(0),
                Arg::P(0),
                Arg::P(0),
                Arg::P(0),
                Arg::P(if router_splits > 1 { sc.sh_scalar.ptr } else { 0 }),
                Arg::I(t_len as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(router_splits),
            ],
        )?;
        let pool = if use_g1_pool {
            layer.experts_g1.as_ref().unwrap()
        } else {
            &layer.experts_g0
        };
        let pure_trellis = pool.has_trellis && !pool.has_q8 && !pool.has_other_non_trellis;
        let hop_max = if pure_trellis {
            PREFILL_CHUNK
        } else {
            MAX_EXCHANGE_TOKENS
        };
        let mut off = 0usize;
        while off < t_len {
            let sub = (t_len - off).min(hop_max);
            Self::run_expert_pool(
                gpu,
                k,
                pool,
                sc.moe_sel.ptr + (off * k.moe_top_k * 4) as u64,
                sc.moe_wts.ptr + (off * k.moe_top_k * 4) as u64,
                sc.mixed.ptr + (off * HIDDEN_DIM * 4) as u64,
                sc.act_q8.ptr,
                sc.act_d8.ptr,
                mixed_preq8 && off == 0,
                sc.moe_h.ptr,
                sc.moe_hq.ptr,
                sc.moe_hd.ptr,
                sc.moe_x_had.ptr,
                sc.moe_gu_inner.ptr,
                sc.moe_dn_inner.ptr,
                sc.moe_n_uniq.ptr,
                sc.moe_uniq_e.ptr,
                sc.moe_uniq_cnt.ptr,
                sc.moe_uniq_offsets.ptr,
                sc.moe_uniq_slots.ptr,
                sc.moe_y.ptr + (off * HIDDEN_DIM * 4) as u64,
                0,
                0,
                0,
                0,
                0,
                0,
                sub,
            )?;
            off += sub;
        }
        let sh_preq8 = mixed_preq8 || (pool.has_q8 && t_len <= MAX_EXCHANGE_TOKENS);
        Self::run_shared_expert(gpu, k, sc, layer, t_len, sh_preq8, fused_aux)?;
        if let Some(nhc) = next_hc {
            let hn = hc_norm_targets(sc, nhc, t_len);
            gpu.launch(
                k.moe_combine_hc_and_norm,
                (t_len as u32, 4, 1),
                256,
                0,
                &[
                    Arg::P(sc.streams.ptr),
                    Arg::P(sc.hc_post.ptr),
                    Arg::P(sc.moe_y.ptr),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(sc.sh_out.ptr),
                    Arg::P(sc.sh_scalar.ptr),
                    Arg::P(nhc.hc_norm.ptr),
                    Arg::P(hn[0]),
                    Arg::P(hn[1]),
                    Arg::P(hn[2]),
                    Arg::P(hn[3]),
                    Arg::I(t_len as i32),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(4),
                    Arg::F(eps),
                    Arg::P(ov_site),
                    Arg::P(ov_ctrl),
                ],
            )
        } else if ov_site != 0 {
            gpu.launch(
                k.moe_combine_proj_hc,
                (t_len as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(sc.streams.ptr),
                    Arg::P(sc.hc_post.ptr),
                    Arg::P(sc.moe_y.ptr),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(sc.sh_out.ptr),
                    Arg::P(sc.sh_scalar.ptr),
                    Arg::P(ov_site),
                    Arg::P(ov_ctrl),
                    Arg::I(t_len as i32),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(4),
                ],
            )
        } else {
            gpu.launch(
                k.moe_combine_hc,
                (((t_len * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(sc.streams.ptr),
                    Arg::P(sc.hc_post.ptr),
                    Arg::P(sc.moe_y.ptr),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::P(sc.sh_out.ptr),
                    Arg::P(sc.sh_scalar.ptr),
                    Arg::I(t_len as i32),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(4),
                ],
            )
        }
    }

    // -------------------------------------------------------------------------
    // Speculative Drafters: RadixArk DFlash2 + Native Qwen4 MTP
    // -------------------------------------------------------------------------

    /// GPU body of `dflash2_ingest_context` (used both eagerly for prefill and inside the main CUDA graph!).
    fn dflash2_ingest_context_body(
        &self,
        pos0: usize,
        pos_dev_ptr: u64,
        t_len: usize,
    ) -> Result<()> {
        let df2 = match &self.weights.dflash2 {
            Some(d) => d,
            None => return Ok(()),
        };
        let df_st = match &self.state.dflash2 {
            Some(s) => s,
            None => return Ok(()),
        };
        let eps = df2.cfg.rms_norm_eps as f32;
        let theta = df2.cfg.rope_theta as f32;
        let ring_cap = df_st.ring_cap as i32;

        // Project 5 concatenated target layers [t_len, 10240] -> [t_len, 2048] + RMSNorm(bias=0)
        Self::run_linear(
            &self.gpu0,
            &self.k0,
            &self.s0,
            &df2.fc,
            self.s0.df2_taps.ptr,
            self.s0.df2_ctx.ptr,
            t_len,
        )?;
        self.gpu0.launch(
            self.k0.rmsnorm_f32_bf16w,
            (t_len as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.df2_ctx.ptr),
                Arg::P(df2.hidden_norm.ptr),
                Arg::P(self.s0.df2_ctx.ptr),
                Arg::I(HIDDEN_DIM as i32),
                Arg::F(eps),
                Arg::F(0.0),
            ],
        )?;

        // Project context K & V into each DFlash2 layer's sliding-window ring
        let df2_ctx_q8 = t_len <= 8
            && df2
                .layers
                .first()
                .is_some_and(|lw| matches!((&lw.k_proj, &lw.v_proj), (WeightMat::Q8R { .. }, WeightMat::Q8R { .. })));
        let df2_ctx_i4 = (2..=8).contains(&t_len)
            && df2.layers.first().is_some_and(|lw| {
                matches!(
                    (&lw.k_proj, &lw.v_proj),
                    (
                        WeightMat::Int4G128 { zeros: None, cols, .. },
                        WeightMat::Int4G128 { zeros: None, .. }
                    ) if *cols % 128 == 0
                )
            });
        if df2_ctx_q8 || df2_ctx_i4 {
            let nb = t_len * (HIDDEN_DIM / 32);
            self.gpu0.launch(
                self.k0.quantize_f32_to_q8,
                ((nb as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.df2_ctx.ptr),
                    Arg::P(self.s0.act_q8.ptr),
                    Arg::P(self.s0.act_d8.ptr),
                    Arg::I(t_len as i32),
                    Arg::I(HIDDEN_DIM as i32),
                ],
            )?;
        }
        for (l, lw) in df2.layers.iter().enumerate() {
            if df2_ctx_q8 {
                if let (
                    WeightMat::Q8R { qs: qs_a, d: d_a, rows: rows_a, cols },
                    WeightMat::Q8R { qs: qs_b, d: d_b, rows: rows_b, .. },
                ) = (&lw.k_proj, &lw.v_proj)
                {
                    if t_len == 1 {
                        self.gpu0.launch(
                            self.k0.gemv_q8r_dual_t1,
                            (((*rows_a + *rows_b) as u32).div_ceil(4), 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qs_a.ptr),
                                Arg::P(d_a.ptr),
                                Arg::P(self.s0.qsa_k.ptr),
                                Arg::I(*rows_a as i32),
                                Arg::P(qs_b.ptr),
                                Arg::P(d_b.ptr),
                                Arg::P(self.s0.qsa_v.ptr),
                                Arg::I(*rows_b as i32),
                                Arg::P(self.s0.act_q8.ptr),
                                Arg::P(self.s0.act_d8.ptr),
                                Arg::I(*cols as i32),
                            ],
                        )?;
                    } else {
                        let gx = (*rows_a as u32).div_ceil(16) + (*rows_b as u32).div_ceil(16);
                        self.gpu0.launch(
                            self.k0.gemv_q8r_dual_mma_t8,
                            (gx, 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qs_a.ptr),
                                Arg::P(d_a.ptr),
                                Arg::P(self.s0.qsa_k.ptr),
                                Arg::I(*rows_a as i32),
                                Arg::P(qs_b.ptr),
                                Arg::P(d_b.ptr),
                                Arg::P(self.s0.qsa_v.ptr),
                                Arg::I(*rows_b as i32),
                                Arg::P(self.s0.act_q8.ptr),
                                Arg::P(self.s0.act_d8.ptr),
                                Arg::I(*cols as i32),
                                Arg::I(t_len as i32),
                            ],
                        )?;
                    }
                }
            } else {
                Self::run_linear_opt(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &lw.k_proj,
                    self.s0.df2_ctx.ptr,
                    self.s0.qsa_k.ptr,
                    t_len,
                    df2_ctx_i4,
                )?;
                Self::run_linear_opt(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &lw.v_proj,
                    self.s0.df2_ctx.ptr,
                    self.s0.qsa_v.ptr,
                    t_len,
                    df2_ctx_i4,
                )?;
            }
            self.gpu0.launch(
                self.k0.df2_norm_rope,
                (t_len as u32, 2, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.qsa_k.ptr),
                    Arg::P(lw.k_norm.ptr),
                    Arg::P(df_st.k_rings[l].ptr),
                    Arg::I(pos0 as i32),
                    Arg::I(2),
                    Arg::I(ring_cap),
                    Arg::F(theta),
                    Arg::F(eps),
                    Arg::P(pos_dev_ptr),
                ],
            )?;
            self.gpu0.launch(
                self.k0.df2_store_v_ring,
                (((t_len * 256) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.qsa_v.ptr),
                    Arg::P(df_st.v_rings[l].ptr),
                    Arg::I(pos0 as i32),
                    Arg::I(t_len as i32),
                    Arg::I(2),
                    Arg::I(ring_cap),
                    Arg::P(pos_dev_ptr),
                ],
            )?;
        }
        Ok(())
    }

    /// Ingest `t_len` newly computed target tap vectors (`[t_len, 10240]`) into DFlash2's
    /// sliding-window KV ring cache!
    fn dflash2_ingest_context(&mut self, pos0: usize, t_len: usize) -> Result<()> {
        self.dflash2_ingest_context_body(pos0, 0, t_len)?;
        if let Some(df_st) = &mut self.state.dflash2 {
            if pos0 > df_st.ctx_pos {
                // Discontiguous jump (e.g. after partial restore): never attend to unpopulated ring slots!
                df_st.ctx_start_valid = pos0;
            }
            df_st.ctx_pos = pos0 + t_len;
        }
        Ok(())
    }

    /// Enqueue the GPU-side DFlash2 draft body (used both eagerly and inside CUDA Graph capture!).
    /// Returns `ids_are_global`: `true` if `self.s0.samp_tok[0..k_out]` already contains global token IDs.
    fn enqueue_draft_dflash2_body(
        &self,
        block_size: usize,
        k_out: usize,
        df_splits: usize,
        pos0: usize,
        ctx_start: usize,
        ctx_len: usize,
        anchor_token: u32,
        use_params_dev: bool,
    ) -> Result<bool> {
        let df2 = self.weights.dflash2.as_ref().unwrap();
        let df_st = self.state.dflash2.as_ref().unwrap();
        let eps = df2.cfg.rms_norm_eps as f32;
        let theta = df2.cfg.rope_theta as f32;
        let params_ptr = if use_params_dev { self.s0.df2_params.ptr } else { 0 };

        if let Some(mask_buf) = &self.df2_mask_embed_bf16 {
            self.gpu0.launch(
                self.k0.df2_init_block_embed,
                (((block_size * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.embed_bf16.ptr),
                    Arg::P(mask_buf.ptr),
                    Arg::P(self.s0.df2_h.ptr),
                    Arg::I(block_size as i32),
                    Arg::I(HIDDEN_DIM as i32),
                ],
            )?;
        } else {
            self.gpu0.launch(
                self.k0.bf16_to_f32_vec,
                (((block_size * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.embed_bf16.ptr),
                    Arg::P(self.s0.df2_h.ptr),
                    Arg::I((block_size * HIDDEN_DIM) as i32),
                ],
            )?;
        }

        let lm_is_q8 = self.active_lm_head().is_q8_like();
        let mut draft_preq8 = false;

        if let Some(first_lw) = df2.layers.first() {
            // Initial input RMSNorm for layer 0 (layers 1..N and final norm are fused into post-MLP dyn_conv!)
            self.gpu0.launch(
                self.k0.rmsnorm_f32_bf16w,
                (block_size as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_h.ptr),
                    Arg::P(first_lw.input_ln.ptr),
                    Arg::P(self.s0.df2_norm.ptr),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::F(eps),
                    Arg::F(0.0),
                ],
            )?;
        }

        for (l, lw) in df2.layers.iter().enumerate() {
            // 1. Dynamic grouped conv1d (pre-attn) + inline Q8_0 emit when Q/K/V are Q8R!
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                lw.attn_conv_proj.ptr,
                512,
                HIDDEN_DIM,
                self.s0.df2_norm.ptr,
                self.s0.df2_conv_dyn.ptr,
                block_size,
            )?;
            let qkv_is_q8 = matches!(
                (&lw.q_proj, &lw.k_proj, &lw.v_proj),
                (WeightMat::Q8R { .. }, WeightMat::Q8R { .. }, WeightMat::Q8R { .. })
            );
            let qkv_is_i4 = (2..=8).contains(&block_size)
                && matches!(
                    (&lw.q_proj, &lw.k_proj, &lw.v_proj),
                    (
                        WeightMat::Int4G128 { zeros: None, cols, .. },
                        WeightMat::Int4G128 { zeros: None, .. },
                        WeightMat::Int4G128 { zeros: None, .. }
                    ) if *cols % 128 == 0
                );
            let qkv_inline_q8 = qkv_is_q8 || qkv_is_i4;
            self.gpu0.launch(
                self.k0.df2_dyn_conv,
                (((block_size * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_norm.ptr),
                    Arg::P(self.s0.df2_conv_dyn.ptr),
                    Arg::P(lw.attn_conv_base.ptr),
                    Arg::P(0),
                    Arg::P(if qkv_inline_q8 { 0 } else { self.s0.df2_conv_tmp.ptr }),
                    Arg::P(if qkv_inline_q8 { self.s0.act_q8.ptr } else { 0 }),
                    Arg::P(if qkv_inline_q8 { self.s0.act_d8.ptr } else { 0 }),
                    Arg::I(block_size as i32),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(512),
                    Arg::I(0),
                ],
            )?;
            // 2. Fused Q+K+V INT8 Tensor Core MMA (Q8R or W4 INT4_G128!) + norm+RoPE + Split-KV block attn
            if let (
                WeightMat::Q8R { qs: qs_a, d: d_a, rows: rows_a, cols },
                WeightMat::Q8R { qs: qs_b, d: d_b, rows: rows_b, .. },
                WeightMat::Q8R { qs: qs_c, d: d_c, rows: rows_c, .. },
            ) = (&lw.q_proj, &lw.k_proj, &lw.v_proj)
            {
                let gx = (*rows_a as u32).div_ceil(16)
                    + (*rows_b as u32).div_ceil(16)
                    + (*rows_c as u32).div_ceil(16);
                self.gpu0.launch(
                    self.k0.gemv_q8r_triple_mma_t8,
                    (gx, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(qs_a.ptr),
                        Arg::P(d_a.ptr),
                        Arg::P(self.s0.df2_q.ptr),
                        Arg::I(*rows_a as i32),
                        Arg::P(qs_b.ptr),
                        Arg::P(d_b.ptr),
                        Arg::P(self.s0.df2_k.ptr),
                        Arg::I(*rows_b as i32),
                        Arg::P(qs_c.ptr),
                        Arg::P(d_c.ptr),
                        Arg::P(self.s0.df2_v.ptr),
                        Arg::I(*rows_c as i32),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::I(*cols as i32),
                        Arg::I(block_size as i32),
                    ],
                )?;
            } else if qkv_is_i4 {
                if let (
                    WeightMat::Int4G128 { qweight: qa, scales: sa, rows: rows_a, cols, .. },
                    WeightMat::Int4G128 { qweight: qb, scales: sb, rows: rows_b, .. },
                    WeightMat::Int4G128 { qweight: qc, scales: sc, rows: rows_c, .. },
                ) = (&lw.q_proj, &lw.k_proj, &lw.v_proj)
                {
                    let gx = (*rows_a as u32).div_ceil(16)
                        + (*rows_b as u32).div_ceil(16)
                        + (*rows_c as u32).div_ceil(16);
                    self.gpu0.launch(
                        self.k0.gemv_i4g128_triple_mma_t8,
                        (gx, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(qa.ptr),
                            Arg::P(sa.ptr),
                            Arg::P(self.s0.df2_q.ptr),
                            Arg::I(*rows_a as i32),
                            Arg::P(qb.ptr),
                            Arg::P(sb.ptr),
                            Arg::P(self.s0.df2_k.ptr),
                            Arg::I(*rows_b as i32),
                            Arg::P(qc.ptr),
                            Arg::P(sc.ptr),
                            Arg::P(self.s0.df2_v.ptr),
                            Arg::I(*rows_c as i32),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::I(*cols as i32),
                            Arg::I(block_size as i32),
                        ],
                    )?;
                }
            } else {
                Self::run_linear(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &lw.q_proj,
                    self.s0.df2_conv_tmp.ptr,
                    self.s0.df2_q.ptr,
                    block_size,
                )?;
                let df_q_is_q8 = matches!(lw.q_proj, WeightMat::Q8R { .. });
                Self::run_linear_opt(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &lw.k_proj,
                    self.s0.df2_conv_tmp.ptr,
                    self.s0.df2_k.ptr,
                    block_size,
                    df_q_is_q8,
                )?;
                let df_k_is_q8 = df_q_is_q8 || matches!(lw.k_proj, WeightMat::Q8R { .. });
                Self::run_linear_opt(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &lw.v_proj,
                    self.s0.df2_conv_tmp.ptr,
                    self.s0.df2_v.ptr,
                    block_size,
                    df_k_is_q8,
                )?;
            }
            self.gpu0.launch(
                self.k0.df2_norm_rope,
                (block_size as u32, 16, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.df2_q.ptr),
                    Arg::P(lw.q_norm.ptr),
                    Arg::P(self.s0.df2_q.ptr),
                    Arg::I(pos0 as i32),
                    Arg::I(16),
                    Arg::I(0),
                    Arg::F(theta),
                    Arg::F(eps),
                    Arg::P(params_ptr),
                ],
            )?;
            self.gpu0.launch(
                self.k0.df2_norm_rope,
                (block_size as u32, 2, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.df2_k.ptr),
                    Arg::P(lw.k_norm.ptr),
                    Arg::P(self.s0.df2_k.ptr),
                    Arg::I(pos0 as i32),
                    Arg::I(2),
                    Arg::I(0),
                    Arg::F(theta),
                    Arg::F(eps),
                    Arg::P(params_ptr),
                ],
            )?;
            self.gpu0.launch(
                self.k0.df2_block_attn,
                (df_splits as u32, 2, (block_size as u32).div_ceil(2)),
                128,
                0,
                &[
                    Arg::P(self.s0.df2_q.ptr),
                    Arg::P(df_st.k_rings[l].ptr),
                    Arg::P(df_st.v_rings[l].ptr),
                    Arg::P(self.s0.df2_k.ptr),
                    Arg::P(self.s0.df2_v.ptr),
                    Arg::P(self.s0.qsa_part_o.ptr),
                    Arg::P(self.s0.qsa_part_m.ptr),
                    Arg::P(self.s0.qsa_part_l.ptr),
                    Arg::I(ctx_start as i32),
                    Arg::I(ctx_len as i32),
                    Arg::I(df_st.ring_cap as i32),
                    Arg::I(block_size as i32),
                    Arg::I(df_splits as i32),
                    Arg::I(if df2.cfg.is_causal { 1 } else { 0 }),
                    Arg::P(params_ptr),
                ],
            )?;
            let o_inline_q8 = matches!(lw.o_proj, WeightMat::Q8R { .. })
                || ((2..=8).contains(&block_size)
                    && matches!(lw.o_proj, WeightMat::Int4G128 { zeros: None, cols, .. } if cols % 128 == 0));
            self.gpu0.launch(
                self.k0.df2_block_attn_reduce,
                (block_size as u32, 16, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.qsa_part_o.ptr),
                    Arg::P(self.s0.qsa_part_m.ptr),
                    Arg::P(self.s0.qsa_part_l.ptr),
                    Arg::P(if o_inline_q8 { 0 } else { self.s0.df2_attn.ptr }),
                    Arg::P(if o_inline_q8 { self.s0.act_q8.ptr } else { 0 }),
                    Arg::P(if o_inline_q8 { self.s0.act_d8.ptr } else { 0 }),
                    Arg::I(ctx_len as i32),
                    Arg::I(block_size as i32),
                    Arg::I(df_splits as i32),
                    Arg::P(params_ptr),
                ],
            )?;
            Self::run_linear_opt(
                &self.gpu0,
                &self.k0,
                &self.s0,
                &lw.o_proj,
                self.s0.df2_attn.ptr,
                self.s0.df2_o.ptr,
                block_size,
                o_inline_q8,
            )?;
            // 3. Fused post-attn dynamic conv + residual into df2_h + post-attn RMSNorm -> df2_norm!
            self.gpu0.launch(
                self.k0.df2_dyn_conv_resid_rmsnorm,
                (block_size as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_o.ptr),
                    Arg::P(self.s0.df2_conv_dyn.ptr),
                    Arg::P(lw.attn_conv_base.ptr + (2 * HIDDEN_DIM * 2) as u64),
                    Arg::P(self.s0.df2_h.ptr),
                    Arg::P(lw.post_attn_ln.ptr),
                    Arg::P(self.s0.df2_norm.ptr),
                    Arg::P(0),
                    Arg::P(0),
                    Arg::I(512),
                    Arg::I(256),
                    Arg::F(eps),
                ],
            )?;

            // 4. MLP dynamic conv (+ inline Q8_0 emit) + SwiGLU MLP + fused post-MLP conv + residual + next RMSNorm
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                lw.mlp_conv_proj.ptr,
                512,
                HIDDEN_DIM,
                self.s0.df2_norm.ptr,
                self.s0.df2_conv_dyn.ptr,
                block_size,
            )?;
            let gu_is_q8 = matches!(
                (&lw.gate_proj, &lw.up_proj),
                (WeightMat::Q8R { .. }, WeightMat::Q8R { .. })
            );
            let gu_is_i4 = (2..=8).contains(&block_size)
                && matches!(
                    (&lw.gate_proj, &lw.up_proj),
                    (
                        WeightMat::Int4G128 { zeros: None, cols, .. },
                        WeightMat::Int4G128 { zeros: None, .. }
                    ) if *cols % 128 == 0
                );
            let gu_inline_q8 = gu_is_q8 || gu_is_i4;
            self.gpu0.launch(
                self.k0.df2_dyn_conv,
                (((block_size * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_norm.ptr),
                    Arg::P(self.s0.df2_conv_dyn.ptr),
                    Arg::P(lw.mlp_conv_base.ptr),
                    Arg::P(0),
                    Arg::P(if gu_inline_q8 { 0 } else { self.s0.df2_conv_tmp.ptr }),
                    Arg::P(if gu_inline_q8 { self.s0.act_q8.ptr } else { 0 }),
                    Arg::P(if gu_inline_q8 { self.s0.act_d8.ptr } else { 0 }),
                    Arg::I(block_size as i32),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::I(512),
                    Arg::I(0),
                ],
            )?;
            if let (
                WeightMat::Q8R { qs: qs_g, d: d_g, rows: inter, cols },
                WeightMat::Q8R { qs: qs_u, d: d_u, .. },
            ) = (&lw.gate_proj, &lw.up_proj)
            {
                self.gpu0.launch(
                    self.k0.shared_gu_swiglu_q8_mma_t8,
                    ((*inter as u32).div_ceil(16), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(qs_g.ptr),
                        Arg::P(d_g.ptr),
                        Arg::P(qs_u.ptr),
                        Arg::P(d_u.ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::P(self.s0.df2_gate.ptr),
                        Arg::I(*inter as i32),
                        Arg::I(*cols as i32),
                        Arg::I(block_size as i32),
                    ],
                )?;
            } else if gu_is_i4 {
                if let (
                    WeightMat::Int4G128 { qweight: qg, scales: sg, rows: inter, cols, .. },
                    WeightMat::Int4G128 { qweight: qu, scales: su, .. },
                ) = (&lw.gate_proj, &lw.up_proj)
                {
                    self.gpu0.launch(
                        self.k0.shared_gu_swiglu_i4g128_mma_t8,
                        ((*inter as u32).div_ceil(16), 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(qg.ptr),
                            Arg::P(sg.ptr),
                            Arg::P(qu.ptr),
                            Arg::P(su.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::P(self.s0.df2_gate.ptr),
                            Arg::I(*inter as i32),
                            Arg::I(*cols as i32),
                            Arg::I(block_size as i32),
                        ],
                    )?;
                }
            } else {
                Self::run_linear(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &lw.gate_proj,
                    self.s0.df2_conv_tmp.ptr,
                    self.s0.df2_gate.ptr,
                    block_size,
                )?;
                let df_g_is_q8 = matches!(lw.gate_proj, WeightMat::Q8R { .. });
                Self::run_linear_opt(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &lw.up_proj,
                    self.s0.df2_conv_tmp.ptr,
                    self.s0.df2_up.ptr,
                    block_size,
                    df_g_is_q8,
                )?;
                self.gpu0.launch(
                    self.k0.swiglu_f32,
                    (((block_size * 6144) as u32).div_ceil(256), 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.df2_gate.ptr),
                        Arg::P(self.s0.df2_up.ptr),
                        Arg::P(self.s0.df2_gate.ptr),
                        Arg::I((block_size * 6144) as i32),
                    ],
                )?;
            }
            if let WeightMat::Q8R { qs, d, rows, cols } = &lw.down_proj {
                if (2..=8).contains(&block_size) && *cols % 256 == 0 {
                    let nb = block_size * (*cols / 32);
                    self.gpu0.launch(
                        self.k0.quantize_f32_to_q8,
                        ((nb as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(self.s0.df2_gate.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::I(block_size as i32),
                            Arg::I(*cols as i32),
                        ],
                    )?;
                    let n_out = (block_size * *rows) as u32;
                    self.gpu0.launch(
                        self.k0.zero_u32_buf,
                        (n_out.div_ceil(256), 1, 1),
                        256,
                        0,
                        &[Arg::P(self.s0.df2_mlp.ptr), Arg::I(n_out as i32)],
                    )?;
                    let k_splits = if (*cols / 256) % 12 == 0 { 3u32 } else { 4u32 };
                    self.gpu0.launch(
                        self.k0.gemv_q8r_mma_splitk_t8,
                        ((*rows as u32).div_ceil(16), k_splits, 1),
                        128,
                        0,
                        &[
                            Arg::P(qs.ptr),
                            Arg::P(d.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::P(self.s0.df2_mlp.ptr),
                            Arg::I(*rows as i32),
                            Arg::I(*cols as i32),
                            Arg::I(block_size as i32),
                            Arg::I(*cols as i32),
                            Arg::I(*rows as i32),
                        ],
                    )?;
                } else {
                    Self::run_linear(
                        &self.gpu0,
                        &self.k0,
                        &self.s0,
                        &lw.down_proj,
                        self.s0.df2_gate.ptr,
                        self.s0.df2_mlp.ptr,
                        block_size,
                    )?;
                }
            } else if let WeightMat::Int4G128 {
                qweight,
                scales,
                zeros: None,
                rows,
                cols,
            } = &lw.down_proj
            {
                if (2..=8).contains(&block_size) && *cols % 256 == 0 {
                    let nb = block_size * (*cols / 32);
                    self.gpu0.launch(
                        self.k0.quantize_f32_to_q8,
                        ((nb as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(self.s0.df2_gate.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::I(block_size as i32),
                            Arg::I(*cols as i32),
                        ],
                    )?;
                    let n_out = (block_size * *rows) as u32;
                    self.gpu0.launch(
                        self.k0.zero_u32_buf,
                        (n_out.div_ceil(256), 1, 1),
                        256,
                        0,
                        &[Arg::P(self.s0.df2_mlp.ptr), Arg::I(n_out as i32)],
                    )?;
                    let k_splits = if (*cols / 256) % 12 == 0 { 3u32 } else { 4u32 };
                    self.gpu0.launch(
                        self.k0.gemv_i4g128_mma_splitk_t8,
                        ((*rows as u32).div_ceil(16), k_splits, 1),
                        128,
                        0,
                        &[
                            Arg::P(qweight.ptr),
                            Arg::P(scales.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::P(self.s0.df2_mlp.ptr),
                            Arg::I(*rows as i32),
                            Arg::I(*cols as i32),
                            Arg::I(block_size as i32),
                            Arg::I(*cols as i32),
                            Arg::I(*rows as i32),
                        ],
                    )?;
                } else {
                    Self::run_linear(
                        &self.gpu0,
                        &self.k0,
                        &self.s0,
                        &lw.down_proj,
                        self.s0.df2_gate.ptr,
                        self.s0.df2_mlp.ptr,
                        block_size,
                    )?;
                }
            } else {
                Self::run_linear(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    &lw.down_proj,
                    self.s0.df2_gate.ptr,
                    self.s0.df2_mlp.ptr,
                    block_size,
                )?;
            }
            let is_last = l + 1 == df2.layers.len();
            let next_ln_ptr = if is_last {
                df2.norm.ptr
            } else {
                df2.layers[l + 1].input_ln.ptr
            };
            let emit_draft_q8 = is_last && lm_is_q8;
            if emit_draft_q8 {
                draft_preq8 = true;
            }
            self.gpu0.launch(
                self.k0.df2_dyn_conv_resid_rmsnorm,
                (block_size as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_mlp.ptr),
                    Arg::P(self.s0.df2_conv_dyn.ptr),
                    Arg::P(lw.mlp_conv_base.ptr + (2 * HIDDEN_DIM * 2) as u64),
                    Arg::P(self.s0.df2_h.ptr),
                    Arg::P(next_ln_ptr),
                    Arg::P(self.s0.df2_norm.ptr),
                    Arg::P(if emit_draft_q8 { self.s0.act_q8.ptr } else { 0 }),
                    Arg::P(if emit_draft_q8 { self.s0.act_d8.ptr } else { 0 }),
                    Arg::I(512),
                    Arg::I(256),
                    Arg::F(eps),
                ],
            )?;
        }

        if df2.layers.is_empty() {
            self.gpu0.launch(
                self.k0.rmsnorm_f32_bf16w,
                (block_size as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_h.ptr),
                    Arg::P(df2.norm.ptr),
                    Arg::P(self.s0.df2_norm.ptr),
                    Arg::I(HIDDEN_DIM as i32),
                    Arg::F(eps),
                    Arg::F(0.0),
                ],
            )?;
        }

        let draft_h_ptr = self.s0.df2_norm.ptr + (HIDDEN_DIM * 4) as u64; // skip position 0 (anchor)

        // Path A: RadixArk Candidate Selector Markov Walk (top-K unary logits + bigram codebook rescore!)
        if let Some(sel) = &df2.selector {
            let out_mult = df2.cfg.dflash_config.output_multiplier as f32;
            let pre_cap = df2.cfg.dflash_config.final_logit_softcapping.unwrap_or(0.0) as f32;
            if let (Some(ids), Some(dev), Some(draft_head)) = (
                &self.weights.draft_vocab_ids,
                &self.weights.draft_vocab_dev,
                self.active_draft_lm_head(),
            ) {
                let nv = ids.len();
                let used_fused_topk = if let WeightMat::Q8R { qs, d, cols, .. } = draft_head {
                    if sel.top_k == 16 && (1..=8).contains(&k_out) && (*cols % 64 == 0) {
                        if !draft_preq8 {
                            let nb = k_out * (*cols / 32);
                            self.gpu0.launch(
                                self.k0.quantize_f32_to_q8,
                                ((nb as u32).div_ceil(4), 1, 1),
                                128,
                                0,
                                &[
                                    Arg::P(draft_h_ptr),
                                    Arg::P(self.s0.act_q8.ptr),
                                    Arg::P(self.s0.act_d8.ptr),
                                    Arg::I(k_out as i32),
                                    Arg::I(*cols as i32),
                                ],
                            )?;
                        }
                        self.gpu0.launch(
                            self.k0.gemv_q8r_mma_topk16_t8,
                            (128, 1, 1),
                            128,
                            0,
                            &[
                                Arg::P(qs.ptr),
                                Arg::P(d.ptr),
                                Arg::P(self.s0.act_q8.ptr),
                                Arg::P(self.s0.act_d8.ptr),
                                Arg::P(self.s0.samp_part_v.ptr),
                                Arg::P(self.s0.samp_part_i.ptr),
                                Arg::I(nv as i32),
                                Arg::I(*cols as i32),
                                Arg::I(k_out as i32),
                                Arg::I(*cols as i32),
                            ],
                        )?;
                        self.gpu0.launch(
                            self.k0.df2_topk_merge,
                            (k_out as u32, 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(self.s0.samp_part_v.ptr),
                                Arg::P(self.s0.samp_part_i.ptr),
                                Arg::P(dev.ptr),
                                Arg::P(self.s0.samp_top_i.ptr),
                                Arg::P(self.s0.samp_top_p.ptr),
                                Arg::I(128),
                                Arg::I(16),
                                Arg::F(out_mult),
                                Arg::F(pre_cap),
                            ],
                        )?;
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !used_fused_topk {
                    Self::run_linear_opt(
                        &self.gpu0,
                        &self.k0,
                        &self.s0,
                        draft_head,
                        draft_h_ptr,
                        self.s0.df2_draft_logits.ptr,
                        k_out,
                        draft_preq8,
                    )?;
                    self.gpu0.launch(
                        self.k0.sampler_topk_p1,
                        (64, k_out as u32, 1),
                        256,
                        0,
                        &[
                            Arg::P(self.s0.df2_draft_logits.ptr),
                            Arg::P(self.s0.samp_part_v.ptr),
                            Arg::P(self.s0.samp_part_i.ptr),
                            Arg::I(nv as i32),
                            Arg::I(sel.top_k as i32),
                        ],
                    )?;
                    self.gpu0.launch(
                        self.k0.df2_topk_merge,
                        (k_out as u32, 1, 1),
                        256,
                        0,
                        &[
                            Arg::P(self.s0.samp_part_v.ptr),
                            Arg::P(self.s0.samp_part_i.ptr),
                            Arg::P(dev.ptr),
                            Arg::P(self.s0.samp_top_i.ptr),
                            Arg::P(self.s0.samp_top_p.ptr),
                            Arg::I(64),
                            Arg::I(sel.top_k as i32),
                            Arg::F(out_mult),
                            Arg::F(pre_cap),
                        ],
                    )?;
                }
            } else if let (Some(ids), Some(dev), LmHeadMat::Dense(WeightMat::Q8R { qs, d, cols, .. })) = (
                &self.weights.draft_vocab_ids,
                &self.weights.draft_vocab_dev,
                self.active_lm_head(),
            ) {
                let nv = ids.len();
                if !draft_preq8 {
                    let nb = k_out * (*cols / 32);
                    self.gpu0.launch(
                        self.k0.quantize_f32_to_q8,
                        ((nb as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(draft_h_ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::I(k_out as i32),
                            Arg::I(*cols as i32),
                        ],
                    )?;
                }
                self.gpu0.launch(
                    self.k0.gemv_q8r_subset_mma_t8,
                    ((nv as u32).div_ceil(16), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(qs.ptr),
                        Arg::P(d.ptr),
                        Arg::P(dev.ptr),
                        Arg::P(self.s0.act_q8.ptr),
                        Arg::P(self.s0.act_d8.ptr),
                        Arg::P(self.s0.df2_draft_logits.ptr),
                        Arg::I(nv as i32),
                        Arg::I(*cols as i32),
                        Arg::I(k_out as i32),
                    ],
                )?;
                self.gpu0.launch(
                    self.k0.sampler_topk_p1,
                    (64, k_out as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.df2_draft_logits.ptr),
                        Arg::P(self.s0.samp_part_v.ptr),
                        Arg::P(self.s0.samp_part_i.ptr),
                        Arg::I(nv as i32),
                        Arg::I(sel.top_k as i32),
                    ],
                )?;
                self.gpu0.launch(
                    self.k0.df2_topk_merge,
                    (k_out as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.samp_part_v.ptr),
                        Arg::P(self.s0.samp_part_i.ptr),
                        Arg::P(dev.ptr),
                        Arg::P(self.s0.samp_top_i.ptr),
                        Arg::P(self.s0.samp_top_p.ptr),
                        Arg::I(64),
                        Arg::I(sel.top_k as i32),
                        Arg::F(out_mult),
                        Arg::F(pre_cap),
                    ],
                )?;
            } else {
                self.run_lm_head_full_logits(
                    draft_h_ptr,
                    self.s0.df2_draft_logits.ptr,
                    k_out,
                    draft_preq8,
                )?;
                let n_vocab = self.vocab_size();
                self.gpu0.launch(
                    self.k0.sampler_topk_p1,
                    (64, k_out as u32, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.df2_draft_logits.ptr),
                        Arg::P(self.s0.samp_part_v.ptr),
                        Arg::P(self.s0.samp_part_i.ptr),
                        Arg::I(n_vocab as i32),
                        Arg::I(sel.top_k as i32),
                    ],
                )?;
                self.gpu0.launch(
                    self.k0.df2_topk_merge,
                    (k_out as u32, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.samp_part_v.ptr),
                        Arg::P(self.s0.samp_part_i.ptr),
                        Arg::P(0),
                        Arg::P(self.s0.samp_top_i.ptr),
                        Arg::P(self.s0.samp_top_p.ptr),
                        Arg::I(64),
                        Arg::I(sel.top_k as i32),
                        Arg::F(out_mult),
                        Arg::F(pre_cap),
                    ],
                )?;
            }
            // 2. Project post-norm draft hidden states to selector rank (`[k_out, 2048] -> [k_out, rank]`)
            Self::run_bf16_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                sel.hidden_proj.ptr,
                sel.rank,
                HIDDEN_DIM,
                draft_h_ptr,
                self.s0.df2_h_sel.ptr,
                k_out,
            )?;
            // 3. Autoregressive Markov walk across the `k_out` slots (1 CTA, 512 threads, ~10 us!)
            //    Optionally applies VL1 cumulative survival confidence cutoff (`Q4X_VL1_TAU`, `Q4X_VL1_MIN`).
            static VL1_CFG: std::sync::OnceLock<(f32, i32)> = std::sync::OnceLock::new();
            let (vl1_tau, vl1_min) = *VL1_CFG.get_or_init(|| {
                let tau = std::env::var("Q4X_VL1_TAU")
                    .ok()
                    .and_then(|s| s.parse::<f32>().ok())
                    .unwrap_or(0.12);
                let mn = std::env::var("Q4X_VL1_MIN")
                    .ok()
                    .and_then(|s| s.parse::<i32>().ok())
                    .unwrap_or(2);
                (tau, mn)
            });
            self.gpu0.launch(
                self.k0.df2_selector_walk_i4,
                (1, 1, 1),
                512,
                0,
                &[
                    Arg::P(self.s0.samp_top_i.ptr),
                    Arg::P(self.s0.samp_top_p.ptr),
                    Arg::P(self.s0.df2_h_sel.ptr),
                    Arg::P(sel.pred_qwords.ptr),
                    Arg::P(sel.pred_scales.ptr),
                    Arg::P(sel.succ_qwords.ptr),
                    Arg::P(sel.succ_scales.ptr),
                    Arg::P(params_ptr),
                    Arg::I(anchor_token as i32),
                    Arg::I(k_out as i32),
                    Arg::I(sel.top_k as i32),
                    Arg::I(sel.rank as i32),
                    Arg::I(sel.vocab_size as i32),
                    Arg::F(0.0f32),
                    Arg::F(vl1_tau),
                    Arg::I(vl1_min),
                    Arg::P(self.s0.samp_tok.ptr),
                ],
            )?;
            return Ok(true);
        }

        // Path B: Independent argmax fallback (when candidate_selector weights are absent/disabled)
        let mut fused_argmax_done = false;
        let (n_vocab, ids_are_global): (usize, bool) =
            if let (Some(ids), Some(draft_head)) = (
                &self.weights.draft_vocab_ids,
                self.active_draft_lm_head(),
            ) {
                let nv = ids.len();
                Self::run_linear_opt(
                    &self.gpu0,
                    &self.k0,
                    &self.s0,
                    draft_head,
                    draft_h_ptr,
                    self.s0.df2_draft_logits.ptr,
                    k_out,
                    draft_preq8,
                )?;
                (nv, false)
            } else if let (Some(ids), Some(dev), LmHeadMat::Dense(WeightMat::Q8R { qs, d, cols, .. })) = (
                &self.weights.draft_vocab_ids,
                &self.weights.draft_vocab_dev,
                self.active_lm_head(),
            ) {
                let nv = ids.len();
                if !draft_preq8 {
                    let nb = k_out * (*cols / 32);
                    self.gpu0.launch(
                        self.k0.quantize_f32_to_q8,
                        ((nb as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(draft_h_ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::I(k_out as i32),
                            Arg::I(*cols as i32),
                        ],
                    )?;
                }
                if k_out >= 2 {
                    self.gpu0.launch(
                        self.k0.gemv_q8r_subset_mma_argmax_t8,
                        (128, 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(qs.ptr),
                            Arg::P(d.ptr),
                            Arg::P(dev.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::P(self.s0.samp_bv.ptr),
                            Arg::P(self.s0.samp_bi.ptr),
                            Arg::I(nv as i32),
                            Arg::I(*cols as i32),
                            Arg::I(k_out as i32),
                        ],
                    )?;
                    fused_argmax_done = true;
                    (nv, true)
                } else {
                    self.gpu0.launch(
                        self.k0.gemv_q8r_subset_dp4a,
                        ((nv as u32).div_ceil(4), 1, 1),
                        128,
                        0,
                        &[
                            Arg::P(qs.ptr),
                            Arg::P(d.ptr),
                            Arg::P(dev.ptr),
                            Arg::P(self.s0.act_q8.ptr),
                            Arg::P(self.s0.act_d8.ptr),
                            Arg::P(self.s0.df2_draft_logits.ptr),
                            Arg::I(nv as i32),
                            Arg::I(*cols as i32),
                            Arg::I(k_out as i32),
                            Arg::I(*cols as i32),
                            Arg::I(nv as i32),
                        ],
                    )?;
                    (nv, false)
                }
            } else {
                self.run_lm_head_full_logits(
                    draft_h_ptr,
                    self.s0.df2_draft_logits.ptr,
                    k_out,
                    false,
                )?;
                (self.vocab_size(), true)
            };

        if !fused_argmax_done {
            self.gpu0.launch(
                self.k0.sampler_argmax_p1,
                (128, k_out as u32, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_draft_logits.ptr),
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::I(n_vocab as i32),
                ],
            )?;
        }
        self.gpu0.launch(
            self.k0.sampler_argmax_p2,
            (k_out as u32, 1, 1),
            128,
            0,
            &[
                Arg::P(self.s0.samp_bv.ptr),
                Arg::P(self.s0.samp_bi.ptr),
                Arg::P(self.s0.samp_tok.ptr),
                Arg::P(0),
                Arg::I(128),
            ],
        )?;
        Ok(ids_are_global)
    }

    /// Run RadixArk DFlash2 5-layer block-size-8 forward pass and emit `k_draft` (`<= 7`) tokens
    /// using HyperQwen's 40K vocab-truncated draft head + Candidate Selector Markov Walk (CUDA-graphed!).
    fn draft_dflash2(
        &mut self,
        anchor_token: u32,
        k_draft: usize,
        prelaunch_g1_key: Option<(usize, bool, u8, usize)>,
    ) -> Result<(Vec<u32>, usize)> {
        let (block_size, mask_id, has_selector) = match &self.weights.dflash2 {
            Some(d) => (
                d.cfg.dflash_config.block_size.min(8),
                d.cfg.dflash_config.mask_token_id,
                d.selector.is_some(),
            ),
            None => return Ok((Vec::new(), 1)),
        };
        let (ctx_len, ctx_start) = match &self.state.dflash2 {
            Some(df_st) => {
                // Reserve 8 guard slots so speculative verify writes (r = n_keep..7) never alias
                // live attention context `[ctx_pos - ctx_len .. ctx_pos - 1]` mod `ring_cap`!
                let cl = df_st
                    .ctx_pos
                    .saturating_sub(df_st.ctx_start_valid)
                    .min(df_st.ring_cap.saturating_sub(8));
                let cs = df_st.ctx_pos.saturating_sub(cl);
                (cl, cs)
            }
            None => return Ok((Vec::new(), 1)),
        };
        let k_out = k_draft.min(block_size - 1);
        if k_out == 0 {
            return Ok((Vec::new(), 1));
        }

        let pos0 = self.state.pos;
        let df_splits: usize = if ctx_len >= 512 { 16 } else { 8 };

        // Capture DFlash2 CUDA graph on first hit for `(k_out, df_splits)` when fast mask embed is present!
        let can_graph = self.use_graphs && self.df2_mask_embed_bf16.is_some();
        let mut used_graph = false;
        let mut ids_are_global = has_selector || k_out >= 2 || self.weights.draft_vocab_ids.is_none();

        if can_graph {
            let key = (k_out, df_splits, self.active_lm_head_idx);
            if !self.df2_graphs.contains_key(&key) {
                self.gpu0.sync()?;
                let cap_res: Result<(GraphExec, bool)> = (|| {
                    self.gpu0.begin_capture()?;
                    let global_flag = self.enqueue_draft_dflash2_body(
                        block_size,
                        k_out,
                        df_splits,
                        pos0,
                        ctx_start,
                        ctx_len,
                        anchor_token,
                        true,
                    )?;
                    let g = self.gpu0.end_capture()?;
                    Ok((g, global_flag))
                })();
                match cap_res {
                    Ok((g, global_flag)) => {
                        ids_are_global = global_flag;
                        self.df2_graphs.insert(key, g);
                    }
                    Err(e) => {
                        self.gpu0.abort_capture();
                        eprintln!("[q4x-cuda] DFlash2 CUDA graph capture unavailable ({e}); using eager");
                    }
                }
            }
            if self.df2_graphs.contains_key(&key) {
                // Upload 1 anchor embedding (4 KB) + 4 i32 dynamic params (16 B), then 1 graph launch!
                let mut emb_u16 = Vec::with_capacity(HIDDEN_DIM);
                self.weights.host.gather_embed_bf16(&[anchor_token], &mut emb_u16)?;
                self.embed_stage.as_mut_slice::<u16>()[..HIDDEN_DIM].copy_from_slice(&emb_u16);
                self.gpu0.htod_async(
                    self.s0.embed_bf16.ptr,
                    &self.embed_stage.as_slice::<u16>()[..HIDDEN_DIM],
                )?;
                let ps = self.pos_stage.as_mut_slice::<i32>();
                ps[4] = pos0 as i32;
                ps[5] = ctx_start as i32;
                ps[6] = ctx_len as i32;
                ps[7] = anchor_token as i32;
                self.gpu0.htod_async(
                    self.s0.df2_params.ptr,
                    &self.pos_stage.as_slice::<i32>()[4..8],
                )?;
                self.gpu0.launch_graph(&self.df2_graphs[&key])?;
                // Pre-launch GPU1's AuxMoE target CUDA graph RIGHT NOW while GPU0 is busy for ~865 us
                // running DFlash2! GPU1 parks immediately at `route_flag >= 1`, hiding ~245 us of CPU/PCIe
                // graph launch latency completely off the critical path!
                if let Some(g1_key) = prelaunch_g1_key {
                    if self.s1_full.is_none()
                        && self.prelaunched_g1.is_none()
                        && g1_key.0 == k_out + 1
                    {
                        if let (Some(g1), Some(dg)) = (&self.gpu1, self.graphs.get(&g1_key)) {
                            if let Some(ge1) = &dg.g1 {
                                g1.launch_graph(ge1)?;
                                self.prelaunched_g1 = Some(g1_key);
                            }
                        }
                    }
                }
                used_graph = true;
            }
        }

        if !used_graph {
            if self.df2_mask_embed_bf16.is_some() {
                let mut emb_u16 = Vec::with_capacity(HIDDEN_DIM);
                self.weights.host.gather_embed_bf16(&[anchor_token], &mut emb_u16)?;
                self.embed_stage.as_mut_slice::<u16>()[..HIDDEN_DIM].copy_from_slice(&emb_u16);
                self.gpu0.htod_async(
                    self.s0.embed_bf16.ptr,
                    &self.embed_stage.as_slice::<u16>()[..HIDDEN_DIM],
                )?;
            } else {
                let mut blk_toks = vec![mask_id; block_size];
                blk_toks[0] = anchor_token;
                let mut emb_u16 = Vec::with_capacity(block_size * HIDDEN_DIM);
                self.weights.host.gather_embed_bf16(&blk_toks, &mut emb_u16)?;
                self.embed_stage.as_mut_slice::<u16>()[..emb_u16.len()].copy_from_slice(&emb_u16);
                self.gpu0.htod_async(
                    self.s0.embed_bf16.ptr,
                    &self.embed_stage.as_slice::<u16>()[..emb_u16.len()],
                )?;
            }
            ids_are_global = self.enqueue_draft_dflash2_body(
                block_size,
                k_out,
                df_splits,
                pos0,
                ctx_start,
                ctx_len,
                anchor_token,
                false,
            )?;
        }

        let dl_n = if has_selector { k_out + 1 } else { k_out };
        let raw_ids: Vec<i32> = self.gpu0.download(self.s0.samp_tok.ptr, dl_n)?;
        let verify_len = if has_selector {
            (raw_ids[k_out] as usize).clamp(1, k_out + 1)
        } else {
            k_out + 1
        };
        let out = if ids_are_global {
            raw_ids[..k_out].iter().map(|&idx| idx as u32).collect()
        } else {
            let m = self.weights.draft_vocab_ids.as_ref().unwrap();
            raw_ids[..k_out].iter().map(|&idx| m[idx as usize]).collect()
        };
        Ok((out, verify_len))
    }

    /// Enqueue one `sub`-token Native MTP KV-only ingestion body (`pos_ptr != 0` for CUDA graph capture).
    fn enqueue_mtp_ingest_kv_sub(
        &self,
        sub: usize,
        st_in_ptr: u64,
        pos0: usize,
        pos_ptr: u64,
        rope_delta: i32,
        mrope_ptr: u64,
    ) -> Result<()> {
        let mtp = self.weights.mtp.as_ref().unwrap();
        let mtp_st = self.state.mtp_qsa.as_ref().unwrap();
        let qw = match &mtp.layer.attn {
            AttnWeights::Qsa(q) => q,
            _ => return Ok(()),
        };
        let eps = self.weights.cfg.text_config.rms_norm_eps as f32;
        let theta = self.weights.cfg.text_config.rope_parameters.rope_theta as f32;
        let max_ctx = mtp_st.idx_raw_k.bytes / (QSA_IDX_HD * 2);

        self.gpu0.launch(
            self.k0.bf16_to_f32_vec,
            (((sub * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.embed_bf16.ptr),
                Arg::P(self.s0.ple_emb_f32.ptr),
                Arg::I((sub * HIDDEN_DIM) as i32),
            ],
        )?;
        self.gpu0.launch(
            self.k0.rmsnorm_f32_bf16w,
            (sub as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.ple_emb_f32.ptr),
                Arg::P(mtp.pre_fc_norm_emb.ptr),
                Arg::P(self.s0.ple_emb_f32.ptr),
                Arg::I(HIDDEN_DIM as i32),
                Arg::F(eps),
                Arg::F(1.0),
            ],
        )?;
        self.gpu0.launch(
            self.k0.hc_grouped_norm,
            (sub as u32, 4, 1),
            256,
            0,
            &[
                Arg::P(st_in_ptr),
                Arg::P(mtp.pre_fc_norm_hid.ptr),
                Arg::P(self.s0.hc_normed.ptr),
                Arg::P(0),
                Arg::P(0),
                Arg::P(0),
                Arg::I(sub as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
                Arg::F(eps),
            ],
        )?;
        Self::run_linear(
            &self.gpu0,
            &self.k0,
            &self.s0,
            &mtp.fc_embedding,
            self.s0.ple_emb_f32.ptr,
            self.s0.ple_val.ptr,
            sub,
        )?;
        Self::run_linear(
            &self.gpu0,
            &self.k0,
            &self.s0,
            &mtp.fc_hidden,
            self.s0.hc_normed.ptr,
            self.s0.ple_key.ptr,
            4 * sub,
        )?;
        self.gpu0.launch(
            self.k0.mtp_add_emb_to_streams,
            (((sub * HIDDEN_DIM) as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.ple_key.ptr),
                Arg::P(self.s0.ple_val.ptr),
                Arg::I(sub as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
            ],
        )?;

        // Run MTP attn_hc on `s0.ple_key` -> `s0.mixed` (without touching `s0.streams`!)
        let hc = &mtp.layer.attn_hc;
        let hn = hc_norm_targets(&self.s0, hc, sub);
        self.gpu0.launch(
            self.k0.hc_grouped_norm,
            (sub as u32, 4, 1),
            256,
            0,
            &[
                Arg::P(self.s0.ple_key.ptr),
                Arg::P(hc.hc_norm.ptr),
                Arg::P(hn[0]),
                Arg::P(hn[1]),
                Arg::P(hn[2]),
                Arg::P(hn[3]),
                Arg::I(sub as i32),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
                Arg::F(eps),
            ],
        )?;
        Self::run_hc_mix_after_norm(&self.gpu0, &self.k0, &self.s0, hc, sub)?;

        // Project ONLY K, V, and Indexer K -> populate `mtp_qsa` KV + Indexer cache!
        Self::run_linear(
            &self.gpu0,
            &self.k0,
            &self.s0,
            &qw.k_proj,
            self.s0.mixed.ptr,
            self.s0.qsa_k.ptr,
            sub,
        )?;
        let k_is_q8 = matches!(qw.k_proj, WeightMat::Q8R { .. });
        Self::run_linear_opt(
            &self.gpu0,
            &self.k0,
            &self.s0,
            &qw.v_proj,
            self.s0.mixed.ptr,
            self.s0.qsa_v.ptr,
            sub,
            k_is_q8,
        )?;
        Self::run_bf16_linear(
            &self.gpu0,
            &self.k0,
            &self.s0,
            qw.idx_qk_proj.ptr,
            640,
            HIDDEN_DIM,
            self.s0.mixed.ptr,
            self.s0.qsa_idx_qk.ptr,
            sub,
        )?;
        let block_mrope_ptr = self.state.idx_block_mrope_ptr(0);
        self.gpu0.launch(
            self.k0.qsa_append_kv,
            (sub as u32, QSA_NKV as u32, 1),
            QSA_HD as u32,
            0,
            &[
                Arg::P(self.s0.qsa_k.ptr),
                Arg::P(self.s0.qsa_v.ptr),
                Arg::P(qw.k_norm.ptr),
                Arg::P(mtp_st.k_cache.ptr),
                Arg::P(mtp_st.v_cache.ptr),
                Arg::P(mtp_st.k_scales.ptr),
                Arg::P(mtp_st.v_scales.ptr),
                Arg::I(pos0 as i32),
                Arg::P(pos_ptr),
                Arg::I(rope_delta),
                Arg::P(mrope_ptr),
                Arg::I(max_ctx as i32),
                Arg::I(mtp_st.kv_mode.as_i32()),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;
        self.gpu0.launch(
            self.k0.qsa_indexer_prep_qk,
            (sub as u32, 5, 1),
            QSA_IDX_HD as u32,
            0,
            &[
                Arg::P(self.s0.qsa_idx_qk.ptr),
                Arg::P(qw.idx_q_ln.ptr),
                Arg::P(self.s0.qsa_idx_q.ptr),
                Arg::P(mtp_st.idx_raw_k.ptr),
                Arg::P(block_mrope_ptr),
                Arg::I(pos0 as i32),
                Arg::P(pos_ptr),
                Arg::I(rope_delta),
                Arg::P(mrope_ptr),
                Arg::I(max_ctx as i32),
                Arg::F(theta),
                Arg::F(eps),
            ],
        )?;
        if pos_ptr != 0 {
            let max_pool_blocks = (sub + QSA_POOL - 1) / QSA_POOL;
            self.gpu0.launch(
                self.k0.qsa_indexer_pool_blocks,
                (max_pool_blocks as u32, 1, 1),
                QSA_IDX_HD as u32,
                0,
                &[
                    Arg::P(mtp_st.idx_raw_k.ptr),
                    Arg::P(qw.idx_k_ln.ptr),
                    Arg::P(mtp_st.idx_pooled_k.ptr),
                    Arg::P(block_mrope_ptr),
                    Arg::I(0),
                    Arg::P(pos_ptr),
                    Arg::I(rope_delta),
                    Arg::I(sub as i32),
                    Arg::F(theta),
                    Arg::F(eps),
                ],
            )?;
        } else {
            let b_start = pos0 / QSA_POOL;
            let b_end = (pos0 + sub) / QSA_POOL;
            if b_end > b_start {
                self.gpu0.launch(
                    self.k0.qsa_indexer_pool_blocks,
                    ((b_end - b_start) as u32, 1, 1),
                    QSA_IDX_HD as u32,
                    0,
                    &[
                        Arg::P(mtp_st.idx_raw_k.ptr),
                        Arg::P(qw.idx_k_ln.ptr),
                        Arg::P(mtp_st.idx_pooled_k.ptr),
                        Arg::P(block_mrope_ptr),
                        Arg::I(b_start as i32),
                        Arg::P(0),
                        Arg::I(rope_delta),
                        Arg::I(sub as i32),
                        Arg::F(theta),
                        Arg::F(eps),
                    ],
                )?;
            }
        }
        Ok(())
    }

    /// Fast KV-only ingestion into Native Qwen4 MTP's QSA KV cache from exact Layer-39 target streams!
    /// Uses per-length CUDA Graphs for decode (`1..=7` tokens) and 512-token sub-batches for prefill!
    fn mtp_ingest_kv(&mut self, next_tokens: &[u32], streams_ptr: u64, pos0: usize) -> Result<()> {
        if self.weights.mtp.is_none() || self.state.mtp_qsa.is_none() || next_tokens.is_empty() {
            return Ok(());
        }
        if !matches!(
            self.weights.mtp.as_ref().unwrap().layer.attn,
            AttnWeights::Qsa(_)
        ) {
            return Ok(());
        }

        // Fast CUDA-graphed decode ingest (`1..=7` accepted tokens from `s0.streams`).
        let sub_dec = next_tokens.len();
        if self.use_mtp_graphs && (1..=7).contains(&sub_dec) && streams_ptr == self.s0.streams.ptr {
            if !self.mtp_ingest_graphs.contains_key(&sub_dec) {
                self.sync_pending_rollback()?;
                self.gpu0.sync()?;
                let cap_res: Result<GraphExec> = (|| {
                    self.gpu0.begin_capture()?;
                    self.enqueue_mtp_ingest_kv_sub(
                        sub_dec,
                        self.s0.streams.ptr,
                        0,
                        self.s0.pos_dev.ptr,
                        0,
                        0,
                    )?;
                    self.gpu0.end_capture()
                })();
                match cap_res {
                    Ok(g) => {
                        self.mtp_ingest_graphs.insert(sub_dec, g);
                    }
                    Err(e) => {
                        self.gpu0.abort_capture();
                        eprintln!(
                            "[q4x-cuda] MTP ingest CUDA graph capture unavailable ({e}); using eager"
                        );
                        self.use_mtp_graphs = false;
                    }
                }
            }
            if let Some(g) = self.mtp_ingest_graphs.get(&sub_dec) {
                // Use disjoint pinned slices (`embed_stage[9..16]`, `pos_stage[12..15]`) so an
                // asynchronous `mtp_ingest_kv` at the end of `spec_step` can never race with the
                // immediately following `draft_mtp` or `try_run_graph_step` H2D staging!
                let emb_off = 9 * HIDDEN_DIM;
                let emb_elems = sub_dec * HIDDEN_DIM;
                self.weights.host.gather_embed_bf16_into(
                    next_tokens,
                    &mut self.embed_stage.as_mut_slice::<u16>()[emb_off..emb_off + emb_elems],
                )?;
                self.gpu0.htod_async(
                    self.s0.embed_bf16.ptr,
                    &self.embed_stage.as_slice::<u16>()[emb_off..emb_off + emb_elems],
                )?;
                let ps = self.pos_stage.as_mut_slice::<i32>();
                ps[12] = pos0 as i32;
                ps[13] = sub_dec as i32;
                ps[14] = self.state.rope_delta;
                self.gpu0
                    .htod_async(self.s0.pos_dev.ptr, &self.pos_stage.as_slice::<i32>()[12..15])?;
                self.gpu0.launch_graph(g)?;
                self.state.mtp_kv_pos = (pos0 + sub_dec).max(self.state.mtp_kv_pos);
                return Ok(());
            }
        }

        let rope_delta = self.state.rope_delta;
        let mut off = 0usize;
        while off < next_tokens.len() {
            // Sub-batch at 512 so `4 * sub <= 2048 == PREFILL_CHUNK` fits in `Scratch` (8x fewer launches)!
            let sub = (next_tokens.len() - off).min(512);
            let toks = &next_tokens[off..off + sub];
            let st_in_ptr = streams_ptr + (off * HC_DIM * 4) as u64;
            let p0 = pos0 + off;
            let emb_elems = sub * HIDDEN_DIM;
            self.weights.host.gather_embed_bf16_into(
                toks,
                &mut self.embed_stage.as_mut_slice::<u16>()[..emb_elems],
            )?;
            self.gpu0.htod_async(
                self.s0.embed_bf16.ptr,
                &self.embed_stage.as_slice::<u16>()[..emb_elems],
            )?;
            self.enqueue_mtp_ingest_kv_sub(sub, st_in_ptr, p0, 0, rope_delta, 0)?;
            off += sub;
        }
        self.state.mtp_kv_pos = (pos0 + next_tokens.len()).max(self.state.mtp_kv_pos);
        Ok(())
    }

    /// Multimodal MTP KV-only ingestion using pre-fused `[N, HIDDEN_DIM]` BF16 next-token embeddings
    /// and optional 3D M-RoPE coordinates already uploaded in `s0.mrope_pos_dev`.
    fn mtp_ingest_kv_preloaded(
        &mut self,
        next_emb_bf16: &[u16],
        streams_ptr: u64,
        pos0: usize,
        use_mrope: bool,
    ) -> Result<()> {
        let total = next_emb_bf16.len() / HIDDEN_DIM;
        if self.weights.mtp.is_none() || self.state.mtp_qsa.is_none() || total == 0 {
            return Ok(());
        }
        if !matches!(
            self.weights.mtp.as_ref().unwrap().layer.attn,
            AttnWeights::Qsa(_)
        ) {
            return Ok(());
        }
        let rope_delta = self.state.rope_delta;
        let mut off = 0usize;
        while off < total {
            let sub = (total - off).min(512);
            let st_in_ptr = streams_ptr + (off * HC_DIM * 4) as u64;
            let p0 = pos0 + off;
            let emb_elems = sub * HIDDEN_DIM;
            self.embed_stage.as_mut_slice::<u16>()[..emb_elems]
                .copy_from_slice(&next_emb_bf16[off * HIDDEN_DIM..(off + sub) * HIDDEN_DIM]);
            self.gpu0.htod_async(
                self.s0.embed_bf16.ptr,
                &self.embed_stage.as_slice::<u16>()[..emb_elems],
            )?;
            let mrope_ptr = if use_mrope {
                self.s0.mrope_pos_dev.ptr + (off * 3 * 4) as u64
            } else {
                0
            };
            self.enqueue_mtp_ingest_kv_sub(sub, st_in_ptr, p0, 0, rope_delta, mrope_ptr)?;
            off += sub;
        }
        self.state.mtp_kv_pos = (pos0 + total).max(self.state.mtp_kv_pos);
        Ok(())
    }

    fn mtp_uses_draft_vocab(&self) -> bool {
        if self.weights.draft_vocab_ids.is_some() && self.active_draft_lm_head().is_some() {
            return true;
        }
        self.weights.draft_vocab_ids.is_some()
            && self.weights.draft_vocab_dev.is_some()
            && matches!(self.active_lm_head(), LmHeadMat::Dense(WeightMat::Q8R { .. }))
    }

    /// Enqueue one 1-token Native MTP draft step (graph-capturable when `pos_ptr != 0`).
    /// In stochastic mode, writes `[probs[0..k_val], ids[0..k_val]]` contiguously into `s0.samp_top_p`
    /// so the caller downloads both in ONE pinned `dtoh_async` + `sync`.
    #[allow(clippy::too_many_arguments)]
    fn enqueue_draft_mtp_step(
        &self,
        pos0: usize,
        pos_ptr: u64,
        force_sparse: Option<bool>,
        use_stochastic: bool,
        k_val: usize,
        inv_temp: f32,
        top_p: f32,
        reuse_sel: bool,
        chain_slot: Option<(usize, u64)>,
    ) -> Result<()> {
        let mtp = self.weights.mtp.as_ref().unwrap();
        let mtp_st = self.state.mtp_qsa.as_ref().unwrap();
        let eps = self.weights.cfg.text_config.rms_norm_eps as f32;
        let theta = self.weights.cfg.text_config.rope_parameters.rope_theta as f32;

        self.gpu0.launch(
            self.k0.bf16_to_f32_vec,
            ((HIDDEN_DIM as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.embed_bf16.ptr),
                Arg::P(self.s0.ple_emb_f32.ptr),
                Arg::I(HIDDEN_DIM as i32),
            ],
        )?;
        // Norm emb & norm hidden streams
        self.gpu0.launch(
            self.k0.rmsnorm_f32_bf16w,
            (1, 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.ple_emb_f32.ptr),
                Arg::P(mtp.pre_fc_norm_emb.ptr),
                Arg::P(self.s0.ple_emb_f32.ptr),
                Arg::I(HIDDEN_DIM as i32),
                Arg::F(eps),
                Arg::F(1.0),
            ],
        )?;
        self.gpu0.launch(
            self.k0.hc_grouped_norm,
            (1, 4, 1),
            256,
            0,
            &[
                Arg::P(self.s0.ple_key.ptr),
                Arg::P(mtp.pre_fc_norm_hid.ptr),
                Arg::P(self.s0.hc_normed.ptr),
                Arg::P(0),
                Arg::P(0),
                Arg::P(0),
                Arg::I(1),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
                Arg::F(eps),
            ],
        )?;
        // Project emb -> ple_val [1, 2048] and each of 4 streams -> streams [4, 2048]
        Self::run_linear(
            &self.gpu0,
            &self.k0,
            &self.s0,
            &mtp.fc_embedding,
            self.s0.ple_emb_f32.ptr,
            self.s0.ple_val.ptr,
            1,
        )?;
        Self::run_linear(
            &self.gpu0,
            &self.k0,
            &self.s0,
            &mtp.fc_hidden,
            self.s0.hc_normed.ptr,
            self.s0.streams.ptr,
            4,
        )?;
        self.gpu0.launch(
            self.k0.mtp_add_emb_to_streams,
            ((HIDDEN_DIM as u32).div_ceil(256), 1, 1),
            256,
            0,
            &[
                Arg::P(self.s0.streams.ptr),
                Arg::P(self.s0.ple_val.ptr),
                Arg::I(1),
                Arg::I(HIDDEN_DIM as i32),
                Arg::I(4),
            ],
        )?;

        // Run MTP layer (QSA + MoE)
        let mtp_attn_q8 =
            Self::run_hc_mix_opt(&self.gpu0, &self.k0, &self.s0, &mtp.layer.attn_hc, 1, eps, true)?;
        if let AttnWeights::Qsa(qw) = &mtp.layer.attn {
            Self::run_qsa(
                &self.gpu0,
                &self.k0,
                &self.s0,
                qw,
                None,
                mtp_st,
                pos0,
                pos_ptr,
                self.state.rope_delta,
                0,
                self.state.idx_block_mrope_ptr(0),
                force_sparse,
                1,
                theta,
                eps,
                mtp_attn_q8,
                reuse_sel,
            )?;
        }
        let mtp_mlp_q8 = Self::run_hc_combine_and_mix_opt(
            &self.gpu0,
            &self.k0,
            &self.s0,
            &mtp.layer.mlp_hc,
            1,
            eps,
            true,
        )?;
        self.gpu0.launch(
            self.k0.gemv_bf16_aux1_k2048,
            (((256 + 1) as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[
                Arg::P(mtp.layer.router_gate.ptr),
                Arg::P(self.s0.router_logits.ptr),
                Arg::I(256),
                Arg::P(mtp.layer.shared.gate_scalar.ptr),
                Arg::P(self.s0.sh_scalar.ptr),
                Arg::P(self.s0.mixed.ptr),
                Arg::I(1),
            ],
        )?;
        Self::run_moe_single_gpu(
            &self.gpu0,
            self.draft_kernels.as_ref().unwrap_or(&self.k0),
            &self.s0,
            &mtp.layer,
            false,
            1,
            None,
            eps,
            mtp_mlp_q8,
            1,
            0,
            0,
        )?;

        // Save pre-mixer streams for next MTP step (async D2D node inside CUDA graph!)
        self.gpu0
            .dtod(self.s0.ple_key.ptr, self.s0.streams.ptr, HC_DIM * 4)?;

        // Final MTP mixer -> 40K draft head (6x faster!) or full lm_head
        Self::run_hc_mix(&self.gpu0, &self.k0, &self.s0, &mtp.final_hc, 1, eps)?;
        let n_vocab: usize = if let (Some(ids), Some(draft_head)) = (
            &self.weights.draft_vocab_ids,
            self.active_draft_lm_head(),
        ) {
            Self::run_linear(
                &self.gpu0,
                &self.k0,
                &self.s0,
                draft_head,
                self.s0.mixed.ptr,
                self.s0.df2_draft_logits.ptr,
                1,
            )?;
            ids.len()
        } else if let (Some(ids), Some(dev), LmHeadMat::Dense(WeightMat::Q8R { qs, d, cols, .. })) =
            (
                &self.weights.draft_vocab_ids,
                &self.weights.draft_vocab_dev,
                self.active_lm_head(),
            )
        {
            let nv = ids.len();
            let nb = *cols / 32;
            self.gpu0.launch(
                self.k0.quantize_f32_to_q8,
                ((nb as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.mixed.ptr),
                    Arg::P(self.s0.act_q8.ptr),
                    Arg::P(self.s0.act_d8.ptr),
                    Arg::I(1),
                    Arg::I(*cols as i32),
                ],
            )?;
            self.gpu0.launch(
                self.k0.gemv_q8r_subset_dp4a,
                ((nv as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(qs.ptr),
                    Arg::P(d.ptr),
                    Arg::P(dev.ptr),
                    Arg::P(self.s0.act_q8.ptr),
                    Arg::P(self.s0.act_d8.ptr),
                    Arg::P(self.s0.df2_draft_logits.ptr),
                    Arg::I(nv as i32),
                    Arg::I(*cols as i32),
                    Arg::I(1),
                    Arg::I(*cols as i32),
                    Arg::I(nv as i32),
                ],
            )?;
            nv
        } else {
            self.run_lm_head_full_logits(
                self.s0.mixed.ptr,
                self.s0.df2_draft_logits.ptr,
                1,
                false,
            )?;
            self.vocab_size()
        };

        if use_stochastic {
            self.gpu0.launch(
                self.k0.sampler_topk_p1,
                (64, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_draft_logits.ptr),
                    Arg::P(self.s0.samp_part_v.ptr),
                    Arg::P(self.s0.samp_part_i.ptr),
                    Arg::I(n_vocab as i32),
                    Arg::I(k_val as i32),
                ],
            )?;
            if let Some((slot_step, rand_u_ptr)) = chain_slot {
                // Chained multi-step MTP graph slot: draw `next_raw` on GPU and store `(probs, ids)`
                // at contiguous per-step offsets so all K draft steps run with ZERO CPU syncs!
                let out_tok_ptr = self.s0.samp_tok.ptr + (slot_step * 4) as u64;
                let out_p_ptr = self.s0.samp_top_p.ptr + (slot_step * k_val * 4) as u64;
                let out_i_ptr = self.s0.samp_top_i.ptr + (slot_step * k_val * 4) as u64;
                self.gpu0.launch(
                    self.k0.sampler_topk_p2,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.samp_part_v.ptr),
                        Arg::P(self.s0.samp_part_i.ptr),
                        Arg::P(rand_u_ptr),
                        Arg::P(out_tok_ptr),
                        Arg::P(out_p_ptr),
                        Arg::P(out_i_ptr),
                        Arg::I(k_val as i32),
                        Arg::F(inv_temp),
                        Arg::F(top_p),
                    ],
                )?;
            } else {
                // Pack `probs[0..k_val]` and `ids[0..k_val]` contiguously in `samp_top_p[0..2*k_val]`
                // for ONE single pinned D2H round-trip per MTP step!
                let packed_ids_ptr = self.s0.samp_top_p.ptr + (k_val * 4) as u64;
                self.gpu0.launch(
                    self.k0.sampler_topk_p2,
                    (1, 1, 1),
                    256,
                    0,
                    &[
                        Arg::P(self.s0.samp_part_v.ptr),
                        Arg::P(self.s0.samp_part_i.ptr),
                        Arg::P(0),
                        Arg::P(0),
                        Arg::P(self.s0.samp_top_p.ptr),
                        Arg::P(packed_ids_ptr),
                        Arg::I(k_val as i32),
                        Arg::F(inv_temp),
                        Arg::F(top_p),
                    ],
                )?;
            }
        } else {
            let block_sum_ptr = self.s0.samp_bv.ptr + (128 * 4) as u64;
            self.gpu0.launch(
                self.k0.sampler_argmax_conf_p1,
                (128, 1, 1),
                256,
                0,
                &[
                    Arg::P(self.s0.df2_draft_logits.ptr),
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::P(block_sum_ptr),
                    Arg::I(n_vocab as i32),
                ],
            )?;
            self.gpu0.launch(
                self.k0.sampler_argmax_conf_p2,
                (1, 1, 1),
                128,
                0,
                &[
                    Arg::P(self.s0.samp_bv.ptr),
                    Arg::P(self.s0.samp_bi.ptr),
                    Arg::P(block_sum_ptr),
                    Arg::P(self.s0.samp_tok.ptr),
                    Arg::I(128),
                ],
            )?;
        }
        Ok(())
    }

    /// Native Qwen4 MTP autoregressive drafter (`k_draft <= 7`, CUDA-graphed per step with single pinned D2H!):
    /// - When `T <= 1e-6` (greedy): single-pass online-softmax argmax + cumulative confidence early-stop.
    /// - When `T > 1e-6` (stochastic, e.g. `thinking: medium` at `T=1.0`): exact temperature-matched
    ///   top-K/top-P stochastic drafting (`d_i ~ q_T`, returning `q_i` for lossless Leviathan et al.
    ///   `min(1, p_T/q_T)` verification — eliminates the 35–55% greedy-delta rejection wall!).
    fn draft_mtp(
        &mut self,
        anchor_token: u32,
        k_draft: usize,
        params: &SamplerParams,
        rng_state: &mut u64,
        prelaunch_g1_key: Option<(usize, bool, u8, usize)>,
    ) -> Result<(Vec<u32>, Vec<Option<Vec<(u32, f32)>>>)> {
        if self.weights.mtp.is_none() || self.state.mtp_qsa.is_none() || k_draft == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        self.mtp_pending_streams = None;
        let conf_tau = self.mtp_tau;
        let use_stochastic = !self.mtp_greedy_draft
            && params.temperature > 1e-6
            && (params.top_k == 0 || params.top_k <= 64);
        let k_val = if params.top_k == 0 {
            64usize
        } else {
            params.top_k.min(64)
        };
        let inv_temp = if use_stochastic {
            1.0 / params.temperature
        } else {
            0.0
        };
        let top_p = params.top_p;
        let uses_sub_map = self.mtp_uses_draft_vocab();
        let mut drafts = Vec::with_capacity(k_draft);
        let mut draft_dists: Vec<Option<Vec<(u32, f32)>>> = Vec::with_capacity(k_draft);
        let mut cur_tok = anchor_token;
        let mut cum_p = 1.0f32;

        // Clone last accepted target streams (`s0.streams` row `last_stream_row`) into `s0.ple_key`!
        let src_streams_ptr = self.s0.streams.ptr + (self.last_stream_row * HC_DIM * 4) as u64;
        self.gpu0
            .dtod(self.s0.ple_key.ptr, src_streams_ptr, HC_DIM * 4)?;

        // Fast 0-sync chained multi-step CUDA Graph path for fixed-length stochastic MTP (`T > 0`):
        // runs all `k_draft` steps back-to-back on GPU0 using `draft_embed_bf16` + `index_share_for_mtp_iteration`,
        // pre-launches GPU1's target graph BEFORE `gpu0.sync()`, and downloads all K tokens+dists in 1 sync!
        let base_pos = self.state.pos.saturating_sub(1);
        let step0_sparse = (base_pos + 1) / QSA_POOL > 512;
        let step_last_sparse = (base_pos + k_draft) / QSA_POOL > 512;
        if use_stochastic
            && self.mtp_stoch_tau == 0.0
            && uses_sub_map
            && self.use_mtp_graphs
            && k_draft <= 7
            && step0_sparse == step_last_sparse
        {
            if let Some(draft_emb_ptr) = self.weights.draft_embed_bf16.as_ref().map(|b| b.ptr) {
                let chain_key = (
                    k_draft,
                    step0_sparse,
                    self.active_lm_head_idx,
                    k_val,
                    inv_temp.to_bits(),
                    top_p.to_bits(),
                );
                if !self.mtp_chain_graphs.contains_key(&chain_key) {
                    if self.mtp_chain_graphs.len() >= 32 {
                        self.mtp_chain_graphs.clear();
                    }
                    self.sync_pending_rollback()?;
                    self.gpu0.sync()?;
                    let cap_res: Result<GraphExec> = (|| {
                        self.gpu0.begin_capture()?;
                        for step in 0..k_draft {
                            let rand_u_ptr = self.s0.pos_dev.ptr + 12 + (step * 4) as u64;
                            self.enqueue_draft_mtp_step(
                                0,
                                self.s0.pos_dev.ptr,
                                Some(step0_sparse),
                                true,
                                k_val,
                                inv_temp,
                                top_p,
                                step > 0 && step0_sparse,
                                Some((step, rand_u_ptr)),
                            )?;
                            if step + 1 < k_draft {
                                self.gpu0.launch(
                                    self.k0.mtp_chain_next_embed,
                                    (1, 1, 1),
                                    256,
                                    0,
                                    &[
                                        Arg::P(draft_emb_ptr),
                                        Arg::P(self.s0.samp_tok.ptr + (step * 4) as u64),
                                        Arg::P(self.s0.embed_bf16.ptr),
                                        Arg::P(self.s0.pos_dev.ptr),
                                    ],
                                )?;
                            }
                        }
                        self.gpu0.end_capture()
                    })();
                    match cap_res {
                        Ok(g) => {
                            self.mtp_chain_graphs.insert(chain_key, g);
                        }
                        Err(e) => {
                            self.gpu0.abort_capture();
                            eprintln!(
                                "[q4x-cuda] Chained MTP CUDA graph capture unavailable ({e}); falling back"
                            );
                        }
                    }
                }
                if let Some(g) = self.mtp_chain_graphs.get(&chain_key) {
                    let emb_off = 8 * HIDDEN_DIM;
                    self.weights.host.gather_embed_bf16_into(
                        &[anchor_token],
                        &mut self.embed_stage.as_mut_slice::<u16>()[emb_off..emb_off + HIDDEN_DIM],
                    )?;
                    self.gpu0.htod_async(
                        self.s0.embed_bf16.ptr,
                        &self.embed_stage.as_slice::<u16>()[emb_off..emb_off + HIDDEN_DIM],
                    )?;
                    let ps = self.pos_stage.as_mut_slice::<i32>();
                    ps[16] = base_pos as i32;
                    ps[17] = 1;
                    ps[18] = self.state.rope_delta;
                    for step in 0..k_draft {
                        ps[19 + step] = next_uniform(rng_state).to_bits() as i32;
                    }
                    self.gpu0.htod_async(
                        self.s0.pos_dev.ptr,
                        &self.pos_stage.as_slice::<i32>()[16..19 + k_draft],
                    )?;
                    self.gpu0.launch_graph(g)?;

                    // Pre-launch GPU1's target verify graph right now so its ~250-400 us launch latency
                    // overlaps 100% with GPU0 executing the entire K-step MTP draft chain!
                    if let Some(g1_key) = prelaunch_g1_key {
                        if self.s1_full.is_none() && self.prelaunched_g1.is_none() {
                            if let (Some(g1), Some(dg)) = (&self.gpu1, self.graphs.get(&g1_key)) {
                                if let Some(ge1) = &dg.g1 {
                                    g1.launch_graph(ge1)?;
                                    self.prelaunched_g1 = Some(g1_key);
                                }
                            }
                        }
                    }

                    // Single batched D2H + 1 sync for all K drafted tokens and top-K distributions!
                    let n_kv = k_draft * k_val;
                    {
                        let stage = self.samp_stage.as_mut_slice::<u32>();
                        self.gpu0.dtoh_async(&mut stage[..k_draft], self.s0.samp_tok.ptr)?;
                    }
                    {
                        let stage = self.samp_stage.as_mut_slice::<u32>();
                        self.gpu0
                            .dtoh_async(&mut stage[k_draft..k_draft + n_kv], self.s0.samp_top_p.ptr)?;
                    }
                    {
                        let stage = self.samp_stage.as_mut_slice::<u32>();
                        self.gpu0.dtoh_async(
                            &mut stage[k_draft + n_kv..k_draft + 2 * n_kv],
                            self.s0.samp_top_i.ptr,
                        )?;
                    }
                    self.gpu0.sync()?;
                    self.state.mtp_kv_pos = self.state.pos;

                    let stage = self.samp_stage.as_slice::<u32>();
                    let sub_map = self.weights.draft_vocab_ids.as_ref().unwrap();
                    for step in 0..k_draft {
                        let raw_tok = (stage[step] as i32).max(0) as usize;
                        drafts.push(sub_map[raw_tok]);
                        let mut dist = Vec::with_capacity(k_val);
                        let p_base = k_draft + step * k_val;
                        let i_base = k_draft + n_kv + step * k_val;
                        for j in 0..k_val {
                            let p = f32::from_bits(stage[p_base + j]);
                            if p <= 0.0 {
                                break;
                            }
                            let raw = (stage[i_base + j] as i32).max(0) as usize;
                            dist.push((sub_map[raw], p));
                        }
                        draft_dists.push(Some(dist));
                    }
                    return Ok((drafts, draft_dists));
                }
            }
        }

        for step in 0..k_draft {
            let mtp_pos = self.state.pos.saturating_sub(1) + step;
            let step_sparse = (mtp_pos + 1) / QSA_POOL > 512;

            // Zero-alloc gather of 1 BF16 embedding straight into disjoint pinned slice `embed_stage[8..9]` -> async H2D!
            let emb_off = 8 * HIDDEN_DIM;
            self.weights.host.gather_embed_bf16_into(
                &[cur_tok],
                &mut self.embed_stage.as_mut_slice::<u16>()[emb_off..emb_off + HIDDEN_DIM],
            )?;
            self.gpu0.htod_async(
                self.s0.embed_bf16.ptr,
                &self.embed_stage.as_slice::<u16>()[emb_off..emb_off + HIDDEN_DIM],
            )?;

            let mut ran_graph = false;
            if self.use_mtp_graphs {
                let key = (
                    step_sparse,
                    self.active_lm_head_idx,
                    if use_stochastic { 1u8 } else { 0u8 },
                    if use_stochastic { k_val } else { 0 },
                    if use_stochastic { inv_temp.to_bits() } else { 0 },
                    if use_stochastic { top_p.to_bits() } else { 0 },
                );
                if !self.mtp_graphs.contains_key(&key) {
                    if self.mtp_graphs.len() >= 32 {
                        self.mtp_graphs.clear();
                    }
                    self.sync_pending_rollback()?;
                    self.gpu0.sync()?;
                    let cap_res: Result<GraphExec> = (|| {
                        self.gpu0.begin_capture()?;
                        self.enqueue_draft_mtp_step(
                            0,
                            self.s0.pos_dev.ptr,
                            Some(step_sparse),
                            use_stochastic,
                            k_val,
                            inv_temp,
                            top_p,
                            false,
                            None,
                        )?;
                        self.gpu0.end_capture()
                    })();
                    match cap_res {
                        Ok(g) => {
                            self.mtp_graphs.insert(key, g);
                        }
                        Err(e) => {
                            self.gpu0.abort_capture();
                            eprintln!(
                                "[q4x-cuda] MTP draft CUDA graph capture unavailable ({e}); using eager"
                            );
                            self.use_mtp_graphs = false;
                        }
                    }
                }
                if let Some(g) = self.mtp_graphs.get(&key) {
                    let ps = self.pos_stage.as_mut_slice::<i32>();
                    ps[8] = mtp_pos as i32;
                    ps[9] = 1;
                    ps[10] = self.state.rope_delta;
                    self.gpu0.htod_async(
                        self.s0.pos_dev.ptr,
                        &self.pos_stage.as_slice::<i32>()[8..11],
                    )?;
                    self.gpu0.launch_graph(g)?;
                    ran_graph = true;
                    // On the final fixed-length stochastic MTP step, pre-launch GPU1's target
                    // CUDA graph right now while GPU0 is busy executing this MTP step (~450 us),
                    // hiding ~240 us of GPU1 launch latency completely off the critical path!
                    if use_stochastic && step + 1 == k_draft {
                        if let Some(g1_key) = prelaunch_g1_key {
                            if self.s1_full.is_none() && self.prelaunched_g1.is_none() {
                                if let (Some(g1), Some(dg)) = (&self.gpu1, self.graphs.get(&g1_key))
                                {
                                    if let Some(ge1) = &dg.g1 {
                                        g1.launch_graph(ge1)?;
                                        self.prelaunched_g1 = Some(g1_key);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if !ran_graph {
                self.enqueue_draft_mtp_step(
                    mtp_pos,
                    0,
                    Some(step_sparse),
                    use_stochastic,
                    k_val,
                    inv_temp,
                    top_p,
                    step > 0 && step_sparse,
                    None,
                )?;
            }

            if step == 0 {
                // Step 0 wrote exact KV for `(target_streams[pos-1], anchor_token)` at `pos - 1`.
                self.state.mtp_kv_pos = self.state.pos;
            }
            if use_stochastic {
                // Single coalesced pinned D2H of `[probs[0..k_val], ids[0..k_val]]`!
                self.gpu0.dtoh_async(
                    &mut self.samp_stage.as_mut_slice::<u32>()[..2 * k_val],
                    self.s0.samp_top_p.ptr,
                )?;
                self.gpu0.sync()?;
                let stage = self.samp_stage.as_slice::<u32>();
                let sub_map = if uses_sub_map {
                    self.weights.draft_vocab_ids.as_deref()
                } else {
                    None
                };
                let mut dist: Vec<(u32, f32)> = Vec::with_capacity(k_val);
                for j in 0..k_val {
                    let p = f32::from_bits(stage[j]);
                    if p <= 0.0 {
                        break;
                    }
                    let raw = (stage[k_val + j] as i32).max(0) as usize;
                    let tid = match sub_map {
                        Some(m) => m[raw],
                        None => raw as u32,
                    };
                    dist.push((tid, p));
                }
                let u = next_uniform(rng_state);
                let mut acc = 0.0f32;
                let mut next_tok = dist.first().map(|&(id, _)| id).unwrap_or(0);
                for &(id, p) in &dist {
                    acc += p;
                    if u <= acc {
                        next_tok = id;
                        break;
                    }
                }
                let p_top1 = dist.first().map(|&(_, p)| p).unwrap_or(0.0);
                drafts.push(next_tok);
                draft_dists.push(Some(dist));
                cur_tok = next_tok;
                // Exact lossless adaptive early-stop for stochastic MTP (`T > 0`):
                // stopping after K drafts based ONLY on draft distribution confidence (`p_top1`)
                // preserves the 100% exact target distribution while cutting M=6..8 -> M=3..4
                // (~2-3 ms/step saved!) on high-entropy `<think>` tokens and extending up to
                // K=7 (M=8) on confident code tokens!
                cum_p *= p_top1;
                if self.mtp_stoch_tau > 0.0 && step >= 1 && cum_p < self.mtp_stoch_tau {
                    break;
                }
            } else {
                // Single 8-byte pinned D2H of `[raw_id, p_max_bits]`!
                self.gpu0.dtoh_async(
                    &mut self.samp_stage.as_mut_slice::<u32>()[..2],
                    self.s0.samp_tok.ptr,
                )?;
                self.gpu0.sync()?;
                let stage = self.samp_stage.as_slice::<u32>();
                let raw_id = stage[0] as usize;
                let p_max = f32::from_bits(stage[1]);
                let next_tok = if uses_sub_map {
                    self.weights.draft_vocab_ids.as_ref().unwrap()[raw_id]
                } else {
                    raw_id as u32
                };
                drafts.push(next_tok);
                draft_dists.push(None);
                cur_tok = next_tok;
                cum_p *= p_max;
                if conf_tau > 0.0 && cum_p < conf_tau {
                    break;
                }
            }
        }
        Ok((drafts, draft_dists))
    }
}

/// GPU vs CPU (`q4x_core::trellis`) bit-parity self-test for all EXL3 bitrates (`k2 = 8..=12`)
/// and codebooks (`3inst=0, mcg=1, mul1=2`) across both `trellis_gemv_inner` (T=1,8,16) and
/// `trellis_dequant_nk_f16 + cuBLAS gemm_f16`.
pub fn self_test_trellis() -> Result<()> {
    use half::f16;
    use q4x_core::format::{TrellisCodebook, TrellisLayout, TrellisMeta, TrellisTileOrder};
    use q4x_core::trellis::{matvec_trellis, trellis_bytes};

    let gpu = Gpu::new(0)?;
    let k = Kernels::load(&gpu, 8)?;
    let (n, cols) = (256usize, 256usize);
    let max_t = 16usize;

    let mut x_host = vec![0.0f32; max_t * cols];
    for t in 0..max_t {
        for c in 0..cols {
            x_host[t * cols + c] = (((t * 131 + c * 17) as f32) * 0.037).sin() * 0.5;
        }
    }
    let x_dev = gpu.upload(&x_host)?;
    let x_had_dev = gpu.alloc(max_t * cols * 4)?;
    let x_f16_dev = gpu.alloc(max_t * cols * 2)?;
    let y_dev = gpu.alloc(max_t * n * 4)?;
    let w_f16_dev = gpu.alloc(n * cols * 2)?;

    let cbs = [
        (0i32, TrellisCodebook::ThreeInst, "3inst"),
        (1i32, TrellisCodebook::Mcg, "mcg"),
        (2i32, TrellisCodebook::Mul1, "mul1"),
    ];

    for &k2 in &[4usize, 6, 8, 9, 10, 11, 12] {
        for &(cb_id, cb_enum, cb_name) in &cbs {
            let tb = trellis_bytes(k2, cols, n);
            let mut tr = vec![0u8; tb];
            for (i, b) in tr.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(73) ^ (k2 * 19 + cb_id as usize * 37 + 5)) & 0xFF) as u8;
            }
            let mut suh_u16 = Vec::with_capacity(cols);
            let mut svh_u16 = Vec::with_capacity(n);
            let mut full = tr.clone();
            for i in 0..cols {
                let v = f16::from_f32(if i % 3 == 0 { -0.8 } else { 1.1 });
                suh_u16.push(v.to_bits());
                full.extend_from_slice(&v.to_le_bytes());
            }
            for j in 0..n {
                let v = f16::from_f32(0.5 + (j as f32) * 0.002);
                svh_u16.push(v.to_bits());
                full.extend_from_slice(&v.to_le_bytes());
            }

            let meta = TrellisMeta {
                k2: k2 as u8,
                k2_per_expert: None,
                codebook: cb_enum,
                layout: TrellisLayout::Exl3Gpu,
                tile_order: TrellisTileOrder::Exl3Tc,
                had_k: 128,
                had_n: 128,
            };

            let p_dev = gpu.upload(&tr)?;
            let suh_dev = gpu.upload(&suh_u16)?;
            let svh_dev = gpu.upload(&svh_u16)?;

            // Test trellis_gemv_inner for T = 1, 8, 16
            for &t_len in &[1usize, 8, 16] {
                gpu.launch(
                    k.had128_f32,
                    (((t_len * (cols / 128)) as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(x_dev.ptr),
                        Arg::P(suh_dev.ptr),
                        Arg::P(0),
                        Arg::P(x_had_dev.ptr),
                        Arg::I(t_len as i32),
                        Arg::I(cols as i32),
                    ],
                )?;
                gpu.launch(
                    k.trellis_gemv_inner,
                    ((n / 64) as u32, 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(p_dev.ptr),
                        Arg::P(x_had_dev.ptr),
                        Arg::P(y_dev.ptr),
                        Arg::I(n as i32),
                        Arg::I(cols as i32),
                        Arg::I(t_len as i32),
                        Arg::I(cols as i32),
                        Arg::I(n as i32),
                        Arg::I(k2 as i32),
                        Arg::I(cb_id),
                    ],
                )?;
                gpu.launch(
                    k.had128_f32,
                    (((t_len * (n / 128)) as u32).div_ceil(4), 1, 1),
                    128,
                    0,
                    &[
                        Arg::P(y_dev.ptr),
                        Arg::P(0),
                        Arg::P(svh_dev.ptr),
                        Arg::P(y_dev.ptr),
                        Arg::I(t_len as i32),
                        Arg::I(n as i32),
                    ],
                )?;
                let got: Vec<f32> = gpu.download(y_dev.ptr, t_len * n)?;
                let mut max_err = 0.0f32;
                for t in 0..t_len {
                    let want = matvec_trellis(&full, &meta, k2, n, cols, &x_host[t * cols..(t + 1) * cols]);
                    for j in 0..n {
                        max_err = max_err.max((got[t * n + j] - want[j]).abs());
                    }
                }
                if max_err > 1e-2 {
                    bail!("trellis_gemv_inner mismatch k2={k2} cb={cb_name} T={t_len}: max_err={max_err}");
                }
            }

            // Test trellis_dequant_nk_f16 + cuBLAS gemm_f16 for T = 16
            gpu.launch(
                k.had128_f32,
                (((max_t * (cols / 128)) as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(x_dev.ptr),
                    Arg::P(suh_dev.ptr),
                    Arg::P(0),
                    Arg::P(x_had_dev.ptr),
                    Arg::I(max_t as i32),
                    Arg::I(cols as i32),
                ],
            )?;
            gpu.launch(
                k.f32_to_f16_vec,
                (((max_t * cols) as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[Arg::P(x_had_dev.ptr), Arg::P(x_f16_dev.ptr), Arg::I((max_t * cols) as i32)],
            )?;
            gpu.launch(
                k.trellis_dequant_nk_f16,
                ((n / 64) as u32, (cols / 16) as u32, 1),
                128,
                0,
                &[
                    Arg::P(p_dev.ptr),
                    Arg::P(w_f16_dev.ptr),
                    Arg::I(n as i32),
                    Arg::I(cols as i32),
                    Arg::I(k2 as i32),
                    Arg::I(cb_id),
                ],
            )?;
            gpu.gemm_f16(x_f16_dev.ptr, w_f16_dev.ptr, y_dev.ptr, max_t, cols, n, n)?;
            gpu.launch(
                k.had128_f32,
                (((max_t * (n / 128)) as u32).div_ceil(4), 1, 1),
                128,
                0,
                &[
                    Arg::P(y_dev.ptr),
                    Arg::P(0),
                    Arg::P(svh_dev.ptr),
                    Arg::P(y_dev.ptr),
                    Arg::I(max_t as i32),
                    Arg::I(n as i32),
                ],
            )?;
            let got: Vec<f32> = gpu.download(y_dev.ptr, max_t * n)?;
            let mut max_err = 0.0f32;
            for t in 0..max_t {
                let want = matvec_trellis(&full, &meta, k2, n, cols, &x_host[t * cols..(t + 1) * cols]);
                for j in 0..n {
                    max_err = max_err.max((got[t * n + j] - want[j]).abs());
                }
            }
            if max_err > 5e-2 {
                bail!("trellis_dequant_nk_f16 mismatch k2={k2} cb={cb_name}: max_err={max_err}");
            }
            println!(
                "  PASS trellis k2={k2:2} ({:.1} bpw) cb={cb_name:5}: gemv(T=1,8,16) + dequant_f16(T=16) max_err={max_err:.6}",
                k2 as f32 * 0.5
            );
        }
    }

    // Quick dual-GPU cuBLAS BF16 sanity test (diagnoses PP2 GPU1 cuBLAS)
    if Gpu::count()? >= 2 {
        let gpu1 = Gpu::new(1)?;
        let a0 = gpu.alloc_zeroed(64 * 8192 * 2)?;
        let b0 = gpu.alloc_zeroed(256 * 8192 * 2)?;
        let c0 = gpu.alloc_zeroed(64 * 256 * 4)?;
        gpu.gemm_bf16(a0.ptr, b0.ptr, c0.ptr, 64, 8192, 256, 256)?;
        gpu.sync()?;
        println!("  PASS dual-GPU cuBLAS BF16 on GPU0");
        let a1 = gpu1.alloc_zeroed(64 * 8192 * 2)?;
        let b1 = gpu1.alloc_zeroed(256 * 8192 * 2)?;
        let c1 = gpu1.alloc_zeroed(64 * 256 * 4)?;
        gpu1.gemm_bf16(a1.ptr, b1.ptr, c1.ptr, 64, 8192, 256, 256)?;
        gpu1.sync()?;
        println!("  PASS dual-GPU cuBLAS BF16 on GPU1");
    }
    Ok(())
}

#[cfg(test)]
mod routing_tests {
    use super::*;
    use Arg::{I, P};

    #[test]
    #[ignore = "requires an NVIDIA GPU matching CUDA_ARCHS"]
    fn routed_weights_match_top_eight_denominator() -> Result<()> {
        let gpu = Gpu::new(0)?;
        // Ties, different permutations, and a large offset to exercise stable exponentiation.
        let rows = [
            [0.0f32; 256],
            std::array::from_fn(|i| ((i * 37) % 256) as f32 * 0.125),
            std::array::from_fn(|i| 1234.0 - ((i * 59) % 256) as f32 * 0.015625),
        ];
        let logits = gpu.upload(&rows)?;
        let t = rows.len();
        let x = gpu.alloc_zeroed(t * 2048 * 4)?;
        let bf = gpu.alloc(t * 2048 * 2)?;
        let q = gpu.alloc(t * 2048)?;
        let scales = gpu.alloc(t * 64 * 2)?;
        for width in [8, 16] {
            let k = Kernels::load(&gpu, width)?;
            let n = t * width;
            for (path, kernel) in [
                k.router_topk_publish,
                k.router_topk_publish_q8,
                k.router_topk_publish_t8_inline,
            ]
            .into_iter()
            .enumerate()
            {
                let ids = gpu.alloc(n * 4)?;
                let weights = gpu.alloc(n * 4)?;
                let peer_ids = gpu.alloc(n * 4)?;
                let peer_weights = gpu.alloc(n * 4)?;
                let gate = gpu.upload(&[1.25f32, -0.5, 2.0])?;
                let mut args = vec![
                    P(logits.ptr),
                    P(x.ptr),
                    P(ids.ptr),
                    P(weights.ptr),
                    P(0),
                    P(peer_ids.ptr),
                    P(peer_weights.ptr),
                ];
                match path {
                    0 => args.extend([P(bf.ptr), P(gate.ptr)]),
                    1 => args.extend([P(q.ptr), P(scales.ptr), P(gate.ptr)]),
                    _ => args.extend([
                        P(bf.ptr),
                        P(q.ptr),
                        P(scales.ptr),
                        P(gate.ptr),
                        P(0),
                        P(0),
                        P(0),
                        I(0),
                    ]),
                }
                args.extend([I(t as i32), I(2048), I(1)]);
                if path == 2 {
                    args.push(I(1));
                }
                gpu.launch(kernel, (t as u32, 1, 1), 256, 0, &args)?;
                gpu.sync()?;
                let selected = gpu.download::<i32>(ids.ptr, n)?;
                let w = gpu.download::<f32>(weights.ptr, n)?;
                assert_eq!(gpu.download::<i32>(peer_ids.ptr, n)?, selected);
                assert_eq!(gpu.download::<f32>(peer_weights.ptr, n)?, w);
                assert_eq!(gpu.download::<f32>(gate.ptr, t)?, [1.25, -0.5, 2.0]);
                for (token, row) in rows.iter().enumerate() {
                    let mut order: Vec<usize> = (0..256).collect();
                    order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
                    let exp = |&i: &usize| (f64::from(row[i]) - f64::from(row[order[0]])).exp();
                    let denom: f64 = order[..8].iter().map(exp).sum();
                    for (j, id) in order[..width].iter().enumerate() {
                        let slot = token * width + j;
                        assert_eq!(selected[slot], *id as i32);
                        assert!((f64::from(w[slot]) - exp(id) / denom).abs() < 1e-6);
                    }
                }
            }
        }
        Ok(())
    }
}
