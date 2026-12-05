//! Exact configuration deserialization for `Qwen/Qwen4-35B-A3B` and `RadixArk/Qwen4-35B-A3B-Dflash2`.

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use std::path::Path;

/// Top-level `Qwen/Qwen4-35B-A3B/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default = "default_model_type")]
    pub model_type: String,
    pub text_config: Qwen4TextConfig,
    #[serde(default)]
    pub vision_config: Option<Qwen4VisionConfig>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub language_model_only: bool,
    #[serde(default = "default_image_token_id")]
    pub image_token_id: u32,
    #[serde(default = "default_video_token_id")]
    pub video_token_id: u32,
    #[serde(default = "default_vision_start_token_id")]
    pub vision_start_token_id: u32,
    #[serde(default = "default_vision_end_token_id")]
    pub vision_end_token_id: u32,
    #[serde(default)]
    pub transformers_version: Option<String>,
}

fn default_model_type() -> String {
    "qwen4_moe".to_string()
}
fn default_image_token_id() -> u32 {
    248056
}
fn default_video_token_id() -> u32 {
    248057
}
fn default_vision_start_token_id() -> u32 {
    248053
}
fn default_vision_end_token_id() -> u32 {
    248054
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LayerType {
    LinearAttention,
    FullAttention,
    SlidingAttention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RopeParameters {
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    #[serde(default = "default_rope_type")]
    pub rope_type: String,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub mrope_section: Vec<usize>,
    #[serde(default)]
    pub use_fope: bool,
}

fn default_rope_theta() -> f64 {
    10_000_000.0
}
fn default_partial_rotary() -> f64 {
    0.25
}
fn default_rope_type() -> String {
    "default".to_string()
}

impl Default for RopeParameters {
    fn default() -> Self {
        Self {
            rope_theta: 10_000_000.0,
            partial_rotary_factor: 0.25,
            rope_type: "default".to_string(),
            mrope_interleaved: true,
            mrope_section: vec![11, 11, 10],
            use_fope: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpConfig {
    #[serde(default)]
    pub hybrid: bool,
    #[serde(default)]
    pub layer_types: Vec<LayerType>,
    #[serde(default)]
    pub mtp_use_hidden_state_from_layer: Option<usize>,
    #[serde(default = "default_one")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
}

fn default_one() -> usize {
    1
}

/// Text backbone config (`config.json` -> `text_config`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4TextConfig {
    #[serde(default)]
    pub model_type: String,
    #[serde(default)]
    pub dtype: Option<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub attention_dropout: f64,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    // Token IDs
    #[serde(default = "default_eos_id")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos_id")]
    pub eos_token_id: u32,
    #[serde(default)]
    pub pad_token_id: Option<u32>,

    // Layer schedule (30 linear_attention + 10 full_attention)
    #[serde(default = "default_full_attn_interval")]
    pub full_attention_interval: usize,
    #[serde(default)]
    pub layer_types: Vec<LayerType>,

    // Hyper-Connections
    #[serde(default = "default_hc_count")]
    pub hc_count: usize,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,

    // Gated DeltaNet (linear attention)
    #[serde(default = "default_linear_conv")]
    pub linear_conv_kernel_dim: usize,
    #[serde(default = "default_linear_k_dim")]
    pub linear_key_head_dim: usize,
    #[serde(default = "default_linear_k_heads")]
    pub linear_num_key_heads: usize,
    #[serde(default = "default_linear_v_heads")]
    pub linear_num_value_heads: usize,
    #[serde(default = "default_linear_v_dim")]
    pub linear_value_head_dim: usize,
    #[serde(default)]
    pub mamba_ssm_dtype: Option<String>,

    // Qwen Sparse Attention (full attention) + Indexer
    #[serde(default = "default_indexer_budget")]
    pub indexer_budget: usize,
    #[serde(default = "default_indexer_compress")]
    pub indexer_compress_ratio: usize,
    #[serde(default = "default_indexer_head_dim")]
    pub indexer_head_dim: usize,
    #[serde(default = "default_one")]
    pub indexer_kv_heads: usize,
    #[serde(default = "default_indexer_n_heads")]
    pub indexer_n_heads: usize,
    #[serde(default = "default_output_gate")]
    pub output_gate_type: String,
    #[serde(default = "default_partial_rotary")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub rope_parameters: RopeParameters,

    // PLE N-gram Embedding (note: `ple_layer_ids` in HF config is 1-based! `[2]` -> 0-based layer 1)
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default = "default_ple_embed_dim")]
    pub ple_embed_dim: usize,
    #[serde(default = "default_ple_conv")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "default_ngram_size")]
    pub ngram_size: usize,
    #[serde(default = "default_heads_per_ngram")]
    pub heads_per_ngram: usize,
    #[serde(default = "default_ngram_vocab_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(default = "default_ngram_divisible")]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "default_split_ngram_parts")]
    pub split_ngram_parts: usize,

    // MoE
    #[serde(default = "default_num_experts")]
    pub num_experts: usize,
    #[serde(default = "default_num_experts_per_tok")]
    pub num_experts_per_tok: usize,
    #[serde(default = "default_true")]
    pub norm_topk_prob: bool,
    #[serde(default = "default_moe_inter")]
    pub moe_intermediate_size: usize,
    #[serde(default = "default_moe_inter")]
    pub shared_expert_intermediate_size: usize,

    // MTP
    #[serde(default)]
    pub mtp: Option<MtpConfig>,
    #[serde(default)]
    pub mtp_num_hidden_layers: usize,
    #[serde(default)]
    pub mtp_use_dedicated_embeddings: bool,
}

fn default_rms_eps() -> f64 {
    1e-6
}
fn default_hidden_act() -> String {
    "silu".to_string()
}
fn default_max_pos() -> usize {
    1_048_576
}
fn default_eos_id() -> u32 {
    248044
}
fn default_full_attn_interval() -> usize {
    4
}
fn default_hc_count() -> usize {
    4
}
fn default_hc_lowrank() -> usize {
    256
}
fn default_linear_conv() -> usize {
    4
}
fn default_linear_k_dim() -> usize {
    128
}
fn default_linear_k_heads() -> usize {
    16
}
fn default_linear_v_heads() -> usize {
    32
}
fn default_linear_v_dim() -> usize {
    128
}
fn default_indexer_budget() -> usize {
    2048
}
fn default_indexer_compress() -> usize {
    4
}
fn default_indexer_head_dim() -> usize {
    128
}
fn default_indexer_n_heads() -> usize {
    4
}
fn default_output_gate() -> String {
    "sigmoid".to_string()
}
fn default_ple_embed_dim() -> usize {
    2048
}
fn default_ple_conv() -> usize {
    4
}
fn default_ngram_size() -> usize {
    3
}
fn default_heads_per_ngram() -> usize {
    8
}
fn default_ngram_vocab_base() -> usize {
    10_000_000
}
fn default_ngram_divisible() -> usize {
    512
}
fn default_split_ngram_parts() -> usize {
    128
}
fn default_num_experts() -> usize {
    256
}
fn default_num_experts_per_tok() -> usize {
    8
}
fn default_moe_inter() -> usize {
    512
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Qwen4VisionConfig {
    #[serde(default)]
    pub model_type: String,
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub out_hidden_size: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    #[serde(default = "default_in_channels")]
    pub in_channels: usize,
    #[serde(default)]
    pub num_position_embeddings: usize,
    #[serde(default)]
    pub hidden_act: String,
    #[serde(default)]
    pub deepstack_visual_indexes: Vec<usize>,
}

fn default_in_channels() -> usize {
    3
}

impl Qwen4Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read Qwen4 config {}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_file(&dir.join("config.json"))
    }

    pub fn from_json_str(s: &str) -> Result<Self> {
        let cfg: Self = serde_json::from_str(s).context("parse Qwen4Config JSON")?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        let tc = &self.text_config;
        if tc.num_hidden_layers == 0 {
            bail!("num_hidden_layers must be > 0");
        }
        if !tc.layer_types.is_empty() && tc.layer_types.len() != tc.num_hidden_layers {
            bail!(
                "layer_types len {} != num_hidden_layers {}",
                tc.layer_types.len(),
                tc.num_hidden_layers
            );
        }
        for &id in &tc.ple_layer_ids {
            if id == 0 || id > tc.num_hidden_layers {
                bail!("1-based ple_layer_id {id} out of 1..={}", tc.num_hidden_layers);
            }
        }
        Ok(())
    }
}

impl Qwen4TextConfig {
    /// Returns 0-based layer indices that have PLE (HF `ple_layer_ids: [2]` -> `[1]`).
    pub fn ple_layer_indices(&self) -> Vec<usize> {
        self.ple_layer_ids.iter().map(|&id| id - 1).collect()
    }

    pub fn is_ple_layer(&self, layer: usize) -> bool {
        self.ple_layer_ids.contains(&(layer + 1))
    }

    pub fn layer_type(&self, layer: usize) -> LayerType {
        if let Some(&lt) = self.layer_types.get(layer) {
            lt
        } else if (layer + 1) % self.full_attention_interval == 0 {
            LayerType::FullAttention
        } else {
            LayerType::LinearAttention
        }
    }

    pub fn is_full_attention(&self, layer: usize) -> bool {
        self.layer_type(layer) == LayerType::FullAttention
    }

    pub fn is_linear_attention(&self, layer: usize) -> bool {
        self.layer_type(layer) == LayerType::LinearAttention
    }

    pub fn full_attention_layers(&self) -> Vec<usize> {
        (0..self.num_hidden_layers)
            .filter(|&l| self.is_full_attention(l))
            .collect()
    }

    pub fn linear_attention_layers(&self) -> Vec<usize> {
        (0..self.num_hidden_layers)
            .filter(|&l| self.is_linear_attention(l))
            .collect()
    }

    /// Number of rotary dimensions per head (`head_dim * partial_rotary_factor` = 64 for Qwen4-35B-A3B).
    pub fn rotary_dim(&self) -> usize {
        ((self.head_dim as f64) * self.partial_rotary_factor).round() as usize
    }

    /// Total HC state width (`hc_count * hidden_size` = 8192).
    pub fn hc_dim(&self) -> usize {
        self.hc_count * self.hidden_size
    }

    /// Total number of PLE N-gram heads (`(ngram_size - 1) * heads_per_ngram` = 16).
    pub fn total_ple_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// Per-head PLE embedding dim (`ple_embed_dim / total_ple_heads` = 128).
    pub fn ple_head_dim(&self) -> usize {
        let h = self.total_ple_heads().max(1);
        self.ple_embed_dim / h
    }

    /// GDN QKV inner width: `2 * linear_num_key_heads * linear_key_head_dim + linear_num_value_heads * linear_value_head_dim` = 8192.
    pub fn gdn_qkv_dim(&self) -> usize {
        2 * self.linear_num_key_heads * self.linear_key_head_dim
            + self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// GDN value/output width: `linear_num_value_heads * linear_value_head_dim` = 4096.
    pub fn gdn_val_dim(&self) -> usize {
        self.linear_num_value_heads * self.linear_value_head_dim
    }

    /// QSA indexer top-k block budget (`indexer_budget / indexer_compress_ratio` = 512).
    pub fn indexer_top_blocks(&self) -> usize {
        self.indexer_budget / self.indexer_compress_ratio.max(1)
    }

    /// Per-sequence GDN FP16 recurrent + conv1d state bytes across all linear layers (~32.9 MB).
    pub fn gdn_state_bytes_fp16(&self) -> usize {
        let n_lin = self.linear_attention_layers().len();
        let ssm = self.linear_num_value_heads * self.linear_key_head_dim * self.linear_value_head_dim * 2;
        let conv = self.gdn_qkv_dim() * (self.linear_conv_kernel_dim.saturating_sub(1)) * 2;
        n_lin * (ssm + conv)
    }

    /// QSA KV + Indexer K bytes per token in FP16 across all full-attention layers.
    pub fn kv_bytes_per_token_fp16(&self) -> usize {
        let n_full = self.full_attention_layers().len();
        let kv = 2 * self.num_key_value_heads * self.head_dim * 2;
        let idx = self.indexer_kv_heads * self.indexer_head_dim * 2;
        n_full * (kv + idx)
    }

    /// QSA KV + Indexer K bytes per token in FP8/INT8 across all full-attention layers.
    pub fn kv_bytes_per_token_fp8(&self) -> usize {
        let n_full = self.full_attention_layers().len();
        let kv = 2 * self.num_key_value_heads * self.head_dim;
        let idx = self.indexer_kv_heads * self.indexer_head_dim;
        n_full * (kv + idx)
    }
}

/// Nested `dflash_config` in `RadixArk/Qwen4-35B-A3B-Dflash2/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2InnerConfig {
    pub block_size: usize,
    pub target_layer_ids: Vec<usize>,
    #[serde(default)]
    pub num_target_layers: Option<usize>,
    pub mask_token_id: u32,
    #[serde(default)]
    pub mask_token: Option<String>,
    #[serde(default)]
    pub attention_mode: Option<String>,
    #[serde(default = "default_conv_k")]
    pub conv_kernel_size: usize,
    #[serde(default = "default_conv_g")]
    pub conv_group_size: usize,
    #[serde(default = "default_selector_rank")]
    pub selector_rank: usize,
    #[serde(default = "default_selector_topk")]
    pub selector_top_k: usize,
    #[serde(default = "default_output_mult")]
    pub output_multiplier: f64,
    #[serde(default)]
    pub final_logit_softcapping: Option<f64>,
    #[serde(default)]
    pub projector_type: Option<String>,
    #[serde(default)]
    pub attention_sink_bias: bool,
    #[serde(default)]
    pub attention_value_scale: Option<f64>,
}

fn default_conv_k() -> usize {
    2
}
fn default_conv_g() -> usize {
    16
}
fn default_selector_rank() -> usize {
    256
}
fn default_selector_topk() -> usize {
    16
}
fn default_output_mult() -> f64 {
    1.0
}

/// Top-level `RadixArk/Qwen4-35B-A3B-Dflash2/config.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    #[serde(default)]
    pub model_type: String,
    pub hidden_size: usize,
    pub vocab_size: usize,
    #[serde(default)]
    pub draft_vocab_size: Option<usize>,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f64,
    #[serde(default = "default_hidden_act")]
    pub hidden_act: String,
    #[serde(default = "default_max_pos")]
    pub max_position_embeddings: usize,
    #[serde(default)]
    pub sliding_window: Option<usize>,
    #[serde(default)]
    pub use_sliding_window: bool,
    #[serde(default)]
    pub is_causal: bool,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f64,
    #[serde(default = "default_one_f64")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub block_size: usize,
    #[serde(default)]
    pub has_embed_tokens: bool,
    pub dflash_config: DFlash2InnerConfig,
}

fn default_one_f64() -> f64 {
    1.0
}

impl DFlash2Config {
    pub fn from_file(path: &Path) -> Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read DFlash2 config {}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_dir(dir: &Path) -> Result<Self> {
        Self::from_file(&dir.join("config.json"))
    }

    pub fn from_json_str(s: &str) -> Result<Self> {
        serde_json::from_str(s).context("parse DFlash2Config JSON")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_QWEN4_JSON: &str = r#"{
      "architectures": ["Qwen4MoeForConditionalGeneration"],
      "image_token_id": 248056,
      "language_model_only": false,
      "model_type": "qwen4_moe",
      "text_config": {
        "attention_bias": false,
        "bos_token_id": 248044,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "hc_count": 4,
        "hc_lowrank": 256,
        "head_dim": 256,
        "heads_per_ngram": 8,
        "hidden_act": "silu",
        "hidden_size": 2048,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": 128,
        "indexer_kv_heads": 1,
        "indexer_n_heads": 4,
        "layer_types": [
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention",
          "linear_attention","linear_attention","linear_attention","full_attention"
        ],
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 32,
        "linear_value_head_dim": 128,
        "make_ngram_vocab_size_divisible_by": 512,
        "max_position_embeddings": 1048576,
        "model_type": "qwen4_moe_text",
        "moe_intermediate_size": 512,
        "mtp": { "hybrid": true, "layer_types": ["full_attention"], "num_hidden_layers": 1, "rope_theta": 10000000 },
        "mtp_num_hidden_layers": 1,
        "ngram_size": 3,
        "ngram_vocab_size_base": 10000000,
        "num_attention_heads": 16,
        "num_experts": 256,
        "num_experts_per_tok": 8,
        "num_hidden_layers": 40,
        "num_key_value_heads": 2,
        "output_gate_type": "sigmoid",
        "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": 4,
        "ple_embed_dim": 2048,
        "ple_layer_ids": [2],
        "rms_norm_eps": 1e-6,
        "rope_parameters": { "mrope_interleaved": true, "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000, "rope_type": "default" },
        "shared_expert_intermediate_size": 512,
        "split_ngram_parts": 128,
        "tie_word_embeddings": false,
        "vocab_size": 248320
      }
    }"#;

    const SAMPLE_DFLASH2_JSON: &str = r#"{
      "hidden_size": 2048,
      "vocab_size": 248320,
      "draft_vocab_size": 248320,
      "num_hidden_layers": 5,
      "model_type": "qwen3",
      "intermediate_size": 6144,
      "num_attention_heads": 16,
      "num_key_value_heads": 2,
      "head_dim": 128,
      "block_size": 8,
      "has_embed_tokens": false,
      "sliding_window": 2048,
      "use_sliding_window": true,
      "dflash_config": {
        "block_size": 8,
        "target_layer_ids": [19, 23, 27, 31, 35],
        "mask_token_id": 248077,
        "mask_token": "<|MASK|>",
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16
      }
    }"#;

    #[test]
    fn parse_qwen4_config_exact() {
        let cfg = Qwen4Config::from_json_str(SAMPLE_QWEN4_JSON).unwrap();
        let tc = &cfg.text_config;
        assert_eq!(tc.num_hidden_layers, 40);
        assert_eq!(tc.linear_attention_layers().len(), 30);
        assert_eq!(tc.full_attention_layers(), vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39]);
        assert_eq!(tc.ple_layer_indices(), vec![1]);
        assert!(tc.is_ple_layer(1));
        assert!(!tc.is_ple_layer(0));
        assert!(!tc.is_ple_layer(2));
        assert_eq!(tc.hc_count, 4);
        assert_eq!(tc.hc_lowrank, 256);
        assert_eq!(tc.hc_dim(), 8192);
        assert_eq!(tc.rotary_dim(), 64);
        assert_eq!(tc.gdn_qkv_dim(), 8192);
        assert_eq!(tc.gdn_val_dim(), 4096);
        assert_eq!(tc.total_ple_heads(), 16);
        assert_eq!(tc.ple_head_dim(), 128);
        assert_eq!(tc.indexer_top_blocks(), 512);
        assert_eq!(tc.num_experts, 256);
        assert_eq!(tc.num_experts_per_tok, 8);
        assert_eq!(tc.mtp.as_ref().unwrap().num_hidden_layers, 1);
    }

    #[test]
    fn parse_dflash2_config_exact() {
        let cfg = DFlash2Config::from_json_str(SAMPLE_DFLASH2_JSON).unwrap();
        assert_eq!(cfg.num_hidden_layers, 5);
        assert_eq!(cfg.block_size, 8);
        assert_eq!(cfg.dflash_config.target_layer_ids, vec![19, 23, 27, 31, 35]);
        assert_eq!(cfg.dflash_config.mask_token_id, 248077);
    }
}
