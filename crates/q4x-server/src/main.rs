//! `q4x` CLI binary: `serve`, `eval`, and `bench` subcommands.

use std::net::SocketAddr;
#[cfg(feature = "cuda")]
use std::path::Path;
use std::path::PathBuf;
use std::sync::Arc;

#[cfg(feature = "cuda")]
use anyhow::Context;
#[cfg(not(feature = "cuda"))]
use anyhow::bail;
use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use tracing_subscriber::EnvFilter;

use q4x_server::bench::{BenchConfig, run_bench};
use q4x_server::chat::{ChatTokenizer, MockTokenizer};
use q4x_server::engine::{EngineHandle, SpecMode, Topology};
use q4x_server::eval::{TeacherEvalSet, build_teacher_from_engine, run_eval};
use q4x_server::http::{AppState, ServerConfig, router};
use q4x_server::mock::{MockEngine, MockEngineConfig};
use q4x_server::prefix_cache::{CacheContextFingerprint, PrefixCacheConfig};
use q4x_server::webui::resolve_webui_dir;

#[cfg(feature = "cuda")]
use q4x_server::cuda_adapter::{CudaEngine, CudaEngineOptions, CvecMode, KvMode};

#[derive(Parser)]
#[command(
    name = "q4x",
    version,
    about = "Native Rust+CUDA inference engine for Qwen/Qwen4-35B-A3B on dual asymmetric RTX 3090s"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliTopology {
    ExpertSplit,
    Pp2,
    Single,
}

impl From<CliTopology> for Topology {
    fn from(v: CliTopology) -> Self {
        match v {
            CliTopology::ExpertSplit => Topology::ExpertSplit,
            CliTopology::Pp2 => Topology::Pp2,
            CliTopology::Single => Topology::Single,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliSpecMode {
    None,
    Dflash2,
    Mtp,
    Lookup,
}

impl From<CliSpecMode> for SpecMode {
    fn from(v: CliSpecMode) -> Self {
        match v {
            CliSpecMode::None => SpecMode::None,
            CliSpecMode::Dflash2 => SpecMode::Dflash2,
            CliSpecMode::Mtp => SpecMode::Mtp,
            CliSpecMode::Lookup => SpecMode::Lookup,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliKvMode {
    Int8,
    Fp16,
    Nvfp4,
}

#[cfg(feature = "cuda")]
impl From<CliKvMode> for KvMode {
    fn from(v: CliKvMode) -> Self {
        match v {
            CliKvMode::Int8 => KvMode::Int8,
            CliKvMode::Fp16 => KvMode::Fp16,
            CliKvMode::Nvfp4 => KvMode::Nvfp4,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum CliCvecMode {
    Project,
    Add,
}

#[cfg(feature = "cuda")]
impl From<CliCvecMode> for CvecMode {
    fn from(v: CliCvecMode) -> Self {
        match v {
            CliCvecMode::Project => CvecMode::Project,
            CliCvecMode::Add => CvecMode::Add,
        }
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Start the OpenAI + Anthropic + llama.cpp WebUI HTTP server.
    Serve {
        /// Path to Q4X checkpoint (.q4x) or HF safetensors directory.
        #[arg(long)]
        model: Option<PathBuf>,
        /// External lossless BF16/Q8_0 PLE N-gram table / HF model directory.
        #[arg(long)]
        ple: Option<PathBuf>,
        /// Quantized DFlash2 speculative draft model (.q4x or directory).
        #[arg(long)]
        dflash2: Option<PathBuf>,
        /// Optional HF directory holding DFlash2 config.json.
        #[arg(long)]
        dflash2_config: Option<PathBuf>,
        /// Optional standalone Qwen4 MTP weights override (.q4x, e.g. updated 1207 MTP head).
        #[arg(long)]
        mtp: Option<PathBuf>,
        /// Optional standalone BF16 Vision Tower (.q4x) for native multimodal image understanding.
        #[arg(long)]
        vision_tower: Option<PathBuf>,
        /// Calibrated 40K draft vocabulary JSON (`draft_vocab_ids.json`).
        #[arg(long)]
        draft_vocab: Option<PathBuf>,
        /// Per-expert routing frequency ranking JSON (`expert-rank.json`) for 50/50 GPU split.
        #[arg(long)]
        rank: Option<PathBuf>,
        /// Use identically formatted target routed experts from a second Q4X checkpoint.
        #[arg(long, conflicts_with = "mock")]
        expert_weights_from: Option<PathBuf>,
        /// Dual-GPU execution topology.
        #[arg(long, value_enum, default_value_t = CliTopology::ExpertSplit)]
        topology: CliTopology,
        /// Speculative decoding backend.
        #[arg(long, value_enum, default_value_t = CliSpecMode::None)]
        spec: CliSpecMode,
        /// Enable Burst Speculative Editing (warm forward-cursor re-locking, AIMD bursts up to 128 rows, hybrid MTP/lookup blending, OpenAI `prediction` buffers).
        #[arg(long)]
        burst_edit: bool,
        /// Preserve `<think>` blocks from earlier user turns in chat history (default false: strips prior user turns' thinking while preserving interleaved thinking inside the current user turn).
        #[arg(long)]
        preserve_thinking: bool,
        /// QSA KV cache precision (`int8`, `nvfp4`, or `fp16`).
        #[arg(long, value_enum, default_value_t = CliKvMode::Int8)]
        kv_mode: CliKvMode,
        /// Target experts per token: 16 (calibrated token_alpha default, top-8 denominator) or 8 (stock). MTP stays at 8.
        #[arg(long, default_value_t = 16, value_parser = parse_moe_top_k, conflicts_with = "mock")]
        moe_top_k: usize,
        /// Optional GPU0 routed expert fraction override (0.0..1.0).
        #[arg(long)]
        gpu0_expert_frac: Option<f32>,
        /// Primary CUDA device index (default 0; e.g. `--topology single --device 1`).
        #[arg(long, default_value_t = 0)]
        device: usize,
        /// Number of independent single-GPU replicas to spawn (e.g. `--replicas 2 --gpus 0,1`).
        #[arg(long, default_value_t = 1)]
        replicas: usize,
        /// Comma-separated CUDA GPU IDs for `--replicas` (e.g. `0,1`).
        #[arg(long)]
        gpus: Option<String>,
        /// Optional Looped-Qwen4 recurrent-depth sidecar directory or `.safetensors` path.
        #[arg(long = "loop")]
        loop_dir: Option<PathBuf>,
        /// Optional recurrent-depth pass count override (`1`, `2`, or `3`).
        #[arg(long)]
        loop_depth: Option<usize>,
        /// Optional LoopCD-Hidden contrastive depth omega (e.g. `0.15`; `0.0` disables).
        #[arg(long = "loopcd-omega")]
        loop_cd_omega: Option<f32>,
        /// Optional runtime steering / refusal control vector GGUF (`<path>[:<scale>]`).
        #[arg(long)]
        control_vector: Option<String>,
        /// Control vector mode (`project` orthogonal projection or `add` additive steering).
        #[arg(long, value_enum, default_value_t = CliCvecMode::Project)]
        cvec_mode: CliCvecMode,
        /// First layer (inclusive) to apply control vector (default 1).
        #[arg(long, default_value_t = 1)]
        cvec_layer_start: usize,
        /// Last layer (inclusive) to apply control vector (default 39).
        #[arg(long, default_value_t = 39)]
        cvec_layer_end: usize,
        /// Optional runtime dense attention overlay `<name>=<path.q4x>` (repeatable, e.g. `swift=/path/to/swift-attn-overlay.q4x`).
        #[arg(long = "attn-overlay")]
        attn_overlay: Vec<String>,
        /// Optional runtime `lm_head` overlay `<name>=<path.q4x>` (repeatable, e.g. `styletune=/path/to/styletune-lm-head.q4x`).
        #[arg(long = "lm-head-overlay")]
        lm_head_overlay: Vec<String>,
        /// Optional runtime writer-projection overlay `<name>=<path>[:<scale>]` (repeatable; supports GGUF rank-1 LoRA & safetensors edit).
        #[arg(long = "writer-overlay")]
        writer_overlay: Vec<String>,
        /// Context window length (tokens).
        #[arg(long, default_value_t = 262_144)]
        ctx: usize,
        /// Bind host address.
        #[arg(long, default_value = "0.0.0.0")]
        host: String,
        /// HTTP listen port.
        #[arg(long, default_value_t = 8090)]
        port: u16,
        /// Reported model name in /v1/models and /props.
        #[arg(long, default_value = "Qwen4-35B-A3B")]
        model_name: String,
        /// Optional API key required via `Authorization: Bearer` or `x-api-key`.
        #[arg(long)]
        api_key: Option<String>,
        /// Maximum number of retained multi-session prefix cache lineages (0 disables cache).
        #[arg(long, default_value_t = 4)]
        cache_sessions: usize,
        /// Hard host-RAM budget (GiB) for parked GDN+KV prefix cache states.
        #[arg(long, default_value_t = 16.0)]
        session_cache_gb: f64,
        /// Token stride between periodic prefix anchors for cross-agent prefix sharing.
        #[arg(long, default_value_t = 4096)]
        anchor_stride: usize,
        /// Directory containing built llama.cpp WebUI static files (auto-detects DSX webui/dist).
        #[arg(long)]
        webui_dir: Option<PathBuf>,
        /// Run with deterministic MockEngine (for local HTTP/protocol testing without GPUs).
        #[arg(long)]
        mock: bool,
    },

    /// Evaluate KL divergence, NLL, perplexity, and top-1 agreement against BF16 teacher logits.
    Eval {
        /// Path to Q4X checkpoint (.q4x).
        #[arg(long)]
        model: Option<PathBuf>,
        /// External PLE N-gram table / HF checkpoint directory.
        #[arg(long)]
        ple: Option<PathBuf>,
        /// Expert ranking JSON for GPU0/GPU1 split.
        #[arg(long)]
        rank: Option<PathBuf>,
        /// Use identically formatted target routed experts from a second Q4X checkpoint.
        #[arg(long, conflicts_with = "mock")]
        expert_weights_from: Option<PathBuf>,
        /// Dual-GPU topology.
        #[arg(long, value_enum, default_value_t = CliTopology::ExpertSplit)]
        topology: CliTopology,
        /// QSA KV cache precision (`int8`, `nvfp4`, or `fp16`).
        #[arg(long, value_enum, default_value_t = CliKvMode::Fp16)]
        kv_mode: CliKvMode,
        /// Target experts per token: 8 (stock BF16 reference default) or 16 (calibrated token_alpha).
        #[arg(long, default_value_t = 8, value_parser = parse_moe_top_k, conflicts_with = "mock")]
        moe_top_k: usize,
        /// Optional GPU0 routed expert fraction override.
        #[arg(long)]
        gpu0_expert_frac: Option<f32>,
        /// Primary CUDA device index (default 0).
        #[arg(long, default_value_t = 0)]
        device: usize,
        /// Optional Looped-Qwen4 recurrent-depth sidecar directory or `.safetensors` path.
        #[arg(long = "loop")]
        loop_dir: Option<PathBuf>,
        /// Optional recurrent-depth pass count override (`1`, `2`, or `3`).
        #[arg(long)]
        loop_depth: Option<usize>,
        /// Optional LoopCD-Hidden contrastive depth omega (e.g. `0.15`; `0.0` disables).
        #[arg(long = "loopcd-omega")]
        loop_cd_omega: Option<f32>,
        /// Optional runtime steering / refusal control vector GGUF (`<path>[:<scale>]`).
        #[arg(long)]
        control_vector: Option<String>,
        /// Control vector mode (`project` or `add`).
        #[arg(long, value_enum, default_value_t = CliCvecMode::Project)]
        cvec_mode: CliCvecMode,
        /// First layer (inclusive) to apply control vector (default 1).
        #[arg(long, default_value_t = 1)]
        cvec_layer_start: usize,
        /// Last layer (inclusive) to apply control vector (default 39).
        #[arg(long, default_value_t = 39)]
        cvec_layer_end: usize,
        /// Context window length.
        #[arg(long, default_value_t = 8192)]
        ctx: usize,
        /// Path to BF16 teacher fixture (`teacher_eval.bin`).
        #[arg(long)]
        teacher: Option<PathBuf>,
        /// Optional TSV output path for per-position (nll, kl, top1_agree).
        #[arg(long)]
        per_pos: Option<PathBuf>,
        /// Limit evaluation to first N sequences.
        #[arg(long)]
        max_seqs: Option<usize>,
        /// Optional runtime dense attention overlay (`<name>=<path>`).
        #[arg(long = "attn-overlay")]
        eval_attn_overlay: Option<String>,
        /// Optional runtime `lm_head` overlay (`<name>=<path>`).
        #[arg(long = "lm-head-overlay")]
        eval_lm_head_overlay: Option<String>,
        /// Optional runtime writer-projection overlay (`<name>=<path>[:<scale>]`).
        #[arg(long = "writer-overlay")]
        eval_writer_overlay: Option<String>,
        /// Run with deterministic MockEngine (for local verification).
        #[arg(long)]
        mock: bool,
    },

    /// Benchmark prefill tok/s, TTFT, decode tok/s, speculative acceptance, and GPU0/GPU1 wait.
    Bench {
        /// Path to Q4X checkpoint (.q4x).
        #[arg(long)]
        model: Option<PathBuf>,
        /// External PLE N-gram table / HF checkpoint directory.
        #[arg(long)]
        ple: Option<PathBuf>,
        /// Quantized DFlash2 draft model.
        #[arg(long)]
        dflash2: Option<PathBuf>,
        /// Optional HF directory holding DFlash2 config.json.
        #[arg(long)]
        dflash2_config: Option<PathBuf>,
        /// Optional standalone Qwen4 MTP weights override (.q4x, e.g. updated 1207 MTP head).
        #[arg(long)]
        mtp: Option<PathBuf>,
        /// Calibrated 40K draft vocabulary JSON.
        #[arg(long)]
        draft_vocab: Option<PathBuf>,
        /// Expert ranking JSON.
        #[arg(long)]
        rank: Option<PathBuf>,
        /// Use identically formatted target routed experts from a second Q4X checkpoint.
        #[arg(long, conflicts_with = "mock")]
        expert_weights_from: Option<PathBuf>,
        /// Dual-GPU topology.
        #[arg(long, value_enum, default_value_t = CliTopology::ExpertSplit)]
        topology: CliTopology,
        /// QSA KV cache precision (`int8`, `nvfp4`, or `fp16`).
        #[arg(long, value_enum, default_value_t = CliKvMode::Int8)]
        kv_mode: CliKvMode,
        /// Target experts per token: 8 (stock) or 16 (calibrated token_alpha).
        #[arg(long, default_value_t = 8, value_parser = parse_moe_top_k, conflicts_with = "mock")]
        moe_top_k: usize,
        /// Optional GPU0 routed expert fraction override.
        #[arg(long)]
        gpu0_expert_frac: Option<f32>,
        /// Primary CUDA device index (default 0).
        #[arg(long, default_value_t = 0)]
        device: usize,
        /// Optional Looped-Qwen4 recurrent-depth sidecar directory or `.safetensors` path.
        #[arg(long = "loop")]
        loop_dir: Option<PathBuf>,
        /// Optional recurrent-depth pass count override (`1`, `2`, or `3`).
        #[arg(long)]
        loop_depth: Option<usize>,
        /// Optional LoopCD-Hidden contrastive depth omega (e.g. `0.15`; `0.0` disables).
        #[arg(long = "loopcd-omega")]
        loop_cd_omega: Option<f32>,
        /// Optional runtime steering / refusal control vector GGUF (`<path>[:<scale>]`).
        #[arg(long)]
        control_vector: Option<String>,
        /// Control vector mode (`project` or `add`).
        #[arg(long, value_enum, default_value_t = CliCvecMode::Project)]
        cvec_mode: CliCvecMode,
        /// First layer (inclusive) to apply control vector (default 1).
        #[arg(long, default_value_t = 1)]
        cvec_layer_start: usize,
        /// Last layer (inclusive) to apply control vector (default 39).
        #[arg(long, default_value_t = 39)]
        cvec_layer_end: usize,
        /// Prompt length in tokens.
        #[arg(long, default_value_t = 4096)]
        prompt_len: usize,
        /// Number of tokens to generate.
        #[arg(long, default_value_t = 512)]
        gen_len: usize,
        /// Speculative decoding backend (`dflash2`, `mtp`, `lookup`, `none`).
        #[arg(long, value_enum, default_value_t = CliSpecMode::None)]
        spec: CliSpecMode,
        /// Enable Burst Speculative Editing (warm forward-cursor re-locking + AIMD bursts up to 128 rows).
        #[arg(long)]
        burst_edit: bool,
        /// Maximum draft tokens per speculative step.
        #[arg(long, default_value_t = 127)]
        max_draft: usize,
        /// Number of timed runs to average.
        #[arg(long, default_value_t = 1)]
        runs: usize,
        /// Context window length.
        #[arg(long, default_value_t = 262_144)]
        ctx: usize,
        /// Run with deterministic MockEngine (for local verification).
        #[arg(long)]
        mock: bool,
    },
}

#[cfg(feature = "cuda")]
fn extract_amalgam_tokenizer(q4x: &q4x_core::format::Q4xFile) -> Option<PathBuf> {
    use base64::Engine as _;
    use std::process::Command;

    let emb = q4x.header.metadata.get("embedded")?;
    let gz_b64 = emb.get("tiktoken_model_gz_b64")?.as_str()?;
    let gz_bytes = base64::engine::general_purpose::STANDARD
        .decode(gz_b64.trim())
        .ok()?;
    let dir = std::env::temp_dir().join("q4x-amalgam-tok");
    let _ = std::fs::create_dir_all(&dir);
    let tk_path = dir.join("tiktoken.model");
    if !tk_path.is_file() || std::fs::metadata(&tk_path).map(|m| m.len()).unwrap_or(0) == 0 {
        let gz_path = dir.join("tiktoken.model.gz");
        std::fs::write(&gz_path, &gz_bytes).ok()?;
        let out = Command::new("gzip").arg("-dc").arg(&gz_path).output().ok()?;
        let _ = std::fs::remove_file(&gz_path);
        if !out.status.success() || out.stdout.is_empty() {
            return None;
        }
        std::fs::write(&tk_path, &out.stdout).ok()?;
    }
    if let Some(tc) = emb.get("tokenizer_config") {
        let tc_path = dir.join("tokenizer_config.json");
        if let Ok(s) = serde_json::to_string_pretty(tc) {
            let _ = std::fs::write(tc_path, s);
        }
    }
    if let Some(gc) = emb.get("generation_config") {
        let gc_path = dir.join("generation_config.json");
        if let Ok(s) = serde_json::to_string_pretty(gc) {
            let _ = std::fs::write(gc_path, s);
        }
    }
    Some(dir)
}

#[cfg(feature = "cuda")]
fn resolve_tokenizer_dir(ple: Option<&Path>, model: Option<&Path>) -> Option<PathBuf> {
    if let Some(p) = ple {
        if p.join("tiktoken.model").is_file() {
            return Some(p.to_path_buf());
        }
        if p.is_file() {
            if let Ok(q4x) = q4x_core::format::Q4xFile::open(p) {
                if let Some(dir) = extract_amalgam_tokenizer(&q4x) {
                    return Some(dir);
                }
            }
        }
    }
    if let Some(m) = model {
        if m.join("tiktoken.model").is_file() {
            return Some(m.to_path_buf());
        }
        if m.is_file() {
            if let Ok(q4x) = q4x_core::format::Q4xFile::open(m) {
                if let Some(dir) = extract_amalgam_tokenizer(&q4x) {
                    return Some(dir);
                }
                let src = q4x
                    .header
                    .external_assets
                    .as_ref()
                    .and_then(|e| e.source_dir.as_deref())
                    .or_else(|| q4x.header.metadata.get("source_dir").and_then(|v| v.as_str()));
                if let Some(src) = src {
                    let p = PathBuf::from(src);
                    if p.join("tiktoken.model").is_file() {
                        return Some(p);
                    }
                }
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let default_hf = PathBuf::from(home).join("ai/qwen4/Qwen4-35B-A3B");
        if default_hf.join("tiktoken.model").is_file() {
            return Some(default_hf);
        }
    }
    None
}

#[cfg(feature = "cuda")]
fn resolve_dflash2_config_dir(explicit: Option<PathBuf>) -> Option<PathBuf> {
    if explicit.is_some() {
        return explicit;
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join("ai/qwen4/Qwen4-35B-A3B-Dflash2");
        if p.join("config.json").is_file() {
            return Some(p);
        }
    }
    None
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Serve {
            model,
            ple,
            dflash2,
            dflash2_config,
            mtp,
            vision_tower,
            draft_vocab,
            rank,
            expert_weights_from,
            topology,
            spec,
            burst_edit,
            preserve_thinking,
            kv_mode,
            moe_top_k,
            gpu0_expert_frac,
            device,
            replicas,
            gpus,
            loop_dir,
            loop_depth,
            loop_cd_omega,
            control_vector,
            cvec_mode,
            cvec_layer_start,
            cvec_layer_end,
            attn_overlay,
            lm_head_overlay,
            writer_overlay,
            ctx,
            host,
            port,
            model_name,
            api_key,
            cache_sessions,
            session_cache_gb,
            anchor_stride,
            webui_dir,
            mock,
        } => {
            let topo: Topology = topology.into();
            #[allow(unused_mut)]
            let mut spec_mode: SpecMode = if mtp.is_some() && matches!(spec, CliSpecMode::None) {
                SpecMode::Mtp
            } else if dflash2.is_some() && matches!(spec, CliSpecMode::None) {
                SpecMode::Dflash2
            } else {
                spec.into()
            };
            #[cfg(feature = "cuda")]
            if !mock && matches!(spec, CliSpecMode::None) && dflash2.is_none() {
                if let Some(m) = &model {
                    if m.is_file() {
                        if let Ok(q) = q4x_core::format::Q4xFile::open(m) {
                            if q.contains("dflash2.fc.weight") {
                                spec_mode = SpecMode::Dflash2;
                            }
                        }
                    }
                }
            }
            let parsed_attn_overlays: Vec<q4x_core::overlay::AttnOverlaySpec> = attn_overlay
                .iter()
                .map(|s| q4x_core::overlay::parse_attn_overlay_spec(s))
                .collect::<Result<Vec<_>>>()?;
            let parsed_lm_overlays: Vec<q4x_core::overlay::LmHeadOverlaySpec> = lm_head_overlay
                .iter()
                .map(|s| q4x_core::overlay::parse_lm_head_overlay_spec(s))
                .collect::<Result<Vec<_>>>()?;
            let parsed_writer_overlays: Vec<q4x_core::overlay::WriterOverlaySpec> = writer_overlay
                .iter()
                .map(|s| q4x_core::overlay::parse_writer_overlay_spec(s))
                .collect::<Result<Vec<_>>>()?;
            let cfg_attn_names: Vec<String> =
                parsed_attn_overlays.iter().map(|s| s.name.clone()).collect();
            let cfg_lm_names: Vec<String> =
                parsed_lm_overlays.iter().map(|s| s.name.clone()).collect();
            let cfg_writer_specs: Vec<(String, f32)> = parsed_writer_overlays
                .iter()
                .map(|s| (s.name.clone(), s.default_scale))
                .collect();

            let budget_bytes = ((session_cache_gb.max(0.0)) * (1024.0 * 1024.0 * 1024.0)) as usize;
            let cache_cfg = PrefixCacheConfig {
                max_sessions: cache_sessions,
                budget_bytes,
                anchor_stride,
                ..Default::default()
            };
            let fp = CacheContextFingerprint::build(
                &model_name,
                model.as_deref(),
                false,
                &format!("{}:{}:moe{moe_top_k}", topo.as_str(), spec_mode.as_str()),
            );

            let (engine, tok): (EngineHandle, Arc<dyn ChatTokenizer>) = if mock {
                tracing::info!(
                    topology = topo.as_str(),
                    spec = spec_mode.as_str(),
                    ctx,
                    "starting q4x serve with deterministic MockEngine"
                );
                let real_tok_dir = ple
                    .as_deref()
                    .filter(|p| p.join("tiktoken.model").is_file())
                    .or_else(|| model.as_deref().filter(|p| p.join("tiktoken.model").is_file()));
                let (tok, vocab_size): (Arc<dyn ChatTokenizer>, usize) =
                    if let Some(dir) = real_tok_dir {
                        let t = q4x_core::tokenizer::Qwen4Tokenizer::from_dir(dir)?;
                        let v = t.vocab_size;
                        tracing::info!(dir = %dir.display(), vocab_size = v, "loaded real Qwen4Tokenizer");
                        (Arc::new(t), v)
                    } else {
                        (Arc::new(MockTokenizer::new()), 4096)
                    };
                let mcfg = MockEngineConfig {
                    vocab_size,
                    context_limit: ctx,
                    spec_mode,
                    ..Default::default()
                };
                let n_rep = replicas.max(1);
                let makers: Vec<_> = (0..n_rep)
                    .map(|_| {
                        let c = mcfg.clone();
                        move || Ok(MockEngine::new(c))
                    })
                    .collect();
                let handle = EngineHandle::spawn_replicas(makers, cache_cfg, fp)?;
                (handle, tok)
            } else {
                #[cfg(feature = "cuda")]
                {
                    let model_path = model
                        .clone()
                        .context("`--model <PATH>` is required when not using `--mock`")?;
                    let tok_dir = resolve_tokenizer_dir(ple.as_deref(), Some(&model_path))
                        .context("could not locate Qwen4 tokenizer directory (pass `--ple <HF_DIR>`)")?;
                    let tokenizer = Arc::new(q4x_core::tokenizer::Qwen4Tokenizer::from_dir(&tok_dir)?);
                    tracing::info!(
                        dir = %tok_dir.display(),
                        vocab_size = tokenizer.vocab_size,
                        "loaded Qwen4Tokenizer"
                    );
                    let dflash2_cfg_dir = if dflash2.is_some() {
                        resolve_dflash2_config_dir(dflash2_config)
                    } else {
                        None
                    };
                    let n_rep = replicas.max(1);
                    let gpu_ids: Vec<usize> = if let Some(gstr) = &gpus {
                        gstr.split(',')
                            .filter(|s| !s.trim().is_empty())
                            .map(|s| s.trim().parse::<usize>())
                            .collect::<std::result::Result<Vec<_>, _>>()
                            .context("parse `--gpus` comma-separated CUDA device indices")?
                    } else if n_rep > 1 {
                        (0..n_rep).collect()
                    } else {
                        vec![device]
                    };
                    let eff_topo = if n_rep > 1 { Topology::Single } else { topo };
                    let base_opts = CudaEngineOptions {
                        model_path,
                        ple_dir: ple.or(Some(tok_dir)),
                        dflash2_path: dflash2,
                        dflash2_config_dir: dflash2_cfg_dir,
                        mtp_path: mtp,
                        draft_vocab_path: draft_vocab,
                        expert_rank_path: rank,
                        expert_weights_from,
                        topology: eff_topo,
                        spec_mode,
                        kv_mode: kv_mode.into(),
                        moe_top_k,
                        max_ctx: ctx,
                        load_mtp: spec_mode == SpecMode::Mtp,
                        gpu0_device: gpu_ids[0],
                        gpu0_expert_frac,
                        loop_dir,
                        loop_depth,
                        loop_cd_omega,
                        control_vector,
                        cvec_mode: cvec_mode.into(),
                        cvec_layer_start,
                        cvec_layer_end,
                        attn_overlays: parsed_attn_overlays,
                        lm_head_overlays: parsed_lm_overlays,
                        writer_overlays: parsed_writer_overlays,
                        tokenizer: Some(tokenizer.clone()),
                        burst_edit,
                        vision_tower_path: vision_tower,
                    };
                    tracing::info!(
                        model = %base_opts.model_path.display(),
                        topology = eff_topo.as_str(),
                        spec = spec_mode.as_str(),
                        burst_edit,
                        replicas = n_rep,
                        gpus = ?gpu_ids,
                        ctx,
                        "loading CUDA Q4xEngine replica(s)"
                    );
                    let makers: Vec<_> = (0..n_rep)
                        .map(|r| {
                            let mut opts = base_opts.clone();
                            opts.gpu0_device = gpu_ids[r % gpu_ids.len()];
                            move || CudaEngine::load(opts)
                        })
                        .collect();
                    let handle = EngineHandle::spawn_replicas(makers, cache_cfg, fp)?;
                    (handle, tokenizer as Arc<dyn ChatTokenizer>)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (model, ple, dflash2, dflash2_config, mtp, vision_tower, draft_vocab, rank, expert_weights_from, kv_mode, moe_top_k, gpu0_expert_frac, device, replicas, gpus, loop_dir, loop_depth, loop_cd_omega, control_vector, cvec_mode, cvec_layer_start, cvec_layer_end, parsed_attn_overlays, parsed_lm_overlays, parsed_writer_overlays);
                    bail!(
                        "binary built without `--features cuda`; rebuild with `--features cuda` or pass `--mock`"
                    );
                }
            };

            let resolved_webui = resolve_webui_dir(webui_dir.as_deref());
            if let Some(dir) = &resolved_webui {
                tracing::info!(webui_dir = %dir.display(), "serving llama.cpp WebUI assets from disk override");
            } else {
                tracing::info!("serving embedded llama.cpp WebUI assets at /");
            }

            let state = AppState::new(
                engine,
                tok,
                ServerConfig {
                    model_name,
                    ctx,
                    api_key,
                    webui_dir: resolved_webui,
                    attn_overlays: cfg_attn_names,
                    lm_head_overlays: cfg_lm_names,
                    writer_overlays: cfg_writer_specs,
                    burst_edit,
                    moe_top_k,
                    preserve_thinking,
                    ..Default::default()
                },
            );
            let app = router(state);
            let addr: SocketAddr = format!("{host}:{port}").parse()?;
            tracing::info!("listening on http://{addr}");
            let listener = tokio::net::TcpListener::bind(addr).await?;
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await?;
        }

        Cmd::Eval {
            model,
            ple,
            rank,
            expert_weights_from,
            topology,
            kv_mode,
            moe_top_k,
            gpu0_expert_frac,
            device,
            loop_dir,
            loop_depth,
            loop_cd_omega,
            control_vector,
            cvec_mode,
            cvec_layer_start,
            cvec_layer_end,
            ctx,
            teacher,
            per_pos,
            max_seqs,
            eval_attn_overlay,
            eval_lm_head_overlay,
            eval_writer_overlay,
            mock,
        } => {
            if mock {
                let (mut eng, eval_set) = match teacher {
                    Some(p) => {
                        let es = TeacherEvalSet::load(&p)?;
                        let eng = MockEngine::new(MockEngineConfig {
                            vocab_size: es.vocab_size,
                            ..Default::default()
                        });
                        (eng, es)
                    }
                    None => {
                        let mut eng = MockEngine::new(MockEngineConfig {
                            vocab_size: 1024,
                            ..Default::default()
                        });
                        let seqs = vec![
                            ("mock_code", (16u32..80).collect::<Vec<_>>()),
                            ("mock_tool", (100u32..164).collect::<Vec<_>>()),
                        ];
                        let es = build_teacher_from_engine(&mut eng, &seqs, 32)?;
                        (eng, es)
                    }
                };
                let report = run_eval(&mut eng, &eval_set, per_pos.as_deref(), max_seqs)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                #[cfg(feature = "cuda")]
                {
                    let model_path = model
                        .context("`--model <PATH>` is required for `q4x eval`")?;
                    let teacher_path = teacher
                        .context("`--teacher <PATH>` is required for `q4x eval`")?;
                    let eval_set = TeacherEvalSet::load(&teacher_path)?;
                    let max_seq_len = eval_set
                        .sequences
                        .iter()
                        .map(|s| s.tokens.len())
                        .max()
                        .unwrap_or(2048);
                    let opts = CudaEngineOptions {
                        model_path,
                        ple_dir: ple,
                        dflash2_path: None,
                        dflash2_config_dir: None,
                        mtp_path: None,
                        draft_vocab_path: None,
                        expert_rank_path: rank,
                        expert_weights_from,
                        topology: topology.into(),
                        spec_mode: SpecMode::None,
                        kv_mode: kv_mode.into(),
                        moe_top_k,
                        max_ctx: ctx.max(max_seq_len + 64),
                        load_mtp: false,
                        gpu0_device: device,
                        gpu0_expert_frac,
                        loop_dir,
                        loop_depth,
                        loop_cd_omega,
                        control_vector,
                        cvec_mode: cvec_mode.into(),
                        cvec_layer_start,
                        cvec_layer_end,
                        attn_overlays: eval_attn_overlay
                            .as_deref()
                            .map(q4x_server::cuda_adapter::parse_attn_overlay_spec)
                            .transpose()?
                            .into_iter()
                            .collect(),
                        lm_head_overlays: eval_lm_head_overlay
                            .as_deref()
                            .map(q4x_server::cuda_adapter::parse_lm_head_overlay_spec)
                            .transpose()?
                            .into_iter()
                            .collect(),
                        writer_overlays: eval_writer_overlay
                            .as_deref()
                            .map(q4x_server::cuda_adapter::parse_writer_overlay_spec)
                            .transpose()?
                            .into_iter()
                            .collect(),
                        tokenizer: None,
                        burst_edit: false,
                        vision_tower_path: None,
                    };
                    let act_attn = opts.attn_overlays.first().map(|s| s.name.clone());
                    let act_lm = opts.lm_head_overlays.first().map(|s| s.name.clone());
                    let act_wr = opts.writer_overlays.first().map(|s| (s.name.clone(), s.default_scale));
                    let mut eng = CudaEngine::load(opts)?;
                    if act_attn.is_some() || act_lm.is_some() || act_wr.is_some() {
                        use q4x_server::engine::InferenceEngine;
                        eng.set_overlays(
                            act_attn.as_deref(),
                            act_lm.as_deref(),
                            act_wr.as_ref().map(|(n, _)| n.as_str()),
                            act_wr.as_ref().map(|(_, s)| *s),
                        )?;
                    }
                    let report = run_eval(&mut eng, &eval_set, per_pos.as_deref(), max_seqs)?;
                    println!("{}", serde_json::to_string_pretty(&report)?);
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (model, ple, rank, expert_weights_from, topology, kv_mode, moe_top_k, gpu0_expert_frac, device, loop_dir, loop_depth, loop_cd_omega, control_vector, cvec_mode, cvec_layer_start, cvec_layer_end, ctx, teacher, per_pos, max_seqs, eval_attn_overlay, eval_lm_head_overlay, eval_writer_overlay);
                    bail!(
                        "binary built without `--features cuda`; rebuild with `--features cuda` or pass `--mock`"
                    );
                }
            }
        }

        Cmd::Bench {
            model,
            ple,
            dflash2,
            dflash2_config,
            mtp,
            draft_vocab,
            rank,
            expert_weights_from,
            topology,
            kv_mode,
            moe_top_k,
            gpu0_expert_frac,
            device,
            loop_dir,
            loop_depth,
            loop_cd_omega,
            control_vector,
            cvec_mode,
            cvec_layer_start,
            cvec_layer_end,
            prompt_len,
            gen_len,
            spec,
            burst_edit,
            max_draft,
            runs,
            ctx,
            mock,
        } => {
            #[allow(unused_mut)]
            let mut spec_mode: SpecMode = if mtp.is_some() && matches!(spec, CliSpecMode::None) {
                SpecMode::Mtp
            } else if dflash2.is_some() && matches!(spec, CliSpecMode::None) {
                SpecMode::Dflash2
            } else {
                spec.into()
            };
            #[cfg(feature = "cuda")]
            if !mock && matches!(spec, CliSpecMode::None) && dflash2.is_none() {
                if let Some(m) = &model {
                    if m.is_file() {
                        if let Ok(q) = q4x_core::format::Q4xFile::open(m) {
                            if q.contains("dflash2.fc.weight") {
                                spec_mode = SpecMode::Dflash2;
                            }
                        }
                    }
                }
            }
            let bcfg = BenchConfig {
                prompt_len,
                gen_len,
                spec_mode,
                max_draft,
                runs,
            };
            if mock {
                let mut eng = MockEngine::new(MockEngineConfig {
                    context_limit: ctx.max(prompt_len + gen_len + 64),
                    spec_mode,
                    ..Default::default()
                });
                let report = run_bench(&mut eng, &bcfg)?;
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                #[cfg(feature = "cuda")]
                {
                    let model_path = model
                        .context("`--model <PATH>` is required for `q4x bench`")?;
                    let dflash2_cfg_dir = if dflash2.is_some() {
                        resolve_dflash2_config_dir(dflash2_config)
                    } else {
                        None
                    };
                    let bench_tok = resolve_tokenizer_dir(ple.as_deref(), Some(&model_path))
                        .and_then(|d| q4x_core::tokenizer::Qwen4Tokenizer::from_dir(&d).ok())
                        .map(Arc::new);
                    let opts = CudaEngineOptions {
                        model_path,
                        ple_dir: ple,
                        dflash2_path: dflash2,
                        dflash2_config_dir: dflash2_cfg_dir,
                        mtp_path: mtp,
                        draft_vocab_path: draft_vocab,
                        expert_rank_path: rank,
                        expert_weights_from,
                        topology: topology.into(),
                        spec_mode,
                        kv_mode: kv_mode.into(),
                        moe_top_k,
                        max_ctx: ctx.max(prompt_len + gen_len + 64),
                        load_mtp: spec_mode == SpecMode::Mtp,
                        gpu0_device: device,
                        gpu0_expert_frac,
                        loop_dir,
                        loop_depth,
                        loop_cd_omega,
                        control_vector,
                        cvec_mode: cvec_mode.into(),
                        cvec_layer_start,
                        cvec_layer_end,
                        attn_overlays: Vec::new(),
                        lm_head_overlays: Vec::new(),
                        writer_overlays: Vec::new(),
                        tokenizer: bench_tok,
                        burst_edit,
                        vision_tower_path: None,
                    };
                    let mut eng = CudaEngine::load(opts)?;
                    let report = run_bench(&mut eng, &bcfg)?;
                    println!("{}", serde_json::to_string_pretty(&report)?);
                }
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = (model, ple, dflash2, dflash2_config, mtp, draft_vocab, rank, expert_weights_from, topology, kv_mode, moe_top_k, gpu0_expert_frac, device, loop_dir, loop_depth, loop_cd_omega, control_vector, cvec_mode, cvec_layer_start, cvec_layer_end, burst_edit);
                    bail!(
                        "binary built without `--features cuda`; rebuild with `--features cuda` or pass `--mock`"
                    );
                }
            }
        }
    }

    Ok(())
}

fn parse_moe_top_k(s: &str) -> Result<usize, String> {
    match s {
        "8" => Ok(8),
        "16" => Ok(16),
        _ => Err("expected 8 (stock) or 16 (token_alpha)".into()),
    }
}

#[cfg(test)]
mod routing_tests {
    use super::*;

    #[test]
    fn expert_source_is_optional_and_requires_real_inference() {
        for command in ["serve", "bench", "eval"] {
            let path = |args: &[&str]| match Cli::try_parse_from(args).unwrap().cmd {
                Cmd::Serve { expert_weights_from, .. }
                | Cmd::Bench { expert_weights_from, .. }
                | Cmd::Eval { expert_weights_from, .. } => expert_weights_from,
            };
            assert_eq!(path(&["q4x", command]), None);
            let flag = "--expert-weights-from";
            assert_eq!(path(&["q4x", command, flag, "s.q4x"]), Some(PathBuf::from("s.q4x")));
            assert!(Cli::try_parse_from(["q4x", command, "--mock", flag, "s.q4x"]).is_err());
        }
    }

    #[test]
    fn serve_routing_defaults_to_calibrated_top16() {
        let default = Cli::try_parse_from(["q4x", "serve"]).unwrap();
        assert!(matches!(default.cmd, Cmd::Serve { moe_top_k: 16, .. }));
        let stock = Cli::try_parse_from(["q4x", "serve", "--moe-top-k", "8"]).unwrap();
        assert!(matches!(stock.cmd, Cmd::Serve { moe_top_k: 8, .. }));
        let eval_default = Cli::try_parse_from(["q4x", "eval"]).unwrap();
        assert!(matches!(eval_default.cmd, Cmd::Eval { moe_top_k: 8, .. }));
        assert!(Cli::try_parse_from(["q4x", "serve", "--moe-top-k", "12"]).is_err());
        assert!(Cli::try_parse_from(["q4x", "serve", "--mock"]).is_ok());
    }
}
