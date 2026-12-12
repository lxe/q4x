//! Model weight loading & GPU residency management for `q4x-cuda`.
//!
//! Loads from frozen `Q4X` v1 containers (`qwen4-q8.q4x`, `qwen4-best.q4x`, `qwen4-dflash2-q8.q4x`)
//! OR directly from HF BF16 sharded safetensors (for exact BF16 golden parity testing),
//! repacks `Q8_0` blocks to coalesced planar GPU layout on upload, distributes routed experts
//! across GPU0 + GPU1 using `ExpertRank` with automatic VRAM headroom budgeting, and keeps the
//! lossless 41 GB BF16 PLE N-gram table + 1 GB `embed_tokens` memory-mapped in host RAM with a
//! persistent zero-spawn prefetch worker thread.

use crate::gpu::{Arg, Buf, Gpu, Kernel};
use crate::handoff::Topology;
use anyhow::{bail, Context, Result};
use q4x_core::config::{DFlash2Config, LayerType, Qwen4Config, Qwen4TextConfig};
use q4x_core::cvec::{ControlVector, CvecMode};
use q4x_core::overlay::{
    AttnOverlaySpec, LmHeadOverlaySpec, MAX_WRITER_OVERLAYS, WriterOverlayData, WriterOverlaySpec,
};
use q4x_core::format::{
    DType, DraftVocabFile, ExpertRank, Q4xFile, TensorMeta, TrellisCodebook, TrellisMeta,
};
use q4x_core::safetensors::SafeTensors;
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;

/// Exact mirror of `struct ExpertSlot` in `src/kernels/moe.cuh` (64 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ExpertSlot {
    pub gu_ptr: u64,
    pub gu_aux1: u64,
    pub gu_aux2: u64,
    pub dn_ptr: u64,
    pub dn_aux1: u64,
    pub dn_aux2: u64,
    pub gu_fmt: i32, // 0=Q8R, 1=TRELLIS, 2=INT4_G128, 3=BF16
    pub dn_fmt: i32,
    pub gu_k2: i32,
    pub dn_k2: i32,
    pub cb: i32, // 0=3inst, 1=mcg, 2=mul1
    pub _pad: i32,
}

pub enum WeightMat {
    Bf16 {
        w: Buf,
        rows: usize,
        cols: usize,
    },
    /// Planar repacked Q8_0 (`qs: [rows, cols] i8`, `d: [rows, cols/32] f16`)
    Q8R {
        qs: Buf,
        d: Buf,
        rows: usize,
        cols: usize,
    },
    /// EXL3 Trellis (`packed: [cols/16, rows/16, 16*k2] B`, `suh: [cols] f16`, `svh: [rows] f16`)
    Trellis {
        packed: Buf,
        suh: Buf,
        svh: Buf,
        rows: usize,
        cols: usize,
        k2: i32,
        cb: i32,
    },
    /// INT4_G128 (`qweight: [rows, cols/2] u8`, `scales: [rows, cols/128] f16`, optional `zeros`)
    Int4G128 {
        qweight: Buf,
        scales: Buf,
        zeros: Option<Buf>,
        rows: usize,
        cols: usize,
    },
}

impl WeightMat {
    pub fn rows(&self) -> usize {
        match self {
            Self::Bf16 { rows, .. }
            | Self::Q8R { rows, .. }
            | Self::Trellis { rows, .. }
            | Self::Int4G128 { rows, .. } => *rows,
        }
    }
    pub fn cols(&self) -> usize {
        match self {
            Self::Bf16 { cols, .. }
            | Self::Q8R { cols, .. }
            | Self::Trellis { cols, .. }
            | Self::Int4G128 { cols, .. } => *cols,
        }
    }
    pub fn vram_bytes(&self) -> usize {
        match self {
            Self::Bf16 { w, .. } => w.bytes,
            Self::Q8R { qs, d, .. } => qs.bytes + d.bytes,
            Self::Trellis {
                packed, suh, svh, ..
            } => packed.bytes + suh.bytes + svh.bytes,
            Self::Int4G128 {
                qweight,
                scales,
                zeros,
                ..
            } => qweight.bytes + scales.bytes + zeros.as_ref().map_or(0, |z| z.bytes),
        }
    }
}

pub struct HcWeights {
    pub hc_norm: Buf,        // [HCD] bf16
    pub down: WeightMat,     // [LR, HCD] bf16 or Q8_0
    pub up: WeightMat,       // [HCD, LR] bf16 or Q8_0
    pub inject: Option<Buf>, // [HC, HCD] bf16 (None for final mixer)
    /// [HC, HCD] f16 copy of `inject` for the cuBLAS FP16 prefill path of weight-only Q8 HC sites.
    pub inject_f16: Option<Buf>,
}

pub struct PleProjWeights {
    pub key_proj: Buf,    // [HCD, D] bf16
    pub value_proj: Buf,  // [D, D] bf16
    pub conv1d: Buf,      // [HCD, 4] bf16
    pub norm_key: Buf,    // [HCD] bf16
    pub norm_query: Buf,  // [HCD] bf16
    pub norm_conv: Buf,   // [HCD] bf16
}

pub struct GdnWeights {
    pub in_proj_qkv: WeightMat, // [8192, 2048]
    pub in_proj_z: WeightMat,   // [4096, 2048]
    pub in_proj_a: Buf,         // [32, 2048] bf16
    pub in_proj_b: Buf,         // [32, 2048] bf16
    pub out_proj: WeightMat,    // [2048, 4096]
    pub conv1d: Buf,            // [8192, 4] bf16
    pub a_log: Buf,             // [32] bf16
    pub dt_bias: Buf,           // [32] bf16
    pub norm: Buf,              // [128] bf16
}

pub struct QsaWeights {
    pub q_proj: WeightMat,      // [8192, 2048]
    pub k_proj: WeightMat,      // [512, 2048]
    pub v_proj: WeightMat,      // [512, 2048]
    pub o_proj: WeightMat,      // [2048, 4096]
    pub q_norm: Buf,            // [256] bf16
    pub k_norm: Buf,            // [256] bf16
    pub idx_qk_proj: Buf,       // [640, 2048] bf16
    pub idx_q_ln: Buf,          // [128] bf16
    pub idx_k_ln: Buf,          // [128] bf16
}

pub enum AttnWeights {
    Gdn(GdnWeights),
    Qsa(QsaWeights),
}

pub struct SharedExpertWeights {
    pub gate_proj: WeightMat, // [512, 2048]
    pub up_proj: WeightMat,   // [512, 2048]
    pub down_proj: WeightMat, // [2048, 512]
    pub gate_scalar: Buf,     // [1, 2048] bf16
}

/// GPU-resident expert arena for one layer on one GPU.
pub struct LayerExpertPool {
    /// Device residency table `[256] ExpertSlot`
    pub slots_dev: Buf,
    /// Single contiguous backing allocation for all resident experts in this layer (minimizes cuMemAlloc overhead!)
    pub arena: Buf,
    pub n_resident: usize,
    pub has_trellis: bool,
    pub only_mul1_10_12: bool,
    pub has_q8: bool,
    pub has_other_non_trellis: bool,
}

pub struct LayerWeights {
    /// Which GPU owns this layer's dense weights (`0` for ExpertSplit/SingleGpu; `0` or `1` for Pp2)
    pub dense_gpu: usize,
    pub ple: Option<PleProjWeights>,
    pub attn_hc: HcWeights,
    pub attn: AttnWeights,
    pub mlp_hc: HcWeights,
    pub router_gate: Buf, // [256, 2048] bf16
    pub shared: SharedExpertWeights,
    pub experts_g0: LayerExpertPool,
    pub experts_g1: Option<LayerExpertPool>,
}

pub struct MtpWeights {
    pub pre_fc_norm_emb: Buf,    // [2048] bf16
    pub pre_fc_norm_hid: Buf,    // [8192] bf16
    pub fc_embedding: WeightMat, // [2048, 2048] bf16 or q8_0
    pub fc_hidden: WeightMat,    // [2048, 2048] bf16 or q8_0
    pub layer: LayerWeights,
    pub final_hc: HcWeights,
}

pub struct DFlash2LayerWeights {
    pub input_ln: Buf,            // [2048] bf16
    pub post_attn_ln: Buf,        // [2048] bf16
    pub attn_conv_base: Buf,      // [2, 2, 2048] bf16 (pre=[0], post=[1])
    pub attn_conv_proj: Buf,      // [512, 2048] bf16
    pub mlp_conv_base: Buf,       // [2, 2, 2048] bf16
    pub mlp_conv_proj: Buf,       // [512, 2048] bf16
    pub q_proj: WeightMat,        // [2048, 2048]
    pub k_proj: WeightMat,        // [256, 2048]
    pub v_proj: WeightMat,        // [256, 2048]
    pub o_proj: WeightMat,        // [2048, 2048]
    pub q_norm: Buf,              // [128] bf16
    pub k_norm: Buf,              // [128] bf16
    pub gate_proj: WeightMat,     // [6144, 2048]
    pub up_proj: WeightMat,       // [6144, 2048]
    pub down_proj: WeightMat,     // [2048, 6144]
}

pub struct DFlash2SelectorWeights {
    pub rank: usize,          // e.g. 256 (multiple of 128)
    pub top_k: usize,         // e.g. 16 (<= 32)
    pub vocab_size: usize,    // 248320
    pub hidden_proj: Buf,     // [rank, 2048] bf16
    pub pred_qwords: Buf,     // [vocab_size, rank/8] u32 (INT4-g128)
    pub pred_scales: Buf,     // [vocab_size, rank/128] f16
    pub succ_qwords: Buf,     // [vocab_size, rank/8] u32 (INT4-g128)
    pub succ_scales: Buf,     // [vocab_size, rank/128] f16
}

pub struct DFlash2Weights {
    pub cfg: DFlash2Config,
    pub fc: WeightMat,            // [2048, 10240]
    pub hidden_norm: Buf,         // [2048] bf16
    pub layers: Vec<DFlash2LayerWeights>,
    pub norm: Buf,                // [2048] bf16
    pub selector: Option<DFlash2SelectorWeights>,
}

/// Backing zero-copy mmap store for host-RAM PLE N-gram shards + `embed_tokens`
/// (either an external HF sharded SafeTensors directory or a self-contained single-amalgam `.q4x`).
pub enum HostTensorStore {
    SafeTensors(Arc<SafeTensors>),
    Q4x(Arc<Q4xFile>),
}

impl HostTensorStore {
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        match self {
            Self::SafeTensors(st) => Ok(st.tensor_bytes(name)?.1),
            Self::Q4x(q) => Ok(q.tensor_bytes(name)?.1),
        }
    }

    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        match self {
            Self::SafeTensors(st) => Ok(&st.get(name)?.shape),
            Self::Q4x(q) => Ok(&q
                .header
                .tensors
                .get(name)
                .with_context(|| format!("missing tensor {name} in amalgam Q4X"))?
                .shape),
        }
    }

    pub fn is_q8(&self, name: &str) -> bool {
        match self {
            Self::SafeTensors(_) => false,
            Self::Q4x(q) => q
                .header
                .tensors
                .get(name)
                .is_some_and(|m| m.dtype == DType::Q8_0),
        }
    }
}

/// Host-RAM zero-copy PLE N-gram table (40.96 GB lossless BF16 or 21.76 GB Q8_0 across 128 shards)
/// + `embed_tokens` (1.02 GB lossless BF16), plus persistent prefetch worker thread!
pub struct HostEmbedPle {
    pub store: HostTensorStore,
    pub ple_is_q8: bool,
    pub embed_name: String,
    pub embed_dim: usize,
    pub vocab_size: usize,
    // PLE N-gram hash params (from Layer 1)
    pub multipliers: Vec<u64>,     // [3]
    pub head_offsets: Vec<u64>,    // [16]
    pub head_vocab_sizes: Vec<u64>,// [16]
    pub shard_rows: usize,         // 1_250_028
    pub head_dim: usize,           // 128
    pub ngram_size: usize,         // 3
    pub heads_per_ngram: usize,    // 8
    pub eos_token_id: u32,         // 248044
    pub shard_names: Vec<String>,  // 128 shard tensor names
}

impl HostEmbedPle {
    pub fn open_from_q4x(q4x: Arc<Q4xFile>, cfg: &Qwen4TextConfig) -> Result<Self> {
        let ple_pfx = "model.language_model.layers.1.ple.ple_embedding";
        let read_i64_vec = |name: &str| -> Result<Vec<u64>> {
            let bytes = q4x.tensor_bytes(name)?.1;
            Ok(bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u64)
                .collect())
        };
        let multipliers = read_i64_vec(&format!("{ple_pfx}.layer_multipliers"))?;
        let head_offsets = read_i64_vec(&format!("{ple_pfx}.ngram_heads_offsets"))?;
        let head_vocab_sizes = read_i64_vec(&format!("{ple_pfx}.ngram_heads_vocab_sizes"))?;

        let mut shard_names = Vec::with_capacity(128);
        for s in 0..128 {
            shard_names.push(format!("{ple_pfx}.ngram_embedding.shard_{s}.weight"));
        }
        let store = HostTensorStore::Q4x(q4x);
        let ple_is_q8 = store.is_q8(&shard_names[0]);
        let s0_shape = store.shape(&shard_names[0])?;
        let shard_rows = s0_shape[0];
        let head_dim = s0_shape[1];

        Ok(Self {
            store,
            ple_is_q8,
            embed_name: "model.language_model.embed_tokens.weight".to_string(),
            embed_dim: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            shard_rows,
            head_dim,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos_token_id: cfg.eos_token_id,
            shard_names,
        })
    }

    pub fn open(
        source_dir: &Path,
        cfg: &Qwen4TextConfig,
        q4x: Option<&Q4xFile>,
    ) -> Result<Self> {
        // Standalone Q4X PLE file (e.g. `--ple qwen4-ple-q8.q4x`)
        if source_dir.is_file() {
            return Self::open_from_q4x(Arc::new(Q4xFile::open(source_dir)?), cfg);
        }
        // Open only embed_tokens + PLE shards (never mmap 64 GB of BF16 experts if using Q4X!)
        let idx_path = source_dir.join("model.safetensors.index.json");
        let idx_val: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&idx_path)
                .with_context(|| format!("read {}", idx_path.display()))?,
        )?;
        let wm = idx_val["weight_map"].as_object().context("weight_map")?;
        let mut wanted: Vec<&str> = Vec::with_capacity(140);
        for k in wm.keys() {
            if k == "model.language_model.embed_tokens.weight"
                || k.contains(".ple.ple_embedding.")
            {
                wanted.push(k.as_str());
            }
        }
        let st = SafeTensors::open_selected(source_dir, &wanted)?;
        st.advise_random();

        let ple_pfx = "model.language_model.layers.1.ple.ple_embedding";
        let read_i64_vec = |name: &str| -> Result<Vec<u64>> {
            let bytes = if let Some(q) = q4x {
                if q.contains(name) {
                    q.tensor_bytes(name)?.1
                } else {
                    st.tensor_bytes(name)?.1
                }
            } else {
                st.tensor_bytes(name)?.1
            };
            Ok(bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u64)
                .collect())
        };

        let multipliers = read_i64_vec(&format!("{ple_pfx}.layer_multipliers"))?;
        let head_offsets = read_i64_vec(&format!("{ple_pfx}.ngram_heads_offsets"))?;
        let head_vocab_sizes = read_i64_vec(&format!("{ple_pfx}.ngram_heads_vocab_sizes"))?;

        let mut shard_names = Vec::with_capacity(128);
        for s in 0..128 {
            shard_names.push(format!("{ple_pfx}.ngram_embedding.shard_{s}.weight"));
        }
        let s0_meta = st.get(&shard_names[0])?;
        let shard_rows = s0_meta.shape[0];
        let head_dim = s0_meta.shape[1];

        Ok(Self {
            store: HostTensorStore::SafeTensors(Arc::new(st)),
            ple_is_q8: false,
            embed_name: "model.language_model.embed_tokens.weight".to_string(),
            embed_dim: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            multipliers,
            head_offsets,
            head_vocab_sizes,
            shard_rows,
            head_dim,
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos_token_id: cfg.eos_token_id,
            shard_names,
        })
    }

    /// Gather `[tokens.len(), 2048]` BF16 embeddings into `out_u16`.
    pub fn gather_embed_bf16(&self, tokens: &[u32], out_u16: &mut Vec<u16>) -> Result<()> {
        out_u16.resize(tokens.len() * self.embed_dim, 0);
        self.gather_embed_bf16_into(tokens, out_u16)
    }

    /// Zero-allocation gather of `[tokens.len(), 2048]` BF16 embeddings straight into a caller slice
    /// (e.g. pinned `embed_stage`), avoiding heap allocation + intermediate memcpy on hot decode steps.
    pub fn gather_embed_bf16_into(&self, tokens: &[u32], dst: &mut [u16]) -> Result<()> {
        let raw = self.store.tensor_bytes(&self.embed_name)?;
        let row_bytes = self.embed_dim * 2;
        let dim = self.embed_dim;
        for (i, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.vocab_size - 1);
            let slice = &raw[tid * row_bytes..(tid + 1) * row_bytes];
            let u16s: &[u16] = bytemuck::cast_slice(slice);
            dst[i * dim..(i + 1) * dim].copy_from_slice(u16s);
        }
        Ok(())
    }

    /// Compute exact Qwen4 Layer-1 PLE N-gram row indices `[tokens.len(), 16]` for tokens placed at
    /// `history_before` followed by `tokens`. Matches `qwen4exp.cpp` & `golden_layers.safetensors`!
    pub fn compute_ple_ids(&self, history_before: &[u32], tokens: &[u32]) -> Vec<u64> {
        let n_heads = self.head_offsets.len(); // 16
        let mut out = vec![0u64; tokens.len() * n_heads];
        let eos = self.eos_token_id;
        let n_hist = history_before.len();

        let token_at = |global_idx: isize| -> Option<u32> {
            if global_idx < 0 {
                return None;
            }
            let g = global_idx as usize;
            if g < n_hist {
                Some(history_before[g])
            } else {
                tokens.get(g - n_hist).copied()
            }
        };

        for (i, &cur_tok) in tokens.iter().enumerate() {
            let gpos = (n_hist + i) as isize;
            let mut ctx = [0u64; 4];
            ctx[0] = cur_tok as u64;
            let mut cut = false;
            for s in 1..self.ngram_size {
                let prev = if cut {
                    None
                } else {
                    token_at(gpos - s as isize)
                };
                match prev {
                    Some(t) if t != eos => ctx[s] = t as u64,
                    _ => {
                        cut = true;
                        ctx[s] = eos as u64;
                    }
                }
            }

            for n in 2..=self.ngram_size {
                let mut mixed = ctx[0].wrapping_mul(self.multipliers[0]);
                for j in 1..n {
                    mixed ^= ctx[j].wrapping_mul(self.multipliers[j]);
                }
                let base = (n - 2) * self.heads_per_ngram;
                for g in 0..self.heads_per_ngram {
                    let h = base + g;
                    let row = (mixed % self.head_vocab_sizes[h]) + self.head_offsets[h];
                    out[i * n_heads + h] = row;
                }
            }
        }
        out
    }

    /// Gather `[tokens.len(), 2048]` BF16 PLE lookup vectors from the 128 mmap'd shards in host RAM.
    pub fn gather_ple_bf16(
        &self,
        history_before: &[u32],
        tokens: &[u32],
        out_u16: &mut Vec<u16>,
    ) -> Result<Vec<u64>> {
        let ids = self.compute_ple_ids(history_before, tokens);
        self.gather_ple_from_ids(&ids, out_u16)?;
        Ok(ids)
    }

    /// Zero-dequant raw Q8_0 PLE gather directly into a pinned staging byte slice!
    /// Each row is `(head_dim / 32) * 34` bytes (2,176 B for D=2048); GPU `ple_q8_to_f32` unpacks directly to FP32.
    pub fn gather_ple_q8_raw(
        &self,
        history_before: &[u32],
        tokens: &[u32],
        out_bytes: &mut [u8],
    ) -> Result<usize> {
        debug_assert!(self.ple_is_q8);
        let ids = self.compute_ple_ids(history_before, tokens);
        let row_bytes = (self.head_dim / 32) * 34;
        let total = ids.len() * row_bytes;
        debug_assert!(out_bytes.len() >= total);
        for (i, &row) in ids.iter().enumerate() {
            let shard = (row as usize) / self.shard_rows;
            let local = (row as usize) % self.shard_rows;
            let raw = self.store.tensor_bytes(&self.shard_names[shard])?;
            let src = &raw[local * row_bytes..(local + 1) * row_bytes];
            out_bytes[i * row_bytes..(i + 1) * row_bytes].copy_from_slice(src);
        }
        Ok(total)
    }

    pub fn gather_ple_from_ids(&self, ids: &[u64], out_u16: &mut Vec<u16>) -> Result<()> {
        out_u16.clear();
        out_u16.reserve(ids.len() * self.head_dim);
        if !self.ple_is_q8 {
            let row_bytes = self.head_dim * 2;
            for &row in ids {
                let shard = (row as usize) / self.shard_rows;
                let local = (row as usize) % self.shard_rows;
                let raw = self.store.tensor_bytes(&self.shard_names[shard])?;
                let slice = &raw[local * row_bytes..(local + 1) * row_bytes];
                let u16s: &[u16] = bytemuck::cast_slice(slice);
                out_u16.extend_from_slice(u16s);
            }
        } else {
            // Q8_0 row layout: (head_dim / 32) blocks x 34 bytes (2B f16 scale d + 32B i8 qs)
            let n_blocks = self.head_dim / 32;
            let row_bytes = n_blocks * 34;
            for &row in ids {
                let shard = (row as usize) / self.shard_rows;
                let local = (row as usize) % self.shard_rows;
                let raw = self.store.tensor_bytes(&self.shard_names[shard])?;
                let slice = &raw[local * row_bytes..(local + 1) * row_bytes];
                for blk in slice.chunks_exact(34) {
                    let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    for &qb in &blk[2..] {
                        let v = (qb as i8 as f32) * d;
                        out_u16.push(half::bf16::from_f32(v).to_bits());
                    }
                }
            }
        }
        Ok(())
    }

    /// Sequentially fault all 128 PLE N-gram shards (40.96 GB BF16 or 21.76 GB Q8_0) + `embed_tokens`
    /// into the Linux page cache so Layer-1 PLE gathers hit DRAM (~0.1 ms) instead of cold NVMe faults.
    /// Controlled by `Q4X_PLE_PREWARM`: default = background thread when sufficient RAM is available;
    /// `"sync"` = block until warm (for deterministic benchmarks); `"0"` = disable.
    pub fn maybe_prewarm_ram(host: &Arc<Self>) {
        let mode = std::env::var("Q4X_PLE_PREWARM").unwrap_or_else(|_| "bg".into());
        if mode == "0" || mode.eq_ignore_ascii_case("off") || mode.eq_ignore_ascii_case("false") {
            return;
        }
        let avail_gb = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|s| {
                s.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| {
                    l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb / (1024 * 1024))
                })
            })
            .unwrap_or(0);
        let min_gb = if host.ple_is_q8 { 28 } else { 48 };
        if avail_gb < min_gb && mode != "force" && mode != "sync" {
            return;
        }
        let sync_mode = mode.eq_ignore_ascii_case("sync");
        let h = Arc::clone(host);
        let work = move || {
            let t0 = std::time::Instant::now();
            let mut sum = 0u64;
            if let Ok(raw) = h.store.tensor_bytes(&h.embed_name) {
                for off in (0..raw.len()).step_by(4096) {
                    sum = sum.wrapping_add(unsafe { std::ptr::read_volatile(raw.as_ptr().add(off)) } as u64);
                }
            }
            let n = h.shard_names.len();
            let n_threads = 4usize.min(n.max(1));
            let chunk = n.div_ceil(n_threads);
            let mut handles = Vec::with_capacity(n_threads);
            for t in 0..n_threads {
                let start = t * chunk;
                let end = (start + chunk).min(n);
                if start >= end {
                    continue;
                }
                let ht = Arc::clone(&h);
                handles.push(std::thread::spawn(move || {
                    let mut local = 0u64;
                    for s in start..end {
                        if let Ok(raw) = ht.store.tensor_bytes(&ht.shard_names[s]) {
                            // Sequential 4 KiB page touch pulls shard into Linux page cache at NVMe speed
                            for off in (0..raw.len()).step_by(4096) {
                                local = local.wrapping_add(
                                    unsafe { std::ptr::read_volatile(raw.as_ptr().add(off)) } as u64,
                                );
                            }
                        }
                    }
                    local
                }));
            }
            for j in handles {
                if let Ok(v) = j.join() {
                    sum = sum.wrapping_add(v);
                }
            }
            std::hint::black_box(sum);
            eprintln!(
                "[q4x] PLE RAM pre-warm complete ({} shards, {:.2}s)",
                n,
                t0.elapsed().as_secs_f64()
            );
        };
        if sync_mode {
            work();
        } else {
            let _ = std::thread::Builder::new()
                .name("q4x-ple-prewarm".into())
                .spawn(work);
        }
    }
}

/// Persistent zero-spawn PLE prefetch worker: gathers Layer-1 PLE rows in host RAM while GPU0
/// executes Layer 0 so PLE adds ~0 ms latency to decode!
pub struct PlePrefetcher {
    tx: mpsc::Sender<Vec<u64>>,
    rx: mpsc::Receiver<Result<Vec<u16>>>,
    _handle: Option<JoinHandle<()>>,
}

impl PlePrefetcher {
    pub fn spawn(host: Arc<HostEmbedPle>) -> Self {
        let (tx, req_rx) = mpsc::channel::<Vec<u64>>();
        let (res_tx, rx) = mpsc::channel::<Result<Vec<u16>>>();
        let handle = std::thread::Builder::new()
            .name("q4x-ple-prefetch".into())
            .spawn(move || {
                let mut buf = Vec::with_capacity(16 * 2048);
                while let Ok(ids) = req_rx.recv() {
                    let r = host.gather_ple_from_ids(&ids, &mut buf).map(|_| buf.clone());
                    if res_tx.send(r).is_err() {
                        break;
                    }
                }
            })
            .expect("spawn q4x-ple-prefetch");
        Self {
            tx,
            rx,
            _handle: Some(handle),
        }
    }

    pub fn start(&self, ids: Vec<u64>) {
        let _ = self.tx.send(ids);
    }

    pub fn wait(&self) -> Result<Vec<u16>> {
        self.rx
            .recv()
            .context("PLE prefetch thread exited unexpectedly")?
    }
}

/// Per-layer cross-pass residual mixer weights for `Looped-Qwen4-35B-A3B` (`L15, 19, 23, 27`).
pub struct LoopMixerLayerWeights {
    pub norm_w: Buf,              // [8192] f32 (zero-centered: 1 + w)
    pub mix_a_bf16: Buf,          // [rank, 8192] bf16 (transposed from [8192, rank])
    pub mix_b_bf16: Buf,          // [8192, rank] bf16 (transposed from [rank, 8192])
    pub pass_gamma: Vec<Buf>,     // [num_passes - 1], each [8192] f32
    pub pass_one_plus_dk: Vec<Buf>, // [num_passes - 1], each [8192] f32
}

/// Loaded `Looped-Qwen4-35B-A3B` Open-Channel pure-recurrence sidecar (`mlx/default_t*` or `sushi/default_t*`).
pub struct LoopAdapterWeights {
    pub num_passes: usize,        // effective passes T (2 or 3)
    pub core_start: usize,        // 12
    pub core_end: usize,          // 28
    pub rank: usize,              // 128
    pub delta_rms_match: bool,
    pub s_hat_mul_ref: bool,
    pub loop_cd_omega: f32,
    pub loop_cd_ref_first: bool,
    pub norm_a_w: Buf,            // [8192] f32 (zero-centered: 1 + w)
    pub norm_s_w: Buf,            // [8192] f32 (zero-centered: 1 + w)
    pub entry_a_s_bf16: Buf,      // [rank, 8192] bf16 (ns half of [16384, rank])
    pub entry_a_a_bf16: Buf,      // [rank, 8192] bf16 (na half of [16384, rank])
    pub entry_b_bf16: Buf,        // [8192, rank] bf16 (transposed from [rank, 8192])
    pub pass_gs: Vec<Buf>,        // [num_passes - 1], each [8192] f32
    pub pass_gm: Vec<Buf>,        // [num_passes - 1], each [8192] f32
    /// Indexed by layer `0..n_layers` (`Some` at `mixer_layers`, e.g. `[15, 19, 23, 27]`)
    pub mixers: Vec<Option<LoopMixerLayerWeights>>,
}

/// One GPU shard of bit-split planar Q8_0 (`Q80P`: hi4 + mid2 + lo2 + d) for `lm_head`.
pub struct Q80pShard {
    pub hi4: Buf,          // [rows, cols/2] u8 (uint4 per 32-elem block)
    pub mid2: Buf,         // [rows, cols/4] u8 (uint2 per 32-elem block)
    pub lo2: Buf,          // [rows, cols/4] u8 (uint2 per 32-elem block)
    pub d: Buf,            // [rows, cols/32] f16
    pub rows: usize,
    pub row_offset: usize,
}

/// Bit-split `Q80P` LM head, optionally split 50/50 across GPU0 + GPU1 in `ExpertSplit` mode!
pub struct LmHeadQ80p {
    pub g0: Q80pShard,
    pub g1: Option<Q80pShard>,
    pub total_rows: usize,
    pub cols: usize,
}

/// LM head weight representation: either fast bit-split `Q80p` (default for Q8_0 K=2048) or dense `WeightMat`.
pub enum LmHeadMat {
    Q80p(LmHeadQ80p),
    Dense(WeightMat),
}

impl LmHeadMat {
    #[inline]
    pub fn rows(&self) -> usize {
        match self {
            Self::Q80p(q) => q.total_rows,
            Self::Dense(w) => w.rows(),
        }
    }
    #[inline]
    pub fn is_q8_like(&self) -> bool {
        matches!(self, Self::Q80p(_) | Self::Dense(WeightMat::Q8R { .. }))
    }
}

/// GPU-resident runtime control vector (refusal / steering direction per layer).
pub struct CvecWeights {
    pub dirs_g0: Vec<Option<Buf>>,
    pub dirs_g1: Option<Vec<Option<Buf>>>,
    pub scale_g0: Buf,
    pub scale_g1: Option<Buf>,
    pub default_scale: f32,
    pub active_scale: f32,
    pub mode: CvecMode,
    pub layer_start: usize,
    pub layer_end: usize,
}

impl CvecWeights {
    pub fn covers(&self, layer: usize) -> bool {
        self.dirs_g0.get(layer).is_some_and(|v| v.is_some())
            || self
                .dirs_g1
                .as_ref()
                .and_then(|v| v.get(layer))
                .is_some_and(|v| v.is_some())
    }
}

/// Per-layer exact dense attention weight replacement for `--attn-overlay` (e.g. `ukisai/Swift-Qwen4-35B-A3B`).
pub enum LayerAttnOverlay {
    Gdn {
        in_proj_qkv: WeightMat,
        in_proj_z: WeightMat,
        out_proj: WeightMat,
    },
    Qsa {
        q_proj: WeightMat,
        k_proj: WeightMat,
        v_proj: WeightMat,
        o_proj: WeightMat,
    },
}

/// One named dense attention overlay (130 GDN + QSA projection matrices in `Q8_0` / `BF16`, ~1.36 GB VRAM).
pub struct NamedAttnOverlay {
    pub name: String,
    pub layers: Vec<LayerAttnOverlay>,
}

/// One named LM head overlay (e.g., `styletune` from Gryphe/Qwen4-35B-A3B-StyleTune).
pub struct NamedLmHeadOverlay {
    pub name: String,
    pub lm_head: LmHeadMat,
    pub draft_lm_head: Option<WeightMat>,
}

/// C-ABI per-site writer-projection descriptor matching `struct WriterSiteDesc` in `hc.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WriterSiteDescC {
    pub ptrs: [u64; MAX_WRITER_OVERLAYS],
    pub ranks: [i32; MAX_WRITER_OVERLAYS],
    pub base_s: [f32; MAX_WRITER_OVERLAYS],
}

impl Default for WriterSiteDescC {
    fn default() -> Self {
        Self {
            ptrs: [0; MAX_WRITER_OVERLAYS],
            ranks: [0; MAX_WRITER_OVERLAYS],
            base_s: [0.0; MAX_WRITER_OVERLAYS],
        }
    }
}

/// C-ABI runtime switch matching `struct WriterOverlayControl` in `hc.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct WriterOverlayControlC {
    pub active_idx: i32,
    pub scale: f32,
}

/// GPU-resident table of up to `MAX_WRITER_OVERLAYS` writer-projection overlays.
/// Switching between Base (`active_idx = -1`) and any loaded overlay requires only an 8-byte
/// `htod_async` write to `ctrl_g0` (and `ctrl_g1` in PP2) with ZERO CUDA graph re-capture!
pub struct WriterOverlayGpu {
    pub names: Vec<String>,
    pub default_scales: Vec<f32>,
    /// Keep all uploaded basis vectors alive on GPU0/GPU1 for the lifetime of `ModelWeights`.
    pub _basis_bufs_g0: Vec<Buf>,
    pub _basis_bufs_g1: Vec<Buf>,
    /// Per-site `WriterSiteDescC` buffers on GPU0 (`None` if no loaded overlay touches that site).
    pub embed_g0: Option<Buf>,
    pub ple_val_g0: Option<Buf>,
    pub attn_g0: Vec<Option<Buf>>,
    pub mlp_g0: Vec<Option<Buf>>,
    /// Per-site `WriterSiteDescC` buffers on GPU1 (PP2 dense layers only).
    pub attn_g1: Option<Vec<Option<Buf>>>,
    pub mlp_g1: Option<Vec<Option<Buf>>>,
    /// 8-byte `WriterOverlayControlC` on GPU0 (and GPU1 if PP2).
    pub ctrl_g0: Buf,
    pub ctrl_g1: Option<Buf>,
}

impl WriterOverlayGpu {
    pub fn find(&self, name: &str) -> Option<(usize, f32)> {
        self.names
            .iter()
            .position(|n| n.eq_ignore_ascii_case(name))
            .map(|i| (i, self.default_scales[i]))
    }

    pub fn attn_ptr(&self, dense_gpu: usize, layer: usize) -> Option<u64> {
        if dense_gpu == 0 {
            self.attn_g0.get(layer).and_then(|b| b.as_ref()).map(|b| b.ptr)
        } else {
            self.attn_g1
                .as_ref()
                .and_then(|v| v.get(layer))
                .and_then(|b| b.as_ref())
                .map(|b| b.ptr)
        }
    }

    pub fn mlp_ptr(&self, dense_gpu: usize, layer: usize) -> Option<u64> {
        if dense_gpu == 0 {
            self.mlp_g0.get(layer).and_then(|b| b.as_ref()).map(|b| b.ptr)
        } else {
            self.mlp_g1
                .as_ref()
                .and_then(|v| v.get(layer))
                .and_then(|b| b.as_ref())
                .map(|b| b.ptr)
        }
    }
}

/// Complete loaded GPU + host-RAM weights for `Qwen/Qwen4-35B-A3B`.
pub struct ModelWeights {
    pub cfg: Qwen4Config,
    pub topology: Topology,
    pub pp_split_layer: usize,
    pub layers: Vec<LayerWeights>,
    pub final_hc: HcWeights,
    pub lm_head: LmHeadMat,
    /// Optional contiguous 40K draft LM head (`WeightMat::Q8R` on GPU0, 85 MiB) for fast coalesced DFlash2/MTP!
    pub draft_lm_head: Option<WeightMat>,
    /// Optional runtime dense attention overlays (e.g., `Swift-Qwen4-35B-A3B`) indexed 0..N (engine idx = 1..=N).
    pub attn_overlays: Vec<NamedAttnOverlay>,
    /// Optional runtime `lm_head` overlays (e.g., Gryphe StyleTune) indexed 0..N (engine idx = 1..=N).
    pub lm_head_overlays: Vec<NamedLmHeadOverlay>,
    /// Optional calibrated 40K draft vocabulary token IDs uploaded to GPU0 (`[n_draft] i32`)
    pub draft_vocab_ids: Option<Vec<u32>>,
    pub draft_vocab_dev: Option<Buf>,
    /// Contiguous 40K BF16 draft-vocab embeddings on GPU0 (`[n_draft, 2048]` bf16, ~156 MiB) for
    /// 0-sync in-graph multi-step stochastic MTP draft chaining!
    pub draft_embed_bf16: Option<Buf>,
    pub mtp: Option<MtpWeights>,
    pub dflash2: Option<DFlash2Weights>,
    pub loop_adapter: Option<LoopAdapterWeights>,
    pub cvec: Option<CvecWeights>,
    pub writer_overlays: Option<WriterOverlayGpu>,
    pub host: Arc<HostEmbedPle>,
    pub ple_prefetch: PlePrefetcher,
    pub gpu0_weight_bytes: usize,
    pub gpu1_weight_bytes: usize,
}

/// Unified tensor source: either a `Q4X` v1 file or a raw HF BF16 `SafeTensors` directory.
enum WeightSource<'a> {
    Q4x(&'a Q4xFile),
    Bf16St(&'a SafeTensors),
}

impl<'a> WeightSource<'a> {
    fn contains(&self, name: &str) -> bool {
        match self {
            Self::Q4x(f) => f.contains(name),
            Self::Bf16St(st) => st.contains(name),
        }
    }

    fn upload_bf16(&self, gpu: &Gpu, name: &str) -> Result<Buf> {
        match self {
            Self::Q4x(f) => {
                let (tm, bytes) = f.tensor_bytes(name)?;
                if tm.dtype != DType::BF16 {
                    bail!("expected BF16 for {name}, got {:?}", tm.dtype);
                }
                gpu.upload(bytes)
            }
            Self::Bf16St(st) => {
                let (_, bytes) = st.tensor_bytes(name)?;
                gpu.upload(bytes)
            }
        }
    }

    fn upload_mat(&self, gpu: &Gpu, repack_k: Kernel, name: &str) -> Result<WeightMat> {
        match self {
            Self::Bf16St(st) => {
                let (meta, bytes) = st.tensor_bytes(name)?;
                let rows = meta.shape[0];
                let cols = meta.shape[1];
                let w = gpu.upload(bytes)?;
                Ok(WeightMat::Bf16 { w, rows, cols })
            }
            Self::Q4x(f) => {
                let (tm, bytes) = f.tensor_bytes(name)?;
                let rows = tm.shape[0];
                let cols = tm.shape[1];
                upload_mat_bytes(gpu, repack_k, tm, bytes, rows, cols)
            }
        }
    }
}

fn codebook_id(cb: TrellisCodebook) -> i32 {
    match cb {
        TrellisCodebook::ThreeInst => 0,
        TrellisCodebook::Mcg | TrellisCodebook::T16 => 1,
        TrellisCodebook::Mul1 => 2,
    }
}

fn upload_mat_bytes(
    gpu: &Gpu,
    repack_k: Kernel,
    tm: &TensorMeta,
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<WeightMat> {
    match tm.dtype {
        DType::BF16 => Ok(WeightMat::Bf16 {
            w: gpu.upload(bytes)?,
            rows,
            cols,
        }),
        DType::Q8_0 => {
            let tmp = gpu.upload(bytes)?;
            let qs = gpu.alloc(rows * cols)?;
            let d = gpu.alloc(rows * (cols / 32) * 2)?;
            let nblocks = rows * (cols / 32);
            gpu.launch(
                repack_k,
                ((nblocks as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(tmp.ptr),
                    Arg::P(qs.ptr),
                    Arg::P(d.ptr),
                    Arg::I(rows as i32),
                    Arg::I(cols as i32),
                ],
            )?;
            gpu.sync()?;
            Ok(WeightMat::Q8R { qs, d, rows, cols })
        }
        DType::Q8_0Gpu => {
            let qs_len = rows * cols;
            let qs = gpu.upload(&bytes[..qs_len])?;
            let d = gpu.upload(&bytes[qs_len..])?;
            Ok(WeightMat::Q8R { qs, d, rows, cols })
        }
        DType::Trellis => {
            let tmeta = tm.trellis_meta().context("missing TrellisMeta")?;
            let packed_bytes = (cols / 16) * (rows / 16) * 16 * (tmeta.k2 as usize);
            let suh_bytes = cols * 2;
            let svh_bytes = rows * 2;
            let packed = gpu.upload(&bytes[..packed_bytes])?;
            let suh = gpu.upload(&bytes[packed_bytes..packed_bytes + suh_bytes])?;
            let svh = gpu.upload(
                &bytes[packed_bytes + suh_bytes..packed_bytes + suh_bytes + svh_bytes],
            )?;
            Ok(WeightMat::Trellis {
                packed,
                suh,
                svh,
                rows,
                cols,
                k2: tmeta.k2 as i32,
                cb: codebook_id(tmeta.codebook),
            })
        }
        DType::Int4G128 => {
            let imeta = tm.int4_meta().context("missing Int4Meta")?;
            let qw_bytes = rows * (cols / 2);
            let sc_bytes = rows * (cols / imeta.group_size) * 2;
            let qweight = gpu.upload(&bytes[..qw_bytes])?;
            let scales = gpu.upload(&bytes[qw_bytes..qw_bytes + sc_bytes])?;
            let zeros = if imeta.symmetric {
                None
            } else {
                Some(gpu.upload(&bytes[qw_bytes + sc_bytes..qw_bytes + 2 * sc_bytes])?)
            };
            Ok(WeightMat::Int4G128 {
                qweight,
                scales,
                zeros,
                rows,
                cols,
            })
        }
        other => bail!("unsupported WeightMat dtype {other:?}"),
    }
}

/// Repack a standard Q8_0 byte slice `[rows, cols]` on CPU into planar `(qs, d)` bytes.
/// Used when packing 128+ routed experts into a single contiguous GPU arena with zero fragmentation!
fn repack_q8_cpu(src: &[u8], rows: usize, cols: usize, qs_out: &mut [u8], d_out: &mut [u8]) {
    let nb = rows * (cols / 32);
    debug_assert_eq!(src.len(), nb * 34);
    for b in 0..nb {
        let s = &src[b * 34..(b + 1) * 34];
        d_out[b * 2] = s[0];
        d_out[b * 2 + 1] = s[1];
        qs_out[b * 32..(b + 1) * 32].copy_from_slice(&s[2..34]);
    }
}

#[inline]
fn align64(x: usize) -> usize {
    (x + 63) & !63
}

/// Build a single contiguous GPU expert arena + `[256] ExpertSlot` table for a given subset of experts.
fn upload_expert_pool(
    gpu: &Gpu,
    src: &WeightSource<'_>,
    layer_prefix: &str, // e.g. "model.language_model.layers.0" or "mtp.layers.0"
    layer_idx: usize,
    is_mtp: bool,
    num_experts: usize,
    resident_ids: &[usize],
) -> Result<LayerExpertPool> {
    if resident_ids.is_empty() {
        let empty_slots = vec![ExpertSlot::default(); num_experts];
        let slots_dev = gpu.upload(&empty_slots)?;
        let arena = gpu.alloc(64)?;
        return Ok(LayerExpertPool {
            slots_dev,
            arena,
            n_resident: 0,
            has_trellis: false,
            only_mul1_10_12: false,
            has_q8: false,
            has_other_non_trellis: false,
        });
    }

    // Pass 1: stage packed bytes into one host vector and record relative offsets inside the arena.
    struct RelSlot {
        e: usize,
        gu_off: usize,
        gu_aux1_off: usize,
        gu_aux2_off: usize,
        dn_off: usize,
        dn_aux1_off: usize,
        dn_aux2_off: usize,
        gu_fmt: i32,
        dn_fmt: i32,
        gu_k2: i32,
        dn_k2: i32,
        cb: i32,
    }

    let mut host_arena: Vec<u8> = Vec::new();
    let mut rel_slots: Vec<RelSlot> = Vec::with_capacity(resident_ids.len());
    let mut has_trellis = false;
    let mut has_q8 = false;
    let mut has_other_non_trellis = false;

    let append_bytes = |arena: &mut Vec<u8>, data: &[u8]| -> usize {
        let off = align64(arena.len());
        arena.resize(off, 0);
        arena.extend_from_slice(data);
        off
    };

    let append_proj = |arena: &mut Vec<u8>,
                       dtype: DType,
                       rows: usize,
                       cols: usize,
                       data: &[u8],
                       trellis: Option<&TrellisMeta>,
                       int4: Option<&q4x_core::format::Int4Meta>|
     -> Result<(usize, usize, usize, i32, i32, i32)> {
        match dtype {
            DType::Q8_0 => {
                let qs_len = rows * cols;
                let d_len = rows * (cols / 32) * 2;
                let off_qs = align64(arena.len());
                arena.resize(off_qs + qs_len, 0);
                let off_d = align64(arena.len());
                arena.resize(off_d + d_len, 0);
                let (left, right) = arena.split_at_mut(off_d);
                repack_q8_cpu(
                    data,
                    rows,
                    cols,
                    &mut left[off_qs..off_qs + qs_len],
                    &mut right[..d_len],
                );
                Ok((off_qs, off_d, 0, 0, 0, 0))
            }
            DType::Q8_0Gpu => {
                let qs_len = rows * cols;
                let off_qs = append_bytes(arena, &data[..qs_len]);
                let off_d = append_bytes(arena, &data[qs_len..]);
                Ok((off_qs, off_d, 0, 0, 0, 0))
            }
            DType::Trellis => {
                let tm = trellis.context("expert missing TrellisMeta")?;
                let k2 = tm.k2 as usize;
                let packed_len = (cols / 16) * (rows / 16) * 16 * k2;
                let suh_len = cols * 2;
                let svh_len = rows * 2;
                let off_p = append_bytes(arena, &data[..packed_len]);
                let off_suh = append_bytes(arena, &data[packed_len..packed_len + suh_len]);
                let off_svh = append_bytes(
                    arena,
                    &data[packed_len + suh_len..packed_len + suh_len + svh_len],
                );
                Ok((off_p, off_suh, off_svh, 1, k2 as i32, codebook_id(tm.codebook)))
            }
            DType::Int4G128 => {
                let im = int4.context("expert missing Int4Meta")?;
                let qw_len = rows * (cols / 2);
                let sc_len = rows * (cols / im.group_size) * 2;
                let off_qw = append_bytes(arena, &data[..qw_len]);
                let off_sc = append_bytes(arena, &data[qw_len..qw_len + sc_len]);
                let off_zp = if im.symmetric {
                    0
                } else {
                    append_bytes(arena, &data[qw_len + sc_len..qw_len + 2 * sc_len])
                };
                Ok((off_qw, off_sc, off_zp, 2, 0, 0))
            }
            DType::BF16 => {
                let off_w = append_bytes(arena, data);
                Ok((off_w, 0, 0, 3, 0, 0))
            }
            other => bail!("unsupported expert dtype {other:?}"),
        }
    };

    for &e in resident_ids {
        let (gu_res, dn_res) = match src {
            WeightSource::Q4x(f) => {
                let gu = if is_mtp {
                    f.resolve_mtp_expert(layer_idx, e, "gate_up_proj")?
                } else {
                    f.resolve_expert(layer_idx, e, "gate_up_proj")?
                };
                let dn = if is_mtp {
                    f.resolve_mtp_expert(layer_idx, e, "down_proj")?
                } else {
                    f.resolve_expert(layer_idx, e, "down_proj")?
                };
                let gu_tm = gu.trellis.as_ref().map(|t| {
                    let mut c = t.clone();
                    if let Some(k2) = gu.k2 {
                        c.k2 = k2;
                    }
                    c
                });
                let dn_tm = dn.trellis.as_ref().map(|t| {
                    let mut c = t.clone();
                    if let Some(k2) = dn.k2 {
                        c.k2 = k2;
                    }
                    c
                });
                let r_gu = append_proj(
                    &mut host_arena,
                    gu.dtype,
                    gu.rows,
                    gu.cols,
                    gu.data,
                    gu_tm.as_ref(),
                    gu.int4.as_ref(),
                )?;
                let r_dn = append_proj(
                    &mut host_arena,
                    dn.dtype,
                    dn.rows,
                    dn.cols,
                    dn.data,
                    dn_tm.as_ref(),
                    dn.int4.as_ref(),
                )?;
                (r_gu, r_dn)
            }
            WeightSource::Bf16St(st) => {
                let gu_name = format!("{layer_prefix}.mlp.experts.gate_up_proj");
                let dn_name = format!("{layer_prefix}.mlp.experts.down_proj");
                let (gu_meta, gu_all) = st.tensor_bytes(&gu_name)?;
                let (dn_meta, dn_all) = st.tensor_bytes(&dn_name)?;
                let gu_rows = gu_meta.shape[1];
                let gu_cols = gu_meta.shape[2];
                let dn_rows = dn_meta.shape[1];
                let dn_cols = dn_meta.shape[2];
                let gu_eb = gu_rows * gu_cols * 2;
                let dn_eb = dn_rows * dn_cols * 2;
                let r_gu = append_proj(
                    &mut host_arena,
                    DType::BF16,
                    gu_rows,
                    gu_cols,
                    &gu_all[e * gu_eb..(e + 1) * gu_eb],
                    None,
                    None,
                )?;
                let r_dn = append_proj(
                    &mut host_arena,
                    DType::BF16,
                    dn_rows,
                    dn_cols,
                    &dn_all[e * dn_eb..(e + 1) * dn_eb],
                    None,
                    None,
                )?;
                (r_gu, r_dn)
            }
        };

        if gu_res.3 == 1 || dn_res.3 == 1 {
            has_trellis = true;
        }
        if gu_res.3 == 0 || dn_res.3 == 0 {
            has_q8 = true;
        }
        if (gu_res.3 != 0 && gu_res.3 != 1) || (dn_res.3 != 0 && dn_res.3 != 1) {
            has_other_non_trellis = true;
        }
        rel_slots.push(RelSlot {
            e,
            gu_off: gu_res.0,
            gu_aux1_off: gu_res.1,
            gu_aux2_off: gu_res.2,
            dn_off: dn_res.0,
            dn_aux1_off: dn_res.1,
            dn_aux2_off: dn_res.2,
            gu_fmt: gu_res.3,
            dn_fmt: dn_res.3,
            gu_k2: gu_res.4,
            dn_k2: dn_res.4,
            cb: gu_res.5.max(dn_res.5),
        });
    }

    let arena = gpu.upload(&host_arena)?;
    let base = arena.ptr;
    let mut slots = vec![ExpertSlot::default(); num_experts];
    for rs in rel_slots {
        slots[rs.e] = ExpertSlot {
            gu_ptr: base + rs.gu_off as u64,
            gu_aux1: if rs.gu_aux1_off > 0 {
                base + rs.gu_aux1_off as u64
            } else {
                0
            },
            gu_aux2: if rs.gu_aux2_off > 0 {
                base + rs.gu_aux2_off as u64
            } else {
                0
            },
            dn_ptr: base + rs.dn_off as u64,
            dn_aux1: if rs.dn_aux1_off > 0 {
                base + rs.dn_aux1_off as u64
            } else {
                0
            },
            dn_aux2: if rs.dn_aux2_off > 0 {
                base + rs.dn_aux2_off as u64
            } else {
                0
            },
            gu_fmt: rs.gu_fmt,
            dn_fmt: rs.dn_fmt,
            gu_k2: rs.gu_k2,
            dn_k2: rs.dn_k2,
            cb: rs.cb,
            _pad: 0,
        };
    }
    let slots_dev = gpu.upload(&slots)?;
    let only_mul1_10_12 = has_trellis
        && slots.iter().filter(|s| s.gu_ptr != 0).all(|s| {
            (s.gu_fmt != 1 || (s.cb == 2 && matches!(s.gu_k2, 4 | 6 | 8 | 10 | 12)))
                && (s.dn_fmt != 1 || (s.cb == 2 && matches!(s.dn_k2, 4 | 6 | 8 | 10 | 12)))
        });
    Ok(LayerExpertPool {
        slots_dev,
        arena,
        n_resident: resident_ids.len(),
        has_trellis,
        only_mul1_10_12,
        has_q8,
        has_other_non_trellis,
    })
}

/// HC `down`/`up` are quantized BF16 -> Q8_0 on the GPU at load time unless `Q4X_HC_BF16=1`.
fn hc_q8_enabled() -> bool {
    std::env::var("Q4X_HC_BF16").map_or(true, |v| v != "1")
}

/// Quantize a BF16 `WeightMat` to planar Q8_0 on `gpu` (frees the BF16 copy); other formats pass through.
fn bf16_mat_to_q8r(gpu: &Gpu, m: WeightMat) -> Result<WeightMat> {
    match m {
        WeightMat::Bf16 { w, rows, cols } if cols % 32 == 0 => {
            let k = gpu.kernel("quantize_bf16_to_q8r")?;
            let nblk = rows * cols / 32;
            let qs = gpu.alloc(rows * cols)?;
            let d = gpu.alloc(nblk * 2)?;
            gpu.launch(
                k,
                ((nblk as u32).div_ceil(8), 1, 1),
                256,
                0,
                &[Arg::P(w.ptr), Arg::P(qs.ptr), Arg::P(d.ptr), Arg::I(nblk as i32)],
            )?;
            gpu.sync()?;
            drop(w);
            Ok(WeightMat::Q8R { qs, d, rows, cols })
        }
        other => Ok(other),
    }
}

fn load_hc(
    gpu: &Gpu,
    repack: Kernel,
    src: &WeightSource<'_>,
    pfx: &str,
    with_inject: bool,
) -> Result<HcWeights> {
    let mut down = src.upload_mat(gpu, repack, &format!("{pfx}.input_mix_weight_down.weight"))?;
    let mut up = src.upload_mat(gpu, repack, &format!("{pfx}.input_mix_weight_up.weight"))?;
    if hc_q8_enabled() {
        down = bf16_mat_to_q8r(gpu, down)?;
        up = bf16_mat_to_q8r(gpu, up)?;
    }
    let inject = if with_inject {
        Some(src.upload_bf16(gpu, &format!("{pfx}.block_inject_weight.weight"))?)
    } else {
        None
    };
    let inject_f16 = match (&inject, &down) {
        (Some(inj), WeightMat::Q8R { .. }) => {
            let n = inj.bytes / 2;
            let f16: Vec<u16> = gpu
                .download::<u16>(inj.ptr, n)?
                .into_iter()
                .map(|b| half::f16::from_f32(half::bf16::from_bits(b).to_f32()).to_bits())
                .collect();
            Some(gpu.upload(&f16)?)
        }
        _ => None,
    };
    Ok(HcWeights {
        hc_norm: src.upload_bf16(gpu, &format!("{pfx}.hc_norm.weight"))?,
        down,
        up,
        inject,
        inject_f16,
    })
}

fn load_layer(
    gpu0: &Gpu,
    gpu1: Option<&Gpu>,
    repack0: Kernel,
    repack1: Option<Kernel>,
    src: &WeightSource<'_>,
    expert_src: &WeightSource<'_>,
    cfg: &Qwen4TextConfig,
    layer_prefix: &str,
    layer_idx: usize,
    is_mtp: bool,
    is_full_attn: bool,
    has_ple: bool,
    dense_gpu: usize,
    g0_experts: &[usize],
    g1_experts: &[usize],
) -> Result<LayerWeights> {
    let dgpu = if dense_gpu == 1 {
        gpu1.context("dense_gpu=1 requires gpu1")?
    } else {
        gpu0
    };
    let drepack = if dense_gpu == 1 {
        repack1.context("dense_gpu=1 requires repack1")?
    } else {
        repack0
    };

    let ple = if has_ple {
        Some(PleProjWeights {
            key_proj: src.upload_bf16(dgpu, &format!("{layer_prefix}.ple.key_proj.weight"))?,
            value_proj: src.upload_bf16(dgpu, &format!("{layer_prefix}.ple.value_proj.weight"))?,
            conv1d: src.upload_bf16(dgpu, &format!("{layer_prefix}.ple.conv1d.weight"))?,
            norm_key: src.upload_bf16(dgpu, &format!("{layer_prefix}.ple.norm_key.weight"))?,
            norm_query: src.upload_bf16(dgpu, &format!("{layer_prefix}.ple.norm_query.weight"))?,
            norm_conv: src.upload_bf16(dgpu, &format!("{layer_prefix}.ple.norm_conv.weight"))?,
        })
    } else {
        None
    };

    let attn_hc = load_hc(dgpu, drepack, src, &format!("{layer_prefix}.attn_hyper_connection"), true)?;
    let mlp_hc = load_hc(dgpu, drepack, src, &format!("{layer_prefix}.mlp_hyper_connection"), true)?;

    let attn = if is_full_attn {
        AttnWeights::Qsa(QsaWeights {
            q_proj: src.upload_mat(dgpu, drepack, &format!("{layer_prefix}.self_attn.q_proj.weight"))?,
            k_proj: src.upload_mat(dgpu, drepack, &format!("{layer_prefix}.self_attn.k_proj.weight"))?,
            v_proj: src.upload_mat(dgpu, drepack, &format!("{layer_prefix}.self_attn.v_proj.weight"))?,
            o_proj: src.upload_mat(dgpu, drepack, &format!("{layer_prefix}.self_attn.o_proj.weight"))?,
            q_norm: src.upload_bf16(dgpu, &format!("{layer_prefix}.self_attn.q_norm.weight"))?,
            k_norm: src.upload_bf16(dgpu, &format!("{layer_prefix}.self_attn.k_norm.weight"))?,
            idx_qk_proj: src.upload_bf16(
                dgpu,
                &format!("{layer_prefix}.self_attn.indexer.index_qk_proj.weight"),
            )?,
            idx_q_ln: src.upload_bf16(
                dgpu,
                &format!("{layer_prefix}.self_attn.indexer.q_layernorm.weight"),
            )?,
            idx_k_ln: src.upload_bf16(
                dgpu,
                &format!("{layer_prefix}.self_attn.indexer.k_layernorm.weight"),
            )?,
        })
    } else {
        AttnWeights::Gdn(GdnWeights {
            in_proj_qkv: src.upload_mat(
                dgpu,
                drepack,
                &format!("{layer_prefix}.linear_attn.in_proj_qkv.weight"),
            )?,
            in_proj_z: src.upload_mat(
                dgpu,
                drepack,
                &format!("{layer_prefix}.linear_attn.in_proj_z.weight"),
            )?,
            in_proj_a: src.upload_bf16(
                dgpu,
                &format!("{layer_prefix}.linear_attn.in_proj_a.weight"),
            )?,
            in_proj_b: src.upload_bf16(
                dgpu,
                &format!("{layer_prefix}.linear_attn.in_proj_b.weight"),
            )?,
            out_proj: src.upload_mat(
                dgpu,
                drepack,
                &format!("{layer_prefix}.linear_attn.out_proj.weight"),
            )?,
            conv1d: src.upload_bf16(dgpu, &format!("{layer_prefix}.linear_attn.conv1d.weight"))?,
            a_log: src.upload_bf16(dgpu, &format!("{layer_prefix}.linear_attn.A_log"))?,
            dt_bias: src.upload_bf16(dgpu, &format!("{layer_prefix}.linear_attn.dt_bias"))?,
            norm: src.upload_bf16(dgpu, &format!("{layer_prefix}.linear_attn.norm.weight"))?,
        })
    };

    let router_gate = src.upload_bf16(dgpu, &format!("{layer_prefix}.mlp.gate.weight"))?;
    let shared = SharedExpertWeights {
        gate_proj: src.upload_mat(
            dgpu,
            drepack,
            &format!("{layer_prefix}.mlp.shared_expert.gate_proj.weight"),
        )?,
        up_proj: src.upload_mat(
            dgpu,
            drepack,
            &format!("{layer_prefix}.mlp.shared_expert.up_proj.weight"),
        )?,
        down_proj: src.upload_mat(
            dgpu,
            drepack,
            &format!("{layer_prefix}.mlp.shared_expert.down_proj.weight"),
        )?,
        gate_scalar: src.upload_bf16(
            dgpu,
            &format!("{layer_prefix}.mlp.shared_expert_gate.weight"),
        )?,
    };

    let experts_g0 = upload_expert_pool(
        gpu0,
        expert_src,
        layer_prefix,
        layer_idx,
        is_mtp,
        cfg.num_experts,
        g0_experts,
    )?;
    let experts_g1 = if let Some(g1) = gpu1 {
        if !g1_experts.is_empty() {
            Some(upload_expert_pool(
                g1,
                expert_src,
                layer_prefix,
                layer_idx,
                is_mtp,
                cfg.num_experts,
                g1_experts,
            )?)
        } else {
            None
        }
    } else {
        None
    };

    Ok(LayerWeights {
        dense_gpu,
        ple,
        attn_hc,
        attn,
        mlp_hc,
        router_gate,
        shared,
        experts_g0,
        experts_g1,
    })
}

pub struct LoadOptions {
    pub model_path: PathBuf,
    pub source_dir: Option<PathBuf>,
    pub dflash2_path: Option<PathBuf>,
    pub dflash2_config_dir: Option<PathBuf>,
    pub mtp_path: Option<PathBuf>,
    pub draft_vocab_path: Option<PathBuf>,
    pub expert_rank_path: Option<PathBuf>,
    pub expert_weights_from: Option<PathBuf>,
    pub topology: Topology,
    pub load_mtp: bool,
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
}

impl ModelWeights {
    pub fn load(gpu0: &Gpu, gpu1: Option<&Gpu>, opts: &LoadOptions) -> Result<Self> {
        let is_q4x = opts.model_path.is_file()
            && opts
                .model_path
                .extension()
                .and_then(|s| s.to_str())
                .map(|s| s.eq_ignore_ascii_case("q4x"))
                .unwrap_or(false);

        let q4x_holder: Option<Arc<Q4xFile>> = if is_q4x {
            Some(Arc::new(Q4xFile::open(&opts.model_path)?))
        } else {
            None
        };

        let is_amalgam = q4x_holder.as_ref().is_some_and(|q| {
            q.contains("model.language_model.embed_tokens.weight")
                && q.contains(
                    "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
                )
        });

        // Resolve HF source directory for config.json + external BF16 PLE/embed_tokens
        let source_dir = if let Some(d) = &opts.source_dir {
            d.clone()
        } else if let Some(q) = &q4x_holder {
            q.header
                .external_assets
                .as_ref()
                .and_then(|e| e.source_dir.as_ref())
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("/home/lxe/ai/qwen4/Qwen4-35B-A3B"))
        } else {
            opts.model_path.clone()
        };

        let cfg = if let Some(cfg_val) = q4x_holder.as_ref().and_then(|q| q.header.config.as_ref()) {
            serde_json::from_value::<Qwen4Config>(cfg_val.clone())
                .or_else(|_| Qwen4Config::from_dir(&source_dir))?
        } else {
            Qwen4Config::from_dir(&source_dir)?
        };
        let tc = &cfg.text_config;

        // Open full safetensors only if loading raw BF16 directory (otherwise Q4X + external PLE/embed)
        let bf16_st_holder = if !is_q4x {
            Some(SafeTensors::open_dir(&opts.model_path)?)
        } else {
            None
        };

        let src = if let Some(q) = &q4x_holder {
            WeightSource::Q4x(q.as_ref())
        } else {
            WeightSource::Bf16St(bf16_st_holder.as_ref().unwrap())
        };

        // Keep attention, shared experts, routing gates and the MTP draft on their
        // original sources. Only the target's routed matrices may be replaced.
        let expert_file = if let Some(path) = &opts.expert_weights_from {
            let file = Q4xFile::open(path)
                .with_context(|| format!("open expert weights {}", path.display()))?;
            let base = q4x_holder.as_ref().context("--expert-weights-from requires a Q4X base")?;
            for layer in 0..tc.num_hidden_layers {
                for proj in ["gate_up_proj", "down_proj"] {
                    let name = format!("model.language_model.layers.{layer}.mlp.experts.{proj}");
                    let a = base.meta(&name)?;
                    let b = file.meta(&name)?;
                    if a.shape != b.shape
                        || a.dtype != b.dtype
                        || a.nbytes != b.nbytes
                        || serde_json::to_value(&a.meta)? != serde_json::to_value(&b.meta)?
                    {
                        bail!("incompatible expert format for {name} in --expert-weights-from");
                    }
                }
            }
            eprintln!("[q4x] using routed experts from {}", path.display());
            Some(file)
        } else {
            None
        };
        let expert_override = expert_file.as_ref().map(WeightSource::Q4x);
        let expert_src = expert_override.as_ref().unwrap_or(&src);

        let repack0 = gpu0.kernel("repack_q8_0_to_planar")?;
        let repack1 = match gpu1 {
            Some(g1) => Some(g1.kernel("repack_q8_0_to_planar")?),
            None => None,
        };

        // Determine expert split fraction dynamically based on total expert size & GPU1 VRAM!
        let rank = match &opts.expert_rank_path {
            Some(p) if p.exists() => Some(ExpertRank::from_file(p)?),
            _ => q4x_holder
                .as_ref()
                .and_then(|q| q.header.metadata.get("embedded"))
                .and_then(|e| e.get("expert_rank"))
                .and_then(|v| serde_json::from_value::<ExpertRank>(v.clone()).ok()),
        };

        let est_total_expert_bytes: usize = if let Some(q) = &q4x_holder {
            q.header
                .tensors
                .iter()
                .filter(|(k, _)| k.contains(".mlp.experts.") && !k.starts_with("mtp."))
                .map(|(_, m)| m.nbytes as usize)
                .sum()
        } else {
            64_425_000_000
        };

        let env_frac = std::env::var("Q4X_GPU0_EXPERT_FRAC")
            .ok()
            .and_then(|s| s.parse::<f32>().ok());
        let gpu0_frac = opts.gpu0_expert_frac.or(env_frac).unwrap_or_else(|| {
            if gpu1.is_none() || opts.topology == Topology::SingleGpu {
                1.0
            } else if est_total_expert_bytes > 28_000_000_000 {
                // Profile A Q8_0 (~34.2 GB experts): 45/55 split balances GPU0 (routed+shared) & GPU1 while keeping ~6 GB free on both!
                0.45
            } else {
                // Profile C Trellis (~20-24 GB experts): near-50/50 split (~48% GPU0 / 52% GPU1)
                0.48
            }
        });

        let pp_split_layer = if opts.topology == Topology::Pp2 && gpu1.is_some() {
            // Balance 20 layers on GPU0, 20 layers on GPU1 (~17.5 GB each) so cuBLAS workspace fits cleanly!
            20
        } else {
            tc.num_hidden_layers
        };

        let (free0_before, _) = gpu0.mem_info()?;
        let free1_before = match gpu1 {
            Some(g1) => g1.mem_info()?.0,
            None => 0,
        };

        let mut layers = Vec::with_capacity(tc.num_hidden_layers);
        for l in 0..tc.num_hidden_layers {
            let is_full_attn = tc.layer_types.get(l).copied() == Some(LayerType::FullAttention)
                || (tc.layer_types.is_empty() && (l + 1) % tc.full_attention_interval == 0);
            let has_ple = tc.ple_layer_ids.contains(&(l + 1)); // 1-based -> 0-based!

            let (dense_gpu, g0_exps, g1_exps) = match opts.topology {
                Topology::SingleGpu => (0, (0..tc.num_experts).collect::<Vec<_>>(), vec![]),
                Topology::Pp2 if gpu1.is_some() => {
                    if l < pp_split_layer {
                        (0, (0..tc.num_experts).collect::<Vec<_>>(), vec![])
                    } else {
                        (1, vec![], (0..tc.num_experts).collect::<Vec<_>>())
                    }
                }
                _ => {
                    if gpu1.is_none() {
                        (0, (0..tc.num_experts).collect::<Vec<_>>(), vec![])
                    } else if let Some(rk) = &rank {
                        let (a, b) = rk.balanced_split(l, tc.num_experts, gpu0_frac);
                        (0, a, b)
                    } else {
                        let n0 = ((tc.num_experts as f32) * gpu0_frac).round() as usize;
                        (
                            0,
                            (0..n0).collect::<Vec<_>>(),
                            (n0..tc.num_experts).collect::<Vec<_>>(),
                        )
                    }
                }
            };

            let pfx = format!("model.language_model.layers.{l}");
            layers.push(load_layer(
                gpu0,
                gpu1,
                repack0,
                repack1,
                &src,
                expert_src,
                tc,
                &pfx,
                l,
                false,
                is_full_attn,
                has_ple,
                dense_gpu,
                &g0_exps,
                &g1_exps,
            )?);
        }

        let final_hc = load_hc(
            gpu0,
            repack0,
            &src,
            "model.language_model.hyper_connection_mixer",
            false,
        )?;
        // Optional calibrated 40K draft vocabulary (external file or embedded in amalgam header)
        let (draft_vocab_ids, draft_vocab_dev) = match &opts.draft_vocab_path {
            Some(p) if p.exists() => {
                let ids = DraftVocabFile::from_file(p)?;
                let ids_i32: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
                let dev = gpu0.upload(&ids_i32)?;
                (Some(ids), Some(dev))
            }
            _ => {
                let emb_ids = q4x_holder
                    .as_ref()
                    .and_then(|q| q.header.metadata.get("embedded"))
                    .and_then(|e| e.get("draft_vocab_ids"))
                    .and_then(|v| serde_json::from_value::<DraftVocabFile>(v.clone()).ok())
                    .map(|f| match f {
                        DraftVocabFile::Plain(v) => v,
                        DraftVocabFile::Structured { token_ids, .. } => token_ids,
                    });
                if let Some(ids) = emb_ids {
                    let ids_i32: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
                    let dev = gpu0.upload(&ids_i32)?;
                    (Some(ids), Some(dev))
                } else {
                    (None, None)
                }
            }
        };

        // Load LM head as bit-split `Q80P` (optionally split 50/50 across GPU0 + GPU1 in ExpertSplit!)
        // + contiguous 40K `draft_lm_head` on GPU0 for zero-gather coalesced DFlash2/MTP drafting.
        let disable_q80p = std::env::var("Q4X_DISABLE_Q80P")
            .ok()
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let (lm_head, draft_lm_head) = match &src {
            WeightSource::Q4x(f) if !disable_q80p => {
                let (tm, bytes) = f.tensor_bytes("lm_head.weight")?;
                let rows = tm.shape[0];
                let cols = tm.shape[1];
                if tm.dtype == DType::Q8_0 && cols == 2048 {
                    let row_bytes_q8 = (cols / 32) * 34;
                    // Build contiguous 40K draft head on GPU0 if draft_vocab_ids is present.
                    // For MTP-only serving (no DFlash2), quantize the draft head to symmetric INT4_G128
                    // (43 MB vs 87 MB Q8_0 -> 2x less draft LM-head DRAM traffic across K=5 MTP steps,
                    // 100% lossless target distribution via exact rejection sampling against 8-bit Q80P!).
                    let use_int4_draft_head = opts.dflash2_path.is_none()
                        && std::env::var("Q4X_DRAFT_HEAD_Q8")
                            .map_or(true, |v| v != "1" && !v.eq_ignore_ascii_case("true"));
                    let draft_head = if let Some(ids) = &draft_vocab_ids {
                        let nv = ids.len();
                        if use_int4_draft_head && cols % 128 == 0 {
                            let ng = cols / 128;
                            let mut qweight = vec![0u8; nv * (cols / 2)];
                            let mut scales = vec![0u16; nv * ng];
                            for (i, &tok) in ids.iter().enumerate() {
                                let row_raw = &bytes[(tok as usize) * row_bytes_q8..(tok as usize + 1) * row_bytes_q8];
                                let qw_row = &mut qweight[i * (cols / 2)..(i + 1) * (cols / 2)];
                                let sc_row = &mut scales[i * ng..(i + 1) * ng];
                                for g in 0..ng {
                                    // 128 elements = 4 consecutive Q8_0 blocks of 34 bytes (2B f16 scale + 32B i8)
                                    let mut vals = [0.0f32; 128];
                                    let mut amax = 0.0f32;
                                    for b in 0..4 {
                                        let blk = &row_raw[(g * 4 + b) * 34..(g * 4 + b + 1) * 34];
                                        let d = half::f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                                        for k in 0..32 {
                                            let v = (blk[2 + k] as i8 as f32) * d;
                                            vals[b * 32 + k] = v;
                                            amax = amax.max(v.abs());
                                        }
                                    }
                                    let s = if amax > 0.0 { amax / 7.0 } else { 0.0 };
                                    let s_f16 = half::f16::from_f32(s);
                                    sc_row[g] = s_f16.to_bits();
                                    let inv = if s_f16.to_f32() > 0.0 { 1.0 / s_f16.to_f32() } else { 0.0 };
                                    let qw_grp = &mut qw_row[g * 64..(g + 1) * 64];
                                    for j in 0..64 {
                                        let q0 = ((vals[2 * j] * inv).round() as i32 + 8).clamp(1, 15) as u8;
                                        let q1 = ((vals[2 * j + 1] * inv).round() as i32 + 8).clamp(1, 15) as u8;
                                        qw_grp[j] = (q0 & 0x0f) | ((q1 & 0x0f) << 4);
                                    }
                                }
                            }
                            Some(WeightMat::Int4G128 {
                                qweight: gpu0.upload(&qweight)?,
                                scales: gpu0.upload(&scales)?,
                                zeros: None,
                                rows: nv,
                                cols,
                            })
                        } else {
                            let mut sub_raw = vec![0u8; nv * row_bytes_q8];
                            for (i, &tok) in ids.iter().enumerate() {
                                let r = tok as usize;
                                sub_raw[i * row_bytes_q8..(i + 1) * row_bytes_q8]
                                    .copy_from_slice(&bytes[r * row_bytes_q8..(r + 1) * row_bytes_q8]);
                            }
                            Some(upload_mat_bytes(gpu0, repack0, tm, &sub_raw, nv, cols)?)
                        }
                    } else {
                        None
                    };

                    let upload_q80p_shard = |g: &Gpu, row_off: usize, n_rows: usize| -> Result<Q80pShard> {
                        let rk = g.kernel("repack_q8_0_to_q80p")?;
                        let slice = &bytes[row_off * row_bytes_q8..(row_off + n_rows) * row_bytes_q8];
                        let tmp = g.upload(slice)?;
                        let hi4 = g.alloc(n_rows * (cols / 2))?;
                        let mid2 = g.alloc(n_rows * (cols / 4))?;
                        let lo2 = g.alloc(n_rows * (cols / 4))?;
                        let d = g.alloc(n_rows * (cols / 32) * 2)?;
                        let nblocks = n_rows * (cols / 32);
                        g.launch(
                            rk,
                            ((nblocks as u32).div_ceil(256), 1, 1),
                            256,
                            0,
                            &[
                                Arg::P(tmp.ptr),
                                Arg::P(hi4.ptr),
                                Arg::P(mid2.ptr),
                                Arg::P(lo2.ptr),
                                Arg::P(d.ptr),
                                Arg::I(n_rows as i32),
                                Arg::I(cols as i32),
                            ],
                        )?;
                        g.sync()?;
                        Ok(Q80pShard { hi4, mid2, lo2, d, rows: n_rows, row_offset: row_off })
                    };

                    let (g0_shard, g1_shard) =
                        if let (Some(g1), Topology::ExpertSplit) = (gpu1, opts.topology) {
                            // 42/58 split balances GPU0's slightly lower thermal boost + higher
                            // common-token survivor count against GPU1's higher clock & rare tokens!
                            let v0 = (((rows * 42) / 100) + 15) & !15;
                            let v1 = rows - v0;
                            (upload_q80p_shard(gpu0, 0, v0)?, Some(upload_q80p_shard(g1, v0, v1)?))
                        } else {
                            (upload_q80p_shard(gpu0, 0, rows)?, None)
                        };
                    (
                        LmHeadMat::Q80p(LmHeadQ80p {
                            g0: g0_shard,
                            g1: g1_shard,
                            total_rows: rows,
                            cols,
                        }),
                        draft_head,
                    )
                } else {
                    (LmHeadMat::Dense(src.upload_mat(gpu0, repack0, "lm_head.weight")?), None)
                }
            }
            _ => (LmHeadMat::Dense(src.upload_mat(gpu0, repack0, "lm_head.weight")?), None),
        };

        // Optional native Qwen4 MTP layer (standalone `--mtp` override takes precedence over embedded `mtp.*`).
        let mtp_override_q4x: Option<Arc<Q4xFile>> = match &opts.mtp_path {
            Some(p) if p.exists() => Some(Arc::new(Q4xFile::open(p)?)),
            Some(p) => bail!("--mtp file not found: {}", p.display()),
            None => None,
        };
        let mtp_override_src = mtp_override_q4x.as_ref().map(|q| WeightSource::Q4x(q.as_ref()));
        let mtp_src: &WeightSource = mtp_override_src.as_ref().unwrap_or(&src);
        let mtp = if opts.load_mtp && mtp_src.contains("mtp.fc_embedding.weight") {
            // Keep all 256 MTP experts resident on GPU0 because `draft_mtp` executes
            // `run_moe_single_gpu(&self.gpu0, ...)` with zero cross-GPU PCIe latency.
            let g0_exps: Vec<usize> = (0..tc.num_experts).collect();
            let g1_exps: Vec<usize> = vec![];
            if let Some(p) = &opts.mtp_path {
                eprintln!("[q4x] loading standalone MTP override from {}", p.display());
            }
            let mtp_layer = load_layer(
                gpu0,
                None,
                repack0,
                None,
                mtp_src,
                mtp_src,
                tc,
                "mtp.layers.0",
                0,
                true,
                true,
                false,
                0,
                &g0_exps,
                &g1_exps,
            )?;
            Some(MtpWeights {
                pre_fc_norm_emb: mtp_src.upload_bf16(gpu0, "mtp.pre_fc_norm_embedding.weight")?,
                pre_fc_norm_hid: mtp_src.upload_bf16(gpu0, "mtp.pre_fc_norm_hidden.weight")?,
                fc_embedding: mtp_src.upload_mat(gpu0, repack0, "mtp.fc_embedding.weight")?,
                fc_hidden: mtp_src.upload_mat(gpu0, repack0, "mtp.fc_hidden.weight")?,
                layer: mtp_layer,
                final_hc: load_hc(gpu0, repack0, mtp_src, "mtp.hyper_connection_mixer", false)?,
            })
        } else {
            None
        };

        // Optional RadixArk DFlash2 drafter (external file OR embedded under `dflash2.*` in amalgam)
        let dflash2 = match &opts.dflash2_path {
            Some(p) if p.exists() => Some(load_dflash2(
                gpu0,
                repack0,
                p,
                opts.dflash2_config_dir.as_deref(),
                Some(&opts.model_path),
            )?),
            _ => {
                if let Some(q) = &q4x_holder {
                    if q.contains("dflash2.fc.weight") {
                        Some(load_dflash2_embedded(
                            gpu0,
                            repack0,
                            q.as_ref(),
                            opts.dflash2_config_dir.as_deref(),
                            Some(&opts.model_path),
                        )?)
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        let loop_adapter = match &opts.loop_dir {
            Some(p) => load_loop_adapter(
                gpu0,
                p,
                layers.len(),
                opts.loop_depth,
                opts.loop_cd_omega,
            )?,
            None => None,
        };

        let cvec = match &opts.control_vector {
            Some(spec) if !spec.is_empty() => Some(load_cvec_weights(
                gpu0,
                gpu1,
                &layers,
                spec,
                opts.cvec_mode,
                opts.cvec_layer_start,
                opts.cvec_layer_end,
                tc.hidden_size,
            )?),
            _ => None,
        };

        let mut attn_overlays = Vec::with_capacity(opts.attn_overlays.len());
        for spec in &opts.attn_overlays {
            let (ov_layers, total_bytes) =
                load_attn_overlay(gpu0, gpu1, repack0, repack1, &layers, &spec.path)?;
            eprintln!(
                "[q4x] loaded attn overlay {:?} from {} ({} layers, {:.1} MiB)",
                spec.name,
                spec.path.display(),
                ov_layers.len(),
                total_bytes as f64 / (1024.0 * 1024.0),
            );
            attn_overlays.push(NamedAttnOverlay {
                name: spec.name.clone(),
                layers: ov_layers,
            });
        }

        let mut lm_head_overlays = Vec::with_capacity(opts.lm_head_overlays.len());
        for spec in &opts.lm_head_overlays {
            let (ov_lm, ov_draft) = load_lm_head_overlay(
                gpu0,
                gpu1,
                repack0,
                opts.topology,
                &spec.path,
                draft_vocab_ids.as_deref(),
                disable_q80p,
            )?;
            eprintln!(
                "[q4x] loaded lm_head overlay {:?} from {} ({} rows, q80p={})",
                spec.name,
                spec.path.display(),
                ov_lm.rows(),
                matches!(ov_lm, LmHeadMat::Q80p(_)),
            );
            lm_head_overlays.push(NamedLmHeadOverlay {
                name: spec.name.clone(),
                lm_head: ov_lm,
                draft_lm_head: ov_draft,
            });
        }

        let writer_overlays = if opts.writer_overlays.is_empty() {
            None
        } else {
            Some(load_writer_overlays(
                gpu0,
                gpu1,
                &layers,
                &opts.writer_overlays,
                tc.hidden_size,
            )?)
        };

        let host = if is_amalgam {
            Arc::new(HostEmbedPle::open_from_q4x(
                Arc::clone(q4x_holder.as_ref().unwrap()),
                tc,
            )?)
        } else {
            Arc::new(HostEmbedPle::open(
                &source_dir,
                tc,
                q4x_holder.as_deref(),
            )?)
        };
        HostEmbedPle::maybe_prewarm_ram(&host);
        let ple_prefetch = PlePrefetcher::spawn(Arc::clone(&host));
        let draft_embed_bf16 = if mtp.is_some() {
            if let Some(ids) = &draft_vocab_ids {
                let mut emb = vec![0u16; ids.len() * 2048];
                host.gather_embed_bf16_into(ids, &mut emb)?;
                Some(gpu0.upload(&emb)?)
            } else {
                None
            }
        } else {
            None
        };

        let (free0_after, _) = gpu0.mem_info()?;
        let free1_after = match gpu1 {
            Some(g1) => g1.mem_info()?.0,
            None => 0,
        };

        Ok(Self {
            cfg,
            topology: opts.topology,
            pp_split_layer,
            layers,
            final_hc,
            lm_head,
            draft_lm_head,
            attn_overlays,
            lm_head_overlays,
            draft_vocab_ids,
            draft_vocab_dev,
            draft_embed_bf16,
            mtp,
            dflash2,
            loop_adapter,
            cvec,
            writer_overlays,
            host,
            ple_prefetch,
            gpu0_weight_bytes: free0_before.saturating_sub(free0_after),
            gpu1_weight_bytes: free1_before.saturating_sub(free1_after),
        })
    }
}

fn load_loop_adapter(
    gpu0: &Gpu,
    path: &Path,
    n_layers: usize,
    depth_override: Option<usize>,
    cd_omega_override: Option<f32>,
) -> Result<Option<LoopAdapterWeights>> {
    let (json_path, st_path) = if path.is_dir() {
        (
            path.join("loop_adapter_mlx.json"),
            path.join("loop_adapter_mlx.safetensors"),
        )
    } else {
        (path.with_extension("json"), path.to_path_buf())
    };
    if !st_path.exists() {
        bail!("loop adapter safetensors not found: {}", st_path.display());
    }
    let meta: serde_json::Value = if json_path.exists() {
        serde_json::from_str(&std::fs::read_to_string(&json_path)?)
            .with_context(|| format!("parse {}", json_path.display()))?
    } else {
        serde_json::json!({})
    };

    let ckpt_passes = meta.get("num_passes").and_then(|v| v.as_u64()).unwrap_or(3) as usize;
    let num_passes = depth_override.unwrap_or(ckpt_passes);
    if num_passes <= 1 {
        eprintln!("[q4x] --loop-depth {num_passes} -> loop adapter disabled (stock T=1)");
        return Ok(None);
    }
    if num_passes > ckpt_passes {
        bail!(
            "requested --loop-depth {num_passes} exceeds sidecar num_passes {ckpt_passes} ({})",
            json_path.display()
        );
    }
    let core_start = meta.get("core_start").and_then(|v| v.as_u64()).unwrap_or(12) as usize;
    let core_end = meta.get("core_end").and_then(|v| v.as_u64()).unwrap_or(28) as usize;
    let delta_rms_match = meta
        .get("delta_rms_match")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let s_hat_mul_ref = meta
        .get("s_hat_mode")
        .and_then(|v| v.as_str())
        .is_some_and(|s| s == "mul_ref_rms");
    let loop_cd_omega = cd_omega_override.unwrap_or_else(|| {
        meta.get("loop_cd_omega")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32
    });
    let loop_cd_ref_first = meta
        .get("loop_cd_ref")
        .and_then(|v| v.as_str())
        .map(|s| s != "prev")
        .unwrap_or(true);
    let mixer_layers: Vec<usize> = meta
        .get("mixer_layers")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|x| x.as_u64().map(|u| u as usize))
                .collect()
        })
        .unwrap_or_else(|| vec![15, 19, 23, 27]);

    let st = SafeTensors::open_file(&st_path)?;

    let read_f32_buf = |name: &str| -> Result<Buf> {
        let (meta_t, raw) = st.tensor_bytes(name)?;
        let vals: Vec<f32> = match meta_t.dtype.as_str() {
            "F32" => bytemuck::cast_slice::<u8, f32>(raw).to_vec(),
            "BF16" => bytemuck::cast_slice::<u8, u16>(raw)
                .iter()
                .map(|&u| half::bf16::from_bits(u).to_f32())
                .collect(),
            "F16" => bytemuck::cast_slice::<u8, u16>(raw)
                .iter()
                .map(|&u| half::f16::from_bits(u).to_f32())
                .collect(),
            other => bail!("unsupported loop tensor dtype {other} for {name}"),
        };
        gpu0.upload(&vals)
    };
    let read_bf16_u16 = |name: &str| -> Result<(Vec<usize>, Vec<u16>)> {
        let (meta_t, raw) = st.tensor_bytes(name)?;
        let vals: Vec<u16> = match meta_t.dtype.as_str() {
            "BF16" => bytemuck::cast_slice::<u8, u16>(raw).to_vec(),
            "F32" => bytemuck::cast_slice::<u8, f32>(raw)
                .iter()
                .map(|&f| half::bf16::from_f32(f).to_bits())
                .collect(),
            other => bail!("unsupported loop bf16 tensor dtype {other} for {name}"),
        };
        Ok((meta_t.shape.clone(), vals))
    };
    let transpose_bf16 = |src: &[u16], rows: usize, cols: usize| -> Vec<u16> {
        let mut dst = vec![0u16; rows * cols];
        for r in 0..rows {
            let row = &src[r * cols..(r + 1) * cols];
            for c in 0..cols {
                dst[c * rows + r] = row[c];
            }
        }
        dst
    };

    let (ea_shape, ea_raw) = read_bf16_u16("workspace_entry.entry_a_t")?;
    if ea_shape.len() != 2 || ea_shape[0] != 16384 {
        bail!("expected workspace_entry.entry_a_t [16384, rank], got {:?}", ea_shape);
    }
    let rank = ea_shape[1];
    // Split [16384, rank] into ns half [8192, rank] and na half [8192, rank], then transpose each to [rank, 8192]
    let ea_s = transpose_bf16(&ea_raw[..8192 * rank], 8192, rank);
    let ea_a = transpose_bf16(&ea_raw[8192 * rank..], 8192, rank);
    let entry_a_s_bf16 = gpu0.upload(&ea_s)?;
    let entry_a_a_bf16 = gpu0.upload(&ea_a)?;

    let (eb_shape, eb_raw) = read_bf16_u16("workspace_entry.entry_b_t")?;
    if eb_shape != [rank, 8192] {
        bail!("expected workspace_entry.entry_b_t [{rank}, 8192], got {:?}", eb_shape);
    }
    let entry_b_bf16 = gpu0.upload(&transpose_bf16(&eb_raw, rank, 8192))?;

    let norm_a_w = read_f32_buf("workspace_entry.norm_a.weight")?;
    let norm_s_w = read_f32_buf("workspace_entry.norm_s.weight")?;

    let mut pass_gs = Vec::with_capacity(num_passes - 1);
    let mut pass_gm = Vec::with_capacity(num_passes - 1);
    for p in 1..num_passes {
        pass_gs.push(read_f32_buf(&format!("pass.{p}.workspace_entry.gs_tanh"))?);
        let gm_tanh = format!("pass.{p}.workspace_entry.gm_tanh");
        let gm_raw = format!("pass.{p}.workspace_entry.gm");
        if delta_rms_match && st.contains(&gm_tanh) {
            pass_gm.push(read_f32_buf(&gm_tanh)?);
        } else {
            pass_gm.push(read_f32_buf(&gm_raw)?);
        }
    }

    let mut mixers: Vec<Option<LoopMixerLayerWeights>> = (0..n_layers).map(|_| None).collect();
    for &lid in &mixer_layers {
        if lid >= n_layers {
            bail!("loop mixer layer {lid} >= n_layers {n_layers}");
        }
        let norm_w = read_f32_buf(&format!("mixer.{lid}.norm.weight"))?;
        let (ma_shape, ma_raw) = read_bf16_u16(&format!("mixer.{lid}.mix_a_t"))?;
        if ma_shape != [8192, rank] {
            bail!("expected mixer.{lid}.mix_a_t [8192, {rank}], got {:?}", ma_shape);
        }
        let mix_a_bf16 = gpu0.upload(&transpose_bf16(&ma_raw, 8192, rank))?;
        let (mb_shape, mb_raw) = read_bf16_u16(&format!("mixer.{lid}.mix_b_t"))?;
        if mb_shape != [rank, 8192] {
            bail!("expected mixer.{lid}.mix_b_t [{rank}, 8192], got {:?}", mb_shape);
        }
        let mix_b_bf16 = gpu0.upload(&transpose_bf16(&mb_raw, rank, 8192))?;

        let mut pass_gamma = Vec::with_capacity(num_passes - 1);
        let mut pass_one_plus_dk = Vec::with_capacity(num_passes - 1);
        for p in 1..num_passes {
            let g_tanh = format!("pass.{p}.mixer.{lid}.gamma_tanh");
            let g_raw = format!("pass.{p}.mixer.{lid}.gamma");
            if delta_rms_match && st.contains(&g_tanh) {
                pass_gamma.push(read_f32_buf(&g_tanh)?);
            } else {
                pass_gamma.push(read_f32_buf(&g_raw)?);
            }
            let dk_tanh = format!("pass.{p}.mixer.{lid}.one_plus_dkappa_tanh");
            let dk_raw = format!("pass.{p}.mixer.{lid}.one_plus_dkappa");
            if delta_rms_match && st.contains(&dk_tanh) {
                pass_one_plus_dk.push(read_f32_buf(&dk_tanh)?);
            } else {
                pass_one_plus_dk.push(read_f32_buf(&dk_raw)?);
            }
        }
        mixers[lid] = Some(LoopMixerLayerWeights {
            norm_w,
            mix_a_bf16,
            mix_b_bf16,
            pass_gamma,
            pass_one_plus_dk,
        });
    }

    eprintln!(
        "[q4x] loaded Looped-Qwen4 sidecar {} (T={num_passes}/{ckpt_passes}, core=L{core_start}..{core_end}, rank={rank}, mixers={:?}, delta_rms_match={delta_rms_match}, cd_omega={loop_cd_omega:.2})",
        st_path.display(),
        mixer_layers
    );

    Ok(Some(LoopAdapterWeights {
        num_passes,
        core_start,
        core_end,
        rank,
        delta_rms_match,
        s_hat_mul_ref,
        loop_cd_omega,
        loop_cd_ref_first,
        norm_a_w,
        norm_s_w,
        entry_a_s_bf16,
        entry_a_a_bf16,
        entry_b_bf16,
        pass_gs,
        pass_gm,
        mixers,
    }))
}

fn upload_codebook_int4_g128(
    gpu0: &Gpu,
    quant_k: Kernel,
    stage: &Buf,
    chunk_rows: usize,
    bytes: &[u8],
    rows: usize,
    cols: usize,
) -> Result<(Buf, Buf)> {
    if cols == 0 || cols % 128 != 0 {
        bail!("DFlash2 selector codebook cols={cols} must be a positive multiple of 128");
    }
    let expected = rows * cols * 2;
    if bytes.len() != expected {
        bail!(
            "DFlash2 selector codebook byte length mismatch: got {}, expected {expected}",
            bytes.len()
        );
    }
    let qwords = gpu0.alloc(rows * (cols / 8) * 4)?;
    let scales = gpu0.alloc(rows * (cols / 128) * 2)?;

    let mut r0 = 0usize;
    while r0 < rows {
        let rc = (rows - r0).min(chunk_rows);
        let src_off = r0 * cols * 2;
        let src_len = rc * cols * 2;
        gpu0.htod_sync(stage.ptr, &bytes[src_off..src_off + src_len])?;

        let total_groups = rc * (cols / 128);
        let q_dst = qwords.ptr + (r0 * (cols / 8) * 4) as u64;
        let s_dst = scales.ptr + (r0 * (cols / 128) * 2) as u64;
        gpu0.launch(
            quant_k,
            ((total_groups as u32).div_ceil(4), 1, 1),
            128,
            0,
            &[
                Arg::P(stage.ptr),
                Arg::I(rc as i32),
                Arg::I(cols as i32),
                Arg::P(q_dst),
                Arg::P(s_dst),
            ],
        )?;
        gpu0.sync()?;
        r0 += rc;
    }
    Ok((qwords, scales))
}

fn try_load_dflash2_selector(
    gpu0: &Gpu,
    src: &WeightSource<'_>,
    pfx: &str,
    cfg: &DFlash2Config,
    search_dirs: &[PathBuf],
) -> Result<Option<DFlash2SelectorWeights>> {
    if std::env::var("Q4X_DFLASH2_NO_SELECTOR")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
    {
        return Ok(None);
    }
    let rank = cfg.dflash_config.selector_rank;
    let top_k = cfg.dflash_config.selector_top_k;
    if rank == 0 || rank % 128 != 0 || rank > 1024 || top_k == 0 || top_k > 32 {
        return Ok(None);
    }

    let k_proj = format!("{pfx}candidate_selector.hidden_projection.weight");
    let k_pred = format!("{pfx}candidate_selector.predecessor_codebook");
    let k_succ = format!("{pfx}candidate_selector.successor_codebook");

    let ext_st: Option<SafeTensors> = if src.contains(&k_proj)
        && src.contains(&k_pred)
        && src.contains(&k_succ)
    {
        None
    } else {
        let mut found = None;
        for dir in search_dirs {
            let cand = dir.join("model.safetensors");
            if cand.is_file() {
                if let Ok(st) = SafeTensors::open_file(&cand) {
                    if st.contains("candidate_selector.hidden_projection.weight")
                        && st.contains("candidate_selector.predecessor_codebook")
                        && st.contains("candidate_selector.successor_codebook")
                    {
                        found = Some(st);
                        break;
                    }
                }
            }
        }
        if found.is_none() {
            return Ok(None);
        }
        found
    };

    let (proj_bytes, pred_bytes, succ_bytes, vocab_size, pred_is_i4, succ_is_i4): (
        &[u8],
        &[u8],
        &[u8],
        usize,
        bool,
        bool,
    ) = if let Some(st) = &ext_st {
        let (_, pb) = st.tensor_bytes("candidate_selector.hidden_projection.weight")?;
        let (pm, prb) = st.tensor_bytes("candidate_selector.predecessor_codebook")?;
        let (_, sub) = st.tensor_bytes("candidate_selector.successor_codebook")?;
        (pb, prb, sub, pm.shape[0], false, false)
    } else {
        match src {
            WeightSource::Q4x(q) => {
                let (_, pb) = q.tensor_bytes(&k_proj)?;
                let (pm, prb) = q.tensor_bytes(&k_pred)?;
                let (sm, sub) = q.tensor_bytes(&k_succ)?;
                (
                    pb,
                    prb,
                    sub,
                    pm.shape[0],
                    pm.dtype == DType::Int4G128,
                    sm.dtype == DType::Int4G128,
                )
            }
            WeightSource::Bf16St(st) => {
                let (_, pb) = st.tensor_bytes(&k_proj)?;
                let (pm, prb) = st.tensor_bytes(&k_pred)?;
                let (_, sub) = st.tensor_bytes(&k_succ)?;
                (pb, prb, sub, pm.shape[0], false, false)
            }
        }
    };

    let hidden_proj = gpu0.upload(proj_bytes)?;
    let (pred_qwords, pred_scales, succ_qwords, succ_scales) = if pred_is_i4 && succ_is_i4 {
        let q_bytes = vocab_size * (rank / 2);
        let s_bytes = vocab_size * (rank / 128) * 2;
        if pred_bytes.len() < q_bytes + s_bytes || succ_bytes.len() < q_bytes + s_bytes {
            bail!(
                "pre-quantized INT4_G128 DFlash2 selector codebook truncated (need {} B)",
                q_bytes + s_bytes
            );
        }
        (
            gpu0.upload(&pred_bytes[..q_bytes])?,
            gpu0.upload(&pred_bytes[q_bytes..q_bytes + s_bytes])?,
            gpu0.upload(&succ_bytes[..q_bytes])?,
            gpu0.upload(&succ_bytes[q_bytes..q_bytes + s_bytes])?,
        )
    } else {
        let quant_k = gpu0.kernel("df2_quantize_int4_g128")?;
        // Stream in 32K-row chunks (~16 MB temp staging) so peak VRAM during quantization stays tiny!
        let chunk_rows = 32768usize.min(vocab_size);
        let stage = gpu0.alloc(chunk_rows * rank * 2)?;
        let (pq, ps) =
            upload_codebook_int4_g128(gpu0, quant_k, &stage, chunk_rows, pred_bytes, vocab_size, rank)?;
        let (sq, ss) =
            upload_codebook_int4_g128(gpu0, quant_k, &stage, chunk_rows, succ_bytes, vocab_size, rank)?;
        drop(stage);
        (pq, ps, sq, ss)
    };

    let vram_mb = (hidden_proj.bytes
        + pred_qwords.bytes
        + pred_scales.bytes
        + succ_qwords.bytes
        + succ_scales.bytes) as f64
        / (1024.0 * 1024.0);
    eprintln!(
        "[q4x] loaded DFlash2 candidate_selector (rank={rank}, top_k={top_k}, vocab={vocab_size}, INT4-g128, {vram_mb:.1} MiB on GPU0)"
    );

    Ok(Some(DFlash2SelectorWeights {
        rank,
        top_k,
        vocab_size,
        hidden_proj,
        pred_qwords,
        pred_scales,
        succ_qwords,
        succ_scales,
    }))
}

fn load_dflash2_from_src(
    gpu0: &Gpu,
    repack0: Kernel,
    src: &WeightSource<'_>,
    cfg: DFlash2Config,
    pfx: &str,
    search_dirs: &[PathBuf],
) -> Result<DFlash2Weights> {
    let fc = src.upload_mat(gpu0, repack0, &format!("{pfx}fc.weight"))?;
    let hidden_norm = src.upload_bf16(gpu0, &format!("{pfx}hidden_norm.weight"))?;
    let norm = src.upload_bf16(gpu0, &format!("{pfx}norm.weight"))?;

    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        let p = format!("{pfx}layers.{l}");
        layers.push(DFlash2LayerWeights {
            input_ln: src.upload_bf16(gpu0, &format!("{p}.input_layernorm.weight"))?,
            post_attn_ln: src.upload_bf16(gpu0, &format!("{p}.post_attention_layernorm.weight"))?,
            attn_conv_base: src.upload_bf16(gpu0, &format!("{p}.attention_conv.base_kernel"))?,
            attn_conv_proj: src.upload_bf16(
                gpu0,
                &format!("{p}.attention_conv.kernel_projection.weight"),
            )?,
            mlp_conv_base: src.upload_bf16(gpu0, &format!("{p}.mlp_conv.base_kernel"))?,
            mlp_conv_proj: src.upload_bf16(
                gpu0,
                &format!("{p}.mlp_conv.kernel_projection.weight"),
            )?,
            q_proj: src.upload_mat(gpu0, repack0, &format!("{p}.self_attn.q_proj.weight"))?,
            k_proj: src.upload_mat(gpu0, repack0, &format!("{p}.self_attn.k_proj.weight"))?,
            v_proj: src.upload_mat(gpu0, repack0, &format!("{p}.self_attn.v_proj.weight"))?,
            o_proj: src.upload_mat(gpu0, repack0, &format!("{p}.self_attn.o_proj.weight"))?,
            q_norm: src.upload_bf16(gpu0, &format!("{p}.self_attn.q_norm.weight"))?,
            k_norm: src.upload_bf16(gpu0, &format!("{p}.self_attn.k_norm.weight"))?,
            gate_proj: src.upload_mat(gpu0, repack0, &format!("{p}.mlp.gate_proj.weight"))?,
            up_proj: src.upload_mat(gpu0, repack0, &format!("{p}.mlp.up_proj.weight"))?,
            down_proj: src.upload_mat(gpu0, repack0, &format!("{p}.mlp.down_proj.weight"))?,
        });
    }

    let selector = try_load_dflash2_selector(gpu0, src, pfx, &cfg, search_dirs)?;

    Ok(DFlash2Weights {
        cfg,
        fc,
        hidden_norm,
        layers,
        norm,
        selector,
    })
}

fn dflash2_search_dirs(
    cfg_dir: Option<&Path>,
    dflash2_path: Option<&Path>,
    model_path: Option<&Path>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(d) = cfg_dir {
        dirs.push(d.to_path_buf());
    }
    if let Some(p) = dflash2_path {
        if p.is_dir() {
            dirs.push(p.to_path_buf());
        } else if let Some(parent) = p.parent() {
            dirs.push(parent.to_path_buf());
            dirs.push(parent.join("Qwen4-35B-A3B-Dflash2"));
        }
    }
    if let Some(mp) = model_path {
        if let Some(parent) = mp.parent() {
            dirs.push(parent.join("Qwen4-35B-A3B-Dflash2"));
            if let Some(gp) = parent.parent() {
                dirs.push(gp.join("Qwen4-35B-A3B-Dflash2"));
            }
        }
    }
    dirs.push(PathBuf::from("/home/lxe/ai/qwen4/Qwen4-35B-A3B-Dflash2"));
    dirs
}

fn load_dflash2_embedded(
    gpu0: &Gpu,
    repack0: Kernel,
    q4x: &Q4xFile,
    cfg_dir: Option<&Path>,
    model_path: Option<&Path>,
) -> Result<DFlash2Weights> {
    let cfg = if let Some(cv) = q4x
        .header
        .metadata
        .get("embedded")
        .and_then(|e| e.get("dflash2_config"))
    {
        serde_json::from_value::<DFlash2Config>(cv.clone())
            .context("parse embedded dflash2_config")?
    } else if let Some(d) = cfg_dir {
        DFlash2Config::from_file(&d.join("config.json"))?
    } else {
        DFlash2Config::from_file(Path::new(
            "/home/lxe/ai/qwen4/Qwen4-35B-A3B-Dflash2/config.json",
        ))?
    };
    let src = WeightSource::Q4x(q4x);
    let search = dflash2_search_dirs(cfg_dir, None, model_path);
    load_dflash2_from_src(gpu0, repack0, &src, cfg, "dflash2.", &search)
}

fn load_dflash2(
    gpu0: &Gpu,
    repack0: Kernel,
    path: &Path,
    cfg_dir: Option<&Path>,
    model_path: Option<&Path>,
) -> Result<DFlash2Weights> {
    let is_q4x = path.is_file()
        && path
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("q4x"))
            .unwrap_or(false);

    let q4x_holder = if is_q4x {
        Some(Q4xFile::open(path)?)
    } else {
        None
    };
    let st_holder = if !is_q4x {
        if path.is_dir() {
            Some(SafeTensors::open_dir(path)?)
        } else {
            Some(SafeTensors::open_file(path)?)
        }
    } else {
        None
    };
    let src = if let Some(q) = &q4x_holder {
        WeightSource::Q4x(q)
    } else {
        WeightSource::Bf16St(st_holder.as_ref().unwrap())
    };

    let cfg = if let Some(cv) = q4x_holder.as_ref().and_then(|q| q.header.config.as_ref()) {
        serde_json::from_value::<DFlash2Config>(cv.clone()).or_else(|_| {
            let cfg_path = if let Some(d) = cfg_dir {
                d.join("config.json")
            } else {
                PathBuf::from("/home/lxe/ai/qwen4/Qwen4-35B-A3B-Dflash2/config.json")
            };
            DFlash2Config::from_file(&cfg_path)
        })?
    } else {
        let cfg_path = if let Some(d) = cfg_dir {
            d.join("config.json")
        } else if path.is_dir() {
            path.join("config.json")
        } else {
            PathBuf::from("/home/lxe/ai/qwen4/Qwen4-35B-A3B-Dflash2/config.json")
        };
        DFlash2Config::from_file(&cfg_path)?
    };

    let search = dflash2_search_dirs(cfg_dir, Some(path), model_path);
    load_dflash2_from_src(gpu0, repack0, &src, cfg, "", &search)
}

fn load_cvec_weights(
    gpu0: &Gpu,
    gpu1: Option<&Gpu>,
    layers: &[LayerWeights],
    spec: &str,
    mode: CvecMode,
    layer_start: usize,
    layer_end: usize,
    hidden_dim: usize,
) -> Result<CvecWeights> {
    let (path_str, scale) = ControlVector::parse_path_scale(spec);
    let n_layers = layers.len();
    let cv = ControlVector::from_gguf(
        Path::new(&path_str),
        scale,
        mode,
        layer_start,
        layer_end,
        n_layers,
        hidden_dim,
    )?;

    let mut dirs_g0: Vec<Option<Buf>> = (0..n_layers).map(|_| None).collect();
    let has_g1_dense = gpu1.is_some() && layers.iter().any(|l| l.dense_gpu != 0);
    let mut dirs_g1: Option<Vec<Option<Buf>>> = if has_g1_dense {
        Some((0..n_layers).map(|_| None).collect())
    } else {
        None
    };

    for (l, maybe_dir) in cv.dirs.iter().enumerate() {
        let Some(v) = maybe_dir else { continue };
        if layers[l].dense_gpu == 0 {
            dirs_g0[l] = Some(gpu0.upload(v)?);
        } else if let (Some(g1), Some(d1)) = (gpu1, dirs_g1.as_mut()) {
            d1[l] = Some(g1.upload(v)?);
        }
    }

    let scale_g0 = gpu0.upload(&[scale])?;
    let scale_g1 = if has_g1_dense {
        match gpu1 {
            Some(g1) => Some(g1.upload(&[scale])?),
            None => None,
        }
    } else {
        None
    };

    eprintln!(
        "[q4x] loaded runtime control vector {} ({} active layers in L{}..={}, mode={:?}, scale={:.3})",
        path_str,
        cv.num_active_layers(),
        layer_start,
        layer_end,
        mode,
        scale,
    );

    Ok(CvecWeights {
        dirs_g0,
        dirs_g1,
        scale_g0,
        scale_g1,
        default_scale: scale,
        active_scale: scale,
        mode,
        layer_start,
        layer_end,
    })
}

fn load_attn_overlay(
    gpu0: &Gpu,
    gpu1: Option<&Gpu>,
    repack0: Kernel,
    repack1: Option<Kernel>,
    layers: &[LayerWeights],
    path: &Path,
) -> Result<(Vec<LayerAttnOverlay>, usize)> {
    let f = Q4xFile::open(path)
        .with_context(|| format!("open attn overlay {}", path.display()))?;
    let mut out = Vec::with_capacity(layers.len());
    let mut total_bytes = 0usize;
    let load_one = |g: &Gpu, rk: Kernel, name: &str| -> Result<(WeightMat, usize)> {
        let (tm, bytes) = f.tensor_bytes(name)?;
        let rows = tm.shape[0];
        let cols = tm.shape[1];
        let mat = upload_mat_bytes(g, rk, tm, bytes, rows, cols)?;
        Ok((mat, bytes.len()))
    };
    for (l, lw) in layers.iter().enumerate() {
        let (g, rk) = if lw.dense_gpu != 0 {
            (
                gpu1.context("attn overlay requires gpu1 for PP2 dense layer")?,
                repack1.context("attn overlay requires repack1 for PP2 dense layer")?,
            )
        } else {
            (gpu0, repack0)
        };
        let p = format!("model.language_model.layers.{l}");
        match &lw.attn {
            AttnWeights::Gdn(_) => {
                let (in_proj_qkv, b0) = load_one(g, rk, &format!("{p}.linear_attn.in_proj_qkv.weight"))?;
                let (in_proj_z, b1) = load_one(g, rk, &format!("{p}.linear_attn.in_proj_z.weight"))?;
                let (out_proj, b2) = load_one(g, rk, &format!("{p}.linear_attn.out_proj.weight"))?;
                total_bytes += b0 + b1 + b2;
                out.push(LayerAttnOverlay::Gdn {
                    in_proj_qkv,
                    in_proj_z,
                    out_proj,
                });
            }
            AttnWeights::Qsa(_) => {
                let (q_proj, b0) = load_one(g, rk, &format!("{p}.self_attn.q_proj.weight"))?;
                let (k_proj, b1) = load_one(g, rk, &format!("{p}.self_attn.k_proj.weight"))?;
                let (v_proj, b2) = load_one(g, rk, &format!("{p}.self_attn.v_proj.weight"))?;
                let (o_proj, b3) = load_one(g, rk, &format!("{p}.self_attn.o_proj.weight"))?;
                total_bytes += b0 + b1 + b2 + b3;
                out.push(LayerAttnOverlay::Qsa {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                });
            }
        }
    }
    Ok((out, total_bytes))
}

fn load_lm_head_overlay(
    gpu0: &Gpu,
    gpu1: Option<&Gpu>,
    repack0: Kernel,
    topology: Topology,
    path: &Path,
    draft_vocab_ids: Option<&[u32]>,
    disable_q80p: bool,
) -> Result<(LmHeadMat, Option<WeightMat>)> {
    let f = Q4xFile::open(path)
        .with_context(|| format!("open lm_head overlay {}", path.display()))?;
    let (tm, bytes) = f.tensor_bytes("lm_head.weight")?;
    let rows = tm.shape[0];
    let cols = tm.shape[1];
    if !disable_q80p && tm.dtype == DType::Q8_0 && cols == 2048 {
        let row_bytes_q8 = (cols / 32) * 34;
        let draft_head = if let Some(ids) = draft_vocab_ids {
            let nv = ids.len();
            let mut sub_raw = vec![0u8; nv * row_bytes_q8];
            for (i, &tok) in ids.iter().enumerate() {
                let r = tok as usize;
                sub_raw[i * row_bytes_q8..(i + 1) * row_bytes_q8]
                    .copy_from_slice(&bytes[r * row_bytes_q8..(r + 1) * row_bytes_q8]);
            }
            Some(upload_mat_bytes(gpu0, repack0, tm, &sub_raw, nv, cols)?)
        } else {
            None
        };

        let upload_q80p_shard = |g: &Gpu, row_off: usize, n_rows: usize| -> Result<Q80pShard> {
            let rk = g.kernel("repack_q8_0_to_q80p")?;
            let slice = &bytes[row_off * row_bytes_q8..(row_off + n_rows) * row_bytes_q8];
            let tmp = g.upload(slice)?;
            let hi4 = g.alloc(n_rows * (cols / 2))?;
            let mid2 = g.alloc(n_rows * (cols / 4))?;
            let lo2 = g.alloc(n_rows * (cols / 4))?;
            let d = g.alloc(n_rows * (cols / 32) * 2)?;
            let nblocks = n_rows * (cols / 32);
            g.launch(
                rk,
                ((nblocks as u32).div_ceil(256), 1, 1),
                256,
                0,
                &[
                    Arg::P(tmp.ptr),
                    Arg::P(hi4.ptr),
                    Arg::P(mid2.ptr),
                    Arg::P(lo2.ptr),
                    Arg::P(d.ptr),
                    Arg::I(n_rows as i32),
                    Arg::I(cols as i32),
                ],
            )?;
            g.sync()?;
            Ok(Q80pShard {
                hi4,
                mid2,
                lo2,
                d,
                rows: n_rows,
                row_offset: row_off,
            })
        };

        let (g0_shard, g1_shard) = if let (Some(g1), Topology::ExpertSplit) = (gpu1, topology) {
            let v0 = (((rows * 42) / 100) + 15) & !15;
            let v1 = rows - v0;
            (
                upload_q80p_shard(gpu0, 0, v0)?,
                Some(upload_q80p_shard(g1, v0, v1)?),
            )
        } else {
            (upload_q80p_shard(gpu0, 0, rows)?, None)
        };
        Ok((
            LmHeadMat::Q80p(LmHeadQ80p {
                g0: g0_shard,
                g1: g1_shard,
                total_rows: rows,
                cols,
            }),
            draft_head,
        ))
    } else {
        Ok((
            LmHeadMat::Dense(upload_mat_bytes(gpu0, repack0, tm, bytes, rows, cols)?),
            None,
        ))
    }
}

fn load_writer_overlays(
    gpu0: &Gpu,
    gpu1: Option<&Gpu>,
    layers: &[LayerWeights],
    specs: &[WriterOverlaySpec],
    hidden_dim: usize,
) -> Result<WriterOverlayGpu> {
    if specs.len() > MAX_WRITER_OVERLAYS {
        bail!(
            "at most {MAX_WRITER_OVERLAYS} --writer-overlay entries are supported, got {}",
            specs.len()
        );
    }
    let n_layers = layers.len();
    let has_g1_dense = gpu1.is_some() && layers.iter().any(|l| l.dense_gpu != 0);

    let mut names = Vec::with_capacity(specs.len());
    let mut default_scales = Vec::with_capacity(specs.len());
    let mut basis_bufs_g0: Vec<Buf> = Vec::new();
    let mut basis_bufs_g1: Vec<Buf> = Vec::new();

    let mut embed_desc = WriterSiteDescC::default();
    let mut embed_any = false;
    let mut ple_desc = WriterSiteDescC::default();
    let mut ple_any = false;
    let mut attn_descs = vec![WriterSiteDescC::default(); n_layers];
    let mut attn_any = vec![false; n_layers];
    let mut mlp_descs = vec![WriterSiteDescC::default(); n_layers];
    let mut mlp_any = vec![false; n_layers];

    for (ov_idx, spec) in specs.iter().enumerate() {
        let ov = WriterOverlayData::from_file(&spec.path, n_layers, hidden_dim)?;
        names.push(spec.name.clone());
        default_scales.push(spec.default_scale);

        let shared_ptr_g0 = if let Some(ref sb) = ov.shared_basis {
            let b = gpu0.upload(sb)?;
            let p = b.ptr;
            basis_bufs_g0.push(b);
            Some(p)
        } else {
            None
        };
        let shared_ptr_g1 = if has_g1_dense {
            if let (Some(ref sb), Some(g1)) = (&ov.shared_basis, gpu1) {
                let b = g1.upload(sb)?;
                let p = b.ptr;
                basis_bufs_g1.push(b);
                Some(p)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(ref site) = ov.embed {
            let ptr = if site.use_shared_basis {
                shared_ptr_g0.unwrap()
            } else {
                let b = gpu0.upload(&site.basis)?;
                let p = b.ptr;
                basis_bufs_g0.push(b);
                p
            };
            embed_desc.ptrs[ov_idx] = ptr;
            embed_desc.ranks[ov_idx] = site.rank as i32;
            embed_desc.base_s[ov_idx] = site.base_strength;
            embed_any = true;
        }
        if let Some(ref site) = ov.ple_val {
            let ptr = if site.use_shared_basis {
                shared_ptr_g0.unwrap()
            } else {
                let b = gpu0.upload(&site.basis)?;
                let p = b.ptr;
                basis_bufs_g0.push(b);
                p
            };
            ple_desc.ptrs[ov_idx] = ptr;
            ple_desc.ranks[ov_idx] = site.rank as i32;
            ple_desc.base_s[ov_idx] = site.base_strength;
            ple_any = true;
        }
        for l in 0..n_layers {
            let on_g1 = layers[l].dense_gpu != 0;
            if let Some(ref site) = ov.attn_out[l] {
                let ptr = if on_g1 {
                    if site.use_shared_basis {
                        shared_ptr_g1.unwrap()
                    } else {
                        let b = gpu1.unwrap().upload(&site.basis)?;
                        let p = b.ptr;
                        basis_bufs_g1.push(b);
                        p
                    }
                } else if site.use_shared_basis {
                    shared_ptr_g0.unwrap()
                } else {
                    let b = gpu0.upload(&site.basis)?;
                    let p = b.ptr;
                    basis_bufs_g0.push(b);
                    p
                };
                attn_descs[l].ptrs[ov_idx] = ptr;
                attn_descs[l].ranks[ov_idx] = site.rank as i32;
                attn_descs[l].base_s[ov_idx] = site.base_strength;
                attn_any[l] = true;
            }
            if let Some(ref site) = ov.mlp_out[l] {
                let ptr = if on_g1 {
                    if site.use_shared_basis {
                        shared_ptr_g1.unwrap()
                    } else {
                        let b = gpu1.unwrap().upload(&site.basis)?;
                        let p = b.ptr;
                        basis_bufs_g1.push(b);
                        p
                    }
                } else if site.use_shared_basis {
                    shared_ptr_g0.unwrap()
                } else {
                    let b = gpu0.upload(&site.basis)?;
                    let p = b.ptr;
                    basis_bufs_g0.push(b);
                    p
                };
                mlp_descs[l].ptrs[ov_idx] = ptr;
                mlp_descs[l].ranks[ov_idx] = site.rank as i32;
                mlp_descs[l].base_s[ov_idx] = site.base_strength;
                mlp_any[l] = true;
            }
        }

        eprintln!(
            "[q4x] loaded writer overlay {:?} ({}, {} sites, default_scale={:.2}) from {}",
            spec.name,
            ov.source_format,
            ov.covered_sites(),
            spec.default_scale,
            spec.path.display(),
        );
    }

    let embed_g0 = if embed_any {
        Some(gpu0.upload(&[embed_desc])?)
    } else {
        None
    };
    let ple_val_g0 = if ple_any {
        Some(gpu0.upload(&[ple_desc])?)
    } else {
        None
    };
    let mut attn_g0: Vec<Option<Buf>> = (0..n_layers).map(|_| None).collect();
    let mut mlp_g0: Vec<Option<Buf>> = (0..n_layers).map(|_| None).collect();
    let mut attn_g1: Option<Vec<Option<Buf>>> = if has_g1_dense {
        Some((0..n_layers).map(|_| None).collect())
    } else {
        None
    };
    let mut mlp_g1: Option<Vec<Option<Buf>>> = if has_g1_dense {
        Some((0..n_layers).map(|_| None).collect())
    } else {
        None
    };

    for l in 0..n_layers {
        if attn_any[l] {
            if layers[l].dense_gpu == 0 {
                attn_g0[l] = Some(gpu0.upload(&[attn_descs[l]])?);
            } else if let (Some(g1), Some(v1)) = (gpu1, attn_g1.as_mut()) {
                v1[l] = Some(g1.upload(&[attn_descs[l]])?);
            }
        }
        if mlp_any[l] {
            if layers[l].dense_gpu == 0 {
                mlp_g0[l] = Some(gpu0.upload(&[mlp_descs[l]])?);
            } else if let (Some(g1), Some(v1)) = (gpu1, mlp_g1.as_mut()) {
                v1[l] = Some(g1.upload(&[mlp_descs[l]])?);
            }
        }
    }

    let init_ctrl = WriterOverlayControlC {
        active_idx: -1,
        scale: 0.0,
    };
    let ctrl_g0 = gpu0.upload(&[init_ctrl])?;
    let ctrl_g1 = if has_g1_dense {
        match gpu1 {
            Some(g1) => Some(g1.upload(&[init_ctrl])?),
            None => None,
        }
    } else {
        None
    };

    Ok(WriterOverlayGpu {
        names,
        default_scales,
        _basis_bufs_g0: basis_bufs_g0,
        _basis_bufs_g1: basis_bufs_g1,
        embed_g0,
        ple_val_g0,
        attn_g0,
        mlp_g0,
        attn_g1,
        mlp_g1,
        ctrl_g0,
        ctrl_g1,
    })
}
