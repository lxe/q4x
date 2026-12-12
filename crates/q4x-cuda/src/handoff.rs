//! Lock-free asymmetric Dual-GPU exchange (`GPU0 PCIe 4.0 x16` <-> `GPU1 PCIe 3.0 x4 PCH`).
//!
//! Uses `CU_MEMHOSTALLOC_PORTABLE | DEVICEMAP | WRITECOMBINED` mapped host memory with
//! zero-copy kernel stores/loads and `cuStreamWaitValue32_v2` / `cuStreamWriteValue32_v2`.
//! Measured on `.102`: 24.2 us/hop at 4 KB (`M=1`) and 37.5 us/hop at 32 KB (`M=8`).
//!
//! Supports:
//! - `Topology::ExpertSplit` (default): GPU0 holds dense backbone + KV/GDN + drafter + ~48%
//!   balanced routed experts; GPU1 holds the complementary ~52% routed experts permanently pinned
//!   in VRAM (zero weight streaming, zero CPU expert worker).
//! - `Topology::Pp2`: Pipeline-parallel split (GPU0 runs layers `0..split`, GPU1 runs `split..40`)
//!   for empirical A/B comparison on raw `M=1` decode.
//! - `Topology::SingleGpu`: GPU0 only (unit tests / BF16 parity / single-card debugging).

use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
use crate::gpu::{Gpu, HostBuf};
#[cfg(feature = "cuda")]
use anyhow::Result;

/// Maximum tokens per batched decode / CUDA-graph speculative exchange (`M = 1..=16`).
pub const MAX_EXCHANGE_TOKENS: usize = 16;
/// Maximum tokens per wide prompt-lookup / shadow speculative verification pass (`M = 1..=64`).
pub const MAX_VERIFY_TOKENS: usize = 64;
/// Maximum tokens per burst speculative editing verification pass (`--burst-edit`, `M = 1..=128`).
pub const MAX_BURST_VERIFY_TOKENS: usize = 128;
/// Maximum tokens per batched prefill chunk across both ExpertSplit & PP2 inter-GPU handoffs (`C = 2048`).
pub const MAX_PP_TOKENS: usize = 2048;
/// Capacity of the mapped selection and weight planes, independent of active routing.
pub const MAX_TOPK: usize = 16;
/// Qwen4-35B-A3B hidden dimension.
pub const HIDDEN_DIM: usize = 2048;
/// Qwen4-35B-A3B hyper-connection stream width (`hc_count * hidden_size`).
pub const HC_DIM: usize = 4 * HIDDEN_DIM;

// Cache-line-separated offsets inside the mapped WC exchange buffer.
pub const OFF_FLAG_ROUTE: usize = 0; // u32: GPU0 -> GPU1 (expert-split)
pub const OFF_FLAG_GPU1: usize = 64; // u32: GPU1 -> GPU0 (expert-split)
pub const OFF_FLAG_PP_FWD: usize = 128; // u32: GPU0 -> GPU1 (pp2 forward)
pub const OFF_FLAG_PP_BACK: usize = 192; // u32: GPU1 -> GPU0 (pp2 return)
pub const OFF_NTOK: usize = 256; // i32: active token count M
pub const OFF_SEL: usize = 512; // [MAX_PP_TOKENS][MAX_TOPK] i32
pub const OFF_WTS: usize = OFF_SEL + MAX_PP_TOKENS * MAX_TOPK * 4; // [MAX_PP_TOKENS][MAX_TOPK] f32
pub const OFF_X_BF16: usize = OFF_WTS + MAX_PP_TOKENS * MAX_TOPK * 4; // [MAX_PP_TOKENS][HIDDEN_DIM] u16 bf16 (1 MB)
pub const OFF_Y_GPU1: usize = OFF_X_BF16 + MAX_PP_TOKENS * HIDDEN_DIM * 2; // [256][2048] f32 (2 MB)
pub const OFF_PP_STREAMS: usize = OFF_Y_GPU1 + MAX_PP_TOKENS * HIDDEN_DIM * 4; // [256][8192] f32 (8 MB)
/// DFlash2 target-layer taps forwarded GPU1 -> GPU0 in PP2 mode (`[256][5][2048]` f32 = 10 MB).
pub const OFF_PP_DF2_TAPS: usize = OFF_PP_STREAMS + MAX_PP_TOKENS * HC_DIM * 4;
/// Static per-layer flags for CUDA Graph capture (up to 128 graph layer slots for looped T=1..3 + pp/lm flags).
pub const MAX_GRAPH_LAYERS: usize = 128;
pub const NUM_GRAPH_FLAGS: usize = 2 * MAX_GRAPH_LAYERS + 8;
pub const OFF_G_FLAGS: usize = OFF_PP_DF2_TAPS + MAX_PP_TOKENS * 5 * HIDDEN_DIM * 4;
/// 2-GPU Q80P LM head exchange buffers (18 KB input + 8 KB top-64 output = 26 KB total!).
pub const OFF_LM_XQ: usize = OFF_G_FLAGS + ((NUM_GRAPH_FLAGS * 4 + 255) & !255); // [16, 2048] i8 (32 KB)
pub const OFF_LM_XD: usize = OFF_LM_XQ + MAX_EXCHANGE_TOKENS * HIDDEN_DIM;        // [16, 64] f32 (4 KB)
pub const OFF_LM_OUT_VAL: usize = OFF_LM_XD + MAX_EXCHANGE_TOKENS * (HIDDEN_DIM / 32) * 4; // [16, 64] f32 (4 KB)
pub const OFF_LM_OUT_ID: usize = OFF_LM_OUT_VAL + MAX_EXCHANGE_TOKENS * 64 * 4;   // [16, 64] i32 (4 KB)
pub const OFF_LM_THR: usize = OFF_LM_OUT_ID + MAX_EXCHANGE_TOKENS * 64 * 4;       // [16] f32 (64 B)
pub const EXCHANGE_TOTAL_BYTES: usize = OFF_LM_THR + 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Topology {
    /// Asymmetric Expert-Split: GPU0 = dense + KV/GDN + drafter + ~48% experts, GPU1 = ~52% experts.
    ExpertSplit,
    /// Pipeline Parallel 2-way: GPU0 = layers 0..split, GPU1 = layers split..40.
    Pp2,
    /// Single GPU0 only (all layers & experts on GPU0).
    SingleGpu,
}

impl Default for Topology {
    fn default() -> Self {
        Self::ExpertSplit
    }
}

impl Topology {
    pub fn from_str_opt(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "expert-split" | "expertsplit" | "expert_split" | "es" => Some(Self::ExpertSplit),
            "pp2" | "pp" | "pipeline" => Some(Self::Pp2),
            "single" | "single-gpu" | "single_gpu" | "gpu0" => Some(Self::SingleGpu),
            _ => None,
        }
    }

    pub fn from_env_or(default: Self) -> Self {
        std::env::var("Q4X_TOPOLOGY")
            .ok()
            .and_then(|s| Self::from_str_opt(&s))
            .unwrap_or(default)
    }
}

#[cfg(feature = "cuda")]
pub struct ExchangeBuf {
    pub buf: HostBuf,
    /// Monotonic sequence number for `ROUTE` / `GPU1` expert-split handoffs.
    pub seq_moe: u32,
    /// Monotonic sequence number for `PP_FWD` / `PP_BACK` pipeline handoffs.
    pub seq_pp: u32,
}

#[cfg(feature = "cuda")]
impl ExchangeBuf {
    pub fn new() -> Result<Self> {
        let buf = HostBuf::new(EXCHANGE_TOTAL_BYTES, true)?;
        Ok(Self {
            buf,
            seq_moe: 0,
            seq_pp: 0,
        })
    }

    #[inline]
    pub fn dev_ptr(&self, offset: usize) -> u64 {
        self.buf.dev_ptr + offset as u64
    }

    #[inline]
    pub fn host_ptr(&self, offset: usize) -> *mut u8 {
        unsafe { self.buf.host_ptr().add(offset) }
    }

    #[inline]
    pub fn flag_route_dev(&self) -> u64 {
        self.dev_ptr(OFF_FLAG_ROUTE)
    }
    #[inline]
    pub fn flag_gpu1_dev(&self) -> u64 {
        self.dev_ptr(OFF_FLAG_GPU1)
    }
    #[inline]
    pub fn flag_pp_fwd_dev(&self) -> u64 {
        self.dev_ptr(OFF_FLAG_PP_FWD)
    }
    #[inline]
    pub fn flag_pp_back_dev(&self) -> u64 {
        self.dev_ptr(OFF_FLAG_PP_BACK)
    }
    #[inline]
    pub fn ntok_dev(&self) -> u64 {
        self.dev_ptr(OFF_NTOK)
    }
    #[inline]
    pub fn sel_dev(&self) -> u64 {
        self.dev_ptr(OFF_SEL)
    }
    #[inline]
    pub fn wts_dev(&self) -> u64 {
        self.dev_ptr(OFF_WTS)
    }
    #[inline]
    pub fn x_bf16_dev(&self) -> u64 {
        self.dev_ptr(OFF_X_BF16)
    }
    #[inline]
    pub fn y_gpu1_dev(&self) -> u64 {
        self.dev_ptr(OFF_Y_GPU1)
    }
    #[inline]
    pub fn pp_streams_dev(&self) -> u64 {
        self.dev_ptr(OFF_PP_STREAMS)
    }
    #[inline]
    pub fn pp_df2_taps_dev(&self) -> u64 {
        self.dev_ptr(OFF_PP_DF2_TAPS)
    }
    #[inline]
    pub fn g_flags_dev(&self) -> u64 {
        self.dev_ptr(OFF_G_FLAGS)
    }
    #[inline]
    pub fn g_route_dev(&self, l: usize) -> u64 {
        self.dev_ptr(OFF_G_FLAGS + l * 4)
    }
    #[inline]
    pub fn g_gpu1_dev(&self, l: usize) -> u64 {
        self.dev_ptr(OFF_G_FLAGS + (MAX_GRAPH_LAYERS + l) * 4)
    }
    #[inline]
    pub fn g_pp_fwd_dev(&self) -> u64 {
        self.dev_ptr(OFF_G_FLAGS + (2 * MAX_GRAPH_LAYERS) * 4)
    }
    #[inline]
    pub fn g_pp_back_dev(&self) -> u64 {
        self.dev_ptr(OFF_G_FLAGS + (2 * MAX_GRAPH_LAYERS + 1) * 4)
    }
    #[inline]
    pub fn g_lm_in_dev(&self) -> u64 {
        self.dev_ptr(OFF_G_FLAGS + (2 * MAX_GRAPH_LAYERS + 2) * 4)
    }
    #[inline]
    pub fn g_lm_out_dev(&self) -> u64 {
        self.dev_ptr(OFF_G_FLAGS + (2 * MAX_GRAPH_LAYERS + 3) * 4)
    }
    #[inline]
    pub fn g_lm_thr_dev(&self) -> u64 {
        self.dev_ptr(OFF_G_FLAGS + (2 * MAX_GRAPH_LAYERS + 4) * 4)
    }
    #[inline]
    pub fn lm_thr_dev(&self) -> u64 {
        self.dev_ptr(OFF_LM_THR)
    }
    #[inline]
    pub fn lm_xq_dev(&self) -> u64 {
        self.dev_ptr(OFF_LM_XQ)
    }
    #[inline]
    pub fn lm_xd_dev(&self) -> u64 {
        self.dev_ptr(OFF_LM_XD)
    }
    #[inline]
    pub fn lm_out_val_dev(&self) -> u64 {
        self.dev_ptr(OFF_LM_OUT_VAL)
    }
    #[inline]
    pub fn lm_out_id_dev(&self) -> u64 {
        self.dev_ptr(OFF_LM_OUT_ID)
    }
    pub fn zero_graph_flags(&self) {
        unsafe {
            let p = self.buf.host_ptr().add(OFF_G_FLAGS) as *mut u32;
            for i in 0..NUM_GRAPH_FLAGS {
                std::ptr::write_volatile(p.add(i), 0);
            }
        }
    }

    /// Advance and return the next MoE handoff sequence number.
    /// Safely wraps around if approaching `u32::MAX / 2` by synchronizing both GPUs and zeroing flags.
    pub fn next_moe_seq(&mut self, gpu0: &Gpu, gpu1: &Gpu) -> Result<u32> {
        if self.seq_moe >= (u32::MAX / 2) {
            gpu0.sync()?;
            gpu1.sync()?;
            unsafe {
                std::ptr::write_volatile(self.buf.host_ptr().add(OFF_FLAG_ROUTE) as *mut u32, 0);
                std::ptr::write_volatile(self.buf.host_ptr().add(OFF_FLAG_GPU1) as *mut u32, 0);
            }
            self.seq_moe = 0;
        }
        self.seq_moe += 1;
        Ok(self.seq_moe)
    }

    /// Advance and return the next PP2 handoff sequence number.
    pub fn next_pp_seq(&mut self, gpu0: &Gpu, gpu1: &Gpu) -> Result<u32> {
        if self.seq_pp >= (u32::MAX / 2) {
            gpu0.sync()?;
            gpu1.sync()?;
            unsafe {
                std::ptr::write_volatile(self.buf.host_ptr().add(OFF_FLAG_PP_FWD) as *mut u32, 0);
                std::ptr::write_volatile(self.buf.host_ptr().add(OFF_FLAG_PP_BACK) as *mut u32, 0);
            }
            self.seq_pp = 0;
        }
        self.seq_pp += 1;
        Ok(self.seq_pp)
    }

    /// Enqueue GPU0 signal `ROUTE = seq`.
    #[inline]
    pub fn gpu0_signal_route(&self, gpu0: &Gpu, seq: u32) -> Result<()> {
        gpu0.write_value(self.flag_route_dev(), seq)
    }

    /// Enqueue GPU1 wait on `ROUTE >= seq`.
    #[inline]
    pub fn gpu1_wait_route(&self, gpu1: &Gpu, seq: u32) -> Result<()> {
        gpu1.wait_value(self.flag_route_dev(), seq)
    }

    /// Enqueue GPU1 signal `GPU1 = seq`.
    #[inline]
    pub fn gpu1_signal_done(&self, gpu1: &Gpu, seq: u32) -> Result<()> {
        gpu1.write_value(self.flag_gpu1_dev(), seq)
    }

    /// Enqueue GPU0 wait on `GPU1 >= seq`.
    #[inline]
    pub fn gpu0_wait_gpu1(&self, gpu0: &Gpu, seq: u32) -> Result<()> {
        gpu0.wait_value(self.flag_gpu1_dev(), seq)
    }
}
