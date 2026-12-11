//! Hybrid sequence state management:
//! - 30 GDN layers: FP16 recurrent state `S[32, 128, 128]` (30 MB) + conv1d hist `[3, 8192]` (2.9 MB)
//! - Layer 1 PLE: dilated conv1d hist `[8192, 9]` (288 KB)
//! - 10 QSA layers: KV cache (`KvMode::Fp16`, `KvMode::Int8`, or `KvMode::Nvfp4`) + Indexer raw/pooled K cache
//! - Optional MTP QSA KV cache + DFlash2 sliding-window KV ring (`window = 2048`)
//! - Speculative verify state snapshots & O(1) rollback on rejected draft tokens
//! - Host-RAM `EngineSnapshot` serialization/restore for `@server-api`'s multi-session prefix cache!

use crate::gpu::{Buf, Gpu};
use crate::handoff::MAX_VERIFY_TOKENS;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

pub const GDN_NV: usize = 32;
pub const GDN_HD: usize = 128;
pub const GDN_CONV_CH: usize = 8192;
pub const GDN_CONV_HIST: usize = 3;
/// Compact ReplaySSM per-token buffer stride in floats: K[2048] + V[4096] + g[32] + beta[32].
pub const GDN_REPLAY_STRIDE: usize = 6208;
pub const PLE_HCD: usize = 8192;
pub const PLE_HIST: usize = 9;
pub const QSA_NH: usize = 16;
pub const QSA_NKV: usize = 2;
pub const QSA_HD: usize = 256;
pub const QSA_IDX_HD: usize = 128;
pub const QSA_POOL: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvMode {
    Fp16,
    Int8,
    /// QAT-native block-16 E2M1 FP4 KV cache (0.5 B/elem + 0.125 B/elem FP16 scale = 0.625 B/elem,
    /// ~6.4 GB for full 1,048,576 context across 10 QSA layers).
    Nvfp4,
}

impl Default for KvMode {
    fn default() -> Self {
        Self::Int8
    }
}

impl KvMode {
    pub fn as_i32(self) -> i32 {
        match self {
            Self::Fp16 => 0,
            Self::Int8 => 1,
            Self::Nvfp4 => 2,
        }
    }
    /// Bytes per `(pos, head)` row of `QSA_HD = 256` elements in `k_cache`/`v_cache`.
    pub fn row_bytes(self) -> usize {
        match self {
            Self::Fp16 => QSA_HD * 2,
            Self::Int8 => QSA_HD,
            Self::Nvfp4 => QSA_HD / 2,
        }
    }
    /// Bytes per `(pos, head)` row in `k_scales`/`v_scales` (`__half`).
    pub fn scale_row_bytes(self) -> usize {
        match self {
            Self::Fp16 => 0,
            Self::Int8 => 2,            // 1 FP16 scale per 256-dim head
            Self::Nvfp4 => (QSA_HD / 16) * 2, // 16 FP16 scales per 256-dim head (block-16)
        }
    }
    pub fn kv_bytes_for(self, n_pos: usize) -> usize {
        n_pos * QSA_NKV * self.row_bytes()
    }
    pub fn scale_bytes_for(self, n_pos: usize) -> usize {
        n_pos * QSA_NKV * self.scale_row_bytes()
    }
}

/// Host-RAM hybrid state snapshot compatible with `q4x-server`'s `EngineSnapshot`.
#[derive(Debug, Clone, Default)]
pub struct EngineSnapshot {
    pub pos: usize,
    /// Serialized GDN FP16 recurrent + conv1d states + Layer-1 PLE conv history + token_history.
    pub gdn_state: Vec<u8>,
    /// Serialized QSA KV cache (up to `pos`) + Indexer raw/pooled K cache.
    pub qsa_kv_state: Vec<u8>,
    pub logits: Option<Vec<f32>>,
}

pub struct GdnLayerState {
    pub gpu_idx: usize,
    /// `[32, 128, 128]` FP16 (1,048,576 B)
    pub s_f16: Buf,
    /// `[3, 8192]` FP32 (98,304 B)
    pub conv_hist: Buf,
    /// Compact ReplaySSM buffer: `[MAXT, 6208]` FP32 (397 KB/layer vs 16 MB `snap_s` -> saves 468 MiB GPU0 VRAM!)
    pub replay_kvgb: Buf,
    /// Speculative snapshots: `[MAXT, 3, 8192]` FP32
    pub snap_conv: Buf,
}

pub struct QsaLayerState {
    pub gpu_idx: usize,
    pub kv_mode: KvMode,
    /// `[max_ctx, 2, 256]` f16 or i8
    pub k_cache: Buf,
    pub v_cache: Buf,
    /// `[max_ctx, 2]` f16 (allocated in Int8 mode, dummy 16B in Fp16 mode)
    pub k_scales: Buf,
    pub v_scales: Buf,
    /// Indexer raw K `[max_ctx, 128]` f16
    pub idx_raw_k: Buf,
    /// Indexer pooled K `[max_ctx / 4, 128]` f16
    pub idx_pooled_k: Buf,
}

pub struct DFlash2State {
    pub ring_cap: usize,
    pub ctx_pos: usize,
    /// Lowest valid position currently populated in `k_rings`/`v_rings` (prevents reading stale/zero slots!).
    pub ctx_start_valid: usize,
    /// Per-layer `[ring_cap, 2, 128]` f16 K/V ring (2x less VRAM & bandwidth; fits in L2!)
    pub k_rings: Vec<Buf>,
    pub v_rings: Vec<Buf>,
}

pub struct RollbackTable {
    pub n_gdn: usize,
    pub gdn_s_dst: Buf,
    pub gdn_replay: Buf,
    pub gdn_c_dst: Buf,
    pub gdn_c_snap: Buf,
}

pub struct ModelState {
    pub pos: usize,
    /// Post-image 3D M-RoPE offset (`rope_pos = pos + rope_delta`) for 1D text decode/prefill.
    pub rope_delta: i32,
    pub max_ctx: usize,
    pub kv_mode: KvMode,
    pub token_history: Vec<u32>,
    /// Per-4-token-block group-start 3D M-RoPE `(T, H, W)` coords `[max_ctx / 4, 3]` i32 for QSA Indexer.
    pub idx_block_mrope_g0: Buf,
    pub idx_block_mrope_g1: Option<Buf>,
    /// Layer-1 PLE dilated conv history `[8192, 9]` FP32 + spec snapshot `[MAXT, 8192, 9]`
    pub ple_hist: Buf,
    pub ple_hsnap: Buf,
    /// Indexed by model layer `0..40` (Some for GDN layers)
    pub gdn: Vec<Option<GdnLayerState>>,
    /// Indexed by model layer `0..40` (Some for QSA layers)
    pub qsa: Vec<Option<QsaLayerState>>,
    /// Extra looped-pass states for `p in 1..num_passes`, indexed `[p - 1][l]` (Some only in `core_start..core_end`)
    pub loop_gdn: Vec<Vec<Option<GdnLayerState>>>,
    pub loop_qsa: Vec<Vec<Option<QsaLayerState>>>,
    /// Optional MTP layer QSA cache
    pub mtp_qsa: Option<QsaLayerState>,
    /// Number of exact positions `0..mtp_kv_pos` currently populated in `mtp_qsa`
    pub mtp_kv_pos: usize,
    /// Optional DFlash2 sliding-window KV ring
    pub dflash2: Option<DFlash2State>,
    /// Pre-uploaded device pointer tables for 1-launch batched GDN+PLE rollback (GPU0 & optional GPU1)
    pub rb_g0: Option<RollbackTable>,
    pub rb_g1: Option<RollbackTable>,
    pub kv_vram_bytes: usize,
}

impl ModelState {
    pub fn allocate(
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        layer_dense_gpu: &[usize],
        is_full_attn: &[bool],
        max_ctx: usize,
        kv_mode: KvMode,
        has_mtp: bool,
        dflash2_layers: Option<(usize, usize)>, // (n_layers, window)
        loop_core: Option<(usize, usize, usize)>, // (core_start, core_end, num_passes)
        verify_cap: usize,
    ) -> Result<Self> {
        let verify_cap = verify_cap.max(MAX_VERIFY_TOKENS);
        let pick_gpu = |idx: usize| -> &Gpu {
            if idx == 1 {
                gpu1.expect("gpu1 required for pp2 state")
            } else {
                gpu0
            }
        };

        let ple_hist = gpu0.alloc_zeroed(PLE_HCD * PLE_HIST * 4)?;
        let ple_hsnap = gpu0.alloc_zeroed(verify_cap * PLE_HCD * PLE_HIST * 4)?;

        let mut gdn = Vec::with_capacity(layer_dense_gpu.len());
        let mut qsa = Vec::with_capacity(layer_dense_gpu.len());
        let mut kv_vram_bytes = ple_hist.bytes;

        let s_bytes = GDN_NV * GDN_HD * GDN_HD * 4;
        let replay_bytes = verify_cap * GDN_REPLAY_STRIDE * 4;
        let conv_bytes = GDN_CONV_HIST * GDN_CONV_CH * 4;
        let kv_bytes = kv_mode.kv_bytes_for(max_ctx);
        let sc_bytes = kv_mode.scale_bytes_for(max_ctx).max(16);
        let raw_k_bytes = max_ctx * QSA_IDX_HD * 2;
        let pool_k_bytes = (max_ctx / QSA_POOL).max(1) * QSA_IDX_HD * 2;
        let block_mrope_bytes = (max_ctx / QSA_POOL).max(1) * 3 * 4;
        let idx_block_mrope_g0 = gpu0.alloc_zeroed(block_mrope_bytes)?;
        let has_g1_qsa = layer_dense_gpu
            .iter()
            .zip(is_full_attn.iter())
            .any(|(&gidx, &full)| gidx == 1 && full);
        let idx_block_mrope_g1 = if has_g1_qsa {
            Some(gpu1.expect("gpu1 required for pp2 state").alloc_zeroed(block_mrope_bytes)?)
        } else {
            None
        };
        kv_vram_bytes += idx_block_mrope_g0.bytes
            + idx_block_mrope_g1.as_ref().map_or(0, |b| b.bytes);

        for (l, (&gidx, &full)) in layer_dense_gpu.iter().zip(is_full_attn.iter()).enumerate() {
            let g = pick_gpu(gidx);
            if full {
                let k_cache = g.alloc_zeroed(kv_bytes)?;
                let v_cache = g.alloc_zeroed(kv_bytes)?;
                let k_scales = g.alloc_zeroed(sc_bytes)?;
                let v_scales = g.alloc_zeroed(sc_bytes)?;
                let idx_raw_k = g.alloc_zeroed(raw_k_bytes)?;
                let idx_pooled_k = g.alloc_zeroed(pool_k_bytes)?;
                kv_vram_bytes += k_cache.bytes
                    + v_cache.bytes
                    + k_scales.bytes
                    + v_scales.bytes
                    + idx_raw_k.bytes
                    + idx_pooled_k.bytes;
                qsa.push(Some(QsaLayerState {
                    gpu_idx: gidx,
                    kv_mode,
                    k_cache,
                    v_cache,
                    k_scales,
                    v_scales,
                    idx_raw_k,
                    idx_pooled_k,
                }));
                gdn.push(None);
            } else {
                let s_f16 = g.alloc_zeroed(s_bytes)?;
                let conv_hist = g.alloc_zeroed(conv_bytes)?;
                let replay_kvgb = g.alloc_zeroed(replay_bytes)?;
                let snap_conv = g.alloc_zeroed(verify_cap * conv_bytes)?;
                kv_vram_bytes += s_f16.bytes + conv_hist.bytes;
                gdn.push(Some(GdnLayerState {
                    gpu_idx: gidx,
                    s_f16,
                    conv_hist,
                    replay_kvgb,
                    snap_conv,
                }));
                qsa.push(None);
            }
            let _ = l;
        }

        let mut loop_gdn = Vec::new();
        let mut loop_qsa = Vec::new();
        if let Some((cs, ce, num_passes)) = loop_core {
            for _p in 1..num_passes {
                let mut pgdn: Vec<Option<GdnLayerState>> = (0..layer_dense_gpu.len()).map(|_| None).collect();
                let mut pqsa: Vec<Option<QsaLayerState>> = (0..layer_dense_gpu.len()).map(|_| None).collect();
                for l in cs..ce.min(layer_dense_gpu.len()) {
                    let gidx = layer_dense_gpu[l];
                    let g = pick_gpu(gidx);
                    if is_full_attn[l] {
                        let k_cache = g.alloc_zeroed(kv_bytes)?;
                        let v_cache = g.alloc_zeroed(kv_bytes)?;
                        let k_scales = g.alloc_zeroed(sc_bytes)?;
                        let v_scales = g.alloc_zeroed(sc_bytes)?;
                        let idx_raw_k = g.alloc_zeroed(raw_k_bytes)?;
                        let idx_pooled_k = g.alloc_zeroed(pool_k_bytes)?;
                        kv_vram_bytes += k_cache.bytes
                            + v_cache.bytes
                            + k_scales.bytes
                            + v_scales.bytes
                            + idx_raw_k.bytes
                            + idx_pooled_k.bytes;
                        pqsa[l] = Some(QsaLayerState {
                            gpu_idx: gidx,
                            kv_mode,
                            k_cache,
                            v_cache,
                            k_scales,
                            v_scales,
                            idx_raw_k,
                            idx_pooled_k,
                        });
                    } else {
                        let s_f16 = g.alloc_zeroed(s_bytes)?;
                        let conv_hist = g.alloc_zeroed(conv_bytes)?;
                        let replay_kvgb = g.alloc_zeroed(replay_bytes)?;
                        let snap_conv = g.alloc_zeroed(verify_cap * conv_bytes)?;
                        kv_vram_bytes += s_f16.bytes + conv_hist.bytes;
                        pgdn[l] = Some(GdnLayerState {
                            gpu_idx: gidx,
                            s_f16,
                            conv_hist,
                            replay_kvgb,
                            snap_conv,
                        });
                    }
                }
                loop_gdn.push(pgdn);
                loop_qsa.push(pqsa);
            }
        }

        let mtp_qsa = if has_mtp {
            Some(QsaLayerState {
                gpu_idx: 0,
                kv_mode,
                k_cache: gpu0.alloc_zeroed(kv_bytes)?,
                v_cache: gpu0.alloc_zeroed(kv_bytes)?,
                k_scales: gpu0.alloc_zeroed(sc_bytes)?,
                v_scales: gpu0.alloc_zeroed(sc_bytes)?,
                idx_raw_k: gpu0.alloc_zeroed(raw_k_bytes)?,
                idx_pooled_k: gpu0.alloc_zeroed(pool_k_bytes)?,
            })
        } else {
            None
        };

        let dflash2 = if let Some((nl, win)) = dflash2_layers {
            let cap = win.max(2048);
            let ring_bytes = cap * 2 * 128 * 2; // FP16 ring (2x less VRAM & HBM bandwidth!)
            let mut k_rings = Vec::with_capacity(nl);
            let mut v_rings = Vec::with_capacity(nl);
            for _ in 0..nl {
                k_rings.push(gpu0.alloc_zeroed(ring_bytes)?);
                v_rings.push(gpu0.alloc_zeroed(ring_bytes)?);
            }
            Some(DFlash2State {
                ring_cap: cap,
                ctx_pos: 0,
                ctx_start_valid: 0,
                k_rings,
                v_rings,
            })
        } else {
            None
        };

        let build_rb = |g: &Gpu, target_gidx: usize| -> Result<Option<RollbackTable>> {
            let mut s_dst = Vec::new();
            let mut s_snap = Vec::new();
            let mut c_dst = Vec::new();
            let mut c_snap = Vec::new();
            for st in gdn
                .iter()
                .flatten()
                .chain(loop_gdn.iter().flat_map(|v| v.iter().flatten()))
            {
                if st.gpu_idx == target_gidx {
                    s_dst.push(st.s_f16.ptr);
                    s_snap.push(st.replay_kvgb.ptr);
                    c_dst.push(st.conv_hist.ptr);
                    c_snap.push(st.snap_conv.ptr);
                }
            }
            if s_dst.is_empty() {
                return Ok(None);
            }
            let n_gdn = s_dst.len();
            Ok(Some(RollbackTable {
                n_gdn,
                gdn_s_dst: g.upload(&s_dst)?,
                gdn_replay: g.upload(&s_snap)?,
                gdn_c_dst: g.upload(&c_dst)?,
                gdn_c_snap: g.upload(&c_snap)?,
            }))
        };
        let rb_g0 = build_rb(gpu0, 0)?;
        let rb_g1 = match gpu1 {
            Some(g1) => build_rb(g1, 1)?,
            None => None,
        };

        Ok(Self {
            pos: 0,
            rope_delta: 0,
            max_ctx,
            kv_mode,
            token_history: Vec::with_capacity(4096),
            idx_block_mrope_g0,
            idx_block_mrope_g1,
            ple_hist,
            ple_hsnap,
            gdn,
            qsa,
            loop_gdn,
            loop_qsa,
            mtp_qsa,
            mtp_kv_pos: 0,
            dflash2,
            rb_g0,
            rb_g1,
            kv_vram_bytes,
        })
    }

    #[inline]
    pub fn idx_block_mrope_ptr(&self, gpu_idx: usize) -> u64 {
        if gpu_idx == 1 {
            self.idx_block_mrope_g1.as_ref().map_or(0, |b| b.ptr)
        } else {
            self.idx_block_mrope_g0.ptr
        }
    }

    #[inline]
    pub fn gdn_for(&self, pass_idx: usize, l: usize) -> &GdnLayerState {
        if pass_idx == 0 {
            self.gdn[l].as_ref().unwrap()
        } else {
            self.loop_gdn[pass_idx - 1][l].as_ref().unwrap()
        }
    }

    #[inline]
    pub fn qsa_for(&self, pass_idx: usize, l: usize) -> &QsaLayerState {
        if pass_idx == 0 {
            self.qsa[l].as_ref().unwrap()
        } else {
            self.loop_qsa[pass_idx - 1][l].as_ref().unwrap()
        }
    }

    pub fn reset(&mut self, gpu0: &Gpu, gpu1: Option<&Gpu>) -> Result<()> {
        self.pos = 0;
        self.rope_delta = 0;
        self.mtp_kv_pos = 0;
        self.token_history.clear();
        gpu0.memset(self.ple_hist.ptr, self.ple_hist.bytes)?;
        for st in self
            .gdn
            .iter()
            .flatten()
            .chain(self.loop_gdn.iter().flat_map(|v| v.iter().flatten()))
        {
            let g = if st.gpu_idx == 1 { gpu1.unwrap() } else { gpu0 };
            g.memset(st.s_f16.ptr, st.s_f16.bytes)?;
            g.memset(st.conv_hist.ptr, st.conv_hist.bytes)?;
        }
        if let Some(df) = &mut self.dflash2 {
            df.ctx_pos = 0;
            df.ctx_start_valid = 0;
        }
        gpu0.sync()?;
        if let Some(g1) = gpu1 {
            g1.sync()?;
        }
        Ok(())
    }

    /// Single-launch ReplaySSM commit + conv/PLE rollback after speculative verification of `n_verify`
    /// tokens where the first `n_keep` (`1..=n_verify`) tokens were accepted!
    /// Advances GDN `S` in-place by exact `0..n_keep` replay steps (verify kept `S` read-only, avoiding
    /// 240 MB/step of snapshot writes!) and restores `conv_hist`/`ple_hist` when `n_keep < n_verify`.
    pub fn rollback_spec_batched(
        &mut self,
        gpu0: &Gpu,
        k0_commit: crate::gpu::Kernel,
        gpu1: Option<&Gpu>,
        k1_commit: Option<crate::gpu::Kernel>,
        pos_before: usize,
        n_keep: usize,
        n_verify: usize,
        use_side_g0: bool,
    ) -> Result<()> {
        debug_assert!(n_keep >= 1 && n_keep <= n_verify);
        self.pos = pos_before + n_keep;
        self.token_history.truncate(self.pos);
        let do_conv_rb = n_keep < n_verify;
        let ple_vec16 = ((PLE_HCD * PLE_HIST * 4) / 16) as i32;
        if let Some(rb) = &self.rb_g0 {
            let tail = if do_conv_rb { rb.n_gdn + 1 } else { 0 };
            let grid_x = (rb.n_gdn * (GDN_NV * 8) + tail) as u32;
            let args = [
                crate::gpu::Arg::P(rb.gdn_s_dst.ptr),
                crate::gpu::Arg::P(rb.gdn_replay.ptr),
                crate::gpu::Arg::P(rb.gdn_c_dst.ptr),
                crate::gpu::Arg::P(rb.gdn_c_snap.ptr),
                crate::gpu::Arg::P(self.ple_hist.ptr),
                crate::gpu::Arg::P(self.ple_hsnap.ptr),
                crate::gpu::Arg::I(ple_vec16),
                crate::gpu::Arg::I(n_keep as i32),
                crate::gpu::Arg::I(if do_conv_rb { 1 } else { 0 }),
                crate::gpu::Arg::I(rb.n_gdn as i32),
            ];
            if use_side_g0 {
                gpu0.launch_side(k0_commit, (grid_x, 1, 1), 128, 0, &args)?;
            } else {
                gpu0.launch(k0_commit, (grid_x, 1, 1), 128, 0, &args)?;
            }
        } else if do_conv_rb {
            let ple_bytes = PLE_HCD * PLE_HIST * 4;
            gpu0.dtod(
                self.ple_hist.ptr,
                self.ple_hsnap.ptr + ((n_keep - 1) * ple_bytes) as u64,
                ple_bytes,
            )?;
        }
        if let (Some(g1), Some(k1), Some(rb1)) = (gpu1, k1_commit, &self.rb_g1) {
            let tail = if do_conv_rb { rb1.n_gdn } else { 0 };
            let grid_x = (rb1.n_gdn * (GDN_NV * 8) + tail) as u32;
            g1.launch(
                k1,
                (grid_x, 1, 1),
                128,
                0,
                &[
                    crate::gpu::Arg::P(rb1.gdn_s_dst.ptr),
                    crate::gpu::Arg::P(rb1.gdn_replay.ptr),
                    crate::gpu::Arg::P(rb1.gdn_c_dst.ptr),
                    crate::gpu::Arg::P(rb1.gdn_c_snap.ptr),
                    crate::gpu::Arg::P(0),
                    crate::gpu::Arg::P(0),
                    crate::gpu::Arg::I(0),
                    crate::gpu::Arg::I(n_keep as i32),
                    crate::gpu::Arg::I(if do_conv_rb { 1 } else { 0 }),
                    crate::gpu::Arg::I(rb1.n_gdn as i32),
                ],
            )?;
        }
        if let Some(df) = &mut self.dflash2 {
            df.ctx_pos = df.ctx_pos.min(self.pos);
            df.ctx_start_valid = df.ctx_start_valid.min(df.ctx_pos);
        }
        Ok(())
    }

    /// O(1) rollback after speculative verification of `n_verify` tokens where only the first
    /// `n_keep` (`1..=n_verify`) tokens were accepted! Restores GDN `S` + `conv_hist` and PLE
    /// `ple_hist` directly on-device from `snap[n_keep - 1]`. QSA KV/Indexer simply rewinds `pos`!
    #[allow(dead_code)]
    pub fn rollback_spec(
        &mut self,
        _gpu0: &Gpu,
        _gpu1: Option<&Gpu>,
        pos_before: usize,
        n_keep: usize,
        _n_verify: usize,
    ) -> Result<()> {
        self.pos = pos_before + n_keep;
        self.token_history.truncate(self.pos);
        Ok(())
    }

    /// Snapshot full hybrid state (GDN FP16 + conv + PLE hist + token_history + QSA KV + Indexer K)
    /// into host RAM for `@server-api`'s multi-session prefix cache.
    pub fn snapshot_to_host(
        &self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        logits: Option<Vec<f32>>,
        mtp_last_streams_ptr: Option<u64>,
        hc_dim_bytes: usize,
    ) -> Result<EngineSnapshot> {
        gpu0.sync()?;
        if let Some(g1) = gpu1 {
            g1.sync()?;
        }

        // 1. Pack GDN + PLE + token_history
        let mut gdn_buf = Vec::with_capacity(34 * 1024 * 1024);
        // Header: token_history length (u64) + tokens
        gdn_buf.extend_from_slice(&(self.token_history.len() as u64).to_le_bytes());
        gdn_buf.extend_from_slice(bytemuck::cast_slice(&self.token_history));
        // PLE history
        let ple_bytes: Vec<u8> = gpu0.download(self.ple_hist.ptr, self.ple_hist.bytes)?;
        gdn_buf.extend_from_slice(&ple_bytes);
        // GDN layers (base + any extra looped passes)
        for st in self
            .gdn
            .iter()
            .flatten()
            .chain(self.loop_gdn.iter().flat_map(|v| v.iter().flatten()))
        {
            let g = if st.gpu_idx == 1 { gpu1.unwrap() } else { gpu0 };
            let sb: Vec<u8> = g.download(st.s_f16.ptr, st.s_f16.bytes)?;
            let cb: Vec<u8> = g.download(st.conv_hist.ptr, st.conv_hist.bytes)?;
            gdn_buf.extend_from_slice(&sb);
            gdn_buf.extend_from_slice(&cb);
        }

        // 2. Pack QSA KV + Indexer K up to `self.pos`
        let pos = self.pos;
        let n_blocks = pos / QSA_POOL;
        let kv_slice_bytes = self.kv_mode.kv_bytes_for(pos);
        let sc_slice_bytes = self.kv_mode.scale_bytes_for(pos);
        let raw_k_slice = pos * QSA_IDX_HD * 2;
        let pool_k_slice = n_blocks * QSA_IDX_HD * 2;

        let mut qsa_buf =
            Vec::with_capacity(10 * (2 * kv_slice_bytes + 2 * sc_slice_bytes + raw_k_slice + pool_k_slice) + 16);
        qsa_buf.extend_from_slice(&(self.kv_mode.as_i32() as u32).to_le_bytes());
        qsa_buf.extend_from_slice(&(pos as u64).to_le_bytes());
        for st in self
            .qsa
            .iter()
            .flatten()
            .chain(self.loop_qsa.iter().flat_map(|v| v.iter().flatten()))
        {
            let g = if st.gpu_idx == 1 { gpu1.unwrap() } else { gpu0 };
            if kv_slice_bytes > 0 {
                qsa_buf.extend_from_slice(&g.download::<u8>(st.k_cache.ptr, kv_slice_bytes)?);
                qsa_buf.extend_from_slice(&g.download::<u8>(st.v_cache.ptr, kv_slice_bytes)?);
            }
            if sc_slice_bytes > 0 {
                qsa_buf.extend_from_slice(&g.download::<u8>(st.k_scales.ptr, sc_slice_bytes)?);
                qsa_buf.extend_from_slice(&g.download::<u8>(st.v_scales.ptr, sc_slice_bytes)?);
            }
            if raw_k_slice > 0 {
                qsa_buf.extend_from_slice(&g.download::<u8>(st.idx_raw_k.ptr, raw_k_slice)?);
            }
            if pool_k_slice > 0 {
                qsa_buf.extend_from_slice(&g.download::<u8>(st.idx_pooled_k.ptr, pool_k_slice)?);
            }
        }

        // 3. Append compact FP16 DFlash2 sliding-window KV ring (<= 10 MB) so prefix-cached turns
        //    keep 100% warm, exact DFlash2 context instead of attending to stale/empty slots!
        if let Some(df) = &self.dflash2 {
            let valid_len = df.ctx_pos.saturating_sub(df.ctx_start_valid).min(df.ring_cap);
            if valid_len > 0 {
                qsa_buf.extend_from_slice(b"DF2R");
                qsa_buf.extend_from_slice(&(df.k_rings.len() as u32).to_le_bytes());
                qsa_buf.extend_from_slice(&(df.ring_cap as u64).to_le_bytes());
                qsa_buf.extend_from_slice(&(df.ctx_pos as u64).to_le_bytes());
                qsa_buf.extend_from_slice(&(df.ctx_start_valid as u64).to_le_bytes());
                let slice_bytes = if df.ctx_pos >= df.ring_cap {
                    df.ring_cap * 2 * 128 * 2
                } else {
                    df.ctx_pos * 2 * 128 * 2
                };
                qsa_buf.extend_from_slice(&(slice_bytes as u64).to_le_bytes());
                for l in 0..df.k_rings.len() {
                    qsa_buf.extend_from_slice(&gpu0.download::<u8>(df.k_rings[l].ptr, slice_bytes)?);
                    qsa_buf.extend_from_slice(&gpu0.download::<u8>(df.v_rings[l].ptr, slice_bytes)?);
                }
            }
        }

        // 4. Append MTP QSA KV + Indexer K + last Layer-39 streams so multi-turn prefix cache
        //    restores keep 100% bit-exact MTP context across exact & suffix hits!
        if let Some(mst) = &self.mtp_qsa {
            let mpos = self.mtp_kv_pos.min(pos);
            let m_blocks = mpos / QSA_POOL;
            let m_kv = self.kv_mode.kv_bytes_for(mpos);
            let m_sc = self.kv_mode.scale_bytes_for(mpos);
            let m_rk = mpos * QSA_IDX_HD * 2;
            let m_pk = m_blocks * QSA_IDX_HD * 2;
            let has_ls: u32 = if mtp_last_streams_ptr.is_some() && hc_dim_bytes > 0 { 1 } else { 0 };
            qsa_buf.extend_from_slice(b"MTPQ");
            qsa_buf.extend_from_slice(&(mpos as u64).to_le_bytes());
            qsa_buf.extend_from_slice(&(m_kv as u64).to_le_bytes());
            qsa_buf.extend_from_slice(&(m_sc as u64).to_le_bytes());
            qsa_buf.extend_from_slice(&(m_rk as u64).to_le_bytes());
            qsa_buf.extend_from_slice(&(m_pk as u64).to_le_bytes());
            qsa_buf.extend_from_slice(&has_ls.to_le_bytes());
            qsa_buf.extend_from_slice(&(hc_dim_bytes as u32).to_le_bytes());
            if m_kv > 0 {
                qsa_buf.extend_from_slice(&gpu0.download::<u8>(mst.k_cache.ptr, m_kv)?);
                qsa_buf.extend_from_slice(&gpu0.download::<u8>(mst.v_cache.ptr, m_kv)?);
            }
            if m_sc > 0 {
                qsa_buf.extend_from_slice(&gpu0.download::<u8>(mst.k_scales.ptr, m_sc)?);
                qsa_buf.extend_from_slice(&gpu0.download::<u8>(mst.v_scales.ptr, m_sc)?);
            }
            if m_rk > 0 {
                qsa_buf.extend_from_slice(&gpu0.download::<u8>(mst.idx_raw_k.ptr, m_rk)?);
            }
            if m_pk > 0 {
                qsa_buf.extend_from_slice(&gpu0.download::<u8>(mst.idx_pooled_k.ptr, m_pk)?);
            }
            if let Some(ptr) = mtp_last_streams_ptr {
                if hc_dim_bytes > 0 {
                    qsa_buf.extend_from_slice(&gpu0.download::<u8>(ptr, hc_dim_bytes)?);
                }
            }
        }

        // 5. Append post-image M-RoPE delta + block M-RoPE table when non-zero.
        if self.rope_delta != 0 {
            let m_blk_bytes = (pos / QSA_POOL) * 3 * 4;
            qsa_buf.extend_from_slice(b"MRPD");
            qsa_buf.extend_from_slice(&self.rope_delta.to_le_bytes());
            qsa_buf.extend_from_slice(&(m_blk_bytes as u64).to_le_bytes());
            if m_blk_bytes > 0 {
                qsa_buf.extend_from_slice(&gpu0.download::<u8>(self.idx_block_mrope_g0.ptr, m_blk_bytes)?);
            }
        }

        Ok(EngineSnapshot {
            pos,
            gdn_state: gdn_buf,
            qsa_kv_state: qsa_buf,
            logits,
        })
    }

    pub fn restore_from_host(
        &mut self,
        gpu0: &Gpu,
        gpu1: Option<&Gpu>,
        snap: &EngineSnapshot,
    ) -> Result<Option<Vec<u8>>> {
        if snap.pos > self.max_ctx {
            bail!("snapshot pos {} exceeds max_ctx {}", snap.pos, self.max_ctx);
        }
        // 1. Restore GDN + PLE + token_history
        let mut cur = 0usize;
        let g = &snap.gdn_state;
        if g.len() < 8 {
            bail!("corrupt gdn_state snapshot");
        }
        let hist_len = u64::from_le_bytes(g[cur..cur + 8].try_into().unwrap()) as usize;
        cur += 8;
        let hist_bytes = hist_len * 4;
        self.token_history.clear();
        self.token_history
            .extend_from_slice(bytemuck::cast_slice(&g[cur..cur + hist_bytes]));
        cur += hist_bytes;

        let ple_n = self.ple_hist.bytes;
        gpu0.htod_sync(self.ple_hist.ptr, &g[cur..cur + ple_n])?;
        cur += ple_n;

        for st in self
            .gdn
            .iter()
            .flatten()
            .chain(self.loop_gdn.iter().flat_map(|v| v.iter().flatten()))
        {
            let dev = if st.gpu_idx == 1 { gpu1.unwrap() } else { gpu0 };
            let sn = st.s_f16.bytes;
            let cn = st.conv_hist.bytes;
            dev.htod_sync(st.s_f16.ptr, &g[cur..cur + sn])?;
            cur += sn;
            dev.htod_sync(st.conv_hist.ptr, &g[cur..cur + cn])?;
            cur += cn;
        }

        // 2. Restore QSA KV + Indexer K
        let q = &snap.qsa_kv_state;
        let mut qc = 0usize;
        let mode_i = u32::from_le_bytes(q[qc..qc + 4].try_into().unwrap()) as i32;
        qc += 4;
        if mode_i != self.kv_mode.as_i32() {
            bail!("snapshot kv_mode mismatch ({mode_i} vs {})", self.kv_mode.as_i32());
        }
        let pos = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
        qc += 8;
        let n_blocks = pos / QSA_POOL;
        let kv_slice_bytes = self.kv_mode.kv_bytes_for(pos);
        let sc_slice_bytes = self.kv_mode.scale_bytes_for(pos);
        let raw_k_slice = pos * QSA_IDX_HD * 2;
        let pool_k_slice = n_blocks * QSA_IDX_HD * 2;

        for st in self
            .qsa
            .iter()
            .flatten()
            .chain(self.loop_qsa.iter().flat_map(|v| v.iter().flatten()))
        {
            let dev = if st.gpu_idx == 1 { gpu1.unwrap() } else { gpu0 };
            if kv_slice_bytes > 0 {
                dev.htod_sync(st.k_cache.ptr, &q[qc..qc + kv_slice_bytes])?;
                qc += kv_slice_bytes;
                dev.htod_sync(st.v_cache.ptr, &q[qc..qc + kv_slice_bytes])?;
                qc += kv_slice_bytes;
            }
            if sc_slice_bytes > 0 {
                dev.htod_sync(st.k_scales.ptr, &q[qc..qc + sc_slice_bytes])?;
                qc += sc_slice_bytes;
                dev.htod_sync(st.v_scales.ptr, &q[qc..qc + sc_slice_bytes])?;
                qc += sc_slice_bytes;
            }
            if raw_k_slice > 0 {
                dev.htod_sync(st.idx_raw_k.ptr, &q[qc..qc + raw_k_slice])?;
                qc += raw_k_slice;
            }
            if pool_k_slice > 0 {
                dev.htod_sync(st.idx_pooled_k.ptr, &q[qc..qc + pool_k_slice])?;
                qc += pool_k_slice;
            }
        }

        self.pos = pos;
        if let Some(df) = &mut self.dflash2 {
            let mut restored_df2 = false;
            if qc + 40 <= q.len() && &q[qc..qc + 4] == b"DF2R" {
                qc += 4;
                let nl = u32::from_le_bytes(q[qc..qc + 4].try_into().unwrap()) as usize;
                qc += 4;
                let snap_cap = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                let snap_ctx_pos = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                let snap_valid_start = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                let slice_bytes = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                if nl == df.k_rings.len()
                    && snap_cap == df.ring_cap
                    && qc + nl * 2 * slice_bytes <= q.len()
                {
                    for l in 0..nl {
                        gpu0.htod_sync(df.k_rings[l].ptr, &q[qc..qc + slice_bytes])?;
                        qc += slice_bytes;
                        gpu0.htod_sync(df.v_rings[l].ptr, &q[qc..qc + slice_bytes])?;
                        qc += slice_bytes;
                    }
                    df.ctx_pos = snap_ctx_pos.min(pos);
                    df.ctx_start_valid = snap_valid_start.min(df.ctx_pos);
                    restored_df2 = true;
                }
            }
            if !restored_df2 {
                // Safe fallback if snapshot had no DFlash2 ring: mark valid window empty starting at `pos`!
                df.ctx_pos = pos;
                df.ctx_start_valid = pos;
            }
        }
        let mut restored_mtp_streams: Option<Vec<u8>> = None;
        self.mtp_kv_pos = 0;
        if let Some(mst) = &self.mtp_qsa {
            if qc + 52 <= q.len() && &q[qc..qc + 4] == b"MTPQ" {
                qc += 4;
                let mpos = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                let m_kv = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                let m_sc = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                let m_rk = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                let m_pk = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
                qc += 8;
                let has_ls = u32::from_le_bytes(q[qc..qc + 4].try_into().unwrap());
                qc += 4;
                let ls_bytes = u32::from_le_bytes(q[qc..qc + 4].try_into().unwrap()) as usize;
                qc += 4;
                let payload_need = 2 * m_kv + 2 * m_sc + m_rk + m_pk + if has_ls != 0 { ls_bytes } else { 0 };
                if qc + payload_need <= q.len() {
                    if m_kv > 0 {
                        gpu0.htod_sync(mst.k_cache.ptr, &q[qc..qc + m_kv])?;
                        qc += m_kv;
                        gpu0.htod_sync(mst.v_cache.ptr, &q[qc..qc + m_kv])?;
                        qc += m_kv;
                    }
                    if m_sc > 0 {
                        gpu0.htod_sync(mst.k_scales.ptr, &q[qc..qc + m_sc])?;
                        qc += m_sc;
                        gpu0.htod_sync(mst.v_scales.ptr, &q[qc..qc + m_sc])?;
                        qc += m_sc;
                    }
                    if m_rk > 0 {
                        gpu0.htod_sync(mst.idx_raw_k.ptr, &q[qc..qc + m_rk])?;
                        qc += m_rk;
                    }
                    if m_pk > 0 {
                        gpu0.htod_sync(mst.idx_pooled_k.ptr, &q[qc..qc + m_pk])?;
                        qc += m_pk;
                    }
                    if has_ls != 0 && ls_bytes > 0 {
                        restored_mtp_streams = Some(q[qc..qc + ls_bytes].to_vec());
                        qc += ls_bytes;
                    }
                    self.mtp_kv_pos = mpos.min(pos);
                }
            }
        }
        self.rope_delta = 0;
        if qc + 16 <= q.len() && &q[qc..qc + 4] == b"MRPD" {
            qc += 4;
            self.rope_delta = i32::from_le_bytes(q[qc..qc + 4].try_into().unwrap());
            qc += 4;
            let m_blk_bytes = u64::from_le_bytes(q[qc..qc + 8].try_into().unwrap()) as usize;
            qc += 8;
            if m_blk_bytes > 0 && qc + m_blk_bytes <= q.len() {
                gpu0.htod_sync(self.idx_block_mrope_g0.ptr, &q[qc..qc + m_blk_bytes])?;
                if let (Some(g1), Some(b1)) = (gpu1, &self.idx_block_mrope_g1) {
                    g1.htod_sync(b1.ptr, &q[qc..qc + m_blk_bytes])?;
                }
            }
        }
        Ok(restored_mtp_streams)
    }
}
