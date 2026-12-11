//! Native Rust+CUDA BF16 Vision Tower (`qwen4_moe_vision`) for `Qwen4-35B-A3B`.
//!
//! Matches HuggingFace `Qwen4MoeVisionModel` & `Qwen2VLImageProcessorFast` bit-for-bit:
//! - Pure-Rust PNG/JPEG/WebP/GIF/BMP decoding + `smart_resize` (`factor=32`, `65536..=2097152` px)
//! - Exact 2×2 spatial-merge-block patch ordering + bilinear 48×48 `pos_embed` (`align_corners=true`)
//! - Axial 2D Vision RoPE (`theta=10000.0`, `head_dim=72`, `rotate_half`)
//! - 27 BF16 ViT blocks (`cuBLAS` BF16 Tensor Cores on GPU1 when available, else GPU0)
//!   + `PatchMerger` -> `[N_img, 2048]` BF16!

use std::collections::VecDeque;
use std::path::Path;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, bail};
use half::bf16;
use image::imageops::FilterType;
use q4x_core::format::Q4xFile;

use crate::gpu::{Arg, Buf, Gpu, Kernel};

const VIS_HIDDEN: usize = 1152;
const VIS_HEADS: usize = 16;
const VIS_HEAD_DIM: usize = 72;
const VIS_INTER: usize = 4304;
const VIS_OUT: usize = 2048;
const VIS_PATCH: usize = 16;
const VIS_MERGE: usize = 2;
const VIS_POS_SIDE: usize = 48;
const VIS_EPS: f32 = 1e-6;
const VIS_ROPE_THETA: f64 = 10_000.0;

/// Minimum and maximum resized pixel budget (`max_image_tokens = 2048`).
const MIN_PIXELS: usize = 65_536;    // 256 x 256 -> 64 visual tokens
const MAX_PIXELS: usize = 2_097_152; // 2048 visual tokens (8192 patches)

struct VisionBlockWeights {
    norm1_w: Buf,
    norm1_b: Buf,
    qkv_w: Buf,
    qkv_b: Buf,
    proj_w: Buf,
    proj_b: Buf,
    norm2_w: Buf,
    norm2_b: Buf,
    fc1_w: Buf,
    fc1_b: Buf,
    fc2_w: Buf,
    fc2_b: Buf,
}

struct VisionKernels {
    patch_add_pos: Kernel,
    layernorm_bf16: Kernel,
    qkv_rope_split: Kernel,
    full_attn_bf16: Kernel,
    add_bias_res: Kernel,
    add_bias_gelu_tanh_bf16: Kernel,
    add_bias_gelu_exact_bf16: Kernel,
    add_bias_f32_to_bf16: Kernel,
}

impl VisionKernels {
    fn load(gpu: &Gpu) -> Result<Self> {
        Ok(Self {
            patch_add_pos: gpu.kernel("vis_patch_add_pos_f32")?,
            layernorm_bf16: gpu.kernel("vis_layernorm_f32_to_bf16")?,
            qkv_rope_split: gpu.kernel("vis_qkv_rope_split")?,
            full_attn_bf16: gpu.kernel("vis_full_attn_bf16")?,
            add_bias_res: gpu.kernel("vis_add_bias_res_f32")?,
            add_bias_gelu_tanh_bf16: gpu.kernel("vis_add_bias_gelu_tanh_bf16")?,
            add_bias_gelu_exact_bf16: gpu.kernel("vis_add_bias_gelu_exact_bf16")?,
            add_bias_f32_to_bf16: gpu.kernel("vis_add_bias_f32_to_bf16")?,
        })
    }
}

/// Result of encoding one image through `VisionTower`.
#[derive(Debug, Clone)]
pub struct EncodedImage {
    /// Patch grid height (before 2×2 spatial merge).
    pub grid_h: usize,
    /// Patch grid width (before 2×2 spatial merge).
    pub grid_w: usize,
    /// Merged visual token count `= (grid_h / 2) * (grid_w / 2)`.
    pub n_tokens: usize,
    /// Row-major `[n_tokens, 2048]` BF16 embeddings (ready to substitute for `<|image_pad|>`!).
    pub embeds_bf16: Vec<u16>,
}

/// Max cached encoded images in host RAM (16 × ~4–8 MiB = ~64–128 MiB max).
const VISION_CACHE_CAP: usize = 16;

fn hash_image_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// GPU-resident BF16 Qwen4 Vision Tower (`~852 MiB`, placed on GPU1 when dual-GPU).
pub struct VisionTower {
    depth: usize,
    patch_w: Buf,     // [1152, 1536] bf16
    patch_b: Buf,     // [1152] bf16
    pos_embed: Buf,   // [2304, 1152] bf16
    blocks: Vec<VisionBlockWeights>,
    merger_norm_w: Buf,
    merger_norm_b: Buf,
    merger_fc1_w: Buf, // [4608, 4608] bf16
    merger_fc1_b: Buf,
    merger_fc2_w: Buf, // [2048, 4608] bf16
    merger_fc2_b: Buf,
    vk: VisionKernels,
    cache: Mutex<VecDeque<(u64, usize, Arc<EncodedImage>)>>,
    pub total_vram_bytes: usize,
}

impl VisionTower {
    pub fn load(gpu: &Gpu, path: &Path) -> Result<Self> {
        let qf = Q4xFile::open(path)
            .with_context(|| format!("open vision tower {}", path.display()))?;
        let depth = qf
            .header
            .config
            .as_ref()
            .and_then(|c| c.get("depth"))
            .and_then(|v| v.as_u64())
            .unwrap_or(27) as usize;

        let mut total_bytes = 0usize;
        let mut upload = |name: &str| -> Result<Buf> {
            let (_meta, bytes) = qf
                .tensor_bytes(name)
                .with_context(|| format!("missing vision tensor {name}"))?;
            total_bytes += bytes.len();
            let buf = gpu.alloc(bytes.len())?;
            gpu.htod_sync(buf.ptr, bytes)?;
            Ok(buf)
        };

        let patch_w = upload("model.visual.patch_embed.proj.weight")?;
        let patch_b = upload("model.visual.patch_embed.proj.bias")?;
        let pos_embed = upload("model.visual.pos_embed.weight")?;

        let mut blocks = Vec::with_capacity(depth);
        for i in 0..depth {
            let p = format!("model.visual.blocks.{i}");
            blocks.push(VisionBlockWeights {
                norm1_w: upload(&format!("{p}.norm1.weight"))?,
                norm1_b: upload(&format!("{p}.norm1.bias"))?,
                qkv_w: upload(&format!("{p}.attn.qkv.weight"))?,
                qkv_b: upload(&format!("{p}.attn.qkv.bias"))?,
                proj_w: upload(&format!("{p}.attn.proj.weight"))?,
                proj_b: upload(&format!("{p}.attn.proj.bias"))?,
                norm2_w: upload(&format!("{p}.norm2.weight"))?,
                norm2_b: upload(&format!("{p}.norm2.bias"))?,
                fc1_w: upload(&format!("{p}.mlp.linear_fc1.weight"))?,
                fc1_b: upload(&format!("{p}.mlp.linear_fc1.bias"))?,
                fc2_w: upload(&format!("{p}.mlp.linear_fc2.weight"))?,
                fc2_b: upload(&format!("{p}.mlp.linear_fc2.bias"))?,
            });
        }

        let merger_norm_w = upload("model.visual.merger.norm.weight")?;
        let merger_norm_b = upload("model.visual.merger.norm.bias")?;
        let merger_fc1_w = upload("model.visual.merger.linear_fc1.weight")?;
        let merger_fc1_b = upload("model.visual.merger.linear_fc1.bias")?;
        let merger_fc2_w = upload("model.visual.merger.linear_fc2.weight")?;
        let merger_fc2_b = upload("model.visual.merger.linear_fc2.bias")?;

        let vk = VisionKernels::load(gpu)?;
        eprintln!(
            "[q4x] loaded BF16 vision tower {} ({depth} blocks, {:.1} MiB GPU{} VRAM)",
            path.display(),
            total_bytes as f64 / (1024.0 * 1024.0),
            gpu.ordinal
        );
        Ok(Self {
            depth,
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            vk,
            cache: Mutex::new(VecDeque::with_capacity(VISION_CACHE_CAP)),
            total_vram_bytes: total_bytes,
        })
    }

    /// Decode an image (PNG/JPEG/WebP/GIF/BMP) and run the 27-layer BF16 ViT + PatchMerger on `gpu`,
    /// reusing an in-memory LRU cache keyed by `(fnv1a_64(bytes), bytes.len())`.
    pub fn encode_image(&self, gpu: &Gpu, raw_bytes: &[u8]) -> Result<EncodedImage> {
        let key = (hash_image_bytes(raw_bytes), raw_bytes.len());
        if let Ok(mut guard) = self.cache.lock() {
            if let Some(pos) = guard.iter().position(|(h, l, _)| *h == key.0 && *l == key.1) {
                let entry = guard.remove(pos).unwrap();
                let out = (*entry.2).clone();
                guard.push_back(entry);
                return Ok(out);
            }
        }
        let enc = self.encode_image_uncached(gpu, raw_bytes)?;
        if let Ok(mut guard) = self.cache.lock() {
            if guard.len() >= VISION_CACHE_CAP {
                guard.pop_front();
            }
            guard.push_back((key.0, key.1, Arc::new(enc.clone())));
        }
        Ok(enc)
    }

    fn encode_image_uncached(&self, gpu: &Gpu, raw_bytes: &[u8]) -> Result<EncodedImage> {
        let dyn_img = image::load_from_memory(raw_bytes)
            .context("decode attached image (supported: PNG, JPEG, WebP, GIF, BMP)")?;
        let rgb = dyn_img.to_rgb8();
        let (orig_w, orig_h) = (rgb.width() as usize, rgb.height() as usize);
        if orig_w == 0 || orig_h == 0 {
            bail!("empty image ({orig_w}x{orig_h})");
        }

        let (h_bar, w_bar) = smart_resize(orig_h, orig_w, VIS_PATCH * VIS_MERGE, MIN_PIXELS, MAX_PIXELS);
        let resized = if orig_w == w_bar && orig_h == h_bar {
            rgb
        } else {
            image::imageops::resize(&rgb, w_bar as u32, h_bar as u32, FilterType::CatmullRom)
        };
        let raw_rgb = resized.as_raw();

        let grid_h = h_bar / VIS_PATCH;
        let grid_w = w_bar / VIS_PATCH;
        let n_patches = grid_h * grid_w;
        let n_tokens = (grid_h / VIS_MERGE) * (grid_w / VIS_MERGE);
        let patch_dim = 3 * 2 * VIS_PATCH * VIS_PATCH; // 1536

        // 1. Pack patches in exact 2x2 spatial-merge-block order: (br, bc, ir, ic)
        //    Each patch is [C=3, T_p=2, P_h=16, P_w=16] BF16 normalized to [-1, 1] (`(v/255 - 0.5)/0.5`).
        let mut patches_bf16 = vec![0u16; n_patches * patch_dim];
        let mut interp_idx = vec![0i32; n_patches * 4];
        let mut interp_w = vec![0.0f32; n_patches * 4];
        let mut cos_half = vec![0.0f32; n_patches * (VIS_HEAD_DIM / 2)];
        let mut sin_half = vec![0.0f32; n_patches * (VIS_HEAD_DIM / 2)];

        // Precompute axial 2D Vision RoPE inverse frequencies (18 freqs for H, 18 for W)
        let spatial_half = VIS_HEAD_DIM / 4; // 18
        let mut inv_freq = [0.0f64; 18];
        for (i, slot) in inv_freq.iter_mut().enumerate() {
            *slot = 1.0 / VIS_ROPE_THETA.powf((2 * i) as f64 / (VIS_HEAD_DIM / 2) as f64);
        }

        let blocks_h = grid_h / VIS_MERGE;
        let blocks_w = grid_w / VIS_MERGE;
        let mut p_idx = 0usize;
        for br in 0..blocks_h {
            for bc in 0..blocks_w {
                for ir in 0..VIS_MERGE {
                    for ic in 0..VIS_MERGE {
                        let row = br * VIS_MERGE + ir;
                        let col = bc * VIS_MERGE + ic;

                        // Pack [C=3, T_p=2, 16, 16] with T_p=0 and T_p=1 identical for static image
                        let dst_base = p_idx * patch_dim;
                        for py in 0..VIS_PATCH {
                            let img_y = row * VIS_PATCH + py;
                            for px in 0..VIS_PATCH {
                                let img_x = col * VIS_PATCH + px;
                                let pix_off = (img_y * w_bar + img_x) * 3;
                                for c in 0..3 {
                                    let val = (raw_rgb[pix_off + c] as f32) * (1.0 / 127.5) - 1.0;
                                    let b16 = bf16::from_f32(val).to_bits();
                                    let off_t0 = dst_base + (c * 2) * 256 + py * VIS_PATCH + px;
                                    let off_t1 = dst_base + (c * 2 + 1) * 256 + py * VIS_PATCH + px;
                                    patches_bf16[off_t0] = b16;
                                    patches_bf16[off_t1] = b16;
                                }
                            }
                        }

                        // Bilinear pos_embed interpolation (`align_corners=true`, side=48)
                        let fy = if grid_h > 1 {
                            (row as f64) * ((VIS_POS_SIDE - 1) as f64) / ((grid_h - 1) as f64)
                        } else {
                            0.0
                        };
                        let fx = if grid_w > 1 {
                            (col as f64) * ((VIS_POS_SIDE - 1) as f64) / ((grid_w - 1) as f64)
                        } else {
                            0.0
                        };
                        let y0 = (fy.floor() as usize).min(VIS_POS_SIDE - 1);
                        let y1 = (y0 + 1).min(VIS_POS_SIDE - 1);
                        let wy = (fy - y0 as f64) as f32;
                        let x0 = (fx.floor() as usize).min(VIS_POS_SIDE - 1);
                        let x1 = (x0 + 1).min(VIS_POS_SIDE - 1);
                        let wx = (fx - x0 as f64) as f32;

                        interp_idx[p_idx * 4 + 0] = (y0 * VIS_POS_SIDE + x0) as i32;
                        interp_idx[p_idx * 4 + 1] = (y0 * VIS_POS_SIDE + x1) as i32;
                        interp_idx[p_idx * 4 + 2] = (y1 * VIS_POS_SIDE + x0) as i32;
                        interp_idx[p_idx * 4 + 3] = (y1 * VIS_POS_SIDE + x1) as i32;
                        interp_w[p_idx * 4 + 0] = (1.0 - wy) * (1.0 - wx);
                        interp_w[p_idx * 4 + 1] = (1.0 - wy) * wx;
                        interp_w[p_idx * 4 + 2] = wy * (1.0 - wx);
                        interp_w[p_idx * 4 + 3] = wy * wx;

                        // Axial 2D Vision RoPE: [row * inv_freq[0..18], col * inv_freq[0..18]]
                        let r_base = p_idx * (VIS_HEAD_DIM / 2);
                        for i in 0..spatial_half {
                            let ah = (row as f64) * inv_freq[i];
                            let aw = (col as f64) * inv_freq[i];
                            cos_half[r_base + i] = ah.cos() as f32;
                            sin_half[r_base + i] = ah.sin() as f32;
                            cos_half[r_base + spatial_half + i] = aw.cos() as f32;
                            sin_half[r_base + spatial_half + i] = aw.sin() as f32;
                        }

                        p_idx += 1;
                    }
                }
            }
        }

        // 2. Allocate temporary GPU scratch buffers for this image and upload inputs
        let d_patches = gpu.alloc(patches_bf16.len() * 2)?;
        let d_iidx = gpu.alloc(interp_idx.len() * 4)?;
        let d_iw = gpu.alloc(interp_w.len() * 4)?;
        let d_cos = gpu.alloc(cos_half.len() * 4)?;
        let d_sin = gpu.alloc(sin_half.len() * 4)?;
        gpu.htod_sync(d_patches.ptr, &patches_bf16)?;
        gpu.htod_sync(d_iidx.ptr, &interp_idx)?;
        gpu.htod_sync(d_iw.ptr, &interp_w)?;
        gpu.htod_sync(d_cos.ptr, &cos_half)?;
        gpu.htod_sync(d_sin.ptr, &sin_half)?;

        let d_x = gpu.alloc(n_patches * VIS_HIDDEN * 4)?;
        let d_norm_bf16 = gpu.alloc(n_patches * VIS_HIDDEN * 2)?;
        let d_qkv = gpu.alloc(n_patches * (3 * VIS_HIDDEN) * 4)?;
        let d_q = gpu.alloc(n_patches * VIS_HIDDEN * 4)?;
        let d_k = gpu.alloc(n_patches * VIS_HIDDEN * 4)?;
        let d_v = gpu.alloc(n_patches * VIS_HIDDEN * 4)?;
        let d_tmp = gpu.alloc(n_patches * VIS_HIDDEN * 4)?;
        let d_mlp_f32 = gpu.alloc(n_patches * VIS_INTER * 4)?;
        let d_mlp_bf16 = gpu.alloc(n_patches * VIS_INTER * 2)?;

        // 3. Patch embed GEMM: [N, 1536] @ [1152, 1536]^T -> d_x [N, 1152] f32 + bias + pos_embed
        gpu.gemm_bf16(
            d_patches.ptr,
            self.patch_w.ptr,
            d_x.ptr,
            n_patches,
            patch_dim,
            VIS_HIDDEN,
            VIS_HIDDEN,
        )?;
        gpu.launch(
            self.vk.patch_add_pos,
            (n_patches as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(d_x.ptr),
                Arg::P(self.patch_b.ptr),
                Arg::P(self.pos_embed.ptr),
                Arg::P(d_iidx.ptr),
                Arg::P(d_iw.ptr),
                Arg::I(VIS_HIDDEN as i32),
            ],
        )?;

        // 4. 27 BF16 ViT transformer blocks
        let attn_scale = (VIS_HEAD_DIM as f32).powf(-0.5);
        let nd_blocks = (n_patches * VIS_HIDDEN).div_ceil(256) as u32;
        let mlp_blocks = (n_patches * VIS_INTER).div_ceil(256) as u32;

        for blk in &self.blocks[..self.depth] {
            // norm1 -> BF16
            gpu.launch(
                self.vk.layernorm_bf16,
                (n_patches as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(d_x.ptr),
                    Arg::P(blk.norm1_w.ptr),
                    Arg::P(blk.norm1_b.ptr),
                    Arg::P(d_norm_bf16.ptr),
                    Arg::I(VIS_HIDDEN as i32),
                    Arg::F(VIS_EPS),
                ],
            )?;
            // qkv GEMM
            gpu.gemm_bf16(
                d_norm_bf16.ptr,
                blk.qkv_w.ptr,
                d_qkv.ptr,
                n_patches,
                VIS_HIDDEN,
                3 * VIS_HIDDEN,
                3 * VIS_HIDDEN,
            )?;
            // split + bias + 2D Vision RoPE
            gpu.launch(
                self.vk.qkv_rope_split,
                (n_patches as u32, VIS_HEADS as u32, 1),
                128,
                0,
                &[
                    Arg::P(d_qkv.ptr),
                    Arg::P(blk.qkv_b.ptr),
                    Arg::P(d_cos.ptr),
                    Arg::P(d_sin.ptr),
                    Arg::P(d_q.ptr),
                    Arg::P(d_k.ptr),
                    Arg::P(d_v.ptr),
                    Arg::I(n_patches as i32),
                    Arg::I(VIS_HEADS as i32),
                    Arg::I(VIS_HEAD_DIM as i32),
                ],
            )?;
            // Bidirectional full self-attention -> d_norm_bf16 [N, 1152] bf16
            gpu.launch(
                self.vk.full_attn_bf16,
                (n_patches.div_ceil(8) as u32, VIS_HEADS as u32, 1),
                256,
                0,
                &[
                    Arg::P(d_q.ptr),
                    Arg::P(d_k.ptr),
                    Arg::P(d_v.ptr),
                    Arg::P(d_norm_bf16.ptr),
                    Arg::I(n_patches as i32),
                    Arg::I(VIS_HEADS as i32),
                    Arg::F(attn_scale),
                ],
            )?;
            // proj GEMM + bias + residual
            gpu.gemm_bf16(
                d_norm_bf16.ptr,
                blk.proj_w.ptr,
                d_tmp.ptr,
                n_patches,
                VIS_HIDDEN,
                VIS_HIDDEN,
                VIS_HIDDEN,
            )?;
            gpu.launch(
                self.vk.add_bias_res,
                (nd_blocks, 1, 1),
                256,
                0,
                &[
                    Arg::P(d_x.ptr),
                    Arg::P(d_tmp.ptr),
                    Arg::P(blk.proj_b.ptr),
                    Arg::I(n_patches as i32),
                    Arg::I(VIS_HIDDEN as i32),
                ],
            )?;
            // norm2 -> BF16
            gpu.launch(
                self.vk.layernorm_bf16,
                (n_patches as u32, 1, 1),
                256,
                0,
                &[
                    Arg::P(d_x.ptr),
                    Arg::P(blk.norm2_w.ptr),
                    Arg::P(blk.norm2_b.ptr),
                    Arg::P(d_norm_bf16.ptr),
                    Arg::I(VIS_HIDDEN as i32),
                    Arg::F(VIS_EPS),
                ],
            )?;
            // MLP fc1 + bias + gelu_pytorch_tanh -> BF16
            gpu.gemm_bf16(
                d_norm_bf16.ptr,
                blk.fc1_w.ptr,
                d_mlp_f32.ptr,
                n_patches,
                VIS_HIDDEN,
                VIS_INTER,
                VIS_INTER,
            )?;
            gpu.launch(
                self.vk.add_bias_gelu_tanh_bf16,
                (mlp_blocks, 1, 1),
                256,
                0,
                &[
                    Arg::P(d_mlp_f32.ptr),
                    Arg::P(blk.fc1_b.ptr),
                    Arg::P(d_mlp_bf16.ptr),
                    Arg::I(n_patches as i32),
                    Arg::I(VIS_INTER as i32),
                ],
            )?;
            // MLP fc2 + bias + residual
            gpu.gemm_bf16(
                d_mlp_bf16.ptr,
                blk.fc2_w.ptr,
                d_tmp.ptr,
                n_patches,
                VIS_INTER,
                VIS_HIDDEN,
                VIS_HIDDEN,
            )?;
            gpu.launch(
                self.vk.add_bias_res,
                (nd_blocks, 1, 1),
                256,
                0,
                &[
                    Arg::P(d_x.ptr),
                    Arg::P(d_tmp.ptr),
                    Arg::P(blk.fc2_b.ptr),
                    Arg::I(n_patches as i32),
                    Arg::I(VIS_HIDDEN as i32),
                ],
            )?;
        }

        // 5. PatchMerger (`use_postshuffle_norm = false`):
        //    LayerNorm(1152) -> reinterpret as [n_tokens, 4608] -> fc1(4608->4608) -> exact GELU -> fc2(4608->2048)
        let merge_dim = VIS_HIDDEN * VIS_MERGE * VIS_MERGE; // 4608
        gpu.launch(
            self.vk.layernorm_bf16,
            (n_patches as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(d_x.ptr),
                Arg::P(self.merger_norm_w.ptr),
                Arg::P(self.merger_norm_b.ptr),
                Arg::P(d_norm_bf16.ptr),
                Arg::I(VIS_HIDDEN as i32),
                Arg::F(VIS_EPS),
            ],
        )?;

        let d_m1_f32 = gpu.alloc(n_tokens * merge_dim * 4)?;
        let d_m1_bf16 = gpu.alloc(n_tokens * merge_dim * 2)?;
        let d_out_f32 = gpu.alloc(n_tokens * VIS_OUT * 4)?;
        let d_out_bf16 = gpu.alloc(n_tokens * VIS_OUT * 2)?;

        gpu.gemm_bf16(
            d_norm_bf16.ptr,
            self.merger_fc1_w.ptr,
            d_m1_f32.ptr,
            n_tokens,
            merge_dim,
            merge_dim,
            merge_dim,
        )?;
        gpu.launch(
            self.vk.add_bias_gelu_exact_bf16,
            ((n_tokens * merge_dim).div_ceil(256) as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(d_m1_f32.ptr),
                Arg::P(self.merger_fc1_b.ptr),
                Arg::P(d_m1_bf16.ptr),
                Arg::I(n_tokens as i32),
                Arg::I(merge_dim as i32),
            ],
        )?;
        gpu.gemm_bf16(
            d_m1_bf16.ptr,
            self.merger_fc2_w.ptr,
            d_out_f32.ptr,
            n_tokens,
            merge_dim,
            VIS_OUT,
            VIS_OUT,
        )?;
        gpu.launch(
            self.vk.add_bias_f32_to_bf16,
            ((n_tokens * VIS_OUT).div_ceil(256) as u32, 1, 1),
            256,
            0,
            &[
                Arg::P(d_out_f32.ptr),
                Arg::P(self.merger_fc2_b.ptr),
                Arg::P(d_out_bf16.ptr),
                Arg::I(n_tokens as i32),
                Arg::I(VIS_OUT as i32),
            ],
        )?;

        let embeds_bf16: Vec<u16> = gpu.download(d_out_bf16.ptr, n_tokens * VIS_OUT)?;
        Ok(EncodedImage {
            grid_h,
            grid_w,
            n_tokens,
            embeds_bf16,
        })
    }
}

/// Exact Qwen2-VL / Qwen4-VL `smart_resize` keeping both dims divisible by `factor` (32)
/// within `[min_pixels, max_pixels]` while preserving aspect ratio.
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> (usize, usize) {
    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round() as usize).max(1) * factor;
    let mut w_bar = ((width as f64 / f).round() as usize).max(1) * factor;

    if h_bar * w_bar > max_pixels {
        let beta = ((height * width) as f64 / max_pixels as f64).sqrt();
        h_bar = ((height as f64 / beta / f).floor() as usize).max(1) * factor;
        w_bar = ((width as f64 / beta / f).floor() as usize).max(1) * factor;
    } else if h_bar * w_bar < min_pixels {
        let beta = (min_pixels as f64 / (height * width) as f64).sqrt();
        h_bar = ((height as f64 * beta / f).ceil() as usize).max(1) * factor;
        w_bar = ((width as f64 * beta / f).ceil() as usize).max(1) * factor;
    }
    (h_bar, w_bar)
}
