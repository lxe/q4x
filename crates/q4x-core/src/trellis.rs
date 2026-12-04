//! EXL3 / T16-Extended Trellis CPU Unpacker & Reference Forward/Matvec.
//!
//! Supports all four codebooks (`mul1`, `mcg`, `t16`, `3inst`), integer and half-integer bit-rates
//! (`k2 = 2 * bpw` in `3..=16`, covering 1.5..8.0 bpw including 4.0 / 4.5 / 5.0 / 5.5 / 6.0),
//! both tile layouts (`Exl3Gpu` and `DsxStored`), and both intra-tile weight orders
//! (`Exl3Tc` tensor-core MMA permutation and `ColMajor` DSX T16 order).
//!
//! Effective matrix: `W_eff = diag(svh) @ H_n @ W_inner^T @ H_k @ diag(suh)`,
//! i.e. `y = had(had(x * suh) @ W_inner) * svh`.

use crate::format::{TrellisCodebook, TrellisLayout, TrellisMeta, TrellisTileOrder};
use half::f16;
use rayon::prelude::*;

/// Orthonormal Walsh-Hadamard transform of block size `block` (power of 2, typically 128), in-place.
/// Self-inverse: `fwht_blocks(fwht_blocks(x)) == x`.
pub fn fwht_blocks(x: &mut [f32], block: usize) {
    assert!(block.is_power_of_two() && x.len() % block == 0);
    let scale = 1.0 / (block as f32).sqrt();
    for chunk in x.chunks_exact_mut(block) {
        let mut h = 1usize;
        while h < block {
            for i in (0..block).step_by(h * 2) {
                for j in i..i + h {
                    let a = chunk[j];
                    let b = chunk[j + h];
                    chunk[j] = a + b;
                    chunk[j + h] = a - b;
                }
            }
            h *= 2;
        }
        for v in chunk.iter_mut() {
            *v *= scale;
        }
    }
}

/// Decode a 16-bit trellis state using ExLlamaV3's `mul1` codebook (cb 2, default for Q4X).
/// Bit-exact to `exllamav3/exllamav3_ext/quant/codebook.cuh::decode_3inst<2>`.
#[inline]
pub fn decode_mul1(state: u32) -> f32 {
    let x = (state & 0xFFFF).wrapping_mul(0x83DC_D12D);
    let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF);
    let h = f16::from_bits((0x6400u32 + bsum) as u16); // exact 1024 + bsum in fp16
    let k_inv = f16::from_bits(0x1eee);
    let k_bias = f16::from_bits(0xc931);
    let r = h.to_f64() * k_inv.to_f64() + k_bias.to_f64();
    f16::from_f64(r).to_f32()
}

/// Decode a 16-bit trellis state using ExLlamaV3's `mcg` codebook (cb 1).
/// Bit-exact to `exllamav3/exllamav3_ext/quant/codebook.cuh::decode_3inst<1>`.
#[inline]
pub fn decode_mcg(state: u32) -> f32 {
    let mut x = (state & 0xFFFF).wrapping_mul(0xCBAC_1FED);
    x = (x & 0x8FFF_8FFF) ^ 0x3B60_3B60;
    let lo = f16::from_bits((x & 0xFFFF) as u16);
    let hi = f16::from_bits((x >> 16) as u16);
    f16::from_f32(lo.to_f32() + hi.to_f32()).to_f32()
}

/// Decode a 16-bit trellis state using ExLlamaV3's `3inst` codebook (cb 0).
#[inline]
pub fn decode_3inst(state: u32) -> f32 {
    let mut x = (state & 0xFFFF)
        .wrapping_mul(89_226_354)
        .wrapping_add(64_248_484);
    x = (x & 0x8FFF_8FFF) ^ 0x3B60_3B60;
    let lo = f16::from_bits((x & 0xFFFF) as u16);
    let hi = f16::from_bits((x >> 16) as u16);
    f16::from_f32(lo.to_f32() + hi.to_f32()).to_f32()
}

/// Decode a 16-bit trellis state using DSX's `t16` codebook (`core/src/t16.rs`).
#[inline]
pub fn decode_t16(state: u32) -> f32 {
    let p = (state.wrapping_mul(0x3A2F)) & 0xFFFF;
    let b = (p & 0xFF) + (p >> 8);
    let a = 1024.0 + b as f64;
    let r = a * f16::from_bits(0x20e6).to_f64() + f16::from_bits(0xca1e).to_f64();
    f16::from_f64(r).to_f32()
}

#[inline]
pub fn decode_state(codebook: TrellisCodebook, state: u32) -> f32 {
    match codebook {
        TrellisCodebook::Mul1 => decode_mul1(state),
        TrellisCodebook::Mcg => decode_mcg(state),
        TrellisCodebook::T16 => decode_t16(state),
        TrellisCodebook::ThreeInst => decode_3inst(state),
    }
}

/// Exact ExLlamaV3 `tensor_core_perm` (`exl3_lib/quantize.py`): maps stream position `pos in 0..256`
/// to `(tile_row_k, tile_col_n)` within a 16×16 tile.
#[inline]
pub fn exl3_tc_pos_to_rc(pos: usize) -> (usize, usize) {
    let t = pos / 8;
    let q = pos % 8;
    let r0 = (t % 4) * 2;
    let r = match q & 3 {
        0 => r0,
        1 => r0 + 1,
        2 => r0 + 8,
        _ => r0 + 9,
    };
    let c0 = t / 4;
    let c = if q < 4 { c0 } else { c0 + 8 };
    (r, c)
}

#[inline]
pub const fn tile_bytes(k2: usize) -> usize {
    16 * k2
}

#[inline]
pub const fn trellis_bytes(k2: usize, k: usize, n: usize) -> usize {
    (k / 16) * (n / 16) * 16 * k2
}

/// End bit (exclusive) of stream position `t in 0..256` in a tile of `k2 / 2` bits/weight.
#[inline]
const fn bit_end(k2: usize, t: usize) -> usize {
    if k2 % 2 == 1 {
        (t + 1) * (k2 / 2) + (t + 1) / 2
    } else {
        (t + 1) * (k2 / 2)
    }
}

/// Extract 16-bit state at stream position `t` from a tile in `Exl3Gpu` layout
/// (`4 * k2` little-endian `u32` words read MSB-first).
#[inline]
pub fn state_exl3_gpu(tile: &[u8], k2: usize, t: usize) -> u32 {
    let nb = 128 * k2;
    let nw = 4 * k2;
    let b0 = (bit_end(k2, t) + nb - 16) % nb;
    let i0 = b0 >> 5;
    let i1 = if i0 + 1 == nw { 0 } else { i0 + 1 };
    let s = b0 & 31;
    let w0 = u32::from_le_bytes(tile[4 * i0..4 * i0 + 4].try_into().unwrap());
    let w1 = u32::from_le_bytes(tile[4 * i1..4 * i1 + 4].try_into().unwrap());
    let v = ((w0 as u64) << 32) | (w1 as u64);
    ((v >> (48 - s)) & 0xFFFF) as u32
}

/// Extract 16-bit state at stream position `t` from a tile in `DsxStored` layout
/// (circular stream-order bytes).
#[inline]
pub fn state_dsx_stored(tile: &[u8], k2: usize, t: usize) -> u32 {
    let nb = 128 * k2;
    let b0 = (bit_end(k2, t) + nb - 16) % nb;
    let mut st = 0u32;
    for i in 0..16 {
        let b = (b0 + i) % nb;
        st = (st << 1) | ((tile[b >> 3] as u32 >> (7 - (b & 7))) & 1);
    }
    st
}

/// Convert a trellis buffer between `Exl3Gpu` (`[K/16, N/16]` LE u32 words) and `DsxStored` (`[N/16, K/16]` stream bytes).
pub fn convert_layout(src: &[u8], k2: usize, k: usize, n: usize, to_dsx_stored: bool) -> Vec<u8> {
    assert_eq!(src.len(), trellis_bytes(k2, k, n));
    let (kt, nt, tb) = (k / 16, n / 16, tile_bytes(k2));
    let mut out = vec![0u8; src.len()];
    for kb in 0..kt {
        for nb in 0..nt {
            let (src_idx, dst_idx) = if to_dsx_stored {
                (kb * nt + nb, nb * kt + kb)
            } else {
                (nb * kt + kb, kb * nt + nb)
            };
            let s_tile = &src[src_idx * tb..][..tb];
            let d_tile = &mut out[dst_idx * tb..][..tb];
            for (d, s) in d_tile.chunks_exact_mut(4).zip(s_tile.chunks_exact(4)) {
                d.copy_from_slice(&[s[3], s[2], s[1], s[0]]);
            }
        }
    }
    out
}

/// Split one stored trellis matrix `[n, k]` into `(trellis_bytes, suh [k], svh [n])`.
pub fn split_parts<'a>(bytes: &'a [u8], k2: usize, n: usize, k: usize) -> (&'a [u8], Vec<f32>, Vec<f32>) {
    let tb = trellis_bytes(k2, k, n);
    assert_eq!(
        bytes.len(),
        tb + 2 * k + 2 * n,
        "trellis matrix [{n}, {k}] k2={k2}: expected {} bytes, got {}",
        tb + 2 * k + 2 * n,
        bytes.len()
    );
    let read_f16s = |b: &[u8]| -> Vec<f32> {
        b.chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect()
    };
    (
        &bytes[..tb],
        read_f16s(&bytes[tb..tb + 2 * k]),
        read_f16s(&bytes[tb + 2 * k..]),
    )
}

/// Decode inner trellis matrix `W_inner` as row-major `[k, n]` F32 (row = input `k`, col = output `n`).
pub fn decode_inner(trellis: &[u8], meta: &TrellisMeta, k2: usize, n: usize, k: usize) -> Vec<f32> {
    assert_eq!(trellis.len(), trellis_bytes(k2, k, n));
    let (kt, nt, tb) = (k / 16, n / 16, tile_bytes(k2));
    let mut w = vec![0f32; k * n];
    for kb in 0..kt {
        for nb in 0..nt {
            let tile_idx = match meta.layout {
                TrellisLayout::Exl3Gpu => kb * nt + nb,
                TrellisLayout::DsxStored => nb * kt + kb,
            };
            let tile = &trellis[tile_idx * tb..][..tb];
            for t in 0..256 {
                let st = match meta.layout {
                    TrellisLayout::Exl3Gpu => state_exl3_gpu(tile, k2, t),
                    TrellisLayout::DsxStored => state_dsx_stored(tile, k2, t),
                };
                let val = decode_state(meta.codebook, st);
                let (r, c) = match meta.tile_order {
                    TrellisTileOrder::Exl3Tc => exl3_tc_pos_to_rc(t),
                    TrellisTileOrder::ColMajor => (t % 16, t / 16),
                };
                w[(16 * kb + r) * n + (16 * nb + c)] = val;
            }
        }
    }
    w
}

/// Reconstruct the effective weight matrix `W_eff` as `[n, k]` F32 (row = output `n`, col = input `k`)
/// such that `y = W_eff @ x`.
pub fn dequant_effective(bytes: &[u8], meta: &TrellisMeta, k2: usize, n: usize, k: usize) -> Vec<f32> {
    let (tr, suh, svh) = split_parts(bytes, k2, n, k);
    let mut m = decode_inner(tr, meta, k2, n, k); // [k, n]
    for row in m.chunks_exact_mut(n) {
        fwht_blocks(row, meta.had_n);
    }
    let mut eff = vec![0f32; n * k];
    for i in 0..k {
        for j in 0..n {
            eff[j * k + i] = m[i * n + j];
        }
    }
    for (j, row) in eff.chunks_exact_mut(k).enumerate() {
        fwht_blocks(row, meta.had_k);
        for (i, v) in row.iter_mut().enumerate() {
            *v *= suh[i] * svh[j];
        }
    }
    eff
}

/// Fast CPU reference forward `y = had(had(x * suh) @ W_inner) * svh` (parallelized across output tiles).
pub fn matvec_trellis(bytes: &[u8], meta: &TrellisMeta, k2: usize, n: usize, k: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), k);
    let (tr, suh, svh) = split_parts(bytes, k2, n, k);
    let mut xs: Vec<f32> = x.iter().zip(&suh).map(|(a, s)| a * s).collect();
    fwht_blocks(&mut xs, meta.had_k);

    let (kt, nt, tb) = (k / 16, n / 16, tile_bytes(k2));
    let mut y = vec![0f32; n];
    y.par_chunks_exact_mut(16).enumerate().for_each(|(nb, yc)| {
        let mut acc = [0f32; 16];
        for kb in 0..kt {
            let tile_idx = match meta.layout {
                TrellisLayout::Exl3Gpu => kb * nt + nb,
                TrellisLayout::DsxStored => nb * kt + kb,
            };
            let tile = &tr[tile_idx * tb..][..tb];
            let xt = &xs[16 * kb..16 * kb + 16];
            for t in 0..256 {
                let st = match meta.layout {
                    TrellisLayout::Exl3Gpu => state_exl3_gpu(tile, k2, t),
                    TrellisLayout::DsxStored => state_dsx_stored(tile, k2, t),
                };
                let val = decode_state(meta.codebook, st);
                let (r, c) = match meta.tile_order {
                    TrellisTileOrder::Exl3Tc => exl3_tc_pos_to_rc(t),
                    TrellisTileOrder::ColMajor => (t % 16, t / 16),
                };
                acc[c] += val * xt[r];
            }
        }
        yc.copy_from_slice(&acc);
    });
    fwht_blocks(&mut y, meta.had_n);
    for (v, s) in y.iter_mut().zip(&svh) {
        *v *= s;
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fwht128_is_orthonormal_involution() {
        let orig: Vec<f32> = (0..256).map(|i| (i as f32 * 0.23).sin()).collect();
        let mut v = orig.clone();
        fwht_blocks(&mut v, 128);
        // L2 norm preserved
        let n0: f32 = orig.iter().map(|x| x * x).sum();
        let n1: f32 = v.iter().map(|x| x * x).sum();
        assert!((n0 - n1).abs() < 1e-4);
        // Involution
        fwht_blocks(&mut v, 128);
        for (a, b) in orig.iter().zip(&v) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn exl3_tc_perm_is_bijection() {
        let mut seen = [false; 256];
        for pos in 0..256 {
            let (r, c) = exl3_tc_pos_to_rc(pos);
            assert!(r < 16 && c < 16);
            let idx = r * 16 + c;
            assert!(!seen[idx], "duplicate ({r},{c})");
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&b| b));
    }

    #[test]
    fn trellis_matvec_matches_dequant_effective_for_all_k2_and_layouts() {
        let (n, k) = (128, 128);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.17).cos()).collect();
        for &k2 in &[8usize, 9, 10, 11, 12] {
            for &codebook in &[TrellisCodebook::Mul1, TrellisCodebook::Mcg, TrellisCodebook::T16] {
                let tb = trellis_bytes(k2, k, n);
                let mut tr = vec![0u8; tb];
                for (i, b) in tr.iter_mut().enumerate() {
                    *b = ((i * 73 + k2 * 19 + 5) & 0xFF) as u8;
                }
                let mut bytes = tr.clone();
                for i in 0..k {
                    let s = if i % 2 == 0 { 1.0f32 } else { -1.0f32 };
                    bytes.extend_from_slice(&f16::from_f32(s).to_le_bytes());
                }
                for j in 0..n {
                    let s = 0.5 + (j as f32) * 0.002;
                    bytes.extend_from_slice(&f16::from_f32(s).to_le_bytes());
                }

                let meta_gpu = TrellisMeta {
                    k2: k2 as u8,
                    k2_per_expert: None,
                    codebook,
                    layout: TrellisLayout::Exl3Gpu,
                    tile_order: TrellisTileOrder::Exl3Tc,
                    had_k: 128,
                    had_n: 128,
                };
                let eff = dequant_effective(&bytes, &meta_gpu, k2, n, k);
                let y_mv = matvec_trellis(&bytes, &meta_gpu, k2, n, k, &x);
                for j in 0..n {
                    let y_eff: f32 = (0..k).map(|i| eff[j * k + i] * x[i]).sum();
                    assert!(
                        (y_mv[j] - y_eff).abs() < 1e-3,
                        "k2={k2} cb={codebook:?} row {j}: mv={} vs eff={}",
                        y_mv[j],
                        y_eff
                    );
                }

                // Verify Exl3Gpu <-> DsxStored layout conversion yields identical output
                let mut dsx_bytes = convert_layout(&tr, k2, k, n, true);
                dsx_bytes.extend_from_slice(&bytes[tb..]);
                let mut meta_dsx = meta_gpu.clone();
                meta_dsx.layout = TrellisLayout::DsxStored;
                let y_dsx = matvec_trellis(&dsx_bytes, &meta_dsx, k2, n, k, &x);
                for j in 0..n {
                    assert!(
                        (y_mv[j] - y_dsx[j]).abs() < 1e-5,
                        "layout mismatch k2={k2} row {j}"
                    );
                }
            }
        }
    }
}
