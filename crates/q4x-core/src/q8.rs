//! Q8_0 quantize / dequantize / DSX GPU coalesced repack helpers + Int4Group128 reference unpacker.

use half::f16;

pub const Q8_0_BLOCK_ELEMS: usize = 32;
pub const Q8_0_BLOCK_BYTES: usize = 34;

#[inline]
pub const fn q8_0_row_bytes(cols: usize) -> usize {
    (cols / Q8_0_BLOCK_ELEMS) * Q8_0_BLOCK_BYTES
}

/// Quantize one row of `f32` (`cols % 32 == 0`) into standard ggml Q8_0 blocks (2B f16 d + 32B i8 qs).
pub fn quantize_row_q8_0(src: &[f32], dst: &mut [u8]) {
    assert!(src.len() % Q8_0_BLOCK_ELEMS == 0);
    assert_eq!(dst.len(), q8_0_row_bytes(src.len()));
    for (blk_in, blk_out) in src
        .chunks_exact(Q8_0_BLOCK_ELEMS)
        .zip(dst.chunks_exact_mut(Q8_0_BLOCK_BYTES))
    {
        let mut amax = 0.0f32;
        for &v in blk_in {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let d = amax / 127.0;
        let d_f16 = f16::from_f32(d);
        let d_eff = d_f16.to_f32();
        let inv = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
        blk_out[0..2].copy_from_slice(&d_f16.to_le_bytes());
        for (j, &v) in blk_in.iter().enumerate() {
            let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
            blk_out[2 + j] = q as u8;
        }
    }
}

/// Dequantize one row of standard ggml Q8_0 blocks into `f32`.
pub fn dequantize_row_q8_0(src: &[u8], dst: &mut [f32]) {
    assert!(dst.len() % Q8_0_BLOCK_ELEMS == 0);
    assert_eq!(src.len(), q8_0_row_bytes(dst.len()));
    for (blk_in, blk_out) in src
        .chunks_exact(Q8_0_BLOCK_BYTES)
        .zip(dst.chunks_exact_mut(Q8_0_BLOCK_ELEMS))
    {
        let d = f16::from_le_bytes([blk_in[0], blk_in[1]]).to_f32();
        for j in 0..Q8_0_BLOCK_ELEMS {
            blk_out[j] = (blk_in[2 + j] as i8 as f32) * d;
        }
    }
}

pub fn quantize_matrix_q8_0(src: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(src.len(), rows * cols);
    let rb = q8_0_row_bytes(cols);
    let mut dst = vec![0u8; rows * rb];
    for r in 0..rows {
        quantize_row_q8_0(&src[r * cols..(r + 1) * cols], &mut dst[r * rb..(r + 1) * rb]);
    }
    dst
}

pub fn dequantize_matrix_q8_0(src: &[u8], rows: usize, cols: usize) -> Vec<f32> {
    let rb = q8_0_row_bytes(cols);
    assert_eq!(src.len(), rows * rb);
    let mut dst = vec![0f32; rows * cols];
    for r in 0..rows {
        dequantize_row_q8_0(&src[r * rb..(r + 1) * rb], &mut dst[r * cols..(r + 1) * cols]);
    }
    dst
}

/// Repack standard ggml `Q8_0` (`[rows, cols]`, `cols % 64 == 0`) into DSX's coalesced GPU layout
/// (`Q8_0_GPU`, `expert_fast.cuh` type 2008):
/// - First `rows * cols` bytes: `qs[r][u = 0..cols/64][q = 0..4][16 B]`, where for `w = 0..64`,
///   `g = w / 16`, `q = (w % 16) / 4`, `i = w % 4`, byte `4*g + i` holds weight `u*64 + w`.
/// - Followed by `rows * (cols / 32) * 2` bytes: `d: [f16 LE]` row-major `[rows, cols/32]`.
pub fn repack_q8_0_to_gpu(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols % 64 == 0, "Q8_0_GPU requires cols % 64 == 0, got {cols}");
    let nb = cols / 32;
    assert_eq!(src.len(), rows * nb * Q8_0_BLOCK_BYTES);
    let mut dst = vec![0u8; src.len()];
    let d_base = rows * cols;
    let nu = cols / 64;
    for r in 0..rows {
        for b in 0..nb {
            let bid = r * nb + b;
            let s = &src[bid * Q8_0_BLOCK_BYTES..][..Q8_0_BLOCK_BYTES];
            let u = b / 2;
            let half_off = 32 * (b % 2);
            for o in 0..32 {
                let w = half_off + o;
                let g = w / 16;
                let q = (w % 16) / 4;
                let i = w % 4;
                dst[((r * nu + u) * 4 + q) * 16 + 4 * g + i] = s[2 + o];
            }
            dst[d_base + bid * 2] = s[0];
            dst[d_base + bid * 2 + 1] = s[1];
        }
    }
    dst
}

/// Inverse of `repack_q8_0_to_gpu`: `Q8_0_GPU` -> standard ggml `Q8_0`.
pub fn unpack_q8_0_from_gpu(src: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    assert!(cols % 64 == 0, "Q8_0_GPU requires cols % 64 == 0, got {cols}");
    let nb = cols / 32;
    assert_eq!(src.len(), rows * nb * Q8_0_BLOCK_BYTES);
    let mut dst = vec![0u8; src.len()];
    let d_base = rows * cols;
    let nu = cols / 64;
    for r in 0..rows {
        for b in 0..nb {
            let bid = r * nb + b;
            let out = &mut dst[bid * Q8_0_BLOCK_BYTES..][..Q8_0_BLOCK_BYTES];
            out[0] = src[d_base + bid * 2];
            out[1] = src[d_base + bid * 2 + 1];
            let u = b / 2;
            let half_off = 32 * (b % 2);
            for o in 0..32 {
                let w = half_off + o;
                let g = w / 16;
                let q = (w % 16) / 4;
                let i = w % 4;
                out[2 + o] = src[((r * nu + u) * 4 + q) * 16 + 4 * g + i];
            }
        }
    }
    dst
}

/// Exact F32 reference matvec `y = W @ x` where `W` is `[rows, cols]` in standard `Q8_0`.
pub fn matvec_q8_0(w_q8: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(x.len(), cols);
    let rb = q8_0_row_bytes(cols);
    assert_eq!(w_q8.len(), rows * rb);
    let mut y = vec![0f32; rows];
    for (r, yr) in y.iter_mut().enumerate() {
        let row = &w_q8[r * rb..(r + 1) * rb];
        let mut acc = 0.0f32;
        for (b, blk) in row.chunks_exact(Q8_0_BLOCK_BYTES).enumerate() {
            let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
            let xb = &x[b * 32..(b + 1) * 32];
            let mut sum = 0.0f32;
            for j in 0..32 {
                sum += (blk[2 + j] as i8 as f32) * xb[j];
            }
            acc += sum * d;
        }
        *yr = acc;
    }
    y
}

/// Dequantize `INT4_G128` (`qweight [rows, cols/2] || scales [rows, cols/gs] f16 || optional zeros || optional suh`).
pub fn dequantize_int4_g128(
    raw: &[u8],
    rows: usize,
    cols: usize,
    group_size: usize,
    symmetric: bool,
    hadamard: bool,
) -> Vec<f32> {
    assert!(cols % group_size == 0 && cols % 2 == 0);
    let ng = cols / group_size;
    let qw_bytes = rows * (cols / 2);
    let sc_bytes = rows * ng * 2;
    let zp_bytes = if symmetric { 0 } else { sc_bytes };
    let suh_bytes = if hadamard { cols * 2 } else { 0 };
    assert_eq!(raw.len(), qw_bytes + sc_bytes + zp_bytes + suh_bytes);

    let qw = &raw[..qw_bytes];
    let sc = &raw[qw_bytes..qw_bytes + sc_bytes];
    let zp = if symmetric {
        None
    } else {
        Some(&raw[qw_bytes + sc_bytes..qw_bytes + sc_bytes + zp_bytes])
    };
    let mut out = vec![0f32; rows * cols];
    for r in 0..rows {
        for c_pair in 0..(cols / 2) {
            let byte = qw[r * (cols / 2) + c_pair];
            let c0 = c_pair * 2;
            let c1 = c0 + 1;
            let g0 = c0 / group_size;
            let g1 = c1 / group_size;
            let sc_idx0 = (r * ng + g0) * 2;
            let sc_idx1 = (r * ng + g1) * 2;
            let s0 = f16::from_le_bytes([sc[sc_idx0], sc[sc_idx0 + 1]]).to_f32();
            let s1 = f16::from_le_bytes([sc[sc_idx1], sc[sc_idx1 + 1]]).to_f32();
            let q0 = (byte & 0x0F) as f32;
            let q1 = (byte >> 4) as f32;
            out[r * cols + c0] = if let Some(z) = zp {
                let z0 = f16::from_le_bytes([z[sc_idx0], z[sc_idx0 + 1]]).to_f32();
                (q0 - z0) * s0
            } else {
                (q0 - 8.0) * s0
            };
            out[r * cols + c1] = if let Some(z) = zp {
                let z1 = f16::from_le_bytes([z[sc_idx1], z[sc_idx1 + 1]]).to_f32();
                (q1 - z1) * s1
            } else {
                (q1 - 8.0) * s1
            };
        }
    }
    if hadamard {
        let suh_raw = &raw[qw_bytes + sc_bytes + zp_bytes..];
        let suh: Vec<f32> = suh_raw
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        for row in out.chunks_exact_mut(cols) {
            crate::trellis::fwht_blocks(row, 128);
            for (v, &s) in row.iter_mut().zip(&suh) {
                *v *= s;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_quant_dequant_and_gpu_repack_roundtrip() {
        let rows = 4;
        let cols = 128;
        let mut w = vec![0f32; rows * cols];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin()) * 2.5;
        }
        let q8 = quantize_matrix_q8_0(&w, rows, cols);
        let deq = dequantize_matrix_q8_0(&q8, rows, cols);
        let max_err = w
            .iter()
            .zip(&deq)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.025, "Q8_0 max error too large: {max_err}");

        // Repack -> unpack must be bit-identical
        let gpu = repack_q8_0_to_gpu(&q8, rows, cols);
        let back = unpack_q8_0_from_gpu(&gpu, rows, cols);
        assert_eq!(q8, back);

        // Matvec matches dequantized matvec
        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.13).cos()).collect();
        let y_q8 = matvec_q8_0(&q8, rows, cols, &x);
        for r in 0..rows {
            let y_ref: f32 = (0..cols).map(|c| deq[r * cols + c] * x[c]).sum();
            assert!((y_q8[r] - y_ref).abs() < 1e-4);
        }
    }
}
