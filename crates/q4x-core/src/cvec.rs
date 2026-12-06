//! Runtime steering / refusal control vector loader (GGUF v3 `direction.<L>`).
//!
//! Supports zero-weight-modification steering in two modes:
//! - `CvecMode::Project`: orthogonal directional projection `h <- h - s * (h . v_hat) * v_hat`
//!   (Strata / abliteration projection mode, default).
//! - `CvecMode::Add`: additive steering `h <- h + s * v` (llama.cpp control vector mode).

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CvecMode {
    Project,
    Add,
}

impl Default for CvecMode {
    fn default() -> Self {
        Self::Project
    }
}

impl CvecMode {
    pub fn as_i32(self) -> i32 {
        match self {
            Self::Project => 0,
            Self::Add => 1,
        }
    }
}

/// Parsed per-layer control vectors ready for GPU upload.
#[derive(Debug, Clone)]
pub struct ControlVector {
    /// Indexed by layer `0..num_layers`. `Some(vec)` has length `hidden_dim` (unit-normalized in Project mode).
    pub dirs: Vec<Option<Vec<f32>>>,
    pub scale: f32,
    pub mode: CvecMode,
    pub layer_start: usize,
    pub layer_end: usize,
    pub hidden_dim: usize,
}

impl ControlVector {
    /// Parse `<path>[:<scale>]` CLI spec.
    pub fn parse_path_scale(spec: &str) -> (String, f32) {
        if let Some((path, sc_str)) = spec.rsplit_once(':') {
            if !path.is_empty() {
                if let Ok(sc) = sc_str.parse::<f32>() {
                    return (path.to_string(), sc);
                }
            }
        }
        (spec.to_string(), 1.0)
    }

    /// Load a GGUF v2/v3 control vector file (`direction.<L>` tensors in F32, F16, or BF16).
    pub fn from_gguf(
        path: &Path,
        scale: f32,
        mode: CvecMode,
        layer_start: usize,
        layer_end: usize,
        num_layers: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        let data = fs::read(path)
            .with_context(|| format!("read control vector GGUF {}", path.display()))?;
        Self::from_gguf_bytes(&data, scale, mode, layer_start, layer_end, num_layers, hidden_dim)
    }

    pub fn from_gguf_bytes(
        data: &[u8],
        scale: f32,
        mode: CvecMode,
        layer_start: usize,
        layer_end: usize,
        num_layers: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        if data.len() < 24 || &data[0..4] != b"GGUF" {
            bail!("invalid control vector file: missing GGUF magic");
        }
        let mut cur = 4usize;
        let ver = read_u32(data, &mut cur)?;
        if ver < 2 || ver > 3 {
            bail!("unsupported GGUF version {ver} (expected 2 or 3)");
        }
        let n_tensors = read_u64(data, &mut cur)? as usize;
        let n_kv = read_u64(data, &mut cur)? as usize;

        let mut alignment = 32usize;
        for _ in 0..n_kv {
            let key = read_gguf_str(data, &mut cur)?;
            let vtype = read_u32(data, &mut cur)?;
            if key == "general.alignment" && vtype == 4 {
                alignment = (read_u32(data, &mut cur)? as usize).max(1);
            } else {
                skip_gguf_val(data, &mut cur, vtype)?;
            }
        }

        struct TInfo {
            name: String,
            dims: Vec<usize>,
            ggml_type: u32,
            offset: usize,
        }
        let mut tinfos = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_gguf_str(data, &mut cur)?;
            let ndim = read_u32(data, &mut cur)? as usize;
            let mut dims = Vec::with_capacity(ndim);
            for _ in 0..ndim {
                dims.push(read_u64(data, &mut cur)? as usize);
            }
            let ggml_type = read_u32(data, &mut cur)?;
            let offset = read_u64(data, &mut cur)? as usize;
            tinfos.push(TInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let data_base = (cur + alignment - 1) & !(alignment - 1);
        let mut dirs: Vec<Option<Vec<f32>>> = vec![None; num_layers];
        let mut loaded = 0usize;

        for ti in &tinfos {
            let Some(layer_idx) = parse_direction_layer(&ti.name) else {
                continue;
            };
            if layer_idx >= num_layers || layer_idx < layer_start || layer_idx > layer_end {
                continue;
            }
            let nelem: usize = ti.dims.iter().copied().product();
            if nelem != hidden_dim {
                bail!(
                    "control vector tensor {} has {} elements, expected hidden_dim={}",
                    ti.name,
                    nelem,
                    hidden_dim
                );
            }
            let off = data_base + ti.offset;
            let mut vec_f32 = match ti.ggml_type {
                0 => {
                    // GGML_TYPE_F32
                    let end = off + nelem * 4;
                    if end > data.len() {
                        bail!("truncated F32 tensor {}", ti.name);
                    }
                    (0..nelem)
                        .map(|i| f32::from_le_bytes(data[off + i * 4..off + i * 4 + 4].try_into().unwrap()))
                        .collect::<Vec<f32>>()
                }
                1 => {
                    // GGML_TYPE_F16
                    let end = off + nelem * 2;
                    if end > data.len() {
                        bail!("truncated F16 tensor {}", ti.name);
                    }
                    (0..nelem)
                        .map(|i| f16::from_le_bytes([data[off + i * 2], data[off + i * 2 + 1]]).to_f32())
                        .collect::<Vec<f32>>()
                }
                30 => {
                    // GGML_TYPE_BF16
                    let end = off + nelem * 2;
                    if end > data.len() {
                        bail!("truncated BF16 tensor {}", ti.name);
                    }
                    (0..nelem)
                        .map(|i| bf16::from_le_bytes([data[off + i * 2], data[off + i * 2 + 1]]).to_f32())
                        .collect::<Vec<f32>>()
                }
                other => bail!("unsupported control vector ggml_type={other} for {}", ti.name),
            };
            if mode == CvecMode::Project {
                let norm = vec_f32.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                if norm > 1e-12 {
                    let inv = (1.0 / norm) as f32;
                    for v in &mut vec_f32 {
                        *v *= inv;
                    }
                }
            }
            dirs[layer_idx] = Some(vec_f32);
            loaded += 1;
        }

        if loaded == 0 {
            bail!(
                "no control vector directions found in range {}..={} (total tensors={})",
                layer_start,
                layer_end,
                n_tensors
            );
        }

        Ok(Self {
            dirs,
            scale,
            mode,
            layer_start,
            layer_end,
            hidden_dim,
        })
    }

    pub fn covers(&self, layer: usize) -> bool {
        self.dirs.get(layer).is_some_and(|v| v.is_some())
    }

    pub fn num_active_layers(&self) -> usize {
        self.dirs.iter().filter(|v| v.is_some()).count()
    }
}

fn parse_direction_layer(name: &str) -> Option<usize> {
    if let Some(rest) = name.strip_prefix("direction.") {
        return rest.parse::<usize>().ok();
    }
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((num, _)) = rest.split_once('.') {
            return num.parse::<usize>().ok();
        }
    }
    if let Some(rest) = name.strip_prefix("layer.") {
        return rest.parse::<usize>().ok();
    }
    None
}

fn read_u32(data: &[u8], cur: &mut usize) -> Result<u32> {
    if *cur + 4 > data.len() {
        bail!("unexpected EOF reading u32 in GGUF");
    }
    let v = u32::from_le_bytes(data[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_u64(data: &[u8], cur: &mut usize) -> Result<u64> {
    if *cur + 8 > data.len() {
        bail!("unexpected EOF reading u64 in GGUF");
    }
    let v = u64::from_le_bytes(data[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

fn read_gguf_str(data: &[u8], cur: &mut usize) -> Result<String> {
    let len = read_u64(data, cur)? as usize;
    if *cur + len > data.len() {
        bail!("unexpected EOF reading string len={len} in GGUF");
    }
    let s = String::from_utf8_lossy(&data[*cur..*cur + len]).into_owned();
    *cur += len;
    Ok(s)
}

fn skip_gguf_val(data: &[u8], cur: &mut usize, vtype: u32) -> Result<()> {
    match vtype {
        0 | 1 | 7 => *cur += 1,
        2 | 3 => *cur += 2,
        4 | 5 | 6 => *cur += 4,
        10 | 11 | 12 => *cur += 8,
        8 => {
            let _ = read_gguf_str(data, cur)?;
        }
        9 => {
            let elem_t = read_u32(data, cur)?;
            let count = read_u64(data, cur)? as usize;
            for _ in 0..count {
                skip_gguf_val(data, cur, elem_t)?;
            }
        }
        other => bail!("unknown GGUF metadata value type {other}"),
    }
    if *cur > data.len() {
        bail!("unexpected EOF skipping GGUF metadata");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_gguf_cvec_project_normalizes() {
        // Construct minimal valid GGUF v3 with direction.1 = [3.0, 4.0, 0.0, 0.0]
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&1u64.to_le_bytes()); // n_tensors
        buf.extend_from_slice(&0u64.to_le_bytes()); // n_kv
        let name = b"direction.1";
        buf.extend_from_slice(&(name.len() as u64).to_le_bytes());
        buf.extend_from_slice(name);
        buf.extend_from_slice(&1u32.to_le_bytes()); // ndim
        buf.extend_from_slice(&4u64.to_le_bytes()); // dim0
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for v in [3.0f32, 4.0, 0.0, 0.0] {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let cv = ControlVector::from_gguf_bytes(&buf, 1.0, CvecMode::Project, 1, 39, 40, 4).unwrap();
        assert!(!cv.covers(0));
        assert!(cv.covers(1));
        assert_eq!(cv.num_active_layers(), 1);
        let d = cv.dirs[1].as_ref().unwrap();
        assert!((d[0] - 0.6).abs() < 1e-6);
        assert!((d[1] - 0.8).abs() < 1e-6);

        let (p, s) = ControlVector::parse_path_scale("/tmp/cvec.gguf:0.75");
        assert_eq!(p, "/tmp/cvec.gguf");
        assert!((s - 0.75).abs() < 1e-6);
    }
}
