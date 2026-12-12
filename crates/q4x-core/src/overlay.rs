//! Runtime overlay loaders for `q4x`:
//! - **Writer-projection overlays** (`WriterOverlayData`): exact output-space orthogonal
//!   projections `y <- y - (scale * base_s) * B (B^T y)` applied to residual-stream writers
//!   (`embed_tokens`, Layer-1 `ple.value_proj`, `attn_out`/`ssm_out`, and `mlp_out`).
//!   Supports both:
//!   1. **AtomicChat rank-1 GGUF LoRA** (`Qwen4-35B-A3B-Uncensored-LoRA.gguf`): verifies every
//!      `*.lora_b` matches the shared unit direction `r ∈ R^D` (so `W'x = (I - s r r^T)(Wx)` in
//!      just 8 KB VRAM instead of 107 MB!).
//!   2. **Per-layer rank-k safetensors edit** (`OpenUncensored` / Gryphe `edit.safetensors`):
//!      loads `<name>.B` (`[D, k]` f32, transposed to `[k, D]`) and `<name>.s` (`[1]` f32).
//! - **CLI spec parsing** for `--lm-head-overlay name=path` and `--writer-overlay name=path[:scale]`.

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use serde_json::Value;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

/// Maximum simultaneously loaded writer-projection overlays in the GPU descriptor table.
pub const MAX_WRITER_OVERLAYS: usize = 8;

/// Maximum projection rank supported per writer site (`k <= 8`; AtomicChat uses `1`, OpenUncensored uses `2`).
pub const MAX_WRITER_RANK: usize = 8;

/// Parsed CLI specification for a named `--attn-overlay <name>=<path>`.
#[derive(Debug, Clone)]
pub struct AttnOverlaySpec {
    pub name: String,
    pub path: PathBuf,
}

/// Parsed CLI specification for a named `--lm-head-overlay <name>=<path>`.
#[derive(Debug, Clone)]
pub struct LmHeadOverlaySpec {
    pub name: String,
    pub path: PathBuf,
}

/// Parsed CLI specification for a named `--writer-overlay <name>=<path>[:<scale>]`.
#[derive(Debug, Clone)]
pub struct WriterOverlaySpec {
    pub name: String,
    pub path: PathBuf,
    pub default_scale: f32,
}

/// Parse `<name>=<path>` for `--attn-overlay`.
pub fn parse_attn_overlay_spec(spec: &str) -> Result<AttnOverlaySpec> {
    let (name, path) = spec
        .split_once('=')
        .with_context(|| format!("expected `<name>=<path>` for --attn-overlay, got {spec:?}"))?;
    let name = normalize_overlay_name(name)?;
    if path.is_empty() {
        bail!("empty path in --attn-overlay {spec:?}");
    }
    Ok(AttnOverlaySpec {
        name,
        path: PathBuf::from(path),
    })
}

/// Parse `<name>=<path>` for `--lm-head-overlay`.
pub fn parse_lm_head_overlay_spec(spec: &str) -> Result<LmHeadOverlaySpec> {
    let (name, path) = spec
        .split_once('=')
        .with_context(|| format!("expected `<name>=<path>` for --lm-head-overlay, got {spec:?}"))?;
    let name = normalize_overlay_name(name)?;
    if path.is_empty() {
        bail!("empty path in --lm-head-overlay {spec:?}");
    }
    Ok(LmHeadOverlaySpec {
        name,
        path: PathBuf::from(path),
    })
}

/// Parse `<name>=<path>[:<default_scale>]` for `--writer-overlay`.
pub fn parse_writer_overlay_spec(spec: &str) -> Result<WriterOverlaySpec> {
    let (name, rest) = spec
        .split_once('=')
        .with_context(|| format!("expected `<name>=<path>[:<scale>]` for --writer-overlay, got {spec:?}"))?;
    let name = normalize_overlay_name(name)?;
    let (path_str, default_scale) = if let Some((p, sc)) = rest.rsplit_once(':') {
        if !p.is_empty() {
            if let Ok(v) = sc.parse::<f32>() {
                (p, v)
            } else {
                (rest, 1.0)
            }
        } else {
            (rest, 1.0)
        }
    } else {
        (rest, 1.0)
    };
    if path_str.is_empty() {
        bail!("empty path in --writer-overlay {spec:?}");
    }
    Ok(WriterOverlaySpec {
        name,
        path: PathBuf::from(path_str),
        default_scale,
    })
}

fn normalize_overlay_name(raw: &str) -> Result<String> {
    let name = raw.trim().to_ascii_lowercase();
    if name.is_empty() || name == "base" || name == "none" {
        bail!("invalid overlay name {raw:?}");
    }
    if !name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
    {
        bail!(
            "overlay name {raw:?} must contain only ASCII letters, digits, '-' or '_'"
        );
    }
    Ok(name)
}

/// Per-site orthonormal basis `[rank, hidden_dim]` (row-major f32) + baked base strength.
#[derive(Debug, Clone)]
pub struct WriterSiteBasis {
    /// Row-major `[rank, hidden_dim]` basis vectors. Empty when `use_shared_basis == true`.
    pub basis: Vec<f32>,
    pub rank: usize,
    pub base_strength: f32,
    pub use_shared_basis: bool,
}

/// Complete CPU representation of one writer-projection overlay, ready for GPU upload.
#[derive(Debug, Clone)]
pub struct WriterOverlayData {
    pub hidden_dim: usize,
    pub num_layers: usize,
    pub embed: Option<WriterSiteBasis>,
    pub ple_val: Option<WriterSiteBasis>,
    pub attn_out: Vec<Option<WriterSiteBasis>>,
    pub mlp_out: Vec<Option<WriterSiteBasis>>,
    /// When all edited sites share one unit vector `r ∈ R^D`, stored once here (8 KB!).
    pub shared_basis: Option<Vec<f32>>,
    pub source_format: &'static str,
}

impl WriterOverlayData {
    pub fn covered_sites(&self) -> usize {
        usize::from(self.embed.is_some())
            + usize::from(self.ple_val.is_some())
            + self.attn_out.iter().filter(|x| x.is_some()).count()
            + self.mlp_out.iter().filter(|x| x.is_some()).count()
    }

    /// Auto-detect GGUF rank-1 LoRA or safetensors `edit.safetensors` and parse.
    pub fn from_file(path: &Path, num_layers: usize, hidden_dim: usize) -> Result<Self> {
        let data = fs::read(path)
            .with_context(|| format!("read writer overlay {}", path.display()))?;
        Self::from_bytes(&data, num_layers, hidden_dim)
            .with_context(|| format!("parse writer overlay {}", path.display()))
    }

    pub fn from_bytes(data: &[u8], num_layers: usize, hidden_dim: usize) -> Result<Self> {
        if data.len() >= 4 && &data[0..4] == b"GGUF" {
            Self::from_gguf_lora_bytes(data, num_layers, hidden_dim)
        } else {
            Self::from_safetensors_edit_bytes(data, num_layers, hidden_dim)
        }
    }

    /// Parse a rank-1 output-space projection GGUF LoRA (e.g. `Qwen4-35B-A3B-Uncensored-LoRA.gguf`).
    pub fn from_gguf_lora_bytes(
        data: &[u8],
        num_layers: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        if data.len() < 24 || &data[0..4] != b"GGUF" {
            bail!("not a GGUF file");
        }
        let mut cur = 4usize;
        let ver = read_u32(data, &mut cur)?;
        if ver < 2 || ver > 3 {
            bail!("unsupported GGUF version {ver}");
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

        struct GgufTensor {
            name: String,
            dims: Vec<usize>,
            ttype: u32,
            offset: usize,
        }

        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = read_gguf_str(data, &mut cur)?;
            let ndims = read_u32(data, &mut cur)? as usize;
            let mut dims = Vec::with_capacity(ndims);
            for _ in 0..ndims {
                dims.push(read_u64(data, &mut cur)? as usize);
            }
            let ttype = read_u32(data, &mut cur)?;
            let offset = read_u64(data, &mut cur)? as usize;
            tensors.push(GgufTensor {
                name,
                dims,
                ttype,
                offset,
            });
        }
        let data_base = cur.div_ceil(alignment) * alignment;

        let mut shared_dir: Option<Vec<f32>> = None;
        let mut embed = None;
        let mut ple_val = None;
        let mut attn_out = vec![None; num_layers];
        let mut mlp_out = vec![None; num_layers];

        let make_shared_site = || WriterSiteBasis {
            basis: Vec::new(),
            rank: 1,
            base_strength: 1.0,
            use_shared_basis: true,
        };

        for t in &tensors {
            if !t.name.ends_with(".lora_b") {
                continue;
            }
            // Verify rank-1 with hidden_dim
            let has_d = t.dims.contains(&hidden_dim);
            if !has_d {
                bail!(
                    "GGUF LoRA tensor {} has dims {:?} which does not match hidden_dim={}",
                    t.name,
                    t.dims,
                    hidden_dim
                );
            }
            // Check rank is 1 (every dim other than hidden_dim and optional num_experts must be 1)
            let non_d_dims: Vec<usize> = t.dims.iter().copied().filter(|&d| d != hidden_dim).collect();
            let is_rank1 = non_d_dims.is_empty()
                || non_d_dims.iter().all(|&d| d == 1)
                || (non_d_dims.len() == 2 && non_d_dims.contains(&1));
            if !is_rank1 {
                bail!(
                    "GGUF LoRA tensor {} has dims {:?}; only rank-1 output-projection LoRAs are supported via fast writer projection",
                    t.name,
                    t.dims
                );
            }

            // Read first `hidden_dim` elements and verify it matches the shared direction `r`.
            let vec = decode_ggml_f32_slice(data, data_base + t.offset, hidden_dim, t.ttype)
                .with_context(|| format!("decode {}", t.name))?;
            let norm = l2_norm(&vec);
            if norm < 1e-6 {
                bail!("GGUF LoRA tensor {} has zero norm", t.name);
            }
            let unit: Vec<f32> = vec.iter().map(|&v| v / norm).collect();
            if let Some(ref ref_dir) = shared_dir {
                let cos: f32 = ref_dir.iter().zip(unit.iter()).map(|(a, b)| a * b).sum();
                if cos < 0.999 {
                    bail!(
                        "GGUF LoRA tensor {} direction differs from shared unit vector (cos={cos:.5}); not a uniform rank-1 writer projection",
                        t.name
                    );
                }
            } else {
                shared_dir = Some(unit);
            }

            // Map GGUF writer name to model site.
            let base_name = t.name.trim_end_matches(".lora_b");
            if base_name == "token_embd.weight" {
                embed = Some(make_shared_site());
            } else if let Some(rest) = base_name.strip_prefix("blk.") {
                if let Some((l_str, suffix)) = rest.split_once('.') {
                    if let Ok(l) = l_str.parse::<usize>() {
                        if l < num_layers {
                            match suffix {
                                "ple_value.weight" => {
                                    ple_val = Some(make_shared_site());
                                }
                                "attn_output.weight" | "ssm_out.weight" => {
                                    attn_out[l] = Some(make_shared_site());
                                }
                                "ffn_down_exps.weight" | "ffn_down_shexp.weight" => {
                                    mlp_out[l] = Some(make_shared_site());
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
        }

        let Some(r) = shared_dir else {
            bail!("no *.lora_b tensors found in GGUF LoRA");
        };
        let out = Self {
            hidden_dim,
            num_layers,
            embed,
            ple_val,
            attn_out,
            mlp_out,
            shared_basis: Some(r),
            source_format: "gguf-lora-r1",
        };
        if out.covered_sites() == 0 {
            bail!("GGUF LoRA contained no recognized Qwen4 residual writer sites");
        }
        Ok(out)
    }

    /// Parse a per-layer safetensors writer-projection edit (`<name>.B` `[D, k]` + `<name>.s` `[1]`).
    pub fn from_safetensors_edit_bytes(
        data: &[u8],
        num_layers: usize,
        hidden_dim: usize,
    ) -> Result<Self> {
        if data.len() < 8 {
            bail!("safetensors file too short");
        }
        let hlen = u64::from_le_bytes(data[0..8].try_into().unwrap()) as usize;
        if 8 + hlen > data.len() {
            bail!("safetensors header exceeds file length");
        }
        let hdr: HashMap<String, Value> = serde_json::from_slice(&data[8..8 + hlen])
            .context("parse safetensors JSON header")?;
        let base = 8 + hlen;

        let read_st_f32 = |key: &str| -> Result<(Vec<usize>, Vec<f32>)> {
            let entry = hdr.get(key).with_context(|| format!("missing tensor {key}"))?;
            let dtype = entry["dtype"].as_str().unwrap_or("");
            if dtype != "F32" {
                bail!("tensor {key} has unsupported dtype {dtype:?} (expected F32)");
            }
            let shape: Vec<usize> = entry["shape"]
                .as_array()
                .context("shape array")?
                .iter()
                .map(|v| v.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = entry["data_offsets"].as_array().context("data_offsets")?;
            let s = offs[0].as_u64().context("offset[0]")? as usize;
            let e = offs[1].as_u64().context("offset[1]")? as usize;
            if base + e > data.len() || e < s || (e - s) % 4 != 0 {
                bail!("invalid data_offsets [{s}, {e}] for {key}");
            }
            let slice = &data[base + s..base + e];
            let vals: Vec<f32> = slice
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Ok((shape, vals))
        };

        let mut embed = None;
        let mut ple_val = None;
        let mut attn_out: Vec<Option<WriterSiteBasis>> = vec![None; num_layers];
        let mut mlp_out: Vec<Option<WriterSiteBasis>> = vec![None; num_layers];

        let mut stems: Vec<String> = hdr
            .keys()
            .filter_map(|k| k.strip_suffix(".B").map(ToString::to_string))
            .collect();
        stems.sort();

        for stem in stems {
            let (b_shape, b_raw) = read_st_f32(&format!("{stem}.B"))?;
            let (_, s_raw) = read_st_f32(&format!("{stem}.s"))?;
            let base_strength = *s_raw.first().context("empty .s tensor")?;
            if b_shape.len() != 2 || b_shape[0] != hidden_dim {
                bail!(
                    "tensor {stem}.B has shape {:?}, expected [{hidden_dim}, k]",
                    b_shape
                );
            }
            let rank = b_shape[1];
            if rank == 0 || rank > MAX_WRITER_RANK {
                bail!("tensor {stem}.B has unsupported rank {rank} (max {MAX_WRITER_RANK})");
            }
            // Transpose [hidden_dim, rank] -> [rank, hidden_dim] row-major for coalesced GPU loads.
            let mut basis = vec![0.0f32; rank * hidden_dim];
            for d in 0..hidden_dim {
                for r in 0..rank {
                    basis[r * hidden_dim + d] = b_raw[d * rank + r];
                }
            }
            let site = WriterSiteBasis {
                basis,
                rank,
                base_strength,
                use_shared_basis: false,
            };

            if stem.contains("embed_tokens") {
                embed = Some(site);
            } else if stem.contains("value_proj") {
                ple_val = Some(site);
            } else if let Some(after_layers) = stem.split_once("layers.").map(|(_, r)| r) {
                if let Some((l_str, rest)) = after_layers.split_once('.') {
                    if let Ok(l) = l_str.parse::<usize>() {
                        if l < num_layers {
                            if rest.contains("linear_attn.out_proj")
                                || rest.contains("self_attn.o_proj")
                            {
                                attn_out[l] = Some(site);
                            } else if rest.contains("mlp.experts.down_proj")
                                || rest.contains("mlp.shared_expert.down_proj")
                            {
                                if mlp_out[l].is_none() {
                                    mlp_out[l] = Some(site);
                                }
                            }
                        }
                    }
                }
            }
        }

        let out = Self {
            hidden_dim,
            num_layers,
            embed,
            ple_val,
            attn_out,
            mlp_out,
            shared_basis: None,
            source_format: "safetensors-edit",
        };
        if out.covered_sites() == 0 {
            bail!("safetensors edit contained no recognized Qwen4 residual writer sites");
        }
        Ok(out)
    }
}

fn l2_norm(v: &[f32]) -> f32 {
    v.iter().map(|&x| x * x).sum::<f32>().sqrt()
}

fn decode_ggml_f32_slice(data: &[u8], off: usize, n: usize, ttype: u32) -> Result<Vec<f32>> {
    match ttype {
        0 => {
            let end = off + n * 4;
            if end > data.len() {
                bail!("F32 tensor out of bounds");
            }
            Ok(data[off..end]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        }
        1 => {
            let end = off + n * 2;
            if end > data.len() {
                bail!("F16 tensor out of bounds");
            }
            Ok(data[off..end]
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect())
        }
        30 => {
            let end = off + n * 2;
            if end > data.len() {
                bail!("BF16 tensor out of bounds");
            }
            Ok(data[off..end]
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect())
        }
        other => bail!("unsupported GGML tensor type {other} in LoRA"),
    }
}

fn read_u32(data: &[u8], cur: &mut usize) -> Result<u32> {
    if *cur + 4 > data.len() {
        bail!("unexpected EOF reading u32");
    }
    let v = u32::from_le_bytes(data[*cur..*cur + 4].try_into().unwrap());
    *cur += 4;
    Ok(v)
}

fn read_u64(data: &[u8], cur: &mut usize) -> Result<u64> {
    if *cur + 8 > data.len() {
        bail!("unexpected EOF reading u64");
    }
    let v = u64::from_le_bytes(data[*cur..*cur + 8].try_into().unwrap());
    *cur += 8;
    Ok(v)
}

fn read_gguf_str(data: &[u8], cur: &mut usize) -> Result<String> {
    let len = read_u64(data, cur)? as usize;
    if *cur + len > data.len() {
        bail!("unexpected EOF reading GGUF string");
    }
    let s = std::str::from_utf8(&data[*cur..*cur + len])
        .context("invalid UTF-8 in GGUF string")?
        .to_string();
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
        other => bail!("unknown GGUF kv type {other}"),
    }
    if *cur > data.len() {
        bail!("unexpected EOF skipping GGUF value");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_gguf_rank1_writer_lora_and_extracts_shared_unit_dir() {
        let d = 8usize;
        let dir = vec![1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes()); // 3 tensors
        buf.extend_from_slice(&0u64.to_le_bytes()); // 0 kv
        let names = [
            "token_embd.weight.lora_b",
            "blk.1.ple_value.weight.lora_b",
            "blk.0.ffn_down_exps.weight.lora_b",
        ];
        for (i, name) in names.iter().enumerate() {
            push_str(&mut buf, name);
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&1u64.to_le_bytes());
            buf.extend_from_slice(&(d as u64).to_le_bytes());
            buf.extend_from_slice(&0u32.to_le_bytes()); // F32
            buf.extend_from_slice(&((i * d * 4) as u64).to_le_bytes());
        }
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        for _ in 0..3 {
            for &v in &dir {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }

        let ov = WriterOverlayData::from_bytes(&buf, 4, d).unwrap();
        assert_eq!(ov.source_format, "gguf-lora-r1");
        assert!(ov.embed.is_some());
        assert!(ov.ple_val.is_some());
        assert!(ov.mlp_out[0].is_some());
        assert!(ov.attn_out[0].is_none());
        assert_eq!(ov.shared_basis.as_ref().unwrap(), &dir);
    }

    #[test]
    fn parses_safetensors_rank2_edit_and_transposes_basis() {
        let d = 4usize;
        // B shape [4, 2]: col0 = [1,0,0,0], col1 = [0,1,0,0]
        let b_vals: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let s_vals: Vec<f32> = vec![1.5];
        let mut payload = Vec::new();
        for &v in &b_vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let s_off = payload.len();
        for &v in &s_vals {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let hdr = serde_json::json!({
            "model.language_model.layers.2.mlp.experts.down_proj.B": {
                "dtype": "F32",
                "shape": [4, 2],
                "data_offsets": [0, s_off]
            },
            "model.language_model.layers.2.mlp.experts.down_proj.s": {
                "dtype": "F32",
                "shape": [1],
                "data_offsets": [s_off, payload.len()]
            }
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        let mut file_bytes = Vec::new();
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        file_bytes.extend_from_slice(&payload);

        let ov = WriterOverlayData::from_bytes(&file_bytes, 4, d).unwrap();
        assert_eq!(ov.source_format, "safetensors-edit");
        assert!(ov.embed.is_none());
        let site = ov.mlp_out[2].as_ref().unwrap();
        assert_eq!(site.rank, 2);
        assert!((site.base_strength - 1.5).abs() < 1e-6);
        assert_eq!(site.basis, vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
    }

    #[test]
    fn parses_overlay_cli_specs() {
        let attn = parse_attn_overlay_spec("Swift=/tmp/swift-attn.q4x").unwrap();
        assert_eq!(attn.name, "swift");
        assert_eq!(attn.path, PathBuf::from("/tmp/swift-attn.q4x"));

        let lm = parse_lm_head_overlay_spec("StyleTune=/tmp/st.q4x").unwrap();
        assert_eq!(lm.name, "styletune");
        assert_eq!(lm.path, PathBuf::from("/tmp/st.q4x"));

        let wr = parse_writer_overlay_spec("uncensored=/tmp/lora.gguf:1.8").unwrap();
        assert_eq!(wr.name, "uncensored");
        assert_eq!(wr.path, PathBuf::from("/tmp/lora.gguf"));
        assert!((wr.default_scale - 1.8).abs() < 1e-6);

        let wr2 = parse_writer_overlay_spec("openuncensored=/tmp/edit.safetensors").unwrap();
        assert_eq!(wr2.name, "openuncensored");
        assert!((wr2.default_scale - 1.0).abs() < 1e-6);
    }
}
