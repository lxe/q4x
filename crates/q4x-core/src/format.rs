//! Frozen `Q4X` v1 binary container reader (`Q4xFile`) and writer (`Q4xWriter`),
//! plus companion asset loaders (`expert-rank.json`, `draft_vocab_ids.json`).
//!
//! ## Wire Layout (Little-Endian, 64-byte aligned payloads)
//! - `[0..4]`       Magic: `b"Q4X\0"`
//! - `[4..8]`       Version: `1u32` LE
//! - `[8..16]`      `header_json_len: u64` LE (`H`)
//! - `[16..16+H]`   UTF-8 JSON `Q4xHeader`
//! - `[16+H..base]` Zero padding to `data_base = align64(16 + H)`
//! - `[base..EOF]`  Raw tensor payloads; each tensor's `offset` is relative to `data_base` and 64 B-aligned.

use anyhow::{Context, Result, bail};
use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

pub const Q4X_MAGIC: [u8; 4] = *b"Q4X\0";
pub const Q4X_VERSION: u32 = 1;
pub const Q4X_ALIGN: u64 = 64;

#[inline]
pub const fn align64(x: u64) -> u64 {
    (x + (Q4X_ALIGN - 1)) & !(Q4X_ALIGN - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DType {
    #[serde(rename = "BF16")]
    BF16,
    #[serde(rename = "F16")]
    F16,
    #[serde(rename = "F32")]
    F32,
    #[serde(rename = "I64")]
    I64,
    #[serde(rename = "Q8_0")]
    Q8_0,
    #[serde(rename = "Q8_0_GPU")]
    Q8_0Gpu,
    #[serde(rename = "TRELLIS", alias = "Trellis")]
    Trellis,
    #[serde(rename = "INT4_G128", alias = "Int4Group128")]
    Int4G128,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrellisCodebook {
    Mul1,
    Mcg,
    T16,
    #[serde(rename = "3inst")]
    ThreeInst,
}

impl Default for TrellisCodebook {
    fn default() -> Self {
        Self::Mul1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrellisLayout {
    Exl3Gpu,
    DsxStored,
}

impl Default for TrellisLayout {
    fn default() -> Self {
        Self::Exl3Gpu
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrellisTileOrder {
    #[serde(alias = "exl3_mma")]
    Exl3Tc,
    ColMajor,
}

impl Default for TrellisTileOrder {
    fn default() -> Self {
        Self::Exl3Tc
    }
}

fn default_had() -> usize {
    128
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrellisMeta {
    /// Twice bits-per-weight (e.g. 8=4.0, 9=4.5, 10=5.0, 11=5.5, 12=6.0).
    pub k2: u8,
    /// Optional per-expert k2 override for stacked 3D `[E, N, K]` tensors (back-to-back 64B-aligned slices).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k2_per_expert: Option<Vec<u8>>,
    #[serde(default)]
    pub codebook: TrellisCodebook,
    #[serde(default)]
    pub layout: TrellisLayout,
    #[serde(default)]
    pub tile_order: TrellisTileOrder,
    #[serde(default = "default_had")]
    pub had_k: usize,
    #[serde(default = "default_had")]
    pub had_n: usize,
}

impl TrellisMeta {
    pub fn k2_for_expert(&self, expert: usize) -> u8 {
        self.k2_per_expert
            .as_ref()
            .and_then(|v| v.get(expert).copied())
            .unwrap_or(self.k2)
    }

    /// Exact byte size of ONE `[n, k]` trellis matrix (`trellis || suh [k] f16 || svh [n] f16`).
    pub fn matrix_nbytes(k2: u8, n: usize, k: usize) -> usize {
        debug_assert!(k % 16 == 0 && n % 16 == 0);
        (k / 16) * (n / 16) * 16 * (k2 as usize) + 2 * k + 2 * n
    }
}

fn default_group_size() -> usize {
    128
}
fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Int4Meta {
    #[serde(default = "default_group_size")]
    pub group_size: usize,
    #[serde(default = "default_true")]
    pub symmetric: bool,
    #[serde(default)]
    pub hadamard: bool,
}

impl Int4Meta {
    pub fn matrix_nbytes(&self, n: usize, k: usize) -> usize {
        let qw = n * (k / 2);
        let sc = n * (k / self.group_size) * 2;
        let zp = if self.symmetric { 0 } else { sc };
        let suh = if self.hadamard { k * 2 } else { 0 };
        qw + sc + zp + suh
    }
}

/// Optional per-tensor quantization metadata (`meta` field in JSON).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum TensorQuantMeta {
    Trellis(TrellisMeta),
    Int4(Int4Meta),
    Raw(serde_json::Value),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMeta {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub nbytes: u64,
    #[serde(default, alias = "quant", skip_serializing_if = "Option::is_none")]
    pub meta: Option<TensorQuantMeta>,
}

impl TensorMeta {
    pub fn trellis_meta(&self) -> Option<&TrellisMeta> {
        match self.meta.as_ref()? {
            TensorQuantMeta::Trellis(t) => Some(t),
            _ => None,
        }
    }

    pub fn int4_meta(&self) -> Option<&Int4Meta> {
        match self.meta.as_ref()? {
            TensorQuantMeta::Int4(i) => Some(i),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExternalAssets {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_dir: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ple_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vision_source: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Q4xHeader {
    pub format: String,
    pub version: u32,
    #[serde(default)]
    pub arch: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_type: Option<String>,
    #[serde(default)]
    pub profile: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub external_assets: Option<ExternalAssets>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, serde_json::Value>,
    pub tensors: BTreeMap<String, TensorMeta>,
}

/// Resolved slice for a single routed expert matrix `[N, K]` (whether stored stacked 3D or per-expert 2D).
#[derive(Debug, Clone)]
pub struct ExpertSlice<'a> {
    pub dtype: DType,
    pub rows: usize,
    pub cols: usize,
    pub k2: Option<u8>,
    pub trellis: Option<TrellisMeta>,
    pub int4: Option<Int4Meta>,
    pub data: &'a [u8],
}

/// Zero-copy memory-mapped `Q4X` v1 container.
pub struct Q4xFile {
    pub path: PathBuf,
    pub header: Q4xHeader,
    pub data_base: u64,
    mmap: Mmap,
}

impl Q4xFile {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open Q4X {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&file).with_context(|| format!("mmap Q4X {}", path.display()))? };
        if mmap.len() < 16 {
            bail!("Q4X file too small ({} B): {}", mmap.len(), path.display());
        }
        if mmap[0..4] != Q4X_MAGIC {
            bail!("bad Q4X magic {:?} in {}", &mmap[0..4], path.display());
        }
        let version = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if version != Q4X_VERSION {
            bail!("unsupported Q4X version {version} in {}", path.display());
        }
        let hdr_len = u64::from_le_bytes(mmap[8..16].try_into().unwrap());
        let hdr_end = 16u64
            .checked_add(hdr_len)
            .context("Q4X header length overflow")?;
        if hdr_end as usize > mmap.len() {
            bail!("Q4X header runs past EOF in {}", path.display());
        }
        let header: Q4xHeader = serde_json::from_slice(&mmap[16..hdr_end as usize])
            .with_context(|| format!("parse Q4X JSON header in {}", path.display()))?;
        if header.format != "q4x" || header.version != Q4X_VERSION {
            bail!("unexpected Q4X header format/version: {}/{}", header.format, header.version);
        }
        let data_base = align64(hdr_end);
        for (name, tm) in &header.tensors {
            if tm.offset % Q4X_ALIGN != 0 {
                bail!("Q4X tensor {name} offset {} is not 64B-aligned", tm.offset);
            }
            let end = data_base
                .checked_add(tm.offset)
                .and_then(|o| o.checked_add(tm.nbytes))
                .context("Q4X tensor range overflow")?;
            if end as usize > mmap.len() {
                bail!("Q4X tensor {name} [{}, {}) exceeds file size {}", tm.offset, end, mmap.len());
            }
        }
        Ok(Self {
            path: path.to_path_buf(),
            header,
            data_base,
            mmap,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.header.tensors.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.header
            .tensors
            .get(name)
            .with_context(|| format!("Q4X missing tensor {name} in {}", self.path.display()))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&TensorMeta, &[u8])> {
        let tm = self.meta(name)?;
        let start = (self.data_base + tm.offset) as usize;
        let end = start + tm.nbytes as usize;
        Ok((tm, &self.mmap[start..end]))
    }

    /// Resolve a single routed expert matrix (`proj` = `"gate_up_proj"` or `"down_proj"`).
    /// Supports both stacked 3D `...experts.{proj}` `[E, N, K]` (uniform OR `k2_per_expert`)
    /// and per-expert 2D `...experts.{expert}.{proj}` `[N, K]`.
    pub fn resolve_expert(&self, layer: usize, expert: usize, proj: &str) -> Result<ExpertSlice<'_>> {
        let prefix = format!("model.language_model.layers.{layer}.mlp.experts");
        self.resolve_expert_with_prefix(&prefix, expert, proj)
    }

    pub fn resolve_mtp_expert(&self, mtp_layer: usize, expert: usize, proj: &str) -> Result<ExpertSlice<'_>> {
        let prefix = format!("mtp.layers.{mtp_layer}.mlp.experts");
        self.resolve_expert_with_prefix(&prefix, expert, proj)
    }

    fn resolve_expert_with_prefix(&self, prefix: &str, expert: usize, proj: &str) -> Result<ExpertSlice<'_>> {
        let per_exp = format!("{prefix}.{expert}.{proj}");
        if self.contains(&per_exp) {
            let (tm, bytes) = self.tensor_bytes(&per_exp)?;
            if tm.shape.len() != 2 {
                bail!("{per_exp}: expected 2D shape, got {:?}", tm.shape);
            }
            let trellis = tm.trellis_meta().cloned();
            let k2 = trellis.as_ref().map(|t| t.k2);
            return Ok(ExpertSlice {
                dtype: tm.dtype,
                rows: tm.shape[0],
                cols: tm.shape[1],
                k2,
                trellis,
                int4: tm.int4_meta().cloned(),
                data: bytes,
            });
        }

        let stacked = format!("{prefix}.{proj}");
        let (tm, bytes) = self.tensor_bytes(&stacked)?;
        if tm.shape.len() != 3 {
            bail!("{stacked}: expected 3D shape [E, N, K], got {:?}", tm.shape);
        }
        let (num_exp, rows, cols) = (tm.shape[0], tm.shape[1], tm.shape[2]);
        if expert >= num_exp {
            bail!("{stacked}: expert {expert} >= {num_exp}");
        }

        match tm.dtype {
            DType::Trellis => {
                let tmeta = tm
                    .trellis_meta()
                    .context("TRELLIS tensor missing trellis meta")?
                    .clone();
                if let Some(ref k2s) = tmeta.k2_per_expert {
                    if k2s.len() != num_exp {
                        bail!("{stacked}: k2_per_expert len {} != {num_exp}", k2s.len());
                    }
                    let mut off = 0usize;
                    for &k2_i in &k2s[..expert] {
                        let sz = TrellisMeta::matrix_nbytes(k2_i, rows, cols);
                        off += align64(sz as u64) as usize;
                    }
                    let k2_e = k2s[expert];
                    let sz = TrellisMeta::matrix_nbytes(k2_e, rows, cols);
                    return Ok(ExpertSlice {
                        dtype: tm.dtype,
                        rows,
                        cols,
                        k2: Some(k2_e),
                        trellis: Some(tmeta),
                        int4: None,
                        data: &bytes[off..off + sz],
                    });
                }
                let sz = TrellisMeta::matrix_nbytes(tmeta.k2, rows, cols);
                let stride = align64(sz as u64) as usize;
                let off = if stride * num_exp <= bytes.len() {
                    expert * stride
                } else {
                    expert * sz
                };
                Ok(ExpertSlice {
                    dtype: tm.dtype,
                    rows,
                    cols,
                    k2: Some(tmeta.k2),
                    trellis: Some(tmeta),
                    int4: None,
                    data: &bytes[off..off + sz],
                })
            }
            _ => {
                if bytes.len() % num_exp != 0 {
                    bail!("{stacked}: nbytes {} not divisible by {num_exp}", bytes.len());
                }
                let sz = bytes.len() / num_exp;
                let off = expert * sz;
                Ok(ExpertSlice {
                    dtype: tm.dtype,
                    rows,
                    cols,
                    k2: None,
                    trellis: None,
                    int4: tm.int4_meta().cloned(),
                    data: &bytes[off..off + sz],
                })
            }
        }
    }
}

/// Builder/writer for `Q4X` v1 files (used in tests and Rust conversion tools).
pub struct Q4xWriter {
    pub arch: String,
    pub profile: String,
    pub config: Option<serde_json::Value>,
    pub external_assets: Option<ExternalAssets>,
    pub metadata: BTreeMap<String, serde_json::Value>,
    entries: Vec<(String, DType, Vec<usize>, Option<TensorQuantMeta>, Vec<u8>)>,
}

impl Q4xWriter {
    pub fn new(arch: impl Into<String>, profile: impl Into<String>) -> Self {
        Self {
            arch: arch.into(),
            profile: profile.into(),
            config: None,
            external_assets: None,
            metadata: BTreeMap::new(),
            entries: Vec::new(),
        }
    }

    pub fn add_tensor(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        meta: Option<TensorQuantMeta>,
        data: Vec<u8>,
    ) {
        self.entries.push((name.into(), dtype, shape, meta, data));
    }

    pub fn write_to(&self, path: &Path) -> Result<()> {
        let mut tensors = BTreeMap::new();
        let mut cursor = 0u64;
        for (name, dtype, shape, meta, data) in &self.entries {
            let offset = align64(cursor);
            let nbytes = data.len() as u64;
            tensors.insert(
                name.clone(),
                TensorMeta {
                    dtype: *dtype,
                    shape: shape.clone(),
                    offset,
                    nbytes,
                    meta: meta.clone(),
                },
            );
            cursor = offset + nbytes;
        }
        let header = Q4xHeader {
            format: "q4x".to_string(),
            version: Q4X_VERSION,
            arch: self.arch.clone(),
            model_type: Some(self.arch.clone()),
            profile: self.profile.clone(),
            config: self.config.clone(),
            external_assets: self.external_assets.clone(),
            metadata: self.metadata.clone(),
            tensors,
        };
        let hdr_bytes = serde_json::to_vec(&header)?;
        let hdr_end = 16u64 + hdr_bytes.len() as u64;
        let data_base = align64(hdr_end);

        let file = File::create(path).with_context(|| format!("create Q4X {}", path.display()))?;
        let mut w = BufWriter::new(file);
        w.write_all(&Q4X_MAGIC)?;
        w.write_all(&Q4X_VERSION.to_le_bytes())?;
        w.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        w.write_all(&hdr_bytes)?;
        let pad0 = (data_base - hdr_end) as usize;
        if pad0 > 0 {
            w.write_all(&vec![0u8; pad0])?;
        }
        let mut written = 0u64;
        for (_, _, _, _, data) in &self.entries {
            let aligned = align64(written);
            if aligned > written {
                w.write_all(&vec![0u8; (aligned - written) as usize])?;
                written = aligned;
            }
            w.write_all(data)?;
            written += data.len() as u64;
        }
        w.flush()?;
        Ok(())
    }
}

/// Companion `expert-rank.json` produced by `@quant-lab` for 50/50 GPU0/GPU1 load balancing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpertRank {
    /// Per-layer expert ordering (hot -> cold) or per-layer routing counts.
    #[serde(default)]
    pub layers: Vec<Vec<usize>>,
    #[serde(default)]
    pub counts: Vec<Vec<u64>>,
}

impl ExpertRank {
    pub fn from_file(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path)
            .with_context(|| format!("read expert-rank {}", path.display()))?;
        serde_json::from_str(&s).context("parse expert-rank.json")
    }

    /// Partition `0..num_experts` into `(gpu0_experts, gpu1_experts)` using serpentine frequency balance.
    /// `gpu0_frac` controls the fraction of experts assigned to GPU0 (e.g. `0.48`).
    pub fn balanced_split(&self, layer: usize, num_experts: usize, gpu0_frac: f32) -> (Vec<usize>, Vec<usize>) {
        let target_g0 = ((num_experts as f32) * gpu0_frac).round() as usize;
        let order: Vec<usize> = if let Some(ord) = self.layers.get(layer) {
            ord.clone()
        } else if let Some(cnt) = self.counts.get(layer) {
            let mut idx: Vec<usize> = (0..num_experts).collect();
            idx.sort_by(|&a, &b| cnt.get(b).unwrap_or(&0).cmp(cnt.get(a).unwrap_or(&0)));
            idx
        } else {
            (0..num_experts).collect()
        };
        let mut g0 = Vec::with_capacity(target_g0);
        let mut g1 = Vec::with_capacity(num_experts - target_g0);
        // Greedy frequency balancing: alternate hottest experts into GPU0/GPU1 until GPU0 reaches quota.
        for (i, &e) in order.iter().enumerate() {
            let want_g0 = (i % 2 == 0 && g0.len() < target_g0) || g1.len() >= num_experts - target_g0;
            if want_g0 && g0.len() < target_g0 {
                g0.push(e);
            } else {
                g1.push(e);
            }
        }
        g0.sort_unstable();
        g1.sort_unstable();
        (g0, g1)
    }
}

/// Companion `draft_vocab_ids.json` produced by `@quant-lab` for HyperQwen 40K draft head.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(untagged)]
pub enum DraftVocabFile {
    Plain(Vec<u32>),
    Structured {
        token_ids: Vec<u32>,
        #[serde(default)]
        coverage: Option<f64>,
    },
}

impl DraftVocabFile {
    pub fn from_file(path: &Path) -> Result<Vec<u32>> {
        let s = std::fs::read_to_string(path)
            .with_context(|| format!("read draft_vocab_ids {}", path.display()))?;
        let parsed: Self = serde_json::from_str(&s).context("parse draft_vocab_ids.json")?;
        Ok(match parsed {
            Self::Plain(v) => v,
            Self::Structured { token_ids, .. } => token_ids,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_q4x_and_expert_resolution() {
        let dir = std::env::temp_dir().join(format!("q4x_fmt_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("mini.q4x");

        let mut w = Q4xWriter::new("qwen4_moe", "test_profile");
        // Dense BF16 tensor
        w.add_tensor("lm_head.weight", DType::BF16, vec![4, 8], None, vec![0xAB; 64]);
        // Stacked Q8_0 experts: 2 experts of [2, 32] -> 2 * (2 * 34) = 136 bytes
        let mut exp_bytes = vec![0x11u8; 68];
        exp_bytes.extend_from_slice(&[0x22u8; 68]);
        w.add_tensor(
            "model.language_model.layers.0.mlp.experts.down_proj",
            DType::Q8_0,
            vec![2, 2, 32],
            None,
            exp_bytes,
        );
        // Stacked mixed-bpw Trellis experts: 2 experts of [16, 16] with k2 = [8, 10]
        let sz0 = TrellisMeta::matrix_nbytes(8, 16, 16);
        let sz1 = TrellisMeta::matrix_nbytes(10, 16, 16);
        let pad0 = align64(sz0 as u64) as usize;
        let mut tbytes = vec![0x33u8; sz0];
        tbytes.resize(pad0, 0);
        tbytes.extend_from_slice(&vec![0x44u8; sz1]);
        let tmeta = TrellisMeta {
            k2: 8,
            k2_per_expert: Some(vec![8, 10]),
            codebook: TrellisCodebook::Mul1,
            layout: TrellisLayout::Exl3Gpu,
            tile_order: TrellisTileOrder::Exl3Tc,
            had_k: 128,
            had_n: 128,
        };
        w.add_tensor(
            "model.language_model.layers.1.mlp.experts.down_proj",
            DType::Trellis,
            vec![2, 16, 16],
            Some(TensorQuantMeta::Trellis(tmeta)),
            tbytes,
        );
        w.write_to(&path).unwrap();

        let f = Q4xFile::open(&path).unwrap();
        assert_eq!(f.header.arch, "qwen4_moe");
        let (tm, b) = f.tensor_bytes("lm_head.weight").unwrap();
        assert_eq!(tm.dtype, DType::BF16);
        assert_eq!(b.len(), 64);
        assert_eq!(b[0], 0xAB);

        let e0 = f.resolve_expert(0, 0, "down_proj").unwrap();
        let e1 = f.resolve_expert(0, 1, "down_proj").unwrap();
        assert_eq!(e0.data, &[0x11u8; 68]);
        assert_eq!(e1.data, &[0x22u8; 68]);

        let t0 = f.resolve_expert(1, 0, "down_proj").unwrap();
        let t1 = f.resolve_expert(1, 1, "down_proj").unwrap();
        assert_eq!(t0.k2, Some(8));
        assert_eq!(t1.k2, Some(10));
        assert_eq!(t0.data.len(), sz0);
        assert_eq!(t1.data.len(), sz1);
        assert!(t0.data.iter().all(|&x| x == 0x33));
        assert!(t1.data.iter().all(|&x| x == 0x44));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
