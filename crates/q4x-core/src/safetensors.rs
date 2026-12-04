//! Zero-copy `memmap2` reader for HF sharded and standalone `.safetensors` files.

use anyhow::{Context, Result, bail};
use half::{bf16, f16};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct StTensor {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub file: usize,
    pub start: usize,
    pub end: usize,
}

impl StTensor {
    pub fn nbytes(&self) -> usize {
        self.end - self.start
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

pub struct SafeTensors {
    pub files: Vec<PathBuf>,
    maps: Vec<Mmap>,
    pub tensors: HashMap<String, StTensor>,
}

impl SafeTensors {
    /// Open only the shards holding tensors whose names start with `prefix`.
    pub fn open_prefix(dir: &Path, prefix: &str) -> Result<Self> {
        let idx_path = dir.join("model.safetensors.index.json");
        let idx: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&idx_path).with_context(|| format!("read {}", idx_path.display()))?,
        )?;
        let wm = idx["weight_map"].as_object().context("weight_map")?;
        let names: Vec<&str> = wm
            .keys()
            .filter(|k| k.starts_with(prefix))
            .map(|s| s.as_str())
            .collect();
        if names.is_empty() {
            bail!("no tensors matching prefix {prefix:?} in {}", dir.display());
        }
        Self::open_selected(dir, &names)
    }

    /// Open a directory containing either `model.safetensors.index.json` or a single `model.safetensors`.
    /// If `wanted` is empty, opens all shards.
    pub fn open_selected(dir: &Path, wanted: &[&str]) -> Result<Self> {
        let idx_path = dir.join("model.safetensors.index.json");
        if !idx_path.exists() {
            let single = dir.join("model.safetensors");
            if single.exists() {
                return Self::open_file(&single);
            }
            bail!(
                "neither model.safetensors.index.json nor model.safetensors found in {}",
                dir.display()
            );
        }
        let idx: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&idx_path).with_context(|| format!("read {}", idx_path.display()))?,
        )?;
        let wm = idx["weight_map"].as_object().context("weight_map")?;
        let mut shard_names: Vec<String> = Vec::new();
        for (name, f) in wm {
            if wanted.is_empty() || wanted.contains(&name.as_str()) {
                let f = f.as_str().context("weight_map value not string")?.to_string();
                if !shard_names.contains(&f) {
                    shard_names.push(f);
                }
            }
        }
        let mut st = SafeTensors {
            files: Vec::new(),
            maps: Vec::new(),
            tensors: HashMap::new(),
        };
        for f in &shard_names {
            st.add_file(&dir.join(f))?;
        }
        Ok(st)
    }

    /// Open all shards in a HF checkpoint directory.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        Self::open_selected(dir, &[])
    }

    /// Open a single standalone `.safetensors` file.
    pub fn open_file(path: &Path) -> Result<Self> {
        let mut st = SafeTensors {
            files: Vec::new(),
            maps: Vec::new(),
            tensors: HashMap::new(),
        };
        st.add_file(path)?;
        Ok(st)
    }

    fn add_file(&mut self, path: &Path) -> Result<()> {
        let fi = self.files.len();
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let map = unsafe { Mmap::map(&file).with_context(|| format!("mmap {}", path.display()))? };
        if map.len() < 8 {
            bail!("safetensors file too short: {}", path.display());
        }
        let n = u64::from_le_bytes(map[..8].try_into()?) as usize;
        if 8 + n > map.len() {
            bail!("safetensors header exceeds file size: {}", path.display());
        }
        let hdr: serde_json::Value = serde_json::from_slice(&map[8..8 + n])
            .with_context(|| format!("parse safetensors header {}", path.display()))?;
        let obj = hdr.as_object().context("safetensors header not object")?;
        for (name, v) in obj {
            if name == "__metadata__" {
                continue;
            }
            let off = v["data_offsets"].as_array().context("data_offsets")?;
            let start = 8 + n + off[0].as_u64().context("offset[0]")? as usize;
            let end = 8 + n + off[1].as_u64().context("offset[1]")? as usize;
            if end < start || end > map.len() {
                bail!("{name}: invalid data_offsets [{start}, {end}) in {}", path.display());
            }
            let shape = v["shape"]
                .as_array()
                .context("shape")?
                .iter()
                .map(|d| d.as_u64().unwrap_or(0) as usize)
                .collect();
            let t = StTensor {
                dtype: v["dtype"].as_str().unwrap_or("").to_string(),
                shape,
                file: fi,
                start,
                end,
            };
            self.tensors.insert(name.clone(), t);
        }
        self.files.push(path.to_path_buf());
        self.maps.push(map);
        Ok(())
    }

    /// Issue `madvise(MADV_RANDOM)` on all mappings (recommended for scattered PLE / embed lookups).
    pub fn advise_random(&self) {
        for m in &self.maps {
            let _ = m.advise(memmap2::Advice::Random);
        }
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<&StTensor> {
        self.tensors
            .get(name)
            .with_context(|| format!("safetensors: missing tensor {name}"))
    }

    pub fn bytes(&self, t: &StTensor) -> &[u8] {
        &self.maps[t.file][t.start..t.end]
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<(&StTensor, &[u8])> {
        let t = self.get(name)?;
        Ok((t, self.bytes(t)))
    }

    /// Read an `I64` tensor as a `Vec<i64>`.
    pub fn read_i64_vec(&self, name: &str) -> Result<Vec<i64>> {
        let (t, raw) = self.tensor_bytes(name)?;
        if t.dtype != "I64" {
            bail!("{name}: expected I64, got {}", t.dtype);
        }
        Ok(raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Read a `BF16`, `F16`, or `F32` tensor into a `Vec<f32>`.
    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor_bytes(name)?;
        match t.dtype.as_str() {
            "F32" => Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()),
            "BF16" => Ok(raw
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            "F16" => Ok(raw
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()),
            other => bail!("{name}: cannot read dtype {other} as f32"),
        }
    }

    /// Read one BF16 row of length `cols` directly into `out`.
    pub fn read_bf16_row(&self, t: &StTensor, row: usize, cols: usize, out: &mut [f32]) -> Result<()> {
        if t.dtype != "BF16" {
            bail!("read_bf16_row: expected BF16, got {}", t.dtype);
        }
        let start = row * cols * 2;
        let end = start + cols * 2;
        let raw = self.bytes(t);
        if end > raw.len() || out.len() < cols {
            bail!("read_bf16_row: out of bounds row={row} cols={cols}");
        }
        for (dst, c) in out[..cols].iter_mut().zip(raw[start..end].chunks_exact(2)) {
            *dst = bf16::from_le_bytes([c[0], c[1]]).to_f32();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn roundtrip_single_safetensors() {
        let dir = std::env::temp_dir().join(format!("q4x_st_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("test.safetensors");
        let vals: [bf16; 4] = [
            bf16::from_f32(1.0),
            bf16::from_f32(-2.5),
            bf16::from_f32(3.25),
            bf16::from_f32(0.0),
        ];
        let hdr = serde_json::json!({
            "w": { "dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8] }
        });
        let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
        {
            let mut f = File::create(&path).unwrap();
            f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
            f.write_all(&hdr_bytes).unwrap();
            for v in vals {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
        let st = SafeTensors::open_file(&path).unwrap();
        let got = st.read_f32_vec("w").unwrap();
        assert_eq!(got, vec![1.0, -2.5, 3.25, 0.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
