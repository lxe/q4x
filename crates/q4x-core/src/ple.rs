//! PLE Host-RAM N-gram Gather Engine (`Qwen4MoeTextNGramEmbedding` exact port) +
//! zero-spawn persistent prefetch worker modeled on DSX `engram_gather.rs`.
//!
//! Qwen4-35B-A3B Layer 1 (`ple_layer_ids: [2]` -> 0-based layer `1`) has a 20.48B-param
//! (40.96 GB BF16) N-gram table sharded across 128 `[1,250,028, 128]` BF16 tensors in host RAM.
//! Each token hashes its 2-gram and 3-gram context across 16 heads (8 heads/order × 128 dim = 2048 dim = 4 KB/tok).

use crate::format::{DType, Q4xFile};
use crate::q8::dequantize_row_q8_0;
use crate::safetensors::{SafeTensors, StTensor};
use anyhow::{Context, Result, bail};
use half::bf16;
use rayon::prelude::*;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::time::{Duration, Instant};

#[cfg(unix)]
unsafe extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
}
#[cfg(unix)]
const MADV_WILLNEED: i32 = 3;
const PAGE_SIZE: usize = 4096;

/// Exact Qwen4 Layer-1 bigram/trigram hasher matching `Qwen4MoeTextNGramEmbedding`.
#[derive(Debug, Clone)]
pub struct PleHasher {
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
    pub eos_token_id: u32,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
}

impl PleHasher {
    pub fn new(
        layer_multipliers: Vec<u64>,
        head_offsets: Vec<u64>,
        head_vocab_sizes: Vec<u64>,
        eos_token_id: u32,
        ngram_size: usize,
        heads_per_ngram: usize,
    ) -> Result<Self> {
        let total_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
        if layer_multipliers.len() != ngram_size {
            bail!(
                "PLE layer_multipliers len {} != ngram_size {}",
                layer_multipliers.len(),
                ngram_size
            );
        }
        if head_offsets.len() != total_heads || head_vocab_sizes.len() != total_heads {
            bail!(
                "PLE offsets ({}) / vocab_sizes ({}) != total_heads ({})",
                head_offsets.len(),
                head_vocab_sizes.len(),
                total_heads
            );
        }
        for (h, &v) in head_vocab_sizes.iter().enumerate() {
            if v == 0 {
                bail!("PLE head {h} has vocab_size == 0");
            }
        }
        Ok(Self {
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
            eos_token_id,
            ngram_size,
            heads_per_ngram,
        })
    }

    pub fn total_heads(&self) -> usize {
        self.head_offsets.len()
    }

    /// Compute the 16 global table row indices for a single token with up to `ngram_size - 1`
    /// preceding tokens (`prev[0]` = token at `t-1`, `prev[1]` = token at `t-2`, etc.).
    /// Matches `Qwen4MoeTextNGramEmbedding._shift_right_ignore_eos` bit-for-bit:
    /// EOS cuts the n-gram window (any position at or before an EOS becomes `eos_token_id`).
    #[inline]
    pub fn hash_with_prev(&self, tok: u32, prev: &[Option<u32>], out: &mut [u64]) {
        debug_assert_eq!(out.len(), self.total_heads());
        let eos = self.eos_token_id as u64;
        let mut ctx = [eos; 8];
        debug_assert!(self.ngram_size <= ctx.len());
        ctx[0] = tok as u64;
        let mut cut = false;
        for s in 1..self.ngram_size {
            let tk = prev.get(s - 1).copied().flatten();
            match tk {
                Some(t) if !cut && t != self.eos_token_id => {
                    ctx[s] = t as u64;
                }
                _ => {
                    cut = true;
                    ctx[s] = eos;
                }
            }
        }
        for n in 2..=self.ngram_size {
            let mut mixed = ctx[0].wrapping_mul(self.layer_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.layer_multipliers[j]);
            }
            let base = (n - 2) * self.heads_per_ngram;
            for gi in 0..self.heads_per_ngram {
                let h = base + gi;
                out[h] = (mixed % self.head_vocab_sizes[h]) + self.head_offsets[h];
            }
        }
    }

    /// Fast 3-gram decode helper (`prev1` = `t-1`, `prev2` = `t-2`).
    pub fn hash_decode_step(&self, tok: u32, prev1: Option<u32>, prev2: Option<u32>) -> Vec<u64> {
        let mut out = vec![0u64; self.total_heads()];
        self.hash_with_prev(tok, &[prev1, prev2], &mut out);
        out
    }

    /// Hash an entire sequence `tokens` given `prev_ctx` (the up-to-`ngram_size-1` tokens immediately
    /// before `tokens[0]`, ordered chronologically oldest -> newest).
    /// Returns flat `[tokens.len() * total_heads()]` global row indices.
    pub fn hash_sequence(&self, tokens: &[u32], prev_ctx: &[u32]) -> Vec<u64> {
        let nh = self.total_heads();
        let mut out = vec![0u64; tokens.len() * nh];
        let ctx_len = self.ngram_size.saturating_sub(1);
        let mut history = Vec::with_capacity(ctx_len + tokens.len());
        if prev_ctx.len() >= ctx_len {
            history.extend_from_slice(&prev_ctx[prev_ctx.len() - ctx_len..]);
        } else {
            for _ in 0..(ctx_len - prev_ctx.len()) {
                history.push(self.eos_token_id);
            }
            history.extend_from_slice(prev_ctx);
        }
        history.extend_from_slice(tokens);

        let mut prev_buf = [None; 7];
        for (i, &tok) in tokens.iter().enumerate() {
            let p = ctx_len + i;
            for s in 1..self.ngram_size {
                prev_buf[s - 1] = Some(history[p - s]);
            }
            self.hash_with_prev(tok, &prev_buf[..ctx_len], &mut out[i * nh..(i + 1) * nh]);
        }
        out
    }
}

enum PleBacking {
    /// 128 sharded BF16 tensors mapped directly from HF safetensors (`ngram_embedding.shard_{0..127}.weight`).
    SafeTensorsShards {
        st: SafeTensors,
        shards: Vec<StTensor>,
        shard_row_starts: Vec<u64>,
        uniform_shard_rows: Option<u64>,
        head_dim: usize,
    },
    /// Monolithic BF16 or Q8_0 table inside a Q4X container.
    Q4xTable {
        file: Q4xFile,
        tensor_name: String,
        dtype: DType,
        row_bytes: usize,
    },
    /// In-memory BF16 table (unit tests / synthetic benchmarks).
    MemoryBf16 {
        data: Vec<u16>,
        head_dim: usize,
    },
}

/// Host-RAM N-gram embedding table for Layer 1 PLE (lossless BF16 or Q8_0).
pub struct PleTable {
    pub hasher: PleHasher,
    pub head_dim: usize,
    pub total_rows: u64,
    backing: PleBacking,
}

impl PleTable {
    /// Open Qwen4's 128 sharded BF16 PLE N-gram tables directly from the HF safetensors checkpoint directory.
    /// Zero-copy mmap with `MADV_RANDOM` so scattered 256 B reads do not thrash readahead.
    pub fn open_safetensors(
        dir: &Path,
        layer_idx: usize,
        eos_token_id: u32,
        ngram_size: usize,
        heads_per_ngram: usize,
        split_ngram_parts: usize,
    ) -> Result<Self> {
        let prefix = format!("model.language_model.layers.{layer_idx}.ple.ple_embedding.");
        let st = SafeTensors::open_prefix(dir, &prefix)?;
        st.advise_random();

        let mults: Vec<u64> = st
            .read_i64_vec(&format!("{prefix}layer_multipliers"))?
            .into_iter()
            .map(|v| v as u64)
            .collect();
        let offsets: Vec<u64> = st
            .read_i64_vec(&format!("{prefix}ngram_heads_offsets"))?
            .into_iter()
            .map(|v| v as u64)
            .collect();
        let vocabs: Vec<u64> = st
            .read_i64_vec(&format!("{prefix}ngram_heads_vocab_sizes"))?
            .into_iter()
            .map(|v| v as u64)
            .collect();

        let hasher = PleHasher::new(mults, offsets, vocabs, eos_token_id, ngram_size, heads_per_ngram)?;

        // Check for unsharded single tensor first, else load shard_0..shard_{N-1} in numeric order.
        let mut shards = Vec::with_capacity(split_ngram_parts);
        let mut shard_row_starts = Vec::with_capacity(split_ngram_parts + 1);
        let mut head_dim = 0usize;
        let mut total_rows = 0u64;
        shard_row_starts.push(0);

        let single_name = format!("{prefix}ngram_embedding.weight");
        if st.contains(&single_name) {
            let t = st.get(&single_name)?.clone();
            if t.dtype != "BF16" || t.shape.len() != 2 {
                bail!("{single_name}: expected 2D BF16, got {} {:?}", t.dtype, t.shape);
            }
            head_dim = t.shape[1];
            total_rows = t.shape[0] as u64;
            shard_row_starts.push(total_rows);
            shards.push(t);
        } else {
            for s in 0..split_ngram_parts {
                let name = format!("{prefix}ngram_embedding.shard_{s}.weight");
                let t = st.get(&name)?.clone();
                if t.dtype != "BF16" || t.shape.len() != 2 {
                    bail!("{name}: expected 2D BF16, got {} {:?}", t.dtype, t.shape);
                }
                if s == 0 {
                    head_dim = t.shape[1];
                } else if t.shape[1] != head_dim {
                    bail!("{name}: head_dim {} != {head_dim}", t.shape[1]);
                }
                total_rows += t.shape[0] as u64;
                shard_row_starts.push(total_rows);
                shards.push(t);
            }
        }

        let first_rows = shards.first().map(|s| s.shape[0] as u64).unwrap_or(0);
        let uniform = shards.iter().all(|s| s.shape[0] as u64 == first_rows);
        let uniform_shard_rows = if uniform && first_rows > 0 {
            Some(first_rows)
        } else {
            None
        };

        // Validate all head ranges stay inside table.
        for h in 0..hasher.total_heads() {
            let end = hasher.head_offsets[h] + hasher.head_vocab_sizes[h];
            if end > total_rows {
                bail!("PLE head {h} range ends at {end} > total_rows {total_rows}");
            }
        }

        Ok(Self {
            hasher,
            head_dim,
            total_rows,
            backing: PleBacking::SafeTensorsShards {
                st,
                shards,
                shard_row_starts,
                uniform_shard_rows,
                head_dim,
            },
        })
    }

    /// Open a monolithic BF16 or Q8_0 PLE table stored inside a `Q4X` file.
    pub fn open_q4x(
        path: &Path,
        layer_idx: usize,
        eos_token_id: u32,
        ngram_size: usize,
        heads_per_ngram: usize,
    ) -> Result<Self> {
        let file = Q4xFile::open(path)?;
        let prefix = format!("model.language_model.layers.{layer_idx}.ple.ple_embedding.");
        let read_i64 = |name: &str| -> Result<Vec<u64>> {
            let (tm, bytes) = file.tensor_bytes(name)?;
            if tm.dtype != DType::I64 {
                bail!("{name}: expected I64, got {:?}", tm.dtype);
            }
            Ok(bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()) as u64)
                .collect())
        };
        let mults = read_i64(&format!("{prefix}layer_multipliers"))?;
        let offsets = read_i64(&format!("{prefix}ngram_heads_offsets"))?;
        let vocabs = read_i64(&format!("{prefix}ngram_heads_vocab_sizes"))?;
        let hasher = PleHasher::new(mults, offsets, vocabs, eos_token_id, ngram_size, heads_per_ngram)?;

        let tensor_name = format!("{prefix}ngram_embedding.weight");
        let tm = file.meta(&tensor_name)?;
        if tm.shape.len() != 2 {
            bail!("{tensor_name}: expected 2D, got {:?}", tm.shape);
        }
        let total_rows = tm.shape[0] as u64;
        let head_dim = tm.shape[1];
        let dtype = tm.dtype;
        let row_bytes = match dtype {
            DType::BF16 => head_dim * 2,
            DType::Q8_0 => (head_dim / 32) * 34,
            other => bail!("{tensor_name}: unsupported PLE dtype {other:?}"),
        };

        Ok(Self {
            hasher,
            head_dim,
            total_rows,
            backing: PleBacking::Q4xTable {
                file,
                tensor_name,
                dtype,
                row_bytes,
            },
        })
    }

    /// Create an in-memory BF16 PLE table (for unit tests).
    pub fn from_bf16_memory(hasher: PleHasher, data: Vec<u16>, head_dim: usize) -> Result<Self> {
        if head_dim == 0 || data.len() % head_dim != 0 {
            bail!("invalid in-memory PLE table size {} for head_dim {head_dim}", data.len());
        }
        let total_rows = (data.len() / head_dim) as u64;
        Ok(Self {
            hasher,
            head_dim,
            total_rows,
            backing: PleBacking::MemoryBf16 {
                data,
                head_dim,
            },
        })
    }

    pub fn embed_dim(&self) -> usize {
        self.hasher.total_heads() * self.head_dim
    }

    /// Return the raw byte slice for `global_row` (256 B for BF16 head_dim=128).
    #[inline]
    pub fn row_bytes(&self, global_row: u64) -> &[u8] {
        match &self.backing {
            PleBacking::SafeTensorsShards {
                st,
                shards,
                shard_row_starts,
                uniform_shard_rows,
                head_dim,
            } => {
                let (si, local) = if let Some(u) = uniform_shard_rows {
                    ((global_row / u) as usize, (global_row % u) as usize)
                } else {
                    let si = shard_row_starts
                        .partition_point(|&start| start <= global_row)
                        .saturating_sub(1);
                    (si, (global_row - shard_row_starts[si]) as usize)
                };
                let rb = head_dim * 2;
                let raw = st.bytes(&shards[si]);
                &raw[local * rb..(local + 1) * rb]
            }
            PleBacking::Q4xTable {
                file,
                tensor_name,
                row_bytes,
                ..
            } => {
                let (_, raw) = file.tensor_bytes(tensor_name).unwrap();
                let off = (global_row as usize) * (*row_bytes);
                &raw[off..off + *row_bytes]
            }
            PleBacking::MemoryBf16 { data, head_dim, .. } => {
                let bytes: &[u8] = bytemuck::cast_slice(data);
                let rb = head_dim * 2;
                let off = (global_row as usize) * rb;
                &bytes[off..off + rb]
            }
        }
    }

    /// Copy one row into `out_bf16` (`len == self.head_dim`) as raw `u16` BF16 bits.
    #[inline]
    pub fn read_row_bf16(&self, global_row: u64, out_bf16: &mut [u16]) {
        debug_assert_eq!(out_bf16.len(), self.head_dim);
        match &self.backing {
            PleBacking::SafeTensorsShards { .. } | PleBacking::MemoryBf16 { .. } => {
                let src = self.row_bytes(global_row);
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(out_bf16);
                dst_bytes.copy_from_slice(src);
            }
            PleBacking::Q4xTable { dtype: DType::BF16, .. } => {
                let src = self.row_bytes(global_row);
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(out_bf16);
                dst_bytes.copy_from_slice(src);
            }
            PleBacking::Q4xTable { dtype: DType::Q8_0, .. } => {
                let mut tmp = vec![0f32; self.head_dim];
                dequantize_row_q8_0(self.row_bytes(global_row), &mut tmp);
                for (d, &v) in out_bf16.iter_mut().zip(&tmp) {
                    *d = bf16::from_f32(v).to_bits();
                }
            }
            _ => unreachable!(),
        }
    }

    /// Decode one row into `out_f32` (`len == self.head_dim`).
    #[inline]
    pub fn read_row_f32(&self, global_row: u64, out_f32: &mut [f32]) {
        debug_assert_eq!(out_f32.len(), self.head_dim);
        match &self.backing {
            PleBacking::Q4xTable { dtype: DType::Q8_0, .. } => {
                dequantize_row_q8_0(self.row_bytes(global_row), out_f32);
            }
            _ => {
                let src = self.row_bytes(global_row);
                for (d, c) in out_f32.iter_mut().zip(src.chunks_exact(2)) {
                    *d = bf16::from_le_bytes([c[0], c[1]]).to_f32();
                }
            }
        }
    }

    /// Gather 16 heads (4 KB BF16) for a single token given its precomputed `row_ids`.
    pub fn gather_token_bf16(&self, row_ids: &[u64], out_bf16: &mut [u16]) {
        debug_assert_eq!(row_ids.len(), self.hasher.total_heads());
        debug_assert_eq!(out_bf16.len(), self.embed_dim());
        let hd = self.head_dim;
        for (h, &r) in row_ids.iter().enumerate() {
            self.read_row_bf16(r, &mut out_bf16[h * hd..(h + 1) * hd]);
        }
    }

    /// Gather 16 heads (f32) for a single token given its precomputed `row_ids`.
    pub fn gather_token_f32(&self, row_ids: &[u64], out_f32: &mut [f32]) {
        debug_assert_eq!(row_ids.len(), self.hasher.total_heads());
        debug_assert_eq!(out_f32.len(), self.embed_dim());
        let hd = self.head_dim;
        for (h, &r) in row_ids.iter().enumerate() {
            self.read_row_f32(r, &mut out_f32[h * hd..(h + 1) * hd]);
        }
    }

    /// Gather a batch of tokens (`[tokens.len(), embed_dim]`) into raw BF16.
    pub fn gather_batch_bf16(&self, tokens: &[u32], prev_ctx: &[u32], out_bf16: &mut [u16]) {
        let nh = self.hasher.total_heads();
        let ed = self.embed_dim();
        assert_eq!(out_bf16.len(), tokens.len() * ed);
        let row_ids = self.hasher.hash_sequence(tokens, prev_ctx);
        if tokens.len() >= 16 {
            out_bf16
                .par_chunks_exact_mut(ed)
                .enumerate()
                .for_each(|(i, dst)| {
                    self.gather_token_bf16(&row_ids[i * nh..(i + 1) * nh], dst);
                });
        } else {
            for (i, dst) in out_bf16.chunks_exact_mut(ed).enumerate() {
                self.gather_token_bf16(&row_ids[i * nh..(i + 1) * nh], dst);
            }
        }
    }

    /// Gather a batch of tokens (`[tokens.len(), embed_dim]`) into F32.
    pub fn gather_batch_f32(&self, tokens: &[u32], prev_ctx: &[u32], out_f32: &mut [f32]) {
        let nh = self.hasher.total_heads();
        let ed = self.embed_dim();
        assert_eq!(out_f32.len(), tokens.len() * ed);
        let row_ids = self.hasher.hash_sequence(tokens, prev_ctx);
        if tokens.len() >= 16 {
            out_f32
                .par_chunks_exact_mut(ed)
                .enumerate()
                .for_each(|(i, dst)| {
                    self.gather_token_f32(&row_ids[i * nh..(i + 1) * nh], dst);
                });
        } else {
            for (i, dst) in out_f32.chunks_exact_mut(ed).enumerate() {
                self.gather_token_f32(&row_ids[i * nh..(i + 1) * nh], dst);
            }
        }
    }
}

// ---------------- Persistent Zero-Spawn Async Prefetcher (DSX `engram_gather.rs`) ----------------

const MAX_PREFETCH_TOKENS: usize = 16;
const MAX_PREFETCH_ROWS: usize = MAX_PREFETCH_TOKENS * 16; // 256 rows max per verify batch

struct PrefetchShared {
    table: Arc<PleTable>,
    generation: AtomicU64,
    active_rows: AtomicUsize,
    rows: Vec<AtomicU64>,
    next: AtomicUsize,
    done: AtomicUsize,
    willneed: bool,
    stop: AtomicBool,
    // Output buffer: [MAX_PREFETCH_ROWS * head_dim] raw BF16 u16 values
    out_ptr: usize,
    out_cap_u16: usize,
}

/// Zero-spawn persistent host-RAM PLE prefetcher.
/// Call `publish_decode` (or `publish_batch`) before Layer 0 starts; workers gather the 4 KB/tok
/// BF16 rows in parallel while GPU0 runs Layer 0, so `wait_bf16()` before Layer 1 returns in ~0 µs.
pub struct PlePrefetcher {
    sh: Arc<PrefetchShared>,
    // Owned backing buffer keeping `sh.out_ptr` valid for the lifetime of `PlePrefetcher`.
    _buf: Box<[u16]>,
    threads: Vec<std::thread::JoinHandle<()>>,
    last_tokens: usize,
}

impl PlePrefetcher {
    pub fn new(table: Arc<PleTable>, num_workers: usize) -> Result<Self> {
        let nw = num_workers.max(1).min(8);
        let hd = table.head_dim;
        let out_cap_u16 = MAX_PREFETCH_ROWS * hd;
        let mut buf = vec![0u16; out_cap_u16].into_boxed_slice();
        let out_ptr = buf.as_mut_ptr() as usize;

        let sh = Arc::new(PrefetchShared {
            table,
            generation: AtomicU64::new(0),
            active_rows: AtomicUsize::new(0),
            rows: (0..MAX_PREFETCH_ROWS).map(|_| AtomicU64::new(0)).collect(),
            next: AtomicUsize::new(usize::MAX),
            done: AtomicUsize::new(0),
            willneed: std::env::var("Q4X_PLE_WILLNEED").map_or(true, |v| v != "0"),
            stop: AtomicBool::new(false),
            out_ptr,
            out_cap_u16,
        });

        let mut threads = Vec::with_capacity(nw);
        for w in 0..nw {
            let sh_c = sh.clone();
            let handle = std::thread::Builder::new()
                .name(format!("ple-gather-{w}"))
                .spawn(move || prefetch_worker(&sh_c, w, nw))
                .context("spawn ple-gather worker")?;
            threads.push(handle);
        }

        Ok(Self {
            sh,
            _buf: buf,
            threads,
            last_tokens: 0,
        })
    }

    /// Publish a single M=1 decode token's PLE lookup before Layer 0.
    pub fn publish_decode(&mut self, tok: u32, prev1: Option<u32>, prev2: Option<u32>) {
        let ids = self.sh.table.hasher.hash_decode_step(tok, prev1, prev2);
        self.publish_row_ids(&ids, 1);
    }

    /// Publish a verify batch (`M <= 16`) before Layer 0.
    pub fn publish_batch(&mut self, tokens: &[u32], prev_ctx: &[u32]) -> Result<()> {
        if tokens.len() > MAX_PREFETCH_TOKENS {
            bail!(
                "PlePrefetcher batch {} exceeds MAX_PREFETCH_TOKENS ({MAX_PREFETCH_TOKENS}); use PleTable::gather_batch_bf16 for prefill",
                tokens.len()
            );
        }
        let ids = self.sh.table.hasher.hash_sequence(tokens, prev_ctx);
        self.publish_row_ids(&ids, tokens.len());
        Ok(())
    }

    fn publish_row_ids(&mut self, row_ids: &[u64], num_tokens: usize) {
        let sh = &*self.sh;
        let n = row_ids.len();
        sh.done.store(0, Relaxed);
        sh.active_rows.store(n, Relaxed);
        for (i, &r) in row_ids.iter().enumerate() {
            sh.rows[i].store(r, Relaxed);
        }
        sh.next.store(0, Release);
        sh.generation.fetch_add(1, Release);
        for t in &self.threads {
            t.thread().unpark();
        }
        self.last_tokens = num_tokens;
    }

    /// Wait until all published rows are gathered, returning the contiguous `[M * embed_dim]` BF16 slice.
    pub fn wait_bf16(&self) -> Result<&[u16]> {
        let sh = &*self.sh;
        let target = sh.active_rows.load(Relaxed);
        let t0 = Instant::now();
        while sh.done.load(Acquire) < target {
            std::hint::spin_loop();
            if t0.elapsed() > Duration::from_secs(10) {
                bail!("PlePrefetcher timeout waiting for {target} rows");
            }
        }
        let len = self.last_tokens * sh.table.embed_dim();
        Ok(&self._buf[..len])
    }

    /// Wait and convert gathered BF16 slice into F32.
    pub fn wait_f32(&self) -> Result<Vec<f32>> {
        let bf = self.wait_bf16()?;
        Ok(bf.iter().map(|&bits| bf16::from_bits(bits).to_f32()).collect())
    }
}

impl Drop for PlePrefetcher {
    fn drop(&mut self) {
        self.sh.stop.store(true, Release);
        for t in self.threads.drain(..) {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

#[cfg(unix)]
fn advise_willneed(bytes: &[u8]) {
    let a = bytes.as_ptr() as usize & !(PAGE_SIZE - 1);
    let e = (bytes.as_ptr() as usize + bytes.len()).div_ceil(PAGE_SIZE) * PAGE_SIZE;
    unsafe {
        madvise(a as *mut std::ffi::c_void, e - a, MADV_WILLNEED);
    }
}

#[cfg(not(unix))]
fn advise_willneed(_bytes: &[u8]) {}

fn prefetch_worker(sh: &PrefetchShared, w: usize, nw: usize) {
    let hd = sh.table.head_dim;
    let out = unsafe { std::slice::from_raw_parts_mut(sh.out_ptr as *mut u16, sh.out_cap_u16) };
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        loop {
            if sh.stop.load(Acquire) {
                return;
            }
            let g = sh.generation.load(Acquire);
            if g != seen {
                seen = g;
                break;
            }
            if spins < 4096 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::park_timeout(Duration::from_millis(20));
            }
        }
        let n = sh.active_rows.load(Acquire);
        if sh.willneed {
            for i in (w..n).step_by(nw) {
                let r = sh.rows[i].load(Relaxed);
                advise_willneed(sh.table.row_bytes(r));
            }
        }
        loop {
            let i = sh.next.fetch_add(1, AcqRel);
            if i >= n {
                break;
            }
            let r = sh.rows[i].load(Relaxed);
            sh.table.read_row_bf16(r, &mut out[i * hd..(i + 1) * hd]);
            sh.done.fetch_add(1, Release);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_hasher() -> PleHasher {
        PleHasher::new(
            vec![23703573157769, 20109073645365, 8052911324071],
            (0..16).map(|h| h * 100).collect(),
            vec![100; 16],
            248044,
            3,
            8,
        )
        .unwrap()
    }

    #[test]
    fn test_ple_hash_eos_boundary() {
        let h = sample_hasher();
        // Sequence: [10, 248044 (EOS), 20, 30]
        let seq = [10u32, 248044, 20, 30];
        let ids = h.hash_sequence(&seq, &[]);
        // Position 2 (tok=20): prev1 = EOS -> both prev1 and prev2 are EOS!
        let pos2 = &ids[2 * 16..3 * 16];
        let pos2_dec = h.hash_decode_step(20, Some(248044), Some(10));
        assert_eq!(pos2, pos2_dec.as_slice());
        // Position 3 (tok=30): prev1 = 20, prev2 = EOS -> prev2 becomes EOS!
        let pos3 = &ids[3 * 16..4 * 16];
        let pos3_dec = h.hash_decode_step(30, Some(20), Some(248044));
        assert_eq!(pos3, pos3_dec.as_slice());
        // Position 0 (tok=10): no prev -> prev1=EOS, prev2=EOS!
        let pos0 = &ids[0..16];
        let pos0_dec = h.hash_decode_step(10, None, None);
        assert_eq!(pos0, pos0_dec.as_slice());
    }

    #[test]
    fn test_ple_prefetcher_matches_sync_gather() {
        let h = sample_hasher();
        let head_dim = 16;
        let total_rows = 1600;
        let mut data = vec![0u16; total_rows * head_dim];
        for r in 0..total_rows {
            for d in 0..head_dim {
                data[r * head_dim + d] = bf16::from_f32(((r * 17 + d) % 97) as f32 * 0.125).to_bits();
            }
        }
        let table = Arc::new(PleTable::from_bf16_memory(h, data, head_dim).unwrap());
        let mut prefetcher = PlePrefetcher::new(table.clone(), 2).unwrap();

        let tokens = [42u32, 1337, 9999, 248044, 7];
        let mut sync_out = vec![0u16; tokens.len() * table.embed_dim()];
        table.gather_batch_bf16(&tokens, &[], &mut sync_out);

        prefetcher.publish_batch(&tokens, &[]).unwrap();
        let async_out = prefetcher.wait_bf16().unwrap();
        assert_eq!(async_out, sync_out.as_slice());

        // Also test single decode step
        prefetcher.publish_decode(7, Some(248044), Some(9999));
        let dec_out = prefetcher.wait_bf16().unwrap();
        assert_eq!(dec_out, &sync_out[4 * table.embed_dim()..5 * table.embed_dim()]);
    }
}
