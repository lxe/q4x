//! Exact BF16 teacher evaluation (`q4x eval --teacher teacher_eval.bin --per-pos out.tsv`).
//!
//! Reads `@probe-teacher`'s `Q4XTEVAL` v1 binary format:
//! - Header (32 B): `magic="Q4XTEVAL"`, `version=1u32`, `num_seqs: u32`, `topk: u32`,
//!   `vocab_size: u32`, `flags: u32`, `reserved: u32`
//! - Sequence table (`num_seqs` × 40 B): `name: [u8; 16]`, `seq_len: u32`, `reserved: u32`,
//!   `tok_offset: u64`, `data_offset: u64`
//! - At `tok_offset`: `[L_i] u32` input token IDs
//! - At `data_offset`: `[(L_i - 1) * topk] u32` top-k token IDs (col 0 = teacher top-1),
//!   immediately followed by `[(L_i - 1) * topk] f32` exact `log_softmax(bf16_logits.float())` values.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

use crate::engine::InferenceEngine;

pub const TEACHER_EVAL_MAGIC: &[u8; 8] = b"Q4XTEVAL";

#[derive(Debug, Clone)]
pub struct TeacherSequence {
    pub name: String,
    pub tokens: Vec<u32>,
    /// Row-major `[(tokens.len() - 1) * topk]` top-k token IDs (descending log-prob; col 0 = teacher top-1).
    pub topk_ids: Vec<u32>,
    /// Row-major `[(tokens.len() - 1) * topk]` exact BF16 teacher log-probabilities.
    pub topk_logprobs: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct TeacherEvalSet {
    pub version: u32,
    pub topk: usize,
    pub vocab_size: usize,
    pub flags: u32,
    pub sequences: Vec<TeacherSequence>,
}

impl TeacherEvalSet {
    /// Load a `Q4XTEVAL` v1 binary file (`teacher_eval.bin`).
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read teacher eval file {}", path.display()))?;
        Self::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < 32 {
            bail!("teacher_eval.bin too short ({} bytes)", bytes.len());
        }
        if &bytes[0..8] != TEACHER_EVAL_MAGIC {
            bail!(
                "invalid teacher_eval magic {:?}, expected {:?}",
                &bytes[0..8],
                TEACHER_EVAL_MAGIC
            );
        }
        let rd_u32 = |off: usize| u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap());
        let rd_u64 = |off: usize| u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap());

        let version = rd_u32(8);
        if version != 1 {
            bail!("unsupported teacher_eval version {version}");
        }
        let num_seqs = rd_u32(12) as usize;
        let topk = rd_u32(16) as usize;
        let vocab_size = rd_u32(20) as usize;
        let flags = rd_u32(24);
        let _reserved = rd_u32(28);

        let table_end = 32usize
            .checked_add(num_seqs.checked_mul(40).context("seq table overflow")?)
            .context("seq table overflow")?;
        if bytes.len() < table_end {
            bail!("teacher_eval.bin truncated in sequence table");
        }

        let mut sequences = Vec::with_capacity(num_seqs);
        for s in 0..num_seqs {
            let base = 32 + s * 40;
            let raw_name = &bytes[base..base + 16];
            let name_len = raw_name.iter().position(|&b| b == 0).unwrap_or(16);
            let name = String::from_utf8_lossy(&raw_name[..name_len]).into_owned();
            let seq_len = rd_u32(base + 16) as usize;
            let tok_offset = rd_u64(base + 24) as usize;
            let data_offset = rd_u64(base + 32) as usize;

            if seq_len < 2 {
                bail!("sequence {name:?} has seq_len {seq_len} < 2");
            }
            let scored = seq_len - 1;
            let tok_bytes = seq_len * 4;
            let id_count = scored * topk;
            let id_bytes = id_count * 4;
            let lp_bytes = id_count * 4;

            if tok_offset + tok_bytes > bytes.len() {
                bail!("sequence {name:?} tokens out of bounds");
            }
            if data_offset + id_bytes + lp_bytes > bytes.len() {
                bail!("sequence {name:?} topk data out of bounds");
            }

            let tokens: Vec<u32> = bytes[tok_offset..tok_offset + tok_bytes]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            let topk_ids: Vec<u32> = bytes[data_offset..data_offset + id_bytes]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            let lp_start = data_offset + id_bytes;
            let topk_logprobs: Vec<f32> = bytes[lp_start..lp_start + lp_bytes]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();

            sequences.push(TeacherSequence {
                name,
                tokens,
                topk_ids,
                topk_logprobs,
            });
        }

        Ok(Self {
            version,
            topk,
            vocab_size,
            flags,
            sequences,
        })
    }

    /// Serialize into canonical `Q4XTEVAL` v1 binary bytes (used for tests & fixture tooling).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(TEACHER_EVAL_MAGIC);
        out.extend_from_slice(&self.version.to_le_bytes());
        out.extend_from_slice(&(self.sequences.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.topk as u32).to_le_bytes());
        out.extend_from_slice(&(self.vocab_size as u32).to_le_bytes());
        out.extend_from_slice(&self.flags.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());

        let header_and_table = 32 + self.sequences.len() * 40;
        let mut cur_offset = header_and_table as u64;
        let mut offsets = Vec::with_capacity(self.sequences.len());
        for seq in &self.sequences {
            let tok_off = cur_offset;
            cur_offset += (seq.tokens.len() * 4) as u64;
            let data_off = cur_offset;
            let scored = seq.tokens.len().saturating_sub(1);
            cur_offset += (scored * self.topk * 8) as u64;
            offsets.push((tok_off, data_off));
        }

        for (seq, &(tok_off, data_off)) in self.sequences.iter().zip(&offsets) {
            let mut name_buf = [0u8; 16];
            let nb = seq.name.as_bytes();
            let copy_len = nb.len().min(16);
            name_buf[..copy_len].copy_from_slice(&nb[..copy_len]);
            out.extend_from_slice(&name_buf);
            out.extend_from_slice(&(seq.tokens.len() as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&tok_off.to_le_bytes());
            out.extend_from_slice(&data_off.to_le_bytes());
        }

        for seq in &self.sequences {
            for &t in &seq.tokens {
                out.extend_from_slice(&t.to_le_bytes());
            }
            for &id in &seq.topk_ids {
                out.extend_from_slice(&id.to_le_bytes());
            }
            for &lp in &seq.topk_logprobs {
                out.extend_from_slice(&lp.to_le_bytes());
            }
        }
        out
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerSeqEval {
    pub name: String,
    pub positions: usize,
    pub mean_kl: f64,
    pub mean_nll: f64,
    pub ppl: f64,
    pub top1_agree: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub positions: usize,
    pub topk: usize,
    pub mean_kl: f64,
    pub mean_nll: f64,
    pub ppl: f64,
    pub top1_agree: f64,
    pub elapsed_s: f64,
    pub tok_per_sec: f64,
    pub sequences: Vec<PerSeqEval>,
}

/// Compute `log_softmax` denominator `log_sum_exp(logits)` and `argmax(logits)` in f64 precision.
pub fn log_sum_exp_and_argmax(logits: &[f32]) -> (f64, u32) {
    let mut mx = f32::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_nan() && v > mx {
            mx = v;
            argmax = i;
        }
    }
    let mx64 = mx as f64;
    let sum_exp: f64 = logits
        .iter()
        .map(|&v| if v.is_nan() { 0.0 } else { (v as f64 - mx64).exp() })
        .sum();
    (mx64 + sum_exp.ln(), argmax as u32)
}

/// Evaluate `engine` against `eval_set`, optionally writing per-position metrics to `per_pos_tsv`.
pub fn run_eval<E: InferenceEngine>(
    engine: &mut E,
    eval_set: &TeacherEvalSet,
    per_pos_tsv: Option<&Path>,
    max_seqs: Option<usize>,
) -> Result<EvalReport> {
    let mut tsv: Option<BufWriter<File>> = match per_pos_tsv {
        Some(p) => {
            let mut w = BufWriter::new(
                File::create(p).with_context(|| format!("failed to create {}", p.display()))?,
            );
            writeln!(
                w,
                "seq\tpos\ttarget_id\tnll\tkl\ttop1_agree\tstudent_top1\tteacher_top1"
            )?;
            Some(w)
        }
        None => None,
    };

    let t0 = Instant::now();
    let topk = eval_set.topk;
    let mut total_kl = 0.0f64;
    let mut total_nll = 0.0f64;
    let mut total_agree = 0usize;
    let mut total_pos = 0usize;
    let mut seq_reports = Vec::new();

    let n_seqs = max_seqs
        .map(|m| m.min(eval_set.sequences.len()))
        .unwrap_or(eval_set.sequences.len());

    for seq in &eval_set.sequences[..n_seqs] {
        let scored = seq.tokens.len() - 1;
        let input_tokens = &seq.tokens[..scored];
        let mut seq_kl = 0.0f64;
        let mut seq_nll = 0.0f64;
        let mut seq_agree = 0usize;

        engine.eval_logits_cb(input_tokens, &mut |pos, logits| {
            let target = seq.tokens[pos + 1] as usize;
            let (lse, student_top1) = log_sum_exp_and_argmax(logits);
            let log_q = |idx: usize| -> f64 {
                if idx < logits.len() {
                    logits[idx] as f64 - lse
                } else {
                    -100.0
                }
            };

            let nll = -log_q(target);
            let row = pos * topk;
            let tids = &seq.topk_ids[row..row + topk];
            let tlps = &seq.topk_logprobs[row..row + topk];

            // KL(teacher || student) over the teacher's top-K support.
            let mut kl = 0.0f64;
            for (&tid, &tlp) in tids.iter().zip(tlps.iter()) {
                let lt = tlp as f64;
                if lt.is_finite() {
                    let pt = lt.exp();
                    kl += pt * (lt - log_q(tid as usize));
                }
            }
            let teacher_top1 = tids[0];
            let agree = usize::from(student_top1 == teacher_top1);

            seq_kl += kl;
            seq_nll += nll;
            seq_agree += agree;

            if let Some(w) = tsv.as_mut() {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{:.6}\t{:.6}\t{}\t{}\t{}",
                    seq.name, pos, target, nll, kl, agree, student_top1, teacher_top1
                )?;
            }
            Ok(())
        })?;

        total_kl += seq_kl;
        total_nll += seq_nll;
        total_agree += seq_agree;
        total_pos += scored;

        let mean_nll = seq_nll / scored as f64;
        seq_reports.push(PerSeqEval {
            name: seq.name.clone(),
            positions: scored,
            mean_kl: seq_kl / scored as f64,
            mean_nll,
            ppl: mean_nll.exp(),
            top1_agree: seq_agree as f64 / scored as f64,
        });
    }

    if let Some(mut w) = tsv {
        w.flush()?;
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let mean_nll = if total_pos > 0 {
        total_nll / total_pos as f64
    } else {
        0.0
    };
    let mean_kl = if total_pos > 0 {
        total_kl / total_pos as f64
    } else {
        0.0
    };
    let top1_agree = if total_pos > 0 {
        total_agree as f64 / total_pos as f64
    } else {
        0.0
    };

    Ok(EvalReport {
        positions: total_pos,
        topk,
        mean_kl,
        mean_nll,
        ppl: mean_nll.exp(),
        top1_agree,
        elapsed_s,
        tok_per_sec: if elapsed_s > 0.0 {
            total_pos as f64 / elapsed_s
        } else {
            0.0
        },
        sequences: seq_reports,
    })
}

/// Build a synthetic self-consistent `TeacherEvalSet` from an engine (for mock testing).
pub fn build_teacher_from_engine<E: InferenceEngine>(
    engine: &mut E,
    sequences: &[(&str, Vec<u32>)],
    topk: usize,
) -> Result<TeacherEvalSet> {
    let vocab_size = engine.vocab_size();
    let mut out_seqs = Vec::with_capacity(sequences.len());
    for (name, tokens) in sequences {
        let scored = tokens.len() - 1;
        let mut topk_ids = Vec::with_capacity(scored * topk);
        let mut topk_logprobs = Vec::with_capacity(scored * topk);
        engine.eval_logits_cb(&tokens[..scored], &mut |_pos, logits| {
            let (lse, _) = log_sum_exp_and_argmax(logits);
            let mut pairs: Vec<(u32, f32)> = logits
                .iter()
                .enumerate()
                .map(|(i, &v)| (i as u32, (v as f64 - lse) as f32))
                .collect();
            let k = topk.min(pairs.len());
            pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
            pairs[..k].sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            for &(id, lp) in &pairs[..k] {
                topk_ids.push(id);
                topk_logprobs.push(lp);
            }
            Ok(())
        })?;
        out_seqs.push(TeacherSequence {
            name: (*name).to_string(),
            tokens: tokens.clone(),
            topk_ids,
            topk_logprobs,
        });
    }
    Ok(TeacherEvalSet {
        version: 1,
        topk,
        vocab_size,
        flags: 0,
        sequences: out_seqs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mock::{MockEngine, MockEngineConfig};

    #[test]
    fn teacher_eval_roundtrip_and_zero_kl_against_self() {
        let mut teacher_eng = MockEngine::new(MockEngineConfig {
            vocab_size: 256,
            ..Default::default()
        });
        let seqs = vec![
            ("code_0", (10u32..42).collect::<Vec<_>>()),
            ("math_1", (50u32..75).collect::<Vec<_>>()),
        ];
        let eval_set = build_teacher_from_engine(&mut teacher_eng, &seqs, 32).unwrap();
        let raw = eval_set.to_bytes();
        let reloaded = TeacherEvalSet::from_bytes(&raw).unwrap();
        assert_eq!(reloaded.sequences.len(), 2);
        assert_eq!(reloaded.topk, 32);

        let dir = tempfile::tempdir().unwrap();
        let tsv_path = dir.path().join("per_pos.tsv");
        let mut student_eng = MockEngine::new(MockEngineConfig {
            vocab_size: 256,
            ..Default::default()
        });
        let report = run_eval(&mut student_eng, &reloaded, Some(&tsv_path), None).unwrap();
        assert_eq!(report.positions, 31 + 24);
        assert!(report.mean_kl.abs() < 1e-5, "expected ~0 KL, got {}", report.mean_kl);
        assert!((report.top1_agree - 1.0).abs() < 1e-9);

        let tsv_text = std::fs::read_to_string(&tsv_path).unwrap();
        assert_eq!(tsv_text.lines().count(), 1 + 31 + 24);
    }
}
