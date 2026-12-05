//! Throughput & speculative-decoding benchmark runner (`q4x bench`).
//!
//! Measures:
//! - TTFT (time to first token, ms)
//! - Prefill throughput (tok/s)
//! - Decode throughput (tok/s)
//! - Mean accepted tokens / step & draft acceptance rate
//! - GPU0 / GPU1 wait breakdown (µs/step and % of decode time)

use std::time::Instant;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::engine::{InferenceEngine, SpecMode};
use crate::sample::{Sampler, SamplingParams};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchConfig {
    pub prompt_len: usize,
    pub gen_len: usize,
    pub spec_mode: SpecMode,
    pub max_draft: usize,
    pub runs: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    pub prompt_len: usize,
    pub gen_len: usize,
    pub spec_mode: SpecMode,
    pub runs: usize,
    pub ttft_ms: f64,
    pub prefill_tok_per_sec: f64,
    pub decode_ms: f64,
    pub decode_tok_per_sec: f64,
    pub total_steps: usize,
    pub mean_accepted_per_step: f64,
    pub draft_acceptance_rate: f64,
    pub gpu0_wait_us_per_step: f64,
    pub gpu1_wait_us_per_step: f64,
    pub gpu0_wait_pct: f64,
    pub gpu1_wait_pct: f64,
    pub gpu0_vram_used_mb: f64,
    pub gpu1_vram_used_mb: f64,
}

pub fn run_bench<E: InferenceEngine>(engine: &mut E, cfg: &BenchConfig) -> Result<BenchReport> {
    if cfg.prompt_len == 0 || cfg.gen_len == 0 {
        anyhow::bail!("prompt_len and gen_len must both be > 0");
    }
    let runs = cfg.runs.max(1);
    let vocab = engine.vocab_size().max(256);

    // Deterministic synthetic prompt spanning normal non-control token IDs, or a real tokenized prompt
    // from `Q4X_BENCH_TOKENS=<file of whitespace-separated ids>` (stable greedy content across builds,
    // so decode tok/s compares kernels instead of how predictable the generated text happens to be).
    let prompt: Vec<u32> = match std::env::var("Q4X_BENCH_TOKENS") {
        Ok(path) => std::fs::read_to_string(&path)
            .map_err(|e| anyhow::anyhow!("Q4X_BENCH_TOKENS={path}: {e}"))?
            .split_whitespace()
            .map(|t| t.parse::<u32>())
            .collect::<Result<_, _>>()
            .map_err(|e| anyhow::anyhow!("Q4X_BENCH_TOKENS={path}: {e}"))?,
        Err(_) => (0..cfg.prompt_len)
            .map(|i| ((i * 7919 + 17) % (vocab.min(65_536) - 32) + 16) as u32)
            .collect(),
    };

    let mut sum_ttft_ms = 0.0;
    let mut sum_decode_ms = 0.0;
    let mut total_gen = 0usize;
    let mut total_steps = 0usize;
    let mut total_drafted = 0usize;
    let mut total_accepted_draft = 0usize;
    let mut total_gpu0_wait_us = 0.0;
    let mut total_gpu1_wait_us = 0.0;

    for r in 0..runs {
        engine.reset()?;
        let mut sampler = Sampler::new(SamplingParams {
            seed: Some(42 + r as u64),
            ..SamplingParams::greedy()
        });

        let t_prefill = Instant::now();
        let logits = engine.prefill(&prompt, &[])?;
        let first_tok = sampler.sample(&logits);
        let ttft_ms = t_prefill.elapsed().as_secs_f64() * 1e3;
        sum_ttft_ms += ttft_ms;

        let mut generated = 1usize;
        let mut last_tok = first_tok;
        let use_spec = cfg.spec_mode != SpecMode::None && cfg.max_draft > 0;

        let t_dec = Instant::now();
        while generated < cfg.gen_len {
            if use_spec {
                let remaining = cfg.gen_len - generated;
                let k = cfg.max_draft.min(remaining);
                let out = engine.spec_step(last_tok, k, &mut sampler)?;
                total_steps += 1;
                total_drafted += out.drafted;
                total_accepted_draft += out.accepted_draft;
                total_gpu0_wait_us += out.gpu0_wait_us;
                total_gpu1_wait_us += out.gpu1_wait_us;
                for &tok in &out.tokens {
                    generated += 1;
                    last_tok = tok;
                    if generated >= cfg.gen_len {
                        break;
                    }
                }
            } else {
                last_tok = engine.decode_greedy(last_tok)?;
                let st = engine.stats();
                total_gpu0_wait_us += st.gpu0_wait_us;
                total_gpu1_wait_us += st.gpu1_wait_us;
                generated += 1;
                total_steps += 1;
            }
        }
        sum_decode_ms += t_dec.elapsed().as_secs_f64() * 1e3;
        total_gen += generated.saturating_sub(1);
    }

    let stats = engine.stats();
    let avg_ttft_ms = sum_ttft_ms / runs as f64;
    let avg_decode_ms = sum_decode_ms / runs as f64;
    let prefill_tok_per_sec = if avg_ttft_ms > 0.0 {
        prompt.len() as f64 / (avg_ttft_ms / 1e3)
    } else {
        0.0
    };
    let decode_tok_per_sec = if sum_decode_ms > 0.0 {
        total_gen as f64 / (sum_decode_ms / 1e3)
    } else {
        0.0
    };
    let mean_accepted_per_step = if total_steps > 0 {
        total_gen as f64 / total_steps as f64
    } else {
        1.0
    };
    let draft_acceptance_rate = if total_drafted > 0 {
        total_accepted_draft as f64 / total_drafted as f64
    } else {
        0.0
    };
    let gpu0_wait_us_per_step = if total_steps > 0 {
        total_gpu0_wait_us / total_steps as f64
    } else {
        0.0
    };
    let gpu1_wait_us_per_step = if total_steps > 0 {
        total_gpu1_wait_us / total_steps as f64
    } else {
        0.0
    };
    let total_decode_us = sum_decode_ms * 1e3;
    let gpu0_wait_pct = if total_decode_us > 0.0 {
        100.0 * total_gpu0_wait_us / total_decode_us
    } else {
        0.0
    };
    let gpu1_wait_pct = if total_decode_us > 0.0 {
        100.0 * total_gpu1_wait_us / total_decode_us
    } else {
        0.0
    };

    Ok(BenchReport {
        prompt_len: prompt.len(),
        gen_len: cfg.gen_len,
        spec_mode: cfg.spec_mode,
        runs,
        ttft_ms: avg_ttft_ms,
        prefill_tok_per_sec,
        decode_ms: avg_decode_ms,
        decode_tok_per_sec,
        total_steps,
        mean_accepted_per_step,
        draft_acceptance_rate,
        gpu0_wait_us_per_step,
        gpu1_wait_us_per_step,
        gpu0_wait_pct,
        gpu1_wait_pct,
        gpu0_vram_used_mb: stats.gpu0_vram_used_mb,
        gpu1_vram_used_mb: stats.gpu1_vram_used_mb,
    })
}
