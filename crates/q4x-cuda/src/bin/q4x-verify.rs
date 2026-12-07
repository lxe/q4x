//! Verification & benchmark harness for `q4x-cuda` on `.102` dual asymmetric RTX 3090s.
//!
//! Subcommands:
//!   - `q4x-verify parity --model <q4x> --golden <golden_layers.safetensors>`
//!   - `q4x-verify kl --model <q4x> --teacher <teacher_eval.bin> [--max-seqs N]`
//!   - `q4x-verify bench --model <q4x> [--dflash2 <q4x>] [--draft-vocab <json>] [--rank <json>]
//!                      [--topology expert-split|pp2|single] [--spec none|dflash2|lookup|mtp]
//!                      [--kv int8|nvfp4|fp16] [--prompt-len 512] [--gen-len 128]`

use anyhow::{bail, Context, Result};
use half::bf16;
use q4x_core::safetensors::SafeTensors;
use q4x_cuda::{KvMode, Q4xEngine, Q4xEngineConfig, SamplerParams, SpecMode, Topology};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn rel_l2_and_max(got: &[f32], want: &[f32]) -> (f64, f64, f64) {
    assert_eq!(got.len(), want.len(), "len mismatch: {} vs {}", got.len(), want.len());
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    for (&a, &b) in got.iter().zip(want.iter()) {
        let diff = (a - b) as f64;
        num += diff * diff;
        den += (b as f64) * (b as f64);
        ng += (a as f64) * (a as f64);
        dot += (a as f64) * (b as f64);
        max_abs = max_abs.max(diff.abs());
    }
    let rel_l2 = (num / den.max(1e-30)).sqrt();
    let cos = dot / (ng.sqrt() * den.sqrt()).max(1e-30);
    (rel_l2, max_abs, cos)
}

fn read_st_f32(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let (meta, raw) = st.tensor_bytes(name)?;
    match meta.dtype.as_str() {
        "F32" => Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec()),
        "BF16" => Ok(bytemuck::cast_slice::<u8, u16>(raw)
            .iter()
            .map(|&u| bf16::from_bits(u).to_f32())
            .collect()),
        other => bail!("unsupported golden dtype {other} for {name}"),
    }
}

fn log_softmax_kl(logits: &[f32], topk_ids: &[u32], topk_lps: &[f32]) -> (f64, bool) {
    let mut mx = f32::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > mx {
            mx = v;
            argmax = i;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - mx) as f64).exp();
    }
    let lse = (mx as f64) + sum_exp.ln();

    // KL(P_teacher || P_student) over top-256 support (renormalized over top-k mass ~0.999+)
    let mut kl = 0.0f64;
    let mut mass = 0.0f64;
    for (&tid, &t_lp) in topk_ids.iter().zip(topk_lps.iter()) {
        let p = (t_lp as f64).exp();
        let q_lp = (logits[tid as usize] as f64) - lse;
        kl += p * ((t_lp as f64) - q_lp);
        mass += p;
    }
    if mass > 0.0 {
        kl /= mass;
    }
    (kl.max(0.0), argmax as u32 == topk_ids[0])
}

fn run_parity(args: &[String]) -> Result<()> {
    let model = PathBuf::from(
        arg_val(args, "--model").unwrap_or_else(|| "/home/lxe/ai/qwen4/quants/qwen4-q8.q4x".into()),
    );
    let golden_path = PathBuf::from(
        arg_val(args, "--golden")
            .unwrap_or_else(|| "/home/lxe/ai/qwen4/fixtures/golden_layers.safetensors".into()),
    );
    let topo = arg_val(args, "--topology")
        .and_then(|s| Topology::from_str_opt(&s))
        .unwrap_or(Topology::ExpertSplit);
    let kv = match arg_val(args, "--kv").as_deref() {
        Some("fp16") => KvMode::Fp16,
        Some("nvfp4") | Some("fp4") => KvMode::Nvfp4,
        _ => KvMode::Int8,
    };

    let st = SafeTensors::open_file(&golden_path)?;
    let input_ids_i64 = st.read_i64_vec("input_ids")?;
    let tokens: Vec<u32> = input_ids_i64.iter().map(|&x| x as u32).collect();
    println!(
        "=== Q4X LAYER PARITY ({}, topo={topo:?}, kv={kv:?}, T={}) ===",
        model.display(),
        tokens.len()
    );

    let cfg = Q4xEngineConfig {
        model_path: model,
        topology: topo,
        kv_mode: kv,
        max_ctx: 4096,
        ..Default::default()
    };
    let t_load = Instant::now();
    let mut engine = Q4xEngine::load(cfg)?;
    let s = engine.stats();
    println!(
        "Loaded in {:.2}s (GPU0 weights={:.0} MB, GPU1 weights={:.0} MB, KV={:.0} MB)",
        t_load.elapsed().as_secs_f64(),
        s.gpu0_weight_mb,
        s.gpu1_weight_mb,
        s.kv_vram_mb
    );

    let dump = engine.forward_debug_layers(&tokens)?;

    // Check PLE IDs exact match
    let golden_ple_ids = st.read_i64_vec("layer1_ple_ids")?;
    let ple_id_mismatches = dump
        .layer1_ple_ids
        .iter()
        .zip(golden_ple_ids.iter())
        .filter(|(&a, &b)| a != b as u64)
        .count();
    println!("layer1_ple_ids:    mismatches = {ple_id_mismatches} / {}", golden_ple_ids.len());

    let checks: &[(&str, &[f32])] = &[
        ("embed_out", &dump.embed_out),
        ("layer0_attn_in", &dump.layer0_attn_in),
        ("layer0_gdn_out", &dump.layer0_gdn_out),
        ("layer0_out", &dump.layer0_out),
        ("layer1_ple_lookup", &dump.layer1_ple_lookup),
        ("layer1_ple_out", &dump.layer1_ple_out),
        ("layer1_out", &dump.layer1_out),
        ("layer3_qsa_in", &dump.layer3_qsa_in),
        ("layer3_qsa_out", &dump.layer3_qsa_out),
        ("layer3_out", &dump.layer3_out),
        ("layer39_out", &dump.layer39_out),
        ("final_mixed", &dump.final_mixed),
        ("logits", &dump.logits),
    ];

    for &(name, got) in checks {
        let want = read_st_f32(&st, name)?;
        let (rl2, max_abs, cos) = rel_l2_and_max(got, &want);
        println!(
            "{name:18} rel_l2={rl2:.6}  max_abs={max_abs:.5}  cos={cos:.6}"
        );
    }

    // Check last-position top-5 tokens & KL vs golden logits
    let vocab = engine.vocab_size();
    let last_got = &dump.logits[(tokens.len() - 1) * vocab..];
    let want_logits = read_st_f32(&st, "logits")?;
    let last_want = &want_logits[(tokens.len() - 1) * vocab..];

    let mut top_got: Vec<(usize, f32)> = last_got.iter().copied().enumerate().collect();
    top_got.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut top_want: Vec<(usize, f32)> = last_want.iter().copied().enumerate().collect();
    top_want.sort_by(|a, b| b.1.total_cmp(&a.1));

    println!("Last-pos top-5 GOT:  {:?}", &top_got[..5]);
    println!("Last-pos top-5 WANT: {:?}", &top_want[..5]);

    // Compute exact KL across all 16 positions vs golden BF16 logits
    let mut kl_sum = 0.0f64;
    let mut top1_ok = 0usize;
    let mut per_pos = Vec::with_capacity(tokens.len());
    for pos in 0..tokens.len() {
        let g = &dump.logits[pos * vocab..(pos + 1) * vocab];
        let w = &want_logits[pos * vocab..(pos + 1) * vocab];
        let mut tw: Vec<(usize, f32)> = w.iter().copied().enumerate().collect();
        tw.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mx = tw[0].1;
        let lse: f64 = (mx as f64)
            + w.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln();
        let top_ids: Vec<u32> = tw[..256].iter().map(|&(i, _)| i as u32).collect();
        let top_lps: Vec<f32> = tw[..256].iter().map(|&(_, v)| (v as f64 - lse) as f32).collect();
        let (kl, ok) = log_softmax_kl(g, &top_ids, &top_lps);
        kl_sum += kl;
        per_pos.push(format!("{kl:.4}"));
        if ok {
            top1_ok += 1;
        }
    }
    println!("Golden per-pos KL: [{}]", per_pos.join(", "));
    println!(
        "Golden 16-pos summary: mean_KL={:.6}, top1_agree={}/{} ({:.1}%)",
        kl_sum / tokens.len() as f64,
        top1_ok,
        tokens.len(),
        100.0 * top1_ok as f64 / tokens.len() as f64
    );
    Ok(())
}

fn run_kl(args: &[String]) -> Result<()> {
    let model = PathBuf::from(
        arg_val(args, "--model").unwrap_or_else(|| "/home/lxe/ai/qwen4/quants/qwen4-q8.q4x".into()),
    );
    let teacher_path = PathBuf::from(
        arg_val(args, "--teacher")
            .unwrap_or_else(|| "/home/lxe/ai/qwen4/fixtures/teacher_eval.bin".into()),
    );
    let max_seqs: usize = arg_val(args, "--max-seqs")
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let topo = arg_val(args, "--topology")
        .and_then(|s| Topology::from_str_opt(&s))
        .unwrap_or(Topology::ExpertSplit);
    let kv = match arg_val(args, "--kv").as_deref() {
        Some("fp16") => KvMode::Fp16,
        Some("nvfp4") | Some("fp4") => KvMode::Nvfp4,
        _ => KvMode::Int8,
    };

    let raw = std::fs::read(&teacher_path)
        .with_context(|| format!("read {}", teacher_path.display()))?;
    if &raw[0..8] != b"Q4XTEVAL" {
        bail!("bad teacher_eval magic");
    }
    let num_seqs = u32::from_le_bytes(raw[12..16].try_into()?) as usize;
    let topk = u32::from_le_bytes(raw[16..20].try_into()?) as usize;
    let vocab = u32::from_le_bytes(raw[20..24].try_into()?) as usize;

    let cfg = Q4xEngineConfig {
        model_path: model.clone(),
        source_dir: arg_val(args, "--ple").map(PathBuf::from),
        expert_rank_path: arg_val(args, "--rank").map(PathBuf::from),
        topology: topo,
        kv_mode: kv,
        max_ctx: 8192,
        ..Default::default()
    };
    let mut engine = Q4xEngine::load(cfg)?;

    let mut tot_kl = 0.0f64;
    let mut tot_top1 = 0usize;
    let mut tot_pos = 0usize;

    for s in 0..num_seqs.min(max_seqs) {
        let e = 32 + s * 40;
        let name = std::str::from_utf8(&raw[e..e + 16])
            .unwrap_or("seq")
            .trim_end_matches('\0');
        let seq_len = u32::from_le_bytes(raw[e + 16..e + 20].try_into()?) as usize;
        let tok_off = u64::from_le_bytes(raw[e + 24..e + 32].try_into()?) as usize;
        let data_off = u64::from_le_bytes(raw[e + 32..e + 40].try_into()?) as usize;
        let toks: &[u32] = bytemuck::cast_slice(&raw[tok_off..tok_off + seq_len * 4]);
        let n_scored = seq_len - 1;
        let ids_all: &[u32] =
            bytemuck::cast_slice(&raw[data_off..data_off + n_scored * topk * 4]);
        let lps_off = data_off + n_scored * topk * 4;
        let lps_all: &[f32] = bytemuck::cast_slice(&raw[lps_off..lps_off + n_scored * topk * 4]);

        let mut seq_kl = 0.0f64;
        let mut seq_top1 = 0usize;
        let mut b_kl = [0.0f64; 5];
        let mut b_n = [0usize; 5];
        let t0 = Instant::now();
        engine.eval_logits_cb(&toks[..n_scored], |pos, logits| {
            let ids = &ids_all[pos * topk..(pos + 1) * topk];
            let lps = &lps_all[pos * topk..(pos + 1) * topk];
            let (kl, ok) = log_softmax_kl(logits, ids, lps);
            seq_kl += kl;
            if ok {
                seq_top1 += 1;
            }
            let bi = if pos < 16 { 0 } else if pos < 64 { 1 } else if pos < 256 { 2 } else if pos < 512 { 3 } else { 4 };
            b_kl[bi] += kl;
            b_n[bi] += 1;
            Ok(())
        })?;
        let dt = t0.elapsed().as_secs_f64();
        println!(
            "  [{name:14}] pos={n_scored:4}  KL={:.6}  top1={:.2}%  ({:.1} pos/s)  buckets=[0..16:{:.4}, 16..64:{:.4}, 64..256:{:.4}, 256..512:{:.4}, 512+:{:.4}]",
            seq_kl / n_scored as f64,
            100.0 * seq_top1 as f64 / n_scored as f64,
            n_scored as f64 / dt,
            b_kl[0] / b_n[0].max(1) as f64,
            b_kl[1] / b_n[1].max(1) as f64,
            b_kl[2] / b_n[2].max(1) as f64,
            b_kl[3] / b_n[3].max(1) as f64,
            b_kl[4] / b_n[4].max(1) as f64,
        );
        tot_kl += seq_kl;
        tot_top1 += seq_top1;
        tot_pos += n_scored;
    }

    println!(
        "=== OVERALL ({}, kv={kv:?}, vocab={vocab}): pos={tot_pos}  mean_KL={:.6}  top1={:.2}% ===",
        model.display(),
        tot_kl / tot_pos as f64,
        100.0 * tot_top1 as f64 / tot_pos as f64
    );
    Ok(())
}

fn run_bench(args: &[String]) -> Result<()> {
    let model = PathBuf::from(
        arg_val(args, "--model").unwrap_or_else(|| "/home/lxe/ai/qwen4/quants/qwen4-q8.q4x".into()),
    );
    let topo = arg_val(args, "--topology")
        .and_then(|s| Topology::from_str_opt(&s))
        .unwrap_or(Topology::ExpertSplit);
    let spec_mode = match arg_val(args, "--spec").as_deref() {
        Some("dflash2") => SpecMode::Dflash2,
        Some("lookup") => SpecMode::Lookup,
        Some("mtp") => SpecMode::Mtp,
        _ => SpecMode::None,
    };
    let kv = match arg_val(args, "--kv").as_deref() {
        Some("fp16") => KvMode::Fp16,
        Some("nvfp4") | Some("fp4") => KvMode::Nvfp4,
        _ => KvMode::Int8,
    };
    let prompt_len: usize = arg_val(args, "--prompt-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let gen_len: usize = arg_val(args, "--gen-len")
        .and_then(|s| s.parse().ok())
        .unwrap_or(128);
    let max_ctx: usize = arg_val(args, "--ctx")
        .and_then(|s| s.parse().ok())
        .unwrap_or(32768);
    let burst_edit = args.iter().any(|a| a == "--burst-edit");

    let cfg = Q4xEngineConfig {
        model_path: model.clone(),
        source_dir: arg_val(args, "--ple").map(PathBuf::from),
        dflash2_path: arg_val(args, "--dflash2").map(PathBuf::from),
        mtp_path: arg_val(args, "--mtp").map(PathBuf::from),
        draft_vocab_path: arg_val(args, "--draft-vocab").map(PathBuf::from),
        expert_rank_path: arg_val(args, "--rank").map(PathBuf::from),
        topology: topo,
        spec_mode,
        kv_mode: kv,
        max_ctx,
        load_mtp: spec_mode == SpecMode::Mtp,
        gpu0_expert_frac: arg_val(args, "--gpu0-frac").and_then(|s| s.parse().ok()),
        burst_edit,
        ..Default::default()
    };

    let t_load = Instant::now();
    let mut engine = Q4xEngine::load(cfg)?;
    let st = engine.stats();
    println!(
        "Loaded {} in {:.2}s | topo={topo:?} spec={spec_mode:?} kv={kv:?} | GPU0={:.0} MB GPU1={:.0} MB KV={:.0} MB",
        model.display(),
        t_load.elapsed().as_secs_f64(),
        st.gpu0_weight_mb,
        st.gpu1_weight_mb,
        st.kv_vram_mb
    );

    // Use real tokens from teacher_eval.bin (--seq N: 0=code_rust, 2=math_proof, 3=factual_recall, 5=long_qsa)
    let seq_idx: usize = arg_val(args, "--seq")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let seed_toks: Vec<u32> = if Path::new("/home/lxe/ai/qwen4/fixtures/teacher_eval.bin").exists() {
        let raw = std::fs::read("/home/lxe/ai/qwen4/fixtures/teacher_eval.bin")?;
        let num_seqs = u32::from_le_bytes(raw[12..16].try_into()?) as usize;
        let s = seq_idx.min(num_seqs.saturating_sub(1));
        let e = 32 + s * 40;
        let seq_len = u32::from_le_bytes(raw[e + 16..e + 20].try_into()?) as usize;
        let tok_off = u64::from_le_bytes(raw[e + 24..e + 32].try_into()?) as usize;
        let toks: &[u32] = bytemuck::cast_slice(&raw[tok_off..tok_off + seq_len * 4]);
        toks.iter().copied().cycle().take(prompt_len).collect()
    } else {
        (0..prompt_len).map(|i| (1000 + (i % 5000)) as u32).collect()
    };

    // Warmup 1 step
    let _ = engine.prefill(&seed_toks[..16], &[])?;
    let _ = engine.decode_greedy(760)?;
    engine.reset()?;

    // Measure Prefill
    let t_pf = Instant::now();
    let logits = engine.prefill(&seed_toks, &[])?;
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    let first_tok = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i as u32)
        .unwrap_or(760);
    println!(
        "Prefill ({prompt_len} tok): {:.1} ms ({:.1} tok/s)",
        pf_ms,
        prompt_len as f64 / (pf_ms * 1e-3)
    );

    // Measure Decode / Speculative Decode
    let params = SamplerParams::default();
    let mut rng = 42u64;
    let mut cur = first_tok;
    let mut generated = 0usize;
    let mut gen_toks: Vec<u32> = Vec::with_capacity(gen_len + 8);
    let mut slot_trials = [0u64; 8];
    let mut slot_accept = [0u64; 8];
    let t_dec = Instant::now();
    if spec_mode == SpecMode::None {
        for _ in 0..gen_len {
            cur = engine.decode_greedy(cur)?;
            gen_toks.push(cur);
            generated += 1;
        }
    } else {
        let default_draft = match spec_mode {
            SpecMode::Dflash2 => 7,
            SpecMode::Mtp => 5,
            SpecMode::Lookup => 8,
            SpecMode::None => 0,
        };
        let max_draft: usize = arg_val(args, "--max-draft")
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_draft);
        while generated < gen_len {
            let out = engine.spec_step(cur, max_draft, &params, &mut rng)?;
            for s in 0..out.drafted.min(8) {
                slot_trials[s] += 1;
                if s < out.accepted_draft {
                    slot_accept[s] += 1;
                }
            }
            gen_toks.extend_from_slice(&out.tokens);
            generated += out.tokens.len();
            cur = *out.tokens.last().unwrap();
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let end_st = engine.stats();
    println!("First 24 toks: {:?}", &gen_toks[..gen_toks.len().min(24)]);
    let slot_str: String = (0..8)
        .filter(|&s| slot_trials[s] > 0)
        .map(|s| format!("d{}={:.2}", s + 1, slot_accept[s] as f64 / slot_trials[s] as f64))
        .collect::<Vec<_>>()
        .join(" ");
    println!(
        "Decode ({generated} tok, spec={spec_mode:?}, burst_edit={burst_edit}): {:.1} ms ({:.1} tok/s) | spec_steps={} drafted={} accepted={} (avg {:.2} tok/step) | burst={} ({}/{}) | {}",
        dec_s * 1e3,
        generated as f64 / dec_s,
        end_st.spec_steps,
        end_st.spec_drafted,
        end_st.spec_accepted,
        if end_st.spec_steps > 0 {
            (end_st.spec_accepted + end_st.spec_steps) as f64 / end_st.spec_steps as f64
        } else {
            1.0
        },
        end_st.burst_steps,
        end_st.burst_accepted,
        end_st.burst_drafted,
        slot_str
    );
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("parity") => run_parity(&args[2..]),
        Some("kl") => run_kl(&args[2..]),
        Some("bench") => run_bench(&args[2..]),
        Some("trellis-test") => {
            println!("=== EXL3 TRELLIS GPU vs CPU PARITY SELF-TEST ===");
            q4x_cuda::self_test_trellis()?;
            println!("ALL 15 (k2 x codebook) TRELLIS CONFIGS PASSED!");
            Ok(())
        }
        _ => {
            eprintln!("Usage: q4x-verify <parity|kl|bench|trellis-test> [options]");
            Ok(())
        }
    }
}
