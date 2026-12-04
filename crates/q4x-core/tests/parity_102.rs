//! Live parity integration tests against the real `Qwen/Qwen4-35B-A3B` checkpoint,
//! `qwen4-q8.q4x`, `tok_vectors.json`, and `golden_layers.safetensors` on `.102`.
//! Automatically skipped when the `.102` model/fixture paths are not present on this host.

use half::bf16;
use q4x_core::config::{DFlash2Config, Qwen4Config};
use q4x_core::cpu_ref::{
    GdnParams, GdnWeights, HcWeights, PlePostWeights, gdn_step, hyper_connection_read,
    ple_post_ops_step,
};
use q4x_core::format::{DType, DraftVocabFile, ExpertRank, Q4xFile};
use q4x_core::ple::{PlePrefetcher, PleTable};
use q4x_core::q8::dequantize_int4_g128;
use q4x_core::safetensors::SafeTensors;
use q4x_core::trellis::{dequant_effective, matvec_trellis};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn home_dir() -> PathBuf {
    PathBuf::from(std::env::var("HOME").unwrap_or_else(|_| "/home/lxe".to_string()))
}

fn model_dir() -> PathBuf {
    home_dir().join("ai/qwen4/Qwen4-35B-A3B")
}

fn dflash2_dir() -> PathBuf {
    home_dir().join("ai/qwen4/Qwen4-35B-A3B-Dflash2")
}

fn fixtures_dir() -> PathBuf {
    home_dir().join("ai/qwen4/fixtures")
}

fn quants_dir() -> PathBuf {
    home_dir().join("ai/qwen4/quants")
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn rel_l2_err(got: &[f32], exp: &[f32]) -> f32 {
    assert_eq!(got.len(), exp.len());
    let num: f64 = got
        .iter()
        .zip(exp.iter())
        .map(|(&a, &b)| ((a - b) as f64).powi(2))
        .sum();
    let den: f64 = exp.iter().map(|&b| (b as f64).powi(2)).sum();
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

#[test]
fn test_real_configs_on_102() {
    let md = model_dir();
    let dd = dflash2_dir();
    if !md.join("config.json").exists() || !dd.join("config.json").exists() {
        return;
    }
    let q4 = Qwen4Config::from_dir(&md).expect("parse real Qwen4 config.json");
    let tc = &q4.text_config;
    assert_eq!(tc.num_hidden_layers, 40);
    assert_eq!(tc.ple_layer_indices(), vec![1]);
    assert_eq!(tc.linear_attention_layers().len(), 30);
    assert_eq!(tc.full_attention_layers().len(), 10);
    assert_eq!(tc.num_experts, 256);
    assert_eq!(tc.num_experts_per_tok, 8);
    assert!(tc.norm_topk_prob);

    let df = DFlash2Config::from_dir(&dd).expect("parse real DFlash2 config.json");
    assert_eq!(df.num_hidden_layers, 5);
    assert_eq!(df.dflash_config.block_size, 8);
    assert_eq!(df.dflash_config.target_layer_ids, vec![19, 23, 27, 31, 35]);
    assert_eq!(df.dflash_config.mask_token_id, 248077);
}

#[test]
fn test_real_q4x_files_on_102() {
    let q8_path = quants_dir().join("qwen4-q8.q4x");
    if !q8_path.exists() {
        return;
    }
    let f = Q4xFile::open(&q8_path).expect("open real qwen4-q8.q4x");
    assert_eq!(f.header.format, "q4x");
    assert_eq!(f.header.version, 1);
    assert!(f.header.tensors.len() >= 1000, "expected >=1000 tensors, got {}", f.header.tensors.len());

    // Verify dense + stacked routed expert resolution across first and last layers
    let (lm_meta, lm_bytes) = f.tensor_bytes("lm_head.weight").unwrap();
    assert_eq!(lm_meta.dtype, DType::Q8_0);
    assert_eq!(lm_meta.shape, vec![248320, 2048]);
    assert_eq!(lm_bytes.len(), 248320 * (2048 / 32) * 34);

    let e0 = f.resolve_expert(0, 0, "gate_up_proj").unwrap();
    assert_eq!(e0.dtype, DType::Q8_0);
    assert_eq!((e0.rows, e0.cols), (1024, 2048));
    assert_eq!(e0.data.len(), 1024 * (2048 / 32) * 34);

    let e39 = f.resolve_expert(39, 255, "down_proj").unwrap();
    assert_eq!(e39.dtype, DType::Q8_0);
    assert_eq!((e39.rows, e39.cols), (2048, 512));
    assert_eq!(e39.data.len(), 2048 * (512 / 32) * 34);

    let df_path = quants_dir().join("qwen4-dflash2-q8.q4x");
    if df_path.exists() {
        let df = Q4xFile::open(&df_path).expect("open real qwen4-dflash2-q8.q4x");
        assert!(df.header.tensors.len() >= 80);
    }

    let df_w4 = quants_dir().join("qwen4-dflash2-w4.q4x");
    if df_w4.exists() {
        let df = Q4xFile::open(&df_w4).expect("open real qwen4-dflash2-w4.q4x");
        assert!(df.header.tensors.len() >= 80);
        let (tm, raw) = df.tensor_bytes("layers.0.self_attn.q_proj.weight").unwrap();
        assert_eq!(tm.dtype, DType::Int4G128);
        let im = tm.int4_meta().expect("INT4_G128 meta");
        let w = dequantize_int4_g128(raw, tm.shape[0], tm.shape[1], im.group_size, im.symmetric, im.hadamard);
        assert!(w.iter().all(|v| v.is_finite()));
    }

    let rank_path = quants_dir().join("expert-rank.json");
    if rank_path.exists() {
        let er = ExpertRank::from_file(&rank_path).expect("parse real expert-rank.json");
        assert_eq!(er.layers.len(), 40);
        assert_eq!(er.counts.len(), 40);
        let (g0, g1) = er.balanced_split(0, 256, 0.48);
        assert_eq!(g0.len() + g1.len(), 256);
    }

    let draft_path = quants_dir().join("draft_vocab_ids.json");
    if draft_path.exists() {
        let ids = DraftVocabFile::from_file(&draft_path).expect("parse real draft_vocab_ids.json");
        assert_eq!(ids.len(), 40960);
    }
}

#[test]
fn test_real_qwen4_best_trellis_parity_on_102() {
    let best_path = quants_dir().join("qwen4-best.q4x");
    let md = model_dir();
    if !best_path.exists() || !md.join("model.safetensors.index.json").exists() {
        return;
    }
    let f = Q4xFile::open(&best_path).expect("open real qwen4-best.q4x");
    assert_eq!(f.header.format, "q4x");
    assert!(f.header.tensors.len() >= 1000);

    let st = SafeTensors::open_selected(
        &md,
        &[
            "model.language_model.layers.0.mlp.experts.down_proj",
            "model.language_model.layers.39.mlp.experts.down_proj",
        ],
    )
    .expect("open BF16 reference expert shards");

    for &(layer, expert, expected_k2) in &[(0usize, 0usize, 10u8), (39usize, 255usize, 12u8)] {
        let slice = f
            .resolve_expert(layer, expert, "down_proj")
            .expect("resolve trellis expert");
        assert_eq!(slice.dtype, DType::Trellis);
        assert_eq!(slice.k2, Some(expected_k2));
        assert_eq!((slice.rows, slice.cols), (2048, 512));
        let tmeta = slice.trellis.as_ref().expect("TrellisMeta");

        // Reconstruct effective [2048, 512] matrix and verify matvec matches dequant_effective
        let eff = dequant_effective(slice.data, tmeta, expected_k2 as usize, slice.rows, slice.cols);
        assert!(eff.iter().all(|v| v.is_finite()));

        let x: Vec<f32> = (0..slice.cols).map(|i| ((i as f32) * 0.13).sin()).collect();
        let y_mv = matvec_trellis(slice.data, tmeta, expected_k2 as usize, slice.rows, slice.cols, &x);
        let mut max_mv_diff = 0.0f32;
        for r in 0..slice.rows {
            let y_ref: f32 = (0..slice.cols).map(|c| eff[r * slice.cols + c] * x[c]).sum();
            let d = (y_mv[r] - y_ref).abs();
            if d > max_mv_diff {
                max_mv_diff = d;
            }
        }
        assert!(max_mv_diff < 2e-3, "matvec vs dequant_effective mismatch: {max_mv_diff}");

        // Compare reconstructed Trellis weight directly against ground-truth BF16 expert tensor!
        let bf_name = format!("model.language_model.layers.{layer}.mlp.experts.down_proj");
        let (_, raw_bf) = st.tensor_bytes(&bf_name).unwrap();
        let exp_elems = slice.rows * slice.cols;
        let off = expert * exp_elems * 2;
        let bf_w: Vec<f32> = raw_bf[off..off + exp_elems * 2]
            .chunks_exact(2)
            .map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32())
            .collect();
        let rel = rel_l2_err(&eff, &bf_w);
        eprintln!(
            "[parity_102] qwen4-best.q4x L{layer} E{expert} down_proj (k2={expected_k2}, {:.1} bpw): rel_l2 vs BF16 = {rel:.5}, matvec_diff = {max_mv_diff:.6}",
            expected_k2 as f32 / 2.0
        );
        assert!(rel < 0.06, "Trellis vs BF16 rel_l2 too high (possible layout/codebook mismatch!): {rel}");
    }
}

#[test]
fn test_real_ple_lookup_bit_exact_against_golden_layers() {
    let md = model_dir();
    let golden_path = fixtures_dir().join("golden_layers.safetensors");
    if !md.join("model.safetensors.index.json").exists() || !golden_path.exists() {
        return;
    }

    let cfg = Qwen4Config::from_dir(&md).unwrap();
    let tc = &cfg.text_config;
    let golden = SafeTensors::open_file(&golden_path).unwrap();

    let input_ids_i64 = golden.read_i64_vec("input_ids").unwrap();
    let input_ids: Vec<u32> = input_ids_i64.iter().map(|&x| x as u32).collect();
    let seq_len = input_ids.len();
    assert_eq!(seq_len, 16);

    let ple_layer = tc.ple_layer_indices()[0];
    assert_eq!(ple_layer, 1);

    let table = Arc::new(
        PleTable::open_safetensors(
            &md,
            ple_layer,
            tc.eos_token_id,
            tc.ngram_size,
            tc.heads_per_ngram,
            tc.split_ngram_parts,
        )
        .expect("open 128 sharded BF16 PLE tables"),
    );

    // 1. Exact bit-for-bit hash row ID parity vs golden `layer1_ple_ids`
    let got_ids = table.hasher.hash_sequence(&input_ids, &[]);
    let exp_ids: Vec<u64> = golden
        .read_i64_vec("layer1_ple_ids")
        .unwrap()
        .into_iter()
        .map(|x| x as u64)
        .collect();
    assert_eq!(got_ids, exp_ids, "PLE hashed row IDs must match golden bit-for-bit!");

    // 2. Exact bit-for-bit BF16 lookup parity vs golden `layer1_ple_lookup`
    let mut got_bf16 = vec![0u16; seq_len * tc.ple_embed_dim];
    table.gather_batch_bf16(&input_ids, &[], &mut got_bf16);
    let (_, exp_bytes) = golden.tensor_bytes("layer1_ple_lookup").unwrap();
    let exp_bf16: &[u16] = bytemuck::cast_slice(exp_bytes);
    assert_eq!(
        got_bf16.as_slice(),
        exp_bf16,
        "PLE sync BF16 gather must match golden layer1_ple_lookup bit-for-bit!"
    );

    // 3. Exact bit-for-bit parity through zero-spawn persistent PlePrefetcher!
    let mut prefetcher = PlePrefetcher::new(table.clone(), 4).unwrap();
    prefetcher.publish_batch(&input_ids, &[]).unwrap();
    let async_bf16 = prefetcher.wait_bf16().unwrap();
    assert_eq!(
        async_bf16, exp_bf16,
        "PlePrefetcher batch gather must match golden layer1_ple_lookup bit-for-bit!"
    );
    // Single-token decode step at last position (pos = 15)
    prefetcher.publish_decode(input_ids[15], Some(input_ids[14]), Some(input_ids[13]));
    let dec_bf16 = prefetcher.wait_bf16().unwrap();
    assert_eq!(
        dec_bf16,
        &exp_bf16[15 * tc.ple_embed_dim..16 * tc.ple_embed_dim],
        "PlePrefetcher single-token decode gather must match pos 15 bit-for-bit!"
    );
}

#[test]
fn test_real_cpu_ref_ops_against_golden_layers() {
    let md = model_dir();
    let golden_path = fixtures_dir().join("golden_layers.safetensors");
    if !md.join("model.safetensors.index.json").exists() || !golden_path.exists() {
        return;
    }

    let cfg = Qwen4Config::from_dir(&md).unwrap();
    let tc = &cfg.text_config;
    let golden = SafeTensors::open_file(&golden_path).unwrap();
    let eps = tc.rms_norm_eps as f32;
    let seq_len = 16usize;

    // Open only the specific BF16 tensors we need for Layer 0 HC+GDN, Layer 1 PLE post-ops, and final HC mixer
    let wanted = [
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.0.linear_attn.in_proj_z.weight",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.dt_bias",
        "model.language_model.layers.0.linear_attn.norm.weight",
        "model.language_model.layers.0.linear_attn.out_proj.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
        "model.language_model.layers.1.ple.norm_key.weight",
        "model.language_model.layers.1.ple.norm_query.weight",
        "model.language_model.layers.1.ple.norm_conv.weight",
        "model.language_model.layers.1.ple.conv1d.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    ];
    let st = SafeTensors::open_selected(Path::new(&md), &wanted).unwrap();

    // --- 1. Layer 0 Hyper-Connection read vs `layer0_attn_in` ---
    let embed_out = golden.read_f32_vec("embed_out").unwrap();
    let exp_l0_attn_in = golden.read_f32_vec("layer0_attn_in").unwrap();
    let l0_hc_norm = st.read_f32_vec(wanted[0]).unwrap();
    let l0_hc_down = st.read_f32_vec(wanted[1]).unwrap();
    let l0_hc_up = st.read_f32_vec(wanted[2]).unwrap();
    let l0_hc_inj = st.read_f32_vec(wanted[3]).unwrap();
    let hw0 = HcWeights {
        hc_norm: &l0_hc_norm,
        mix_down: &l0_hc_down,
        mix_up: &l0_hc_up,
        block_inject: Some(&l0_hc_inj),
    };
    let mut got_l0_attn_in = Vec::with_capacity(seq_len * tc.hidden_size);
    for t in 0..seq_len {
        let e = &embed_out[t * tc.hidden_size..(t + 1) * tc.hidden_size];
        let mut h_in = Vec::with_capacity(tc.hc_dim());
        for _ in 0..tc.hc_count {
            h_in.extend_from_slice(e);
        }
        let (mixed, _) = hyper_connection_read(&h_in, &hw0, tc.hc_count, tc.hidden_size, tc.hc_lowrank, eps);
        got_l0_attn_in.extend_from_slice(&mixed);
    }
    let hc_rel = rel_l2_err(&got_l0_attn_in, &exp_l0_attn_in);
    eprintln!("[parity_102] Layer 0 HC read: rel_l2={hc_rel:.6}, max_abs={:.6}", max_abs_diff(&got_l0_attn_in, &exp_l0_attn_in));
    assert!(hc_rel < 5e-3, "Layer 0 HC rel_l2 too high: {hc_rel}");

    // --- 2. Layer 0 GDN step (16 tokens) vs `layer0_gdn_out` ---
    let exp_l0_gdn = golden.read_f32_vec("layer0_gdn_out").unwrap();
    let w_qkv = st.read_f32_vec(wanted[4]).unwrap();
    let w_z = st.read_f32_vec(wanted[5]).unwrap();
    let w_a = st.read_f32_vec(wanted[6]).unwrap();
    let w_b = st.read_f32_vec(wanted[7]).unwrap();
    let w_conv = st.read_f32_vec(wanted[8]).unwrap();
    let w_alog = st.read_f32_vec(wanted[9]).unwrap();
    let w_dt = st.read_f32_vec(wanted[10]).unwrap();
    let w_gnorm = st.read_f32_vec(wanted[11]).unwrap();
    let w_out = st.read_f32_vec(wanted[12]).unwrap();
    let gw0 = GdnWeights {
        in_proj_qkv: &w_qkv,
        in_proj_z: &w_z,
        in_proj_a: &w_a,
        in_proj_b: &w_b,
        conv1d: &w_conv,
        a_log: &w_alog,
        dt_bias: &w_dt,
        norm: &w_gnorm,
        out_proj: &w_out,
    };
    let gp = GdnParams {
        hidden_size: tc.hidden_size,
        num_k_heads: tc.linear_num_key_heads,
        num_v_heads: tc.linear_num_value_heads,
        head_k_dim: tc.linear_key_head_dim,
        head_v_dim: tc.linear_value_head_dim,
        conv_kernel_size: tc.linear_conv_kernel_dim,
        eps,
        output_gate_sigmoid: tc.output_gate_type == "sigmoid",
    };
    let mut conv_st = vec![0f32; (tc.linear_conv_kernel_dim - 1) * tc.gdn_qkv_dim()];
    let mut ssm_st = vec![0f32; tc.linear_num_value_heads * tc.linear_key_head_dim * tc.linear_value_head_dim];
    let mut got_l0_gdn = Vec::with_capacity(seq_len * tc.hidden_size);
    for t in 0..seq_len {
        let x = &exp_l0_attn_in[t * tc.hidden_size..(t + 1) * tc.hidden_size];
        let y = gdn_step(x, &gw0, &gp, &mut conv_st, &mut ssm_st);
        got_l0_gdn.extend_from_slice(&y);
    }
    let gdn_rel = rel_l2_err(&got_l0_gdn, &exp_l0_gdn);
    eprintln!("[parity_102] Layer 0 GDN: rel_l2={gdn_rel:.6}, max_abs={:.6}", max_abs_diff(&got_l0_gdn, &exp_l0_gdn));
    assert!(gdn_rel < 1e-2, "Layer 0 GDN rel_l2 too high: {gdn_rel}");

    // --- 3. Layer 1 PLE post-ops (dilated conv1d d=3, k=4) vs `layer1_ple_out` ---
    let l0_out = golden.read_f32_vec("layer0_out").unwrap();
    let ple_lookup = golden.read_f32_vec("layer1_ple_lookup").unwrap();
    let exp_ple_out = golden.read_f32_vec("layer1_ple_out").unwrap();
    let pw = PlePostWeights {
        key_proj: &st.read_f32_vec(wanted[13]).unwrap(),
        value_proj: &st.read_f32_vec(wanted[14]).unwrap(),
        norm_key: &st.read_f32_vec(wanted[15]).unwrap(),
        norm_query: &st.read_f32_vec(wanted[16]).unwrap(),
        norm_conv: &st.read_f32_vec(wanted[17]).unwrap(),
        conv1d: &st.read_f32_vec(wanted[18]).unwrap(),
    };
    let dilation = tc.ngram_size;
    let state_len = (tc.ple_conv_kernel_size - 1) * dilation;
    let mut ple_conv_st = vec![0f32; state_len * tc.hc_dim()];
    let mut got_ple_out = Vec::with_capacity(seq_len * tc.hc_dim());
    for t in 0..seq_len {
        let hs = &l0_out[t * tc.hc_dim()..(t + 1) * tc.hc_dim()];
        let pe = &ple_lookup[t * tc.ple_embed_dim..(t + 1) * tc.ple_embed_dim];
        let y = ple_post_ops_step(
            hs,
            pe,
            &pw,
            &mut ple_conv_st,
            tc.hc_count,
            tc.hidden_size,
            tc.ple_conv_kernel_size,
            dilation,
            eps,
        );
        got_ple_out.extend_from_slice(&y);
    }
    let ple_rel = rel_l2_err(&got_ple_out, &exp_ple_out);
    eprintln!("[parity_102] Layer 1 PLE post-ops: rel_l2={ple_rel:.6}, max_abs={:.6}", max_abs_diff(&got_ple_out, &exp_ple_out));
    assert!(ple_rel < 1e-2, "Layer 1 PLE post-ops rel_l2 too high: {ple_rel}");

    // --- 4. Final HC mixer (`layer39_out` -> `final_mixed`) ---
    let l39_out = golden.read_f32_vec("layer39_out").unwrap();
    let exp_final = golden.read_f32_vec("final_mixed").unwrap();
    let fw = HcWeights {
        hc_norm: &st.read_f32_vec(wanted[19]).unwrap(),
        mix_down: &st.read_f32_vec(wanted[20]).unwrap(),
        mix_up: &st.read_f32_vec(wanted[21]).unwrap(),
        block_inject: None,
    };
    let mut got_final = Vec::with_capacity(seq_len * tc.hidden_size);
    for t in 0..seq_len {
        let hs = &l39_out[t * tc.hc_dim()..(t + 1) * tc.hc_dim()];
        let (mixed, _) = hyper_connection_read(hs, &fw, tc.hc_count, tc.hidden_size, tc.hc_lowrank, eps);
        // Round through bf16 like PyTorch BF16 forward for comparison reporting
        for v in mixed {
            got_final.push(bf16::from_f32(v).to_f32());
        }
    }
    let fin_rel = rel_l2_err(&got_final, &exp_final);
    eprintln!("[parity_102] Final HC mixer: rel_l2={fin_rel:.6}, max_abs={:.6}", max_abs_diff(&got_final, &exp_final));
    assert!(fin_rel < 5e-3, "Final HC mixer rel_l2 too high: {fin_rel}");
}
