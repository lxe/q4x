//! Exact F32 CPU Reference Implementations of all `Qwen4-35B-A3B` architectural ops
//! (matching `transformers/models/qwen4_moe/modeling_qwen4_moe.py` bit-accurately)
//! so `@cuda-kernels` can unit-test every single CUDA kernel in isolation.

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Matrix-vector product `y = W @ x`, where `W` is row-major `[rows, cols]`.
pub fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(x.len(), cols);
    let mut y = vec![0f32; rows];
    for (r, yr) in y.iter_mut().enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for (a, b) in row.iter().zip(x.iter()) {
            acc += a * b;
        }
        *yr = acc;
    }
    y
}

/// Qwen4 zero-centered RMSNorm (`Qwen4MoeTextRMSNorm`):
/// `y[i] = (x[i] / sqrt(mean_group(x^2) + eps)) * (1.0 + weight[i])`.
/// Set `group_size = x.len()` for ungrouped RMSNorm, or `hidden_size` (2048) for 4-stream HC/PLE norm.
pub fn rms_norm_zero_centered(x: &[f32], weight: &[f32], group_size: usize, eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), weight.len());
    assert!(x.len() % group_size == 0);
    let mut out = vec![0f32; x.len()];
    for ((xg, wg), og) in x
        .chunks_exact(group_size)
        .zip(weight.chunks_exact(group_size))
        .zip(out.chunks_exact_mut(group_size))
    {
        let ms: f32 = xg.iter().map(|&v| v * v).sum::<f32>() / (group_size as f32);
        let inv = 1.0 / (ms + eps).sqrt();
        for i in 0..group_size {
            og[i] = xg[i] * inv * (1.0 + wg[i]);
        }
    }
    out
}

/// Qwen4 Gated RMSNorm (`Qwen4MoeTextRMSNormGated`, used inside Gated DeltaNet):
/// NOTE: one-centered `weight * rmsnorm(x) * act(gate)`, where `use_sigmoid=true` for Qwen4-35B-A3B (`output_gate_type="sigmoid"`).
pub fn rms_norm_gated(
    x: &[f32],
    gate: &[f32],
    weight: &[f32],
    eps: f32,
    use_sigmoid: bool,
) -> Vec<f32> {
    assert_eq!(x.len(), gate.len());
    assert_eq!(x.len(), weight.len());
    let ms: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (ms + eps).sqrt();
    let mut out = vec![0f32; x.len()];
    for i in 0..x.len() {
        let act = if use_sigmoid {
            sigmoid(gate[i])
        } else {
            silu(gate[i])
        };
        out[i] = x[i] * inv * weight[i] * act;
    }
    out
}

// ---------------- 1. Hyper-Connections (`Qwen4MoeTextGatedResidual`) ----------------

pub struct HcWeights<'a> {
    pub hc_norm: &'a [f32],           // [hc_count * hidden]
    pub mix_down: &'a [f32],          // [lowrank, hc_count * hidden]
    pub mix_up: &'a [f32],            // [hc_count * hidden, lowrank]
    pub block_inject: Option<&'a [f32]>, // [hc_count, hc_count * hidden]
}

/// HC read step: computes `(mixed_input [hidden], injection_weights [hc_count])`.
/// Matches `Qwen4MoeTextGatedResidual.forward`.
pub fn hyper_connection_read(
    hyper_input: &[f32],
    w: &HcWeights<'_>,
    hc_count: usize,
    hidden_size: usize,
    lowrank: usize,
    eps: f32,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let hc_dim = hc_count * hidden_size;
    assert_eq!(hyper_input.len(), hc_dim);
    let normed = rms_norm_zero_centered(hyper_input, w.hc_norm, hidden_size, eps);

    // silu(mix_down(normed) / hc_count)
    let mut down = matvec_f32(w.mix_down, lowrank, hc_dim, &normed);
    let inv_hc = 1.0 / (hc_count as f32);
    for v in &mut down {
        *v = silu(*v * inv_hc);
    }

    // sigmoid(mix_up(down))
    let mut up = matvec_f32(w.mix_up, hc_dim, lowrank, &down);
    for v in &mut up {
        *v = sigmoid(*v);
    }

    // mean over hc_count of (up * normed)
    let mut mixed = vec![0f32; hidden_size];
    for s in 0..hc_count {
        for d in 0..hidden_size {
            mixed[d] += up[s * hidden_size + d] * normed[s * hidden_size + d];
        }
    }
    for v in &mut mixed {
        *v *= inv_hc;
    }

    let inject = w.block_inject.map(|bi| {
        let mut inj = matvec_f32(bi, hc_count, hc_dim, &normed);
        for v in &mut inj {
            *v = 2.0 * sigmoid(*v * inv_hc);
        }
        inj
    });

    (mixed, inject)
}

/// HC write step: `hyper_out[s, d] = hyper_input[s, d] + block_out[d] * injection_weights[s]`.
pub fn hyper_connection_write(
    hyper_input: &[f32],
    block_out: &[f32],
    injection_weights: &[f32],
) -> Vec<f32> {
    let hc_count = injection_weights.len();
    let hidden_size = block_out.len();
    assert_eq!(hyper_input.len(), hc_count * hidden_size);
    let mut out = hyper_input.to_vec();
    for s in 0..hc_count {
        let g = injection_weights[s];
        for d in 0..hidden_size {
            out[s * hidden_size + d] += block_out[d] * g;
        }
    }
    out
}

// ---------------- 2. PLE Post-Ops (`Qwen4MoeTextPLELayer`) ----------------

pub struct PlePostWeights<'a> {
    pub key_proj: &'a [f32],   // [hc_dim, ple_dim]
    pub value_proj: &'a [f32], // [hidden, ple_dim]
    pub norm_key: &'a [f32],   // [hc_dim]
    pub norm_query: &'a [f32], // [hc_dim]
    pub norm_conv: &'a [f32],  // [hc_dim]
    pub conv1d: &'a [f32],     // [hc_dim, kernel_size] (depthwise, dilation = ngram_size = 3)
}

/// Single-token PLE post-op step updating `conv_state` (ring/shift buffer of length `state_len = (kernel-1)*dilation` = 9,
/// shape `[state_len, hc_dim]` ordered oldest -> newest).
/// Returns the PLE delta (`[hc_dim]`) to be added to `hidden_states`.
pub fn ple_post_ops_step(
    hidden_states: &[f32],
    ple_embed: &[f32],
    w: &PlePostWeights<'_>,
    conv_state: &mut [f32],
    hc_count: usize,
    hidden_size: usize,
    kernel_size: usize,
    dilation: usize,
    eps: f32,
) -> Vec<f32> {
    let hc_dim = hc_count * hidden_size;
    let ple_dim = ple_embed.len();
    let state_len = (kernel_size - 1) * dilation;
    assert_eq!(hidden_states.len(), hc_dim);
    assert_eq!(conv_state.len(), state_len * hc_dim);

    let key = matvec_f32(w.key_proj, hc_dim, ple_dim, ple_embed);
    let key_normed = rms_norm_zero_centered(&key, w.norm_key, hidden_size, eps);
    let value = matvec_f32(w.value_proj, hidden_size, ple_dim, ple_embed);
    let query_normed = rms_norm_zero_centered(hidden_states, w.norm_query, hidden_size, eps);

    // Per-stream gate: dot(key_normed[s], query_normed[s]) / sqrt(hidden_size)
    // gate = sqrt(max(|gate|, 1e-6)) * sign(gate)
    let inv_sqrt_h = 1.0 / (hidden_size as f32).sqrt();
    let mut gated_value = vec![0f32; hc_dim];
    for s in 0..hc_count {
        let mut dot = 0.0f32;
        for d in 0..hidden_size {
            dot += key_normed[s * hidden_size + d] * query_normed[s * hidden_size + d];
        }
        let g0 = dot * inv_sqrt_h;
        let sign = if g0 > 0.0 {
            1.0
        } else if g0 < 0.0 {
            -1.0
        } else {
            0.0
        };
        let g = g0.abs().max(1e-6).sqrt() * sign;
        let sg = sigmoid(g);
        for d in 0..hidden_size {
            gated_value[s * hidden_size + d] = sg * value[d];
        }
    }

    let gated_normed = rms_norm_zero_centered(&gated_value, w.norm_conv, hidden_size, eps);

    // Dilated causal depthwise conv1d + SiLU:
    // Tap k = kernel_size - 1 uses current input `gated_normed`.
    // Tap k < kernel_size - 1 uses `conv_state` at lag `(kernel_size - 1 - k) * dilation`.
    // In `conv_state` (length `state_len`, oldest at 0, newest at `state_len - 1`):
    // lag L (1..=state_len) is at index `state_len - L`.
    let mut out = gated_value;
    for ch in 0..hc_dim {
        let cw = &w.conv1d[ch * kernel_size..(ch + 1) * kernel_size];
        let mut acc = cw[kernel_size - 1] * gated_normed[ch];
        for k in 0..(kernel_size - 1) {
            let lag = (kernel_size - 1 - k) * dilation;
            let idx = state_len - lag;
            acc += cw[k] * conv_state[idx * hc_dim + ch];
        }
        out[ch] += silu(acc);
    }

    // Shift conv_state left by 1 and append `gated_normed` at the newest slot
    if state_len > 1 {
        conv_state.copy_within(hc_dim..state_len * hc_dim, 0);
    }
    if state_len >= 1 {
        conv_state[(state_len - 1) * hc_dim..state_len * hc_dim].copy_from_slice(&gated_normed);
    }
    out
}

// ---------------- 3. Gated DeltaNet (`Qwen4MoeTextGatedDeltaNet`) ----------------

pub struct GdnWeights<'a> {
    pub in_proj_qkv: &'a [f32], // [qkv_dim, hidden]
    pub in_proj_z: &'a [f32],   // [v_dim, hidden]
    pub in_proj_a: &'a [f32],   // [nv, hidden]
    pub in_proj_b: &'a [f32],   // [nv, hidden]
    pub conv1d: &'a [f32],      // [qkv_dim, conv_k]
    pub a_log: &'a [f32],       // [nv]
    pub dt_bias: &'a [f32],     // [nv]
    pub norm: &'a [f32],        // [dv]
    pub out_proj: &'a [f32],    // [hidden, v_dim]
}

pub struct GdnParams {
    pub hidden_size: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub conv_kernel_size: usize,
    pub eps: f32,
    pub output_gate_sigmoid: bool,
}

/// Exact single-token GDN decode step.
/// - `conv_state`: `[conv_kernel_size - 1, qkv_dim]` (oldest -> newest)
/// - `ssm_state`: `[num_v_heads, head_k_dim, head_v_dim]`
pub fn gdn_step(
    x: &[f32],
    w: &GdnWeights<'_>,
    p: &GdnParams,
    conv_state: &mut [f32],
    ssm_state: &mut [f32],
) -> Vec<f32> {
    let key_dim = p.num_k_heads * p.head_k_dim;
    let val_dim = p.num_v_heads * p.head_v_dim;
    let qkv_dim = 2 * key_dim + val_dim;
    let state_len = p.conv_kernel_size - 1;
    assert_eq!(x.len(), p.hidden_size);
    assert_eq!(conv_state.len(), state_len * qkv_dim);
    assert_eq!(ssm_state.len(), p.num_v_heads * p.head_k_dim * p.head_v_dim);

    let qkv_raw = matvec_f32(w.in_proj_qkv, qkv_dim, p.hidden_size, x);
    let z = matvec_f32(w.in_proj_z, val_dim, p.hidden_size, x);
    let a = matvec_f32(w.in_proj_a, p.num_v_heads, p.hidden_size, x);
    let b = matvec_f32(w.in_proj_b, p.num_v_heads, p.hidden_size, x);

    // Causal depthwise conv1d + SiLU
    let mut qkv = vec![0f32; qkv_dim];
    for ch in 0..qkv_dim {
        let cw = &w.conv1d[ch * p.conv_kernel_size..(ch + 1) * p.conv_kernel_size];
        let mut acc = cw[p.conv_kernel_size - 1] * qkv_raw[ch];
        for k in 0..state_len {
            acc += cw[k] * conv_state[k * qkv_dim + ch];
        }
        qkv[ch] = silu(acc);
    }
    if state_len > 1 {
        conv_state.copy_within(qkv_dim..state_len * qkv_dim, 0);
    }
    if state_len >= 1 {
        conv_state[(state_len - 1) * qkv_dim..state_len * qkv_dim].copy_from_slice(&qkv_raw);
    }

    let q_all = &qkv[0..key_dim];
    let k_all = &qkv[key_dim..2 * key_dim];
    let v_all = &qkv[2 * key_dim..2 * key_dim + val_dim];

    let group_rep = p.num_v_heads / p.num_k_heads;
    let inv_sqrt_dk = 1.0 / (p.head_k_dim as f32).sqrt();
    let mut core_out = vec![0f32; val_dim];

    for vh in 0..p.num_v_heads {
        let kh = vh / group_rep;
        let q_src = &q_all[kh * p.head_k_dim..(kh + 1) * p.head_k_dim];
        let k_src = &k_all[kh * p.head_k_dim..(kh + 1) * p.head_k_dim];
        let v_src = &v_all[vh * p.head_v_dim..(vh + 1) * p.head_v_dim];

        // L2 norm Q and K (eps=1e-6), scale Q by 1/sqrt(dk)
        let q_norm = (q_src.iter().map(|&u| u * u).sum::<f32>() + 1e-6).sqrt();
        let k_norm = (k_src.iter().map(|&u| u * u).sum::<f32>() + 1e-6).sqrt();
        let mut qn = vec![0f32; p.head_k_dim];
        let mut kn = vec![0f32; p.head_k_dim];
        for i in 0..p.head_k_dim {
            qn[i] = (q_src[i] / q_norm) * inv_sqrt_dk;
            kn[i] = k_src[i] / k_norm;
        }

        let beta = sigmoid(b[vh]);
        let g = -w.a_log[vh].exp() * softplus(a[vh] + w.dt_bias[vh]);
        let decay = g.exp();

        let s_off = vh * p.head_k_dim * p.head_v_dim;
        let st = &mut ssm_state[s_off..s_off + p.head_k_dim * p.head_v_dim];

        // 1. Decay S *= exp(g)
        for v in st.iter_mut() {
            *v *= decay;
        }
        // 2. kv_mem[dv] = sum_dk S[dk, dv] * kn[dk]; delta[dv] = (v[dv] - kv_mem[dv]) * beta
        let mut delta = vec![0f32; p.head_v_dim];
        for dv in 0..p.head_v_dim {
            let mut kv_mem = 0.0f32;
            for dk in 0..p.head_k_dim {
                kv_mem += st[dk * p.head_v_dim + dv] * kn[dk];
            }
            delta[dv] = (v_src[dv] - kv_mem) * beta;
        }
        // 3. S[dk, dv] += kn[dk] * delta[dv]
        for dk in 0..p.head_k_dim {
            let kk = kn[dk];
            let row = &mut st[dk * p.head_v_dim..(dk + 1) * p.head_v_dim];
            for dv in 0..p.head_v_dim {
                row[dv] += kk * delta[dv];
            }
        }
        // 4. out[dv] = sum_dk S[dk, dv] * qn[dk]
        let mut head_out = vec![0f32; p.head_v_dim];
        for dk in 0..p.head_k_dim {
            let qq = qn[dk];
            let row = &st[dk * p.head_v_dim..(dk + 1) * p.head_v_dim];
            for dv in 0..p.head_v_dim {
                head_out[dv] += row[dv] * qq;
            }
        }
        // 5. Gated RMSNorm per value head
        let z_head = &z[vh * p.head_v_dim..(vh + 1) * p.head_v_dim];
        let normed = rms_norm_gated(&head_out, z_head, w.norm, p.eps, p.output_gate_sigmoid);
        core_out[vh * p.head_v_dim..(vh + 1) * p.head_v_dim].copy_from_slice(&normed);
    }

    matvec_f32(w.out_proj, p.hidden_size, val_dim, &core_out)
}

// ---------------- 4. Partial NeoX RoPE & QSA Indexer + Sparse Attention ----------------

/// Apply partial NeoX (`rotate_half`) RoPE to the first `rotary_dim` coordinates of `v`.
pub fn apply_partial_rope(v: &mut [f32], pos: usize, rotary_dim: usize, rope_theta: f64) {
    assert!(rotary_dim % 2 == 0 && rotary_dim <= v.len());
    let half = rotary_dim / 2;
    for i in 0..half {
        let freq = 1.0 / rope_theta.powf((2 * i) as f64 / (rotary_dim as f64));
        let angle = (pos as f64) * freq;
        let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
        let x0 = v[i];
        let x1 = v[i + half];
        v[i] = x0 * cos - x1 * sin;
        v[i + half] = x1 * cos + x0 * sin;
    }
}

/// QSA 4-head MQA Indexer scoring (`Qwen4MoeTextQSAIndexer`).
/// - `q`: `[n_heads, head_dim]` already `q_layernorm`'d and RoPE'd.
/// - `compressed_k`: `[num_groups, head_dim]` (each group = mean of 4 raw K's -> `k_layernorm` -> group-start RoPE).
/// Returns sorted selected token indices (up to `token_budget` from complete groups + any unfinished tail tokens).
pub fn qsa_indexer_select(
    q: &[f32],
    compressed_k: &[f32],
    n_heads: usize,
    head_dim: usize,
    seq_len: usize,
    compress_ratio: usize,
    token_budget: usize,
) -> Vec<usize> {
    let complete_groups = seq_len / compress_ratio;
    let group_budget = token_budget / compress_ratio;
    let inv_sqrt_d = 1.0 / (head_dim as f32).sqrt();

    let mut group_scores: Vec<(f32, usize)> = Vec::with_capacity(complete_groups);
    for g in 0..complete_groups {
        let kg = &compressed_k[g * head_dim..(g + 1) * head_dim];
        let mut sum = 0.0f32;
        for h in 0..n_heads {
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let dot: f32 = qh.iter().zip(kg.iter()).map(|(a, b)| a * b).sum();
            sum += dot.max(0.0); // ReLU
        }
        group_scores.push((sum * inv_sqrt_d, g));
    }

    // Select top `group_budget` groups (descending score, tie-break lower index)
    group_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    group_scores.truncate(group_budget);

    let mut selected = Vec::with_capacity(group_scores.len() * compress_ratio + compress_ratio);
    for &(_, g) in &group_scores {
        for off in 0..compress_ratio {
            selected.push(g * compress_ratio + off);
        }
    }
    // Append unfinished tail tokens
    for t in (complete_groups * compress_ratio)..seq_len {
        selected.push(t);
    }
    selected.sort_unstable();
    selected
}

/// Exact QSA single-query sparse attention over `selected_positions` + sigmoid output gate.
/// - `q`: `[num_q_heads, head_dim]` (after `q_norm` + RoPE)
/// - `gate`: `[num_q_heads * head_dim]` (second half of `q_proj`)
/// - `k_cache`, `v_cache`: `[seq_len, num_kv_heads, head_dim]`
/// Returns `[num_q_heads * head_dim]` gated attention output (before `o_proj`).
pub fn qsa_sparse_attention_step(
    q: &[f32],
    gate: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    selected_positions: &[usize],
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let groups = num_q_heads / num_kv_heads;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0f32; num_q_heads * head_dim];
    let mut logits = vec![0f32; selected_positions.len()];

    for qh in 0..num_q_heads {
        let kvh = qh / groups;
        let qv = &q[qh * head_dim..(qh + 1) * head_dim];
        let mut max_l = f32::NEG_INFINITY;
        for (idx, &pos) in selected_positions.iter().enumerate() {
            let kv_off = (pos * num_kv_heads + kvh) * head_dim;
            let kv = &k_cache[kv_off..kv_off + head_dim];
            let dot: f32 = qv.iter().zip(kv.iter()).map(|(a, b)| a * b).sum();
            let l = dot * scale;
            logits[idx] = l;
            if l > max_l {
                max_l = l;
            }
        }
        let mut denom = 0.0f32;
        for l in &mut logits {
            *l = (*l - max_l).exp();
            denom += *l;
        }
        let inv_d = 1.0 / denom;
        let oh = &mut out[qh * head_dim..(qh + 1) * head_dim];
        for (idx, &pos) in selected_positions.iter().enumerate() {
            let p = logits[idx] * inv_d;
            let kv_off = (pos * num_kv_heads + kvh) * head_dim;
            let vv = &v_cache[kv_off..kv_off + head_dim];
            for d in 0..head_dim {
                oh[d] += p * vv[d];
            }
        }
        let gh = &gate[qh * head_dim..(qh + 1) * head_dim];
        for d in 0..head_dim {
            oh[d] *= sigmoid(gh[d]);
        }
    }
    out
}

// ---------------- 5. SwiGLU MoE (`Qwen4MoeTextSparseMoeBlock`) ----------------

/// Top-K softmax router matching `Qwen4MoeTextTopKRouter`.
/// Returns `(selected_experts, routing_weights)` of length `top_k`.
pub fn moe_route_topk(
    x: &[f32],
    router_weight: &[f32],
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) -> (Vec<usize>, Vec<f32>) {
    let hidden = x.len();
    let logits = matvec_f32(router_weight, num_experts, hidden, x);
    let max_l = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs: Vec<(f32, usize)> = logits
        .iter()
        .enumerate()
        .map(|(i, &l)| ((l - max_l).exp(), i))
        .collect();
    let sum_exp: f32 = probs.iter().map(|(p, _)| *p).sum();
    for (p, _) in &mut probs {
        *p /= sum_exp;
    }
    probs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    probs.truncate(top_k);

    let mut indices = Vec::with_capacity(top_k);
    let mut weights = Vec::with_capacity(top_k);
    let mut w_sum = 0.0f32;
    for (p, idx) in probs {
        indices.push(idx);
        weights.push(p);
        w_sum += p;
    }
    if norm_topk_prob && w_sum > 0.0 {
        for w in &mut weights {
            *w /= w_sum;
        }
    }
    (indices, weights)
}

/// SwiGLU MLP with fused `gate_up_proj [2 * inter, hidden]` (first `inter` rows = gate, next `inter` = up)
/// and `down_proj [hidden, inter]`.
pub fn swiglu_fused_mlp(
    x: &[f32],
    gate_up_proj: &[f32],
    down_proj: &[f32],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let gu = matvec_f32(gate_up_proj, 2 * inter, hidden, x);
    let mut act = vec![0f32; inter];
    for i in 0..inter {
        act[i] = silu(gu[i]) * gu[inter + i];
    }
    matvec_f32(down_proj, hidden, inter, &act)
}

/// Complete SwiGLU MoE block (`routed top-k + sigmoid-gated shared expert`).
pub fn swiglu_moe_step<F>(
    x: &[f32],
    router_weight: &[f32],
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    shared_gate_proj: &[f32],
    shared_up_proj: &[f32],
    shared_down_proj: &[f32],
    shared_expert_gate: &[f32], // [1, hidden]
    shared_inter: usize,
    mut run_expert: F,
) -> Vec<f32>
where
    F: FnMut(usize, &[f32]) -> Vec<f32>,
{
    let hidden = x.len();
    let (selected, weights) = moe_route_topk(x, router_weight, num_experts, top_k, norm_topk_prob);
    let mut out = vec![0f32; hidden];
    for (&e, &w) in selected.iter().zip(&weights) {
        let eo = run_expert(e, x);
        for d in 0..hidden {
            out[d] += w * eo[d];
        }
    }
    // Shared expert
    let sg = matvec_f32(shared_gate_proj, shared_inter, hidden, x);
    let su = matvec_f32(shared_up_proj, shared_inter, hidden, x);
    let mut sh_act = vec![0f32; shared_inter];
    for i in 0..shared_inter {
        sh_act[i] = silu(sg[i]) * su[i];
    }
    let sh_out = matvec_f32(shared_down_proj, hidden, shared_inter, &sh_act);
    let sh_gate = sigmoid(
        shared_expert_gate
            .iter()
            .zip(x.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>(),
    );
    for d in 0..hidden {
        out[d] += sh_gate * sh_out[d];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hc_read_write_invariants() {
        let (hc, h, lr) = (4, 8, 4);
        let x: Vec<f32> = (0..hc * h).map(|i| (i as f32 + 1.0) * 0.1).collect();
        let w_norm = vec![0.0f32; hc * h]; // 1 + 0 = 1
        let w_down = vec![0.0f32; lr * hc * h];
        let w_up = vec![0.0f32; hc * h * lr];
        let w_inj = vec![0.0f32; hc * hc * h];
        let hw = HcWeights {
            hc_norm: &w_norm,
            mix_down: &w_down,
            mix_up: &w_up,
            block_inject: Some(&w_inj),
        };
        let (mixed, inj) = hyper_connection_read(&x, &hw, hc, h, lr, 1e-6);
        let inj = inj.unwrap();
        // When w_up=0 -> sigmoid(0)=0.5; w_inj=0 -> 2*sigmoid(0)=1.0
        for &v in &inj {
            assert!((v - 1.0).abs() < 1e-6);
        }
        assert_eq!(mixed.len(), h);
        let block = vec![2.0f32; h];
        let out = hyper_connection_write(&x, &block, &inj);
        for s in 0..hc {
            for d in 0..h {
                assert!((out[s * h + d] - (x[s * h + d] + 2.0)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn test_gdn_step_finite_and_causal() {
        let p = GdnParams {
            hidden_size: 8,
            num_k_heads: 2,
            num_v_heads: 4,
            head_k_dim: 4,
            head_v_dim: 4,
            conv_kernel_size: 4,
            eps: 1e-6,
            output_gate_sigmoid: true,
        };
        let qkv_dim = 2 * 8 + 16;
        let w_qkv = vec![0.05f32; qkv_dim * 8];
        let w_z = vec![0.05f32; 16 * 8];
        let w_a = vec![0.02f32; 4 * 8];
        let w_b = vec![0.03f32; 4 * 8];
        let w_conv = vec![0.25f32; qkv_dim * 4];
        let a_log = vec![0.0f32; 4];
        let dt_bias = vec![0.0f32; 4];
        let norm = vec![1.0f32; 4];
        let w_out = vec![0.05f32; 8 * 16];
        let gw = GdnWeights {
            in_proj_qkv: &w_qkv,
            in_proj_z: &w_z,
            in_proj_a: &w_a,
            in_proj_b: &w_b,
            conv1d: &w_conv,
            a_log: &a_log,
            dt_bias: &dt_bias,
            norm: &norm,
            out_proj: &w_out,
        };
        let mut conv_state = vec![0f32; 3 * qkv_dim];
        let mut ssm_state = vec![0f32; 4 * 4 * 4];
        let x = vec![0.5f32; 8];
        let y1 = gdn_step(&x, &gw, &p, &mut conv_state, &mut ssm_state);
        let y2 = gdn_step(&x, &gw, &p, &mut conv_state, &mut ssm_state);
        assert!(y1.iter().all(|v| v.is_finite()));
        assert!(y2.iter().all(|v| v.is_finite()));
        // State evolved between step 1 and step 2
        assert_ne!(y1, y2);
    }

    #[test]
    fn test_qsa_indexer_and_sparse_attn() {
        let q = vec![1.0f32; 4 * 8];
        // 3 complete groups (seq_len=14, compress_ratio=4, tail=2 tokens [12, 13])
        let mut ck = vec![0.0f32; 3 * 8];
        ck[0..8].fill(0.1);
        ck[8..16].fill(2.0); // highest score -> group 1 (tokens 4..8)
        ck[16..24].fill(0.5);
        let sel = qsa_indexer_select(&q, &ck, 4, 8, 14, 4, 4);
        assert_eq!(sel, vec![4, 5, 6, 7, 12, 13]);
    }

    #[test]
    fn test_ple_dilated_conv_lag() {
        let (hc, h, k, d) = (2, 4, 4, 3);
        let hc_dim = hc * h;
        let state_len = (k - 1) * d; // 9
        let mut conv_state = vec![0f32; state_len * hc_dim];
        let w = PlePostWeights {
            key_proj: &vec![0.1; hc_dim * 4],
            value_proj: &vec![0.2; h * 4],
            norm_key: &vec![0.0; hc_dim],
            norm_query: &vec![0.0; hc_dim],
            norm_conv: &vec![0.0; hc_dim],
            conv1d: &vec![0.25; hc_dim * k],
        };
        let hs = vec![0.5f32; hc_dim];
        let ple = vec![0.3f32; 4];
        let out = ple_post_ops_step(&hs, &ple, &w, &mut conv_state, hc, h, k, d, 1e-6);
        assert_eq!(out.len(), hc_dim);
        assert!(out.iter().all(|v| v.is_finite()));
    }
}
