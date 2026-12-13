//! OpenAI-compatible HTTP endpoints:
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions` (streaming SSE + non-streaming, tool calls, `reasoning_effort`,
//!   `reasoning_content` + `content` split, Qwen4 recommended sampling defaults, llama.cpp `timings`)
//! - `POST /v1/responses` (OpenAI Responses API, streaming SSE + non-streaming)

use std::sync::Arc;

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::chat::{
    AssistantDelta, AssistantStreamParser, CanonicalMessage, CanonicalTool, ParsedToolCall,
    ReasoningEffort,
};
use crate::engine::{EngineEvent, FinishReason, GenParams, ImageInput, request_id};
use crate::http::{AppState, RequestTiming, decode_data_url, openai_error, unix_timestamp};

// ======================== /v1/models ========================

pub async fn list_models(State(st): State<Arc<AppState>>) -> Response {
    let created = unix_timestamp();
    let data: Vec<Value> = st
        .cfg
        .available_models()
        .into_iter()
        .map(|id| {
            json!({
                "id": id,
                "model": id,
                "object": "model",
                "created": created,
                "owned_by": "q4x",
                "context_window": st.cfg.ctx,
                "status": {
                    "value": "loaded"
                }
            })
        })
        .collect();
    axum::Json(json!({
        "object": "list",
        "data": data
    }))
    .into_response()
}

// ======================== /v1/chat/completions ========================

#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<u64>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    #[serde(default)]
    pub chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// Per-request toggle for loaded runtime control vector (`false` sets scale=0.0).
    #[serde(default)]
    pub control_vector: Option<bool>,
    /// Alias for `control_vector` matching Strata's request parameter name.
    #[serde(default)]
    pub experimental_speed_projection: Option<bool>,
    /// Explicit per-request runtime control vector scale override.
    #[serde(default)]
    pub cvec_scale: Option<f32>,
    /// Per-request overlays: array of names (`["styletune", "uncensored"]`) or map (`{"uncensored": 1.4}`).
    #[serde(default)]
    pub overlays: Option<Value>,
    #[serde(default)]
    pub attn_overlay: Option<String>,
    #[serde(default)]
    pub lm_head_overlay: Option<String>,
    #[serde(default)]
    pub writer_overlay: Option<String>,
    #[serde(default)]
    pub writer_scale: Option<f32>,
    /// OpenAI Predicted Outputs (`{"type": "content", "content": "..."}`, array of text parts, or string).
    #[serde(default)]
    pub prediction: Option<Value>,
    /// Per-request Burst Speculative Editing toggle (`true`/`false`; omits to use server `--burst-edit` flag).
    #[serde(default)]
    pub burst_edit: Option<bool>,
}

const PRED_MAX_TOKENS: usize = 32_768;
const PRED_SENTINEL: u32 = u32::MAX;

/// Parse OpenAI Predicted Outputs (`prediction` field) into sentinel-separated token IDs.
fn parse_openai_prediction(
    pred: Option<&Value>,
    tok: &dyn crate::chat::ChatTokenizer,
) -> Option<Vec<u32>> {
    let val = pred?;
    let mut texts: Vec<String> = Vec::new();
    fn collect_text(v: &Value, out: &mut Vec<String>) {
        match v {
            Value::String(s) if !s.is_empty() => out.push(s.clone()),
            Value::Array(arr) => {
                for item in arr {
                    collect_text(item, out);
                }
            }
            Value::Object(map) => {
                if let Some(c) = map.get("content") {
                    collect_text(c, out);
                } else if let Some(t) = map.get("text") {
                    collect_text(t, out);
                }
            }
            _ => {}
        }
    }
    collect_text(val, &mut texts);
    if texts.is_empty() {
        return None;
    }
    let mut out: Vec<u32> = Vec::new();
    for t in &texts {
        let ids = tok.encode_plain(t);
        if ids.is_empty() {
            continue;
        }
        if !out.is_empty() {
            if out.len() + 1 >= PRED_MAX_TOKENS {
                break;
            }
            out.push(PRED_SENTINEL);
        }
        let room = PRED_MAX_TOKENS.saturating_sub(out.len());
        if room == 0 {
            break;
        }
        out.extend_from_slice(&ids[..ids.len().min(room)]);
    }
    if out.is_empty() { None } else { Some(out) }
}

pub(crate) fn resolve_cvec_scale(
    cvec_scale: Option<f32>,
    control_vector: Option<bool>,
    experimental_speed_projection: Option<bool>,
) -> Option<f32> {
    if let Some(s) = cvec_scale {
        return Some(s);
    }
    match control_vector.or(experimental_speed_projection) {
        Some(false) => Some(0.0),
        _ => None,
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: bool,
}

#[derive(Debug, Deserialize, Default)]
pub struct ChatTemplateKwargs {
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
}

pub async fn chat_completions(
    State(st): State<Arc<AppState>>,
    axum::Json(req): axum::Json<ChatCompletionRequest>,
) -> Response {
    let model = req
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| st.cfg.model_name.clone());

    let overlays = match st.cfg.resolve_overlays(
        &model,
        req.overlays.as_ref(),
        req.attn_overlay.as_deref(),
        req.lm_head_overlay.as_deref(),
        req.writer_overlay.as_deref(),
        req.writer_scale,
    ) {
        Ok(ov) => ov,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let enable_thinking = req
        .enable_thinking
        .or_else(|| req.chat_template_kwargs.as_ref().and_then(|k| k.enable_thinking));
    let effort_str = req
        .reasoning_effort
        .as_deref()
        .or_else(|| req.reasoning.as_ref().and_then(|r| r.effort.as_deref()))
        .or_else(|| {
            req.chat_template_kwargs
                .as_ref()
                .and_then(|k| k.reasoning_effort.as_deref())
        });
    let effort = match ReasoningEffort::resolve(enable_thinking, effort_str) {
        Ok(e) => e,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let (messages, images) = match parse_openai_messages(&req.messages, st.engine.supports_vision()) {
        Ok(v) => v,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let raw_tools = parse_openai_tools(req.tools.as_deref());
    let (tools, tools_enabled) = match apply_openai_tool_choice(raw_tools, req.tool_choice.as_ref()) {
        Ok(v) => v,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let single_tool = req.parallel_tool_calls == Some(false);
    let preserve_thinking = req
        .preserve_thinking
        .or_else(|| req.chat_template_kwargs.as_ref().and_then(|k| k.preserve_thinking))
        .unwrap_or(st.cfg.preserve_thinking);

    let prompt_ids = match st.tok.render_chat_tokens_with_preserve(
        &messages,
        &tools,
        effort,
        true,
        preserve_thinking,
    ) {
        Ok(ids) => ids,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    if prompt_ids.len() >= st.cfg.ctx {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("prompt length {} exceeds context limit {}", prompt_ids.len(), st.cfg.ctx),
        );
    }

    let mut sampling = effort.default_sampling();
    if overlays.lm_head.as_deref().is_some_and(|n| n.eq_ignore_ascii_case("styletune")) {
        sampling.temperature = 1.0;
        sampling.top_p = 0.95;
        sampling.presence_penalty = 0.25;
    }
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    if let Some(k) = req.top_k {
        sampling.top_k = k;
    }
    if let Some(pp) = req.presence_penalty {
        sampling.presence_penalty = pp;
    }
    if let Some(rp) = req.repetition_penalty {
        sampling.repetition_penalty = rp;
    }
    sampling.seed = req.seed;

    let requested_max = req
        .max_completion_tokens
        .or(req.max_tokens)
        .unwrap_or(st.cfg.default_max_tokens);
    let max_new = requested_max.min(st.cfg.ctx.saturating_sub(prompt_ids.len()));

    let prediction = parse_openai_prediction(req.prediction.as_ref(), st.tok.as_ref());
    let burst_edit = req.burst_edit.or(if prediction.is_some() { Some(true) } else { None });
    let params = GenParams {
        max_new,
        sampling,
        stop_token_ids: st.tok.control_ids().stop_ids(),
        images: Arc::new(images),
        max_draft: 127,
        cvec_scale: resolve_cvec_scale(
            req.cvec_scale,
            req.control_vector,
            req.experimental_speed_projection,
        ),
        overlays,
        burst_edit,
        prediction,
    };

    let id = request_id("chatcmpl-");
    let created = unix_timestamp();
    let n_prompt = prompt_ids.len();
    let rx = match st.engine.submit(id.clone(), prompt_ids, params) {
        Ok(rx) => rx,
        Err(e) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("{e:#}"),
            );
        }
    };

    if req.stream {
        let include_usage = req.stream_options.map(|s| s.include_usage).unwrap_or(true);
        stream_chat_sse(
            st,
            rx,
            id,
            model,
            created,
            n_prompt,
            effort.is_thinking(),
            include_usage,
            tools,
            tools_enabled,
            single_tool,
        )
    } else {
        complete_chat_json(
            st,
            rx,
            id,
            model,
            created,
            n_prompt,
            effort.is_thinking(),
            tools,
            tools_enabled,
            single_tool,
        )
        .await
    }
}

fn apply_openai_tool_choice(
    tools: Vec<CanonicalTool>,
    tool_choice: Option<&Value>,
) -> anyhow::Result<(Vec<CanonicalTool>, bool)> {
    let Some(tc) = tool_choice else {
        let enabled = !tools.is_empty();
        return Ok((tools, enabled));
    };
    if let Some(s) = tc.as_str() {
        return match s {
            "none" => Ok((Vec::new(), false)),
            "auto" | "required" => {
                let enabled = !tools.is_empty();
                Ok((tools, enabled))
            }
            other => anyhow::bail!("unsupported tool_choice {other:?}"),
        };
    }
    if let Some(obj) = tc.as_object() {
        let ty = obj.get("type").and_then(Value::as_str).unwrap_or("");
        if ty == "none" {
            return Ok((Vec::new(), false));
        }
        if ty == "auto" || ty == "required" {
            let enabled = !tools.is_empty();
            return Ok((tools, enabled));
        }
        if let Some(name) = obj
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .or_else(|| obj.get("name").and_then(Value::as_str))
        {
            let filtered: Vec<CanonicalTool> = tools.into_iter().filter(|t| t.name == name).collect();
            if filtered.is_empty() {
                anyhow::bail!("tool_choice requested unknown tool {name:?}");
            }
            return Ok((filtered, true));
        }
    }
    anyhow::bail!("invalid tool_choice value")
}

#[allow(clippy::too_many_arguments)]
async fn complete_chat_json(
    st: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    id: String,
    model: String,
    created: u64,
    n_prompt: usize,
    prefilled_think_open: bool,
    tools: Vec<CanonicalTool>,
    tools_enabled: bool,
    single_tool: bool,
) -> Response {
    let mut parser = AssistantStreamParser::new_with_tool_config(
        st.tok.clone(),
        prefilled_think_open,
        &tools,
        tools_enabled,
    );
    let mut timing = RequestTiming::for_request(st.live.clone(), n_prompt);
    let mut finish = FinishReason::Stop;

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Prefilled {
                cached_prompt_tokens,
                ..
            } => {
                timing.record_prefill(cached_prompt_tokens);
            }
            EngineEvent::Token(t) => {
                timing.record_token();
                let deltas = parser.push_token(t);
                if single_tool
                    && deltas
                        .iter()
                        .any(|d| matches!(d, AssistantDelta::ToolCall(_)))
                {
                    finish = FinishReason::Stop;
                    break;
                }
            }
            EngineEvent::Done { finish: f, .. } => {
                finish = f;
                break;
            }
            EngineEvent::Error(e) => {
                return openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e);
            }
        }
    }

    let parsed = parser.into_parsed();
    let finish_reason = if !parsed.tool_calls.is_empty() && finish == FinishReason::Stop {
        "tool_calls"
    } else {
        match finish {
            FinishReason::Stop => "stop",
            FinishReason::Length => "length",
            FinishReason::Cancelled => "stop",
        }
    };

    let mut msg = serde_json::Map::new();
    msg.insert("role".into(), json!("assistant"));
    msg.insert(
        "content".into(),
        parsed.content.map(Value::String).unwrap_or(Value::Null),
    );
    if let Some(rc) = parsed.reasoning_content {
        msg.insert("reasoning_content".into(), Value::String(rc));
    }
    if !parsed.tool_calls.is_empty() {
        let tcs: Vec<Value> = parsed
            .tool_calls
            .iter()
            .map(|tc| {
                json!({
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into())
                    }
                })
            })
            .collect();
        msg.insert("tool_calls".into(), Value::Array(tcs));
    }

    let completion_tokens = timing.predicted_n;
    let body = json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "system_fingerprint": "q4x",
        "choices": [{
            "index": 0,
            "message": Value::Object(msg),
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": n_prompt,
            "completion_tokens": completion_tokens,
            "total_tokens": n_prompt + completion_tokens,
            "prompt_cache_hit_tokens": timing.cached_prompt_n,
            "prompt_tokens_details": {
                "cached_tokens": timing.cached_prompt_n
            }
        },
        "timings": timing.to_json(n_prompt)
    });

    axum::Json(body).into_response()
}

#[allow(clippy::too_many_arguments)]
fn stream_chat_sse(
    st: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    id: String,
    model: String,
    created: u64,
    n_prompt: usize,
    prefilled_think_open: bool,
    include_usage: bool,
    tools: Vec<CanonicalTool>,
    tools_enabled: bool,
    single_tool: bool,
) -> Response {
    let keepalive = st.cfg.keepalive;
    let (tx, body_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut parser = AssistantStreamParser::new_with_tool_config(
            st.tok.clone(),
            prefilled_think_open,
            &tools,
            tools_enabled,
        );
        let mut timing = RequestTiming::for_request(st.live.clone(), n_prompt);
        let mut sent_role = false;
        let mut tool_idx = 0usize;
        let mut finish = FinishReason::Stop;

        let send_json = |tx: &mpsc::Sender<Result<Bytes, std::io::Error>>, v: &Value| {
            let line = format!("data: {}\n\n", v);
            let tx = tx.clone();
            async move { tx.send(Ok(Bytes::from(line))).await.is_ok() }
        };

        loop {
            let ev = tokio::select! {
                ev = rx.recv() => ev,
                _ = tokio::time::sleep(keepalive) => {
                    if tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                        return;
                    }
                    continue;
                }
            };

            let Some(ev) = ev else { break };
            match ev {
                EngineEvent::Prefilled {
                    cached_prompt_tokens,
                    ..
                } => {
                    timing.record_prefill(cached_prompt_tokens);
                    if !sent_role {
                        sent_role = true;
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "system_fingerprint": "q4x",
                            "choices": [{
                                "index": 0,
                                "delta": {"role": "assistant"},
                                "finish_reason": Value::Null
                            }]
                        });
                        if !send_json(&tx, &chunk).await {
                            return;
                        }
                    }
                }
                EngineEvent::Token(t) => {
                    timing.record_token();
                    if !sent_role {
                        sent_role = true;
                        let chunk = json!({
                            "id": id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model,
                            "system_fingerprint": "q4x",
                            "choices": [{
                                "index": 0,
                                "delta": {"role": "assistant"},
                                "finish_reason": Value::Null
                            }]
                        });
                        if !send_json(&tx, &chunk).await {
                            return;
                        }
                    }
                    let mut hit_single_tool = false;
                    for delta in parser.push_token(t) {
                        let is_tc = matches!(delta, AssistantDelta::ToolCall(_));
                        if !emit_chat_delta(&tx, &id, &model, created, delta, &mut tool_idx).await {
                            return;
                        }
                        if single_tool && is_tc {
                            hit_single_tool = true;
                            break;
                        }
                    }
                    if hit_single_tool {
                        finish = FinishReason::Stop;
                        break;
                    }
                }
                EngineEvent::Done { finish: f, .. } => {
                    finish = f;
                    break;
                }
                EngineEvent::Error(e) => {
                    let err_chunk = json!({"error": {"message": e, "type": "server_error"}});
                    let _ = send_json(&tx, &err_chunk).await;
                    let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
                    return;
                }
            }
        }

        for delta in parser.flush() {
            if !emit_chat_delta(&tx, &id, &model, created, delta, &mut tool_idx).await {
                return;
            }
        }

        let finish_reason = if tool_idx > 0 && finish == FinishReason::Stop {
            "tool_calls"
        } else {
            match finish {
                FinishReason::Stop | FinishReason::Cancelled => "stop",
                FinishReason::Length => "length",
            }
        };

        let mut final_chunk = json!({
            "id": id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "system_fingerprint": "q4x",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": finish_reason
            }],
            "timings": timing.to_json(n_prompt)
        });
        if include_usage {
            final_chunk["usage"] = json!({
                "prompt_tokens": n_prompt,
                "completion_tokens": timing.predicted_n,
                "total_tokens": n_prompt + timing.predicted_n,
                "prompt_cache_hit_tokens": timing.cached_prompt_n,
                "prompt_tokens_details": {
                    "cached_tokens": timing.cached_prompt_n
                }
            });
        }
        let _ = send_json(&tx, &final_chunk).await;
        let _ = tx.send(Ok(Bytes::from_static(b"data: [DONE]\n\n"))).await;
    });

    sse_response(body_rx)
}

async fn emit_chat_delta(
    tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    id: &str,
    model: &str,
    created: u64,
    delta: AssistantDelta,
    tool_idx: &mut usize,
) -> bool {
    let delta_obj = match delta {
        AssistantDelta::Reasoning(s) => json!({"reasoning_content": s}),
        AssistantDelta::Content(s) => json!({"content": s}),
        AssistantDelta::ToolCallStart { index, id, name } => {
            *tool_idx = (*tool_idx).max(index + 1);
            json!({
                "tool_calls": [{
                    "index": index,
                    "id": id,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": ""
                    }
                }]
            })
        }
        AssistantDelta::ToolCallArgsDelta {
            index,
            arguments_delta,
        } => {
            json!({
                "tool_calls": [{
                    "index": index,
                    "function": {
                        "arguments": arguments_delta
                    }
                }]
            })
        }
        AssistantDelta::ToolCall(_) => {
            // Incremental `ToolCallStart` + `ToolCallArgsDelta` already streamed every byte!
            return true;
        }
    };
    let chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "system_fingerprint": "q4x",
        "choices": [{
            "index": 0,
            "delta": delta_obj,
            "finish_reason": Value::Null
        }]
    });
    tx.send(Ok(Bytes::from(format!("data: {chunk}\n\n"))))
        .await
        .is_ok()
}

// ======================== /v1/responses ========================

#[derive(Debug, Deserialize)]
pub struct ResponsesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub input: Value,
    #[serde(default)]
    pub instructions: Option<String>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub max_output_tokens: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub reasoning: Option<ResponsesReasoning>,
    #[serde(default)]
    pub control_vector: Option<bool>,
    #[serde(default)]
    pub experimental_speed_projection: Option<bool>,
    #[serde(default)]
    pub cvec_scale: Option<f32>,
    #[serde(default)]
    pub overlays: Option<Value>,
    #[serde(default)]
    pub attn_overlay: Option<String>,
    #[serde(default)]
    pub lm_head_overlay: Option<String>,
    #[serde(default)]
    pub writer_overlay: Option<String>,
    #[serde(default)]
    pub writer_scale: Option<f32>,
    /// OpenAI Predicted Outputs (`{"type": "content", "content": "..."}`, array of text parts, or string).
    #[serde(default)]
    pub prediction: Option<Value>,
    /// Per-request Burst Speculative Editing toggle (`true`/`false`; omits to use server `--burst-edit` flag).
    #[serde(default)]
    pub burst_edit: Option<bool>,
}

#[derive(Debug, Deserialize, Default)]
pub struct ResponsesReasoning {
    #[serde(default)]
    pub effort: Option<String>,
}

pub async fn responses(
    State(st): State<Arc<AppState>>,
    axum::Json(req): axum::Json<ResponsesRequest>,
) -> Response {
    let model = req
        .model
        .clone()
        .filter(|m| !m.is_empty())
        .unwrap_or_else(|| st.cfg.model_name.clone());

    let overlays = match st.cfg.resolve_overlays(
        &model,
        req.overlays.as_ref(),
        req.attn_overlay.as_deref(),
        req.lm_head_overlay.as_deref(),
        req.writer_overlay.as_deref(),
        req.writer_scale,
    ) {
        Ok(ov) => ov,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let effort_str = req.reasoning.as_ref().and_then(|r| r.effort.as_deref());
    let effort = match ReasoningEffort::resolve(None, effort_str) {
        Ok(e) => e,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let mut messages = Vec::new();
    if let Some(inst) = req.instructions.as_deref().filter(|s| !s.is_empty()) {
        messages.push(CanonicalMessage {
            role: "system".into(),
            content: inst.to_string(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            image_count: 0,
        });
    }
    let mut images = Vec::new();
    match &req.input {
        Value::String(s) => messages.push(CanonicalMessage {
            role: "user".into(),
            content: s.clone(),
            reasoning_content: None,
            tool_calls: vec![],
            tool_call_id: None,
            name: None,
            image_count: 0,
        }),
        Value::Array(items) => match parse_openai_messages(items, st.engine.supports_vision()) {
            Ok((mut ms, mut imgs)) => {
                messages.append(&mut ms);
                images.append(&mut imgs);
            }
            Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
        },
        _ => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                "`input` must be a string or array of items",
            );
        }
    }

    let raw_tools = parse_openai_tools(req.tools.as_deref());
    let (tools, tools_enabled) = match apply_openai_tool_choice(raw_tools, req.tool_choice.as_ref()) {
        Ok(v) => v,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    let single_tool = req.parallel_tool_calls == Some(false);
    let prompt_ids = match st.tok.render_chat_tokens_with_preserve(
        &messages,
        &tools,
        effort,
        true,
        st.cfg.preserve_thinking,
    ) {
        Ok(ids) => ids,
        Err(e) => return openai_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };
    if prompt_ids.len() >= st.cfg.ctx {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("prompt length {} exceeds context limit {}", prompt_ids.len(), st.cfg.ctx),
        );
    }

    let mut sampling = effort.default_sampling();
    if overlays.lm_head.as_deref().is_some_and(|n| n.eq_ignore_ascii_case("styletune")) {
        sampling.temperature = 1.0;
        sampling.top_p = 0.95;
        sampling.presence_penalty = 0.25;
    }
    if let Some(t) = req.temperature {
        sampling.temperature = t;
    }
    if let Some(p) = req.top_p {
        sampling.top_p = p;
    }
    if let Some(k) = req.top_k {
        sampling.top_k = k;
    }

    let max_new = req
        .max_output_tokens
        .unwrap_or(st.cfg.default_max_tokens)
        .min(st.cfg.ctx.saturating_sub(prompt_ids.len()));

    let prediction = parse_openai_prediction(req.prediction.as_ref(), st.tok.as_ref());
    let burst_edit = req.burst_edit.or(if prediction.is_some() { Some(true) } else { None });
    let params = GenParams {
        max_new,
        sampling,
        stop_token_ids: st.tok.control_ids().stop_ids(),
        images: Arc::new(images),
        max_draft: 127,
        cvec_scale: resolve_cvec_scale(
            req.cvec_scale,
            req.control_vector,
            req.experimental_speed_projection,
        ),
        overlays,
        burst_edit,
        prediction,
    };

    let resp_id = request_id("resp_");
    let created = unix_timestamp();
    let n_prompt = prompt_ids.len();
    let rx = match st.engine.submit(resp_id.clone(), prompt_ids, params) {
        Ok(rx) => rx,
        Err(e) => {
            return openai_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("{e:#}"),
            );
        }
    };

    if req.stream {
        stream_responses_sse(
            st,
            rx,
            resp_id,
            model,
            created,
            n_prompt,
            effort.is_thinking(),
            tools,
            tools_enabled,
            single_tool,
        )
    } else {
        complete_responses_json(
            st,
            rx,
            resp_id,
            model,
            created,
            n_prompt,
            effort.is_thinking(),
            tools,
            tools_enabled,
            single_tool,
        )
        .await
    }
}

#[allow(clippy::too_many_arguments)]
async fn complete_responses_json(
    st: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    resp_id: String,
    model: String,
    created: u64,
    n_prompt: usize,
    prefilled_think_open: bool,
    tools: Vec<CanonicalTool>,
    tools_enabled: bool,
    single_tool: bool,
) -> Response {
    let mut parser = AssistantStreamParser::new_with_tool_config(
        st.tok.clone(),
        prefilled_think_open,
        &tools,
        tools_enabled,
    );
    let mut timing = RequestTiming::for_request(st.live.clone(), n_prompt);

    while let Some(ev) = rx.recv().await {
        match ev {
            EngineEvent::Prefilled {
                cached_prompt_tokens,
                ..
            } => timing.record_prefill(cached_prompt_tokens),
            EngineEvent::Token(t) => {
                timing.record_token();
                let deltas = parser.push_token(t);
                if single_tool
                    && deltas
                        .iter()
                        .any(|d| matches!(d, AssistantDelta::ToolCall(_)))
                {
                    break;
                }
            }
            EngineEvent::Done { .. } => break,
            EngineEvent::Error(e) => {
                return openai_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", e);
            }
        }
    }

    let parsed = parser.into_parsed();
    let mut output = Vec::new();
    if let Some(rc) = &parsed.reasoning_content {
        output.push(json!({
            "id": request_id("rs_"),
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": rc}]
        }));
    }
    if let Some(text) = &parsed.content {
        output.push(json!({
            "id": request_id("msg_"),
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}]
        }));
    }
    for tc in &parsed.tool_calls {
        output.push(json!({
            "id": request_id("fc_"),
            "type": "function_call",
            "call_id": tc.id,
            "name": tc.name,
            "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
            "status": "completed"
        }));
    }

    axum::Json(json!({
        "id": resp_id,
        "object": "response",
        "created_at": created,
        "status": "completed",
        "model": model,
        "output": output,
        "output_text": parsed.content.unwrap_or_default(),
        "usage": {
            "input_tokens": n_prompt,
            "input_tokens_details": {"cached_tokens": timing.cached_prompt_n},
            "output_tokens": timing.predicted_n,
            "total_tokens": n_prompt + timing.predicted_n
        }
    }))
    .into_response()
}

#[allow(clippy::too_many_arguments)]
fn stream_responses_sse(
    st: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    resp_id: String,
    model: String,
    created: u64,
    n_prompt: usize,
    prefilled_think_open: bool,
    tools: Vec<CanonicalTool>,
    tools_enabled: bool,
    single_tool: bool,
) -> Response {
    let keepalive = st.cfg.keepalive;
    let (tx, body_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);

    tokio::spawn(async move {
        let mut parser = AssistantStreamParser::new_with_tool_config(
            st.tok.clone(),
            prefilled_think_open,
            &tools,
            tools_enabled,
        );
        let mut timing = RequestTiming::for_request(st.live.clone(), n_prompt);

        let send_ev = |tx: &mpsc::Sender<Result<Bytes, std::io::Error>>, event: &str, v: &Value| {
            let msg = format!("event: {event}\ndata: {v}\n\n");
            let tx = tx.clone();
            async move { tx.send(Ok(Bytes::from(msg))).await.is_ok() }
        };

        let created_payload = json!({
            "type": "response.created",
            "response": {
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": "in_progress",
                "model": model,
                "output": []
            }
        });
        if !send_ev(&tx, "response.created", &created_payload).await {
            return;
        }

        loop {
            let ev = tokio::select! {
                ev = rx.recv() => ev,
                _ = tokio::time::sleep(keepalive) => {
                    if tx.send(Ok(Bytes::from_static(b": keepalive\n\n"))).await.is_err() {
                        return;
                    }
                    continue;
                }
            };
            let Some(ev) = ev else { break };
            match ev {
                EngineEvent::Prefilled {
                    cached_prompt_tokens,
                    ..
                } => timing.record_prefill(cached_prompt_tokens),
                EngineEvent::Token(t) => {
                    timing.record_token();
                    let mut hit_single_tool = false;
                    for delta in parser.push_token(t) {
                        match delta {
                            AssistantDelta::Reasoning(s) => {
                                let v = json!({"type": "response.reasoning_summary_text.delta", "delta": s});
                                if !send_ev(&tx, "response.reasoning_summary_text.delta", &v).await {
                                    return;
                                }
                            }
                            AssistantDelta::Content(s) => {
                                let v = json!({"type": "response.output_text.delta", "delta": s});
                                if !send_ev(&tx, "response.output_text.delta", &v).await {
                                    return;
                                }
                            }
                            AssistantDelta::ToolCallStart { .. }
                            | AssistantDelta::ToolCallArgsDelta { .. } => {}
                            AssistantDelta::ToolCall(tc) => {
                                let v = json!({
                                    "type": "response.output_item.done",
                                    "item": {
                                        "type": "function_call",
                                        "call_id": tc.id,
                                        "name": tc.name,
                                        "arguments": serde_json::to_string(&tc.arguments).unwrap_or_else(|_| "{}".into()),
                                        "status": "completed"
                                    }
                                });
                                if !send_ev(&tx, "response.output_item.done", &v).await {
                                    return;
                                }
                                if single_tool {
                                    hit_single_tool = true;
                                    break;
                                }
                            }
                        }
                    }
                    if hit_single_tool {
                        break;
                    }
                }
                EngineEvent::Done { .. } => break,
                EngineEvent::Error(e) => {
                    let v = json!({"type": "error", "message": e});
                    let _ = send_ev(&tx, "error", &v).await;
                    return;
                }
            }
        }

        let parsed = parser.into_parsed();
        let completed = json!({
            "type": "response.completed",
            "response": {
                "id": resp_id,
                "object": "response",
                "created_at": created,
                "status": "completed",
                "model": model,
                "output_text": parsed.content.unwrap_or_default(),
                "usage": {
                    "input_tokens": n_prompt,
                    "input_tokens_details": {"cached_tokens": timing.cached_prompt_n},
                    "output_tokens": timing.predicted_n,
                    "total_tokens": n_prompt + timing.predicted_n
                }
            }
        });
        let _ = send_ev(&tx, "response.completed", &completed).await;
    });

    sse_response(body_rx)
}

// ======================== Helpers ========================

fn parse_openai_messages(
    raw: &[Value],
    vision_enabled: bool,
) -> anyhow::Result<(Vec<CanonicalMessage>, Vec<ImageInput>)> {
    let mut out = Vec::with_capacity(raw.len());
    let mut images = Vec::new();

    for m in raw {
        let mut role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        if role == "developer" {
            role = "system".into();
        }
        let mut content = String::new();
        let mut image_count = 0usize;

        match m.get("content") {
            Some(Value::String(s)) => content.push_str(s),
            Some(Value::Array(parts)) => {
                for p in parts {
                    if let Some(s) = p.as_str() {
                        content.push_str(s);
                        continue;
                    }
                    let ptype = p.get("type").and_then(Value::as_str).unwrap_or("");
                    match ptype {
                        "text" | "input_text" | "output_text" => {
                            if let Some(t) = p.get("text").and_then(Value::as_str) {
                                content.push_str(t);
                            }
                        }
                        "image_url" | "input_image" | "image" => {
                            if !vision_enabled {
                                anyhow::bail!("image inputs are not supported when vision encoder is not loaded");
                            }
                            if let Some(url) = p
                                .get("image_url")
                                .and_then(|v| v.as_str().or_else(|| v.get("url").and_then(Value::as_str)))
                                .or_else(|| p.get("url").and_then(Value::as_str))
                                .or_else(|| p.get("image").and_then(Value::as_str))
                            {
                                images.push(decode_data_url(url)?);
                                image_count += 1;
                            } else if let Some(src) = p.get("source") {
                                if let Some(url) = src.get("url").and_then(Value::as_str) {
                                    images.push(decode_data_url(url)?);
                                    image_count += 1;
                                } else if let Some(data) = src.get("data").and_then(Value::as_str) {
                                    let media = src
                                        .get("media_type")
                                        .and_then(Value::as_str)
                                        .unwrap_or("image/png");
                                    let data_url = format!("data:{media};base64,{data}");
                                    images.push(decode_data_url(&data_url)?);
                                    image_count += 1;
                                } else {
                                    anyhow::bail!("image source missing url or base64 data");
                                }
                            } else {
                                anyhow::bail!("image_url missing url field");
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }

        let reasoning_content = m
            .get("reasoning_content")
            .and_then(Value::as_str)
            .map(str::to_string);

        let mut tool_calls = Vec::new();
        if let Some(tcs) = m.get("tool_calls").and_then(Value::as_array) {
            for (idx, tc) in tcs.iter().enumerate() {
                let id = tc
                    .get("id")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{idx:04}"));
                let func = tc.get("function").unwrap_or(tc);
                let name = func
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let arguments = match func.get("arguments") {
                    Some(Value::String(s)) => {
                        serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
                    }
                    Some(v) => v.clone(),
                    None => json!({}),
                };
                if !name.is_empty() {
                    tool_calls.push(ParsedToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }

        out.push(CanonicalMessage {
            role,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id: m.get("tool_call_id").and_then(Value::as_str).map(str::to_string),
            name: m.get("name").and_then(Value::as_str).map(str::to_string),
            image_count,
        });
    }

    Ok((out, images))
}

fn parse_openai_tools(raw: Option<&[Value]>) -> Vec<CanonicalTool> {
    let Some(items) = raw else { return Vec::new() };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let f = item.get("function").unwrap_or(item);
        let Some(name) = f.get("name").and_then(Value::as_str) else {
            continue;
        };
        out.push(CanonicalTool {
            name: name.to_string(),
            description: f.get("description").and_then(Value::as_str).map(str::to_string),
            parameters: f.get("parameters").cloned().unwrap_or_else(|| json!({})),
        });
    }
    out
}

pub fn sse_response(rx: mpsc::Receiver<Result<Bytes, std::io::Error>>) -> Response {
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let mut res = Response::new(Body::from_stream(stream));
    let h = res.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream; charset=utf-8"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    h.insert(
        header::HeaderName::from_static("x-accel-buffering"),
        HeaderValue::from_static("no"),
    );
    res
}
