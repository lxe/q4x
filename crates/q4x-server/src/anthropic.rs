//! Anthropic Messages API (`POST /v1/messages`) with `thinking` blocks, `tool_use` /
//! `tool_result`, streaming SSE (`message_start`, `content_block_*`, `message_delta`,
//! `message_stop`), and non-streaming JSON responses.

use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::sync::mpsc;

use crate::chat::{
    AssistantDelta, AssistantStreamParser, CanonicalMessage, CanonicalTool, ParsedToolCall,
    ReasoningEffort,
};
use crate::engine::{EngineEvent, FinishReason, GenParams, ImageInput, request_id};
use crate::http::{AppState, RequestTiming, anthropic_error, decode_data_url};
use crate::openai::sse_response;
use base64::Engine as _;

#[derive(Debug, Deserialize)]
pub struct MessagesRequest {
    #[serde(default)]
    pub model: Option<String>,
    pub messages: Vec<Value>,
    #[serde(default)]
    pub system: Option<Value>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub thinking: Option<AnthropicThinking>,
    #[serde(default)]
    pub output_config: Option<AnthropicOutputConfig>,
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
}

#[derive(Debug, Deserialize)]
pub struct AnthropicThinking {
    #[serde(rename = "type")]
    pub kind: String,
    #[serde(default)]
    pub budget_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
pub struct AnthropicOutputConfig {
    #[serde(default)]
    pub effort: Option<String>,
}

pub async fn messages(
    State(st): State<Arc<AppState>>,
    axum::Json(req): axum::Json<MessagesRequest>,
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
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let effort = match resolve_anthropic_effort(req.thinking.as_ref(), req.output_config.as_ref()) {
        Ok(e) => e,
        Err(e) => return anthropic_error(StatusCode::BAD_REQUEST, "invalid_request_error", e.to_string()),
    };

    let (messages, images) =
        match parse_anthropic_messages(req.system.as_ref(), &req.messages, st.engine.supports_vision())
        {
            Ok(v) => v,
            Err(e) => {
                return anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                );
            }
        };
    let raw_tools = parse_anthropic_tools(req.tools.as_deref());
    let (tools, tools_enabled, single_tool) =
        match apply_anthropic_tool_choice(raw_tools, req.tool_choice.as_ref()) {
            Ok(v) => v,
            Err(e) => {
                return anthropic_error(
                    StatusCode::BAD_REQUEST,
                    "invalid_request_error",
                    e.to_string(),
                );
            }
        };

    let prompt_ids = match st.tok.render_chat_tokens_with_preserve(
        &messages,
        &tools,
        effort,
        true,
        st.cfg.preserve_thinking,
    ) {
        Ok(ids) => ids,
        Err(e) => {
            return anthropic_error(
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
                e.to_string(),
            );
        }
    };
    if prompt_ids.len() >= st.cfg.ctx {
        return anthropic_error(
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
        .max_tokens
        .unwrap_or(st.cfg.default_max_tokens)
        .min(st.cfg.ctx.saturating_sub(prompt_ids.len()));

    let params = GenParams {
        max_new,
        sampling,
        stop_token_ids: st.tok.control_ids().stop_ids(),
        images: Arc::new(images),
        max_draft: 127,
        cvec_scale: crate::openai::resolve_cvec_scale(
            req.cvec_scale,
            req.control_vector,
            req.experimental_speed_projection,
        ),
        overlays,
        burst_edit: None,
        prediction: None,
    };

    let msg_id = request_id("msg_");
    let n_prompt = prompt_ids.len();
    let rx = match st.engine.submit(msg_id.clone(), prompt_ids, params) {
        Ok(rx) => rx,
        Err(e) => {
            return anthropic_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                "api_error",
                format!("{e:#}"),
            );
        }
    };

    if req.stream {
        stream_anthropic_sse(
            st,
            rx,
            msg_id,
            model,
            n_prompt,
            effort.is_thinking(),
            tools,
            tools_enabled,
            single_tool,
        )
    } else {
        complete_anthropic_json(
            st,
            rx,
            msg_id,
            model,
            n_prompt,
            effort.is_thinking(),
            tools,
            tools_enabled,
            single_tool,
        )
        .await
    }
}

fn apply_anthropic_tool_choice(
    tools: Vec<CanonicalTool>,
    tool_choice: Option<&Value>,
) -> anyhow::Result<(Vec<CanonicalTool>, bool, bool)> {
    let Some(tc) = tool_choice else {
        let enabled = !tools.is_empty();
        return Ok((tools, enabled, false));
    };
    let Some(obj) = tc.as_object() else {
        anyhow::bail!("Anthropic tool_choice must be an object");
    };
    let single = obj
        .get("disable_parallel_tool_use")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    match obj.get("type").and_then(Value::as_str).unwrap_or("auto") {
        "none" => Ok((Vec::new(), false, single)),
        "auto" | "any" => {
            let enabled = !tools.is_empty();
            Ok((tools, enabled, single))
        }
        "tool" => {
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("tool_choice type=tool missing name"))?;
            let filtered: Vec<CanonicalTool> = tools.into_iter().filter(|t| t.name == name).collect();
            if filtered.is_empty() {
                anyhow::bail!("tool_choice requested unknown tool {name:?}");
            }
            Ok((filtered, true, single))
        }
        other => anyhow::bail!("unsupported Anthropic tool_choice.type {other:?}"),
    }
}

fn resolve_anthropic_effort(
    thinking: Option<&AnthropicThinking>,
    output_cfg: Option<&AnthropicOutputConfig>,
) -> anyhow::Result<ReasoningEffort> {
    if let Some(th) = thinking {
        match th.kind.as_str() {
            "disabled" => return Ok(ReasoningEffort::Off),
            "enabled" | "adaptive" => {
                if let Some(eff) = output_cfg.and_then(|c| c.effort.as_deref()) {
                    return ReasoningEffort::resolve(Some(true), Some(eff));
                }
                if let Some(budget) = th.budget_tokens {
                    return Ok(if budget <= 2048 {
                        ReasoningEffort::Low
                    } else if budget >= 16384 {
                        ReasoningEffort::Xhigh
                    } else {
                        ReasoningEffort::High
                    });
                }
                return Ok(ReasoningEffort::High);
            }
            other => anyhow::bail!("unsupported thinking.type {other:?}"),
        }
    }
    if let Some(eff) = output_cfg.and_then(|c| c.effort.as_deref()) {
        return ReasoningEffort::resolve(None, Some(eff));
    }
    Ok(ReasoningEffort::High)
}

#[allow(clippy::too_many_arguments)]
async fn complete_anthropic_json(
    st: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    msg_id: String,
    model: String,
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
            } => timing.record_prefill(cached_prompt_tokens),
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
                return anthropic_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e);
            }
        }
    }

    let parsed = parser.into_parsed();
    let mut content = Vec::new();
    if let Some(rc) = parsed.reasoning_content {
        content.push(json!({
            "type": "thinking",
            "thinking": rc
        }));
    }
    if let Some(text) = parsed.content {
        content.push(json!({
            "type": "text",
            "text": text
        }));
    }
    for tc in &parsed.tool_calls {
        content.push(json!({
            "type": "tool_use",
            "id": tc.id,
            "name": tc.name,
            "input": tc.arguments
        }));
    }

    let stop_reason = if !parsed.tool_calls.is_empty() && finish == FinishReason::Stop {
        "tool_use"
    } else {
        match finish {
            FinishReason::Stop | FinishReason::Cancelled => "end_turn",
            FinishReason::Length => "max_tokens",
        }
    };

    axum::Json(json!({
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": Value::Null,
        "usage": {
            "input_tokens": n_prompt.saturating_sub(timing.cached_prompt_n),
            "cache_read_input_tokens": timing.cached_prompt_n,
            "cache_creation_input_tokens": 0,
            "output_tokens": timing.predicted_n
        }
    }))
    .into_response()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveBlock {
    None,
    Thinking(usize),
    Text(usize),
    ToolUse(usize),
}

#[allow(clippy::too_many_arguments)]
fn stream_anthropic_sse(
    st: Arc<AppState>,
    mut rx: mpsc::UnboundedReceiver<EngineEvent>,
    msg_id: String,
    model: String,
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
        let mut started = false;
        let mut active = ActiveBlock::None;
        let mut next_block_idx = 0usize;
        let mut saw_tool = false;
        let mut finish = FinishReason::Stop;

        let send_ev = |tx: &mpsc::Sender<Result<Bytes, std::io::Error>>, ev: &str, v: &Value| {
            let line = format!("event: {ev}\ndata: {v}\n\n");
            let tx = tx.clone();
            async move { tx.send(Ok(Bytes::from(line))).await.is_ok() }
        };

        let close_block = |tx: &mpsc::Sender<Result<Bytes, std::io::Error>>, active: &mut ActiveBlock| {
            let idx = match *active {
                ActiveBlock::None => None,
                ActiveBlock::Thinking(i) | ActiveBlock::Text(i) | ActiveBlock::ToolUse(i) => {
                    Some(i)
                }
            };
            *active = ActiveBlock::None;
            let tx = tx.clone();
            async move {
                if let Some(i) = idx {
                    let v = json!({"type": "content_block_stop", "index": i});
                    tx.send(Ok(Bytes::from(format!(
                        "event: content_block_stop\ndata: {v}\n\n"
                    ))))
                    .await
                    .is_ok()
                } else {
                    true
                }
            }
        };

        loop {
            let ev = tokio::select! {
                ev = rx.recv() => ev,
                _ = tokio::time::sleep(keepalive) => {
                    let ping = json!({"type": "ping"});
                    if !send_ev(&tx, "ping", &ping).await {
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
                    if !started {
                        started = true;
                        let v = message_start_json(&msg_id, &model, n_prompt, timing.cached_prompt_n);
                        if !send_ev(&tx, "message_start", &v).await {
                            return;
                        }
                    }
                }
                EngineEvent::Token(t) => {
                    timing.record_token();
                    if !started {
                        started = true;
                        let v = message_start_json(&msg_id, &model, n_prompt, timing.cached_prompt_n);
                        if !send_ev(&tx, "message_start", &v).await {
                            return;
                        }
                    }
                    let mut hit_single_tool = false;
                    for delta in parser.push_token(t) {
                        let is_tc = matches!(delta, AssistantDelta::ToolCall(_));
                        if !emit_anthropic_delta(
                            &tx,
                            delta,
                            &mut active,
                            &mut next_block_idx,
                            &mut saw_tool,
                        )
                        .await
                        {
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
                    let v = json!({"type": "error", "error": {"type": "api_error", "message": e}});
                    let _ = send_ev(&tx, "error", &v).await;
                    return;
                }
            }
        }

        if !started {
            let v = message_start_json(&msg_id, &model, n_prompt, timing.cached_prompt_n);
            let _ = send_ev(&tx, "message_start", &v).await;
        }
        for delta in parser.flush() {
            if !emit_anthropic_delta(&tx, delta, &mut active, &mut next_block_idx, &mut saw_tool).await
            {
                return;
            }
        }
        let _ = close_block(&tx, &mut active).await;

        let stop_reason = if saw_tool && finish == FinishReason::Stop {
            "tool_use"
        } else {
            match finish {
                FinishReason::Stop | FinishReason::Cancelled => "end_turn",
                FinishReason::Length => "max_tokens",
            }
        };

        let delta_ev = json!({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": Value::Null},
            "usage": {"output_tokens": timing.predicted_n}
        });
        let _ = send_ev(&tx, "message_delta", &delta_ev).await;
        let stop_ev = json!({"type": "message_stop"});
        let _ = send_ev(&tx, "message_stop", &stop_ev).await;
    });

    sse_response(body_rx)
}

fn message_start_json(msg_id: &str, model: &str, n_prompt: usize, cached: usize) -> Value {
    json!({
        "type": "message_start",
        "message": {
            "id": msg_id,
            "type": "message",
            "role": "assistant",
            "model": model,
            "content": [],
            "stop_reason": Value::Null,
            "stop_sequence": Value::Null,
            "usage": {
                "input_tokens": n_prompt.saturating_sub(cached),
                "cache_read_input_tokens": cached,
                "cache_creation_input_tokens": 0,
                "output_tokens": 0
            }
        }
    })
}

async fn emit_anthropic_delta(
    tx: &mpsc::Sender<Result<Bytes, std::io::Error>>,
    delta: AssistantDelta,
    active: &mut ActiveBlock,
    next_block_idx: &mut usize,
    saw_tool: &mut bool,
) -> bool {
    let send = |ev: &str, v: Value| {
        let line = format!("event: {ev}\ndata: {v}\n\n");
        let tx = tx.clone();
        async move { tx.send(Ok(Bytes::from(line))).await.is_ok() }
    };

    match delta {
        AssistantDelta::Reasoning(text) => {
            let idx = match *active {
                ActiveBlock::Thinking(i) => i,
                ActiveBlock::Text(old) | ActiveBlock::ToolUse(old) => {
                    if !send("content_block_stop", json!({"type": "content_block_stop", "index": old})).await {
                        return false;
                    }
                    let i = *next_block_idx;
                    *next_block_idx += 1;
                    *active = ActiveBlock::Thinking(i);
                    if !send(
                        "content_block_start",
                        json!({"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}}),
                    )
                    .await
                    {
                        return false;
                    }
                    i
                }
                ActiveBlock::None => {
                    let i = *next_block_idx;
                    *next_block_idx += 1;
                    *active = ActiveBlock::Thinking(i);
                    if !send(
                        "content_block_start",
                        json!({"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}}),
                    )
                    .await
                    {
                        return false;
                    }
                    i
                }
            };
            send(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": idx, "delta": {"type": "thinking_delta", "thinking": text}}),
            )
            .await
        }
        AssistantDelta::Content(text) => {
            let idx = match *active {
                ActiveBlock::Text(i) => i,
                ActiveBlock::Thinking(old) | ActiveBlock::ToolUse(old) => {
                    if !send("content_block_stop", json!({"type": "content_block_stop", "index": old})).await {
                        return false;
                    }
                    let i = *next_block_idx;
                    *next_block_idx += 1;
                    *active = ActiveBlock::Text(i);
                    if !send(
                        "content_block_start",
                        json!({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}}),
                    )
                    .await
                    {
                        return false;
                    }
                    i
                }
                ActiveBlock::None => {
                    let i = *next_block_idx;
                    *next_block_idx += 1;
                    *active = ActiveBlock::Text(i);
                    if !send(
                        "content_block_start",
                        json!({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}}),
                    )
                    .await
                    {
                        return false;
                    }
                    i
                }
            };
            send(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": idx, "delta": {"type": "text_delta", "text": text}}),
            )
            .await
        }
        AssistantDelta::ToolCallStart { id, name, .. } => {
            if let ActiveBlock::Thinking(old) | ActiveBlock::Text(old) | ActiveBlock::ToolUse(old) =
                *active
            {
                *active = ActiveBlock::None;
                if !send(
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": old}),
                )
                .await
                {
                    return false;
                }
            }
            *saw_tool = true;
            let idx = *next_block_idx;
            *next_block_idx += 1;
            *active = ActiveBlock::ToolUse(idx);
            send(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": idx,
                    "content_block": {
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": {}
                    }
                }),
            )
            .await
        }
        AssistantDelta::ToolCallArgsDelta {
            arguments_delta, ..
        } => {
            if let ActiveBlock::ToolUse(idx) = *active {
                send(
                    "content_block_delta",
                    json!({
                        "type": "content_block_delta",
                        "index": idx,
                        "delta": {"type": "input_json_delta", "partial_json": arguments_delta}
                    }),
                )
                .await
            } else {
                true
            }
        }
        AssistantDelta::ToolCall(_) => {
            if let ActiveBlock::ToolUse(idx) = *active {
                *active = ActiveBlock::None;
                send(
                    "content_block_stop",
                    json!({"type": "content_block_stop", "index": idx}),
                )
                .await
            } else {
                true
            }
        }
    }
}

fn parse_anthropic_messages(
    system: Option<&Value>,
    raw: &[Value],
    vision_enabled: bool,
) -> anyhow::Result<(Vec<CanonicalMessage>, Vec<ImageInput>)> {
    let mut out = Vec::new();
    let mut images = Vec::new();

    if let Some(sys) = system {
        let mut sys_str = String::new();
        match sys {
            Value::String(s) => sys_str.push_str(s),
            Value::Array(blocks) => {
                for b in blocks {
                    if let Some(t) = b.get("text").and_then(Value::as_str) {
                        if !sys_str.is_empty() {
                            sys_str.push('\n');
                        }
                        sys_str.push_str(t);
                    }
                }
            }
            _ => {}
        }
        if !sys_str.is_empty() {
            out.push(CanonicalMessage {
                role: "system".into(),
                content: sys_str,
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                image_count: 0,
            });
        }
    }

    for m in raw {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user")
            .to_string();
        match m.get("content") {
            Some(Value::String(s)) => out.push(CanonicalMessage {
                role,
                content: s.clone(),
                reasoning_content: None,
                tool_calls: vec![],
                tool_call_id: None,
                name: None,
                image_count: 0,
            }),
            Some(Value::Array(blocks)) => {
                let mut text = String::new();
                let mut reasoning = String::new();
                let mut tool_calls = Vec::new();
                let mut tool_results = Vec::new();
                let mut image_count = 0usize;

                for b in blocks {
                    let btype = b.get("type").and_then(Value::as_str).unwrap_or("");
                    match btype {
                        "text" => {
                            if let Some(t) = b.get("text").and_then(Value::as_str) {
                                text.push_str(t);
                            }
                        }
                        "thinking" => {
                            if let Some(t) = b.get("thinking").and_then(Value::as_str) {
                                reasoning.push_str(t);
                            }
                        }
                        "tool_use" => {
                            let id = b
                                .get("id")
                                .and_then(Value::as_str)
                                .unwrap_or("toolu_0")
                                .to_string();
                            let name = b
                                .get("name")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .to_string();
                            let input = b.get("input").cloned().unwrap_or_else(|| json!({}));
                            tool_calls.push(ParsedToolCall {
                                id,
                                name,
                                arguments: input,
                            });
                        }
                        "tool_result" => {
                            let call_id = b
                                .get("tool_use_id")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                            let r_content = match b.get("content") {
                                Some(Value::String(s)) => s.clone(),
                                Some(Value::Array(arr)) => arr
                                    .iter()
                                    .filter_map(|x| x.get("text").and_then(Value::as_str))
                                    .collect::<Vec<_>>()
                                    .join("\n"),
                                Some(v) => v.to_string(),
                                None => String::new(),
                            };
                            tool_results.push(CanonicalMessage {
                                role: "tool".into(),
                                content: r_content,
                                reasoning_content: None,
                                tool_calls: vec![],
                                tool_call_id: call_id,
                                name: None,
                                image_count: 0,
                            });
                        }
                        "image" => {
                            if !vision_enabled {
                                anyhow::bail!("image inputs are not supported when vision encoder is not loaded");
                            }
                            let src = b
                                .get("source")
                                .ok_or_else(|| anyhow::anyhow!("image block missing source"))?;
                            let stype = src.get("type").and_then(Value::as_str).unwrap_or("base64");
                            if stype == "url" {
                                let url = src
                                    .get("url")
                                    .and_then(Value::as_str)
                                    .ok_or_else(|| anyhow::anyhow!("image url source missing url"))?;
                                images.push(decode_data_url(url)?);
                            } else {
                                let media_type = src
                                    .get("media_type")
                                    .and_then(Value::as_str)
                                    .unwrap_or("image/png")
                                    .to_string();
                                let data = src
                                    .get("data")
                                    .and_then(Value::as_str)
                                    .ok_or_else(|| anyhow::anyhow!("image source missing base64 data"))?;
                                let cleaned: String =
                                    data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
                                let bytes = base64::engine::general_purpose::STANDARD
                                    .decode(&cleaned)
                                    .or_else(|_| {
                                        base64::engine::general_purpose::STANDARD_NO_PAD
                                            .decode(&cleaned)
                                    })
                                    .map_err(|e| anyhow::anyhow!("invalid base64 image: {e}"))?;
                                images.push(ImageInput {
                                    bytes,
                                    mime_type: media_type,
                                    token_offset: None,
                                });
                            }
                            image_count += 1;
                        }
                        _ => {}
                    }
                }

                for tr in tool_results {
                    out.push(tr);
                }
                if !text.is_empty()
                    || !reasoning.is_empty()
                    || !tool_calls.is_empty()
                    || image_count > 0
                {
                    out.push(CanonicalMessage {
                        role,
                        content: text,
                        reasoning_content: if reasoning.is_empty() {
                            None
                        } else {
                            Some(reasoning)
                        },
                        tool_calls,
                        tool_call_id: None,
                        name: None,
                        image_count,
                    });
                }
            }
            _ => {}
        }
    }

    Ok((out, images))
}

fn parse_anthropic_tools(raw: Option<&[Value]>) -> Vec<CanonicalTool> {
    let Some(items) = raw else { return Vec::new() };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some(name) = item.get("name").and_then(Value::as_str) else {
            continue;
        };
        out.push(CanonicalTool {
            name: name.to_string(),
            description: item
                .get("description")
                .and_then(Value::as_str)
                .map(str::to_string),
            parameters: item
                .get("input_schema")
                .cloned()
                .unwrap_or_else(|| json!({})),
        });
    }
    out
}
