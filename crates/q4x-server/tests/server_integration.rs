use std::collections::VecDeque;
use std::sync::Arc;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tower::ServiceExt;

use q4x_server::bench::{BenchConfig, run_bench};
use q4x_server::chat::MockTokenizer;
use q4x_server::engine::{EngineHandle, SpecMode};
use q4x_server::http::{AppState, ServerConfig, router};
use q4x_server::mock::{MockEngine, MockEngineConfig};
use q4x_server::prefix_cache::{CacheContextFingerprint, PrefixCacheConfig};

fn build_test_app(replies: Vec<&str>, api_key: Option<&str>) -> axum::Router {
    let tok = Arc::new(MockTokenizer::new());
    let scripted: VecDeque<Vec<u32>> = replies
        .into_iter()
        .map(|r| tok.encode_with_special(r))
        .collect();
    let mcfg = MockEngineConfig {
        vocab_size: 512,
        context_limit: 16384,
        scripted_replies: scripted,
        ..Default::default()
    };
    let cache_cfg = PrefixCacheConfig {
        max_sessions: 4,
        budget_bytes: 64 * 1024 * 1024,
        anchor_stride: 32,
        ..Default::default()
    };
    let engine = EngineHandle::spawn(
        move || Ok(MockEngine::new(mcfg)),
        cache_cfg,
        CacheContextFingerprint::mock(),
    )
    .unwrap();

    let state = AppState::new(
        engine,
        tok,
        ServerConfig {
            model_name: "Qwen4-35B-A3B".into(),
            ctx: 16384,
            api_key: api_key.map(str::to_string),
            ..Default::default()
        },
    );
    router(state)
}

async fn post_json(app: &axum::Router, uri: &str, body: Value, auth: Option<(&str, &str)>) -> (StatusCode, String) {
    let mut builder = Request::builder()
        .method("POST")
        .uri(uri)
        .header("content-type", "application/json");
    if let Some((k, v)) = auth {
        builder = builder.header(k, v);
    }
    let req = builder.body(Body::from(body.to_string())).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

async fn get_req(app: &axum::Router, uri: &str, auth: Option<(&str, &str)>) -> (StatusCode, String) {
    let mut builder = Request::builder().method("GET").uri(uri);
    if let Some((k, v)) = auth {
        builder = builder.header(k, v);
    }
    let req = builder.body(Body::empty()).unwrap();
    let resp = app.clone().oneshot(req).await.unwrap();
    let status = resp.status();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, String::from_utf8(bytes.to_vec()).unwrap())
}

#[tokio::test]
async fn openai_chat_non_streaming_splits_reasoning_content_and_tool_calls() {
    let reply = "Need weather API.</think>Checking now.<tool_call>\n<function=get_weather>\n<parameter=city>\nSan Francisco\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call><|im_end|>";
    let app = build_test_app(vec![reply], None);

    let (status, text) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "Qwen4-35B-A3B",
            "messages": [{"role": "user", "content": "Weather in SF?"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string"}}}
                }
            }],
            "reasoning_effort": "high",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {text}");
    let j: Value = serde_json::from_str(&text).unwrap();
    let choice = &j["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(choice["message"]["reasoning_content"], "Need weather API.");
    assert_eq!(choice["message"]["content"], "Checking now.");
    let tc = &choice["message"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], "get_weather");
    let args: Value = serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "San Francisco");
    assert_eq!(args["unit"], "celsius");
    assert!(j["timings"]["predicted_n"].as_u64().unwrap() > 0);
}

#[tokio::test]
async fn openai_chat_streaming_sse_emits_reasoning_content_tool_and_timings() {
    let reply = "Thinking step.</think>Final answer.<tool_call>\n<function=calc>\n<parameter=x>\n42\n</parameter>\n</function>\n</tool_call><|im_end|>";
    let app = build_test_app(vec![reply], None);

    let (status, body) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Compute 42"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "calc",
                    "description": "Calculate",
                    "parameters": {"type": "object", "properties": {"x": {"type": "number"}}}
                }
            }],
            "stream": true,
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("data: [DONE]"));

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_name = String::new();
    let mut saw_timings = false;

    for line in body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).unwrap();
        if let Some(rc) = chunk["choices"][0]["delta"]["reasoning_content"].as_str() {
            reasoning.push_str(rc);
        }
        if let Some(c) = chunk["choices"][0]["delta"]["content"].as_str() {
            content.push_str(c);
        }
        if let Some(name) = chunk["choices"][0]["delta"]["tool_calls"][0]["function"]["name"].as_str() {
            tool_name = name.to_string();
        }
        if chunk.get("timings").is_some() {
            saw_timings = true;
        }
    }

    assert_eq!(reasoning, "Thinking step.");
    assert_eq!(content, "Final answer.");
    assert_eq!(tool_name, "calc");
    assert!(saw_timings, "expected llama.cpp WebUI compatible timings in final SSE chunk");
}

#[tokio::test]
async fn openai_reasoning_effort_off_and_none_start_directly_in_content() {
    let app = build_test_app(
        vec!["Direct concise answer.<|im_end|>", "Synonym none works.<|im_end|>"],
        None,
    );

    let (status, text) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let j: Value = serde_json::from_str(&text).unwrap();
    assert!(j["choices"][0]["message"].get("reasoning_content").is_none());
    assert_eq!(j["choices"][0]["message"]["content"], "Direct concise answer.");
    assert_eq!(j["choices"][0]["finish_reason"], "stop");

    let (status, text) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Hi again"}],
            "reasoning_effort": "none",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let j: Value = serde_json::from_str(&text).unwrap();
    assert!(j["choices"][0]["message"].get("reasoning_content").is_none());
    assert_eq!(j["choices"][0]["message"]["content"], "Synonym none works.");
}

#[tokio::test]
async fn openai_responses_endpoint_streaming_and_non_streaming() {
    let app = build_test_app(
        vec!["Plan.</think>Hello from Responses!<|im_end|>", "Fast.</think>Streamed!<|im_end|>"],
        None,
    );

    let (status, text) = post_json(
        &app,
        "/v1/responses",
        json!({
            "input": "Say hello",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let j: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(j["object"], "response");
    assert_eq!(j["output_text"], "Hello from Responses!");
    assert_eq!(j["output"][0]["type"], "reasoning");
    assert_eq!(j["output"][1]["type"], "message");

    let (status, sse) = post_json(
        &app,
        "/v1/responses",
        json!({
            "input": "Stream it",
            "stream": true,
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(sse.contains("event: response.created"));
    assert!(sse.contains("event: response.reasoning_summary_text.delta"));
    assert!(sse.contains("event: response.output_text.delta"));
    assert!(sse.contains("event: response.completed"));
}

#[tokio::test]
async fn anthropic_messages_non_streaming_and_streaming_with_thinking_and_tool_use() {
    let reply = "Check docs first.</think>Running lookup.<tool_call>\n<function=search>\n<parameter=q>\nqwen4\n</parameter>\n</function>\n</tool_call><|im_end|>";
    let app = build_test_app(vec![reply, reply], None);

    // Non-streaming
    let (status, text) = post_json(
        &app,
        "/v1/messages",
        json!({
            "model": "Qwen4-35B-A3B",
            "system": "Be helpful.",
            "max_tokens": 256,
            "thinking": {"type": "enabled", "budget_tokens": 4096},
            "tools": [{
                "name": "search",
                "description": "Search docs",
                "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}
            }],
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Search qwen4"}]
        }),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "body: {text}");
    let j: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(j["type"], "message");
    assert_eq!(j["stop_reason"], "tool_use");
    assert_eq!(j["content"][0]["type"], "thinking");
    assert_eq!(j["content"][0]["thinking"], "Check docs first.");
    assert_eq!(j["content"][1]["type"], "text");
    assert_eq!(j["content"][1]["text"], "Running lookup.");
    assert_eq!(j["content"][2]["type"], "tool_use");
    assert_eq!(j["content"][2]["name"], "search");
    assert_eq!(j["content"][2]["input"]["q"], "qwen4");

    // Streaming SSE
    let (status, sse) = post_json(
        &app,
        "/v1/messages",
        json!({
            "model": "Qwen4-35B-A3B",
            "system": "Be helpful.",
            "max_tokens": 256,
            "tools": [{
                "name": "search",
                "description": "Search docs",
                "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}
            }],
            "stream": true,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": "Search qwen4"}]
        }),
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    assert!(sse.contains("event: message_start"));
    assert!(sse.contains("thinking_delta"));
    assert!(sse.contains("text_delta"));
    assert!(sse.contains("input_json_delta"));
    assert!(sse.contains("event: message_delta"));
    assert!(sse.contains("event: message_stop"));
    // Second identical prompt should hit the prefix cache!
    assert!(
        sse.contains("\"cache_read_input_tokens\":") && !sse.contains("\"cache_read_input_tokens\":0"),
        "expected cached prompt tokens on retry, got:\n{sse}"
    );
}

#[tokio::test]
async fn api_key_auth_protects_api_routes_and_leaves_health_and_webui_open() {
    let app = build_test_app(vec!["ok<|im_end|>", "ok<|im_end|>"], Some("sk-q4x-secret-key"));

    // Open routes (embedded llama.cpp WebUI works standalone with zero external webui_dir)
    let (s, _) = get_req(&app, "/health", None).await;
    assert_eq!(s, StatusCode::OK);
    let (s, html) = get_req(&app, "/", None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(html.contains("<!doctype html>") || html.contains("<!DOCTYPE html>") || html.contains("Llama Chat"));
    let (s, manifest) = get_req(&app, "/manifest.webmanifest", None).await;
    assert_eq!(s, StatusCode::OK);
    assert!(manifest.contains("name"));

    // Missing key -> 401 with protocol-specific error envelope
    let (s, body) = get_req(&app, "/v1/models", None).await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(body.contains("invalid_api_key"));

    let (s, body) = post_json(
        &app,
        "/v1/messages",
        json!({"messages": [{"role": "user", "content": "hi"}]}),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::UNAUTHORIZED);
    assert!(body.contains("authentication_error"));

    // Valid Bearer & x-api-key pass
    let (s, models) = get_req(&app, "/v1/models", Some(("authorization", "Bearer sk-q4x-secret-key"))).await;
    assert_eq!(s, StatusCode::OK);
    assert!(models.contains("Qwen4-35B-A3B"));

    let (s, _) = post_json(
        &app,
        "/v1/messages",
        json!({"messages": [{"role": "user", "content": "hi"}], "temperature": 0.0}),
        Some(("x-api-key", "sk-q4x-secret-key")),
    )
    .await;
    assert_eq!(s, StatusCode::OK);
}

#[tokio::test]
async fn webui_props_slots_and_prefix_cache_multi_turn() {
    let app = build_test_app(vec!["First reply.<|im_end|>", "Second reply.<|im_end|>"], None);

    let (s, props) = get_req(&app, "/props", None).await;
    assert_eq!(s, StatusCode::OK);
    let pj: Value = serde_json::from_str(&props).unwrap();
    assert_eq!(pj["model_alias"], "Qwen4-35B-A3B");
    assert_eq!(pj["default_generation_settings"]["params"]["top_k"], 20);

    let (s, slots) = get_req(&app, "/slots", None).await;
    assert_eq!(s, StatusCode::OK);
    let sj: Value = serde_json::from_str(&slots).unwrap();
    assert_eq!(sj[0]["id"], 0);

    let (s, _) = get_req(&app, "/v1/tools", None).await;
    assert_eq!(s, StatusCode::FORBIDDEN);
    let (s, streams) = get_req(&app, "/v1/streams", None).await;
    assert_eq!(s, StatusCode::OK);
    assert_eq!(streams, "[]");

    // Multi-turn prefix cache check via HTTP
    let (s, r1) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [
                {"role": "system", "content": "You are a coding assistant with a long shared system prompt."},
                {"role": "user", "content": "Step 1"}
            ],
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let j1: Value = serde_json::from_str(&r1).unwrap();
    assert_eq!(j1["usage"]["prompt_cache_hit_tokens"], 0);

    // Exact retry hits the prompt checkpoint!
    let (s, r2) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [
                {"role": "system", "content": "You are a coding assistant with a long shared system prompt."},
                {"role": "user", "content": "Step 1"}
            ],
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK);
    let j2: Value = serde_json::from_str(&r2).unwrap();
    let cached = j2["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
    let prompt_toks = j2["usage"]["prompt_tokens"].as_u64().unwrap();
    assert_eq!(cached, prompt_toks, "exact retry should serve 100% of prompt from prefix cache");
}

#[test]
fn bench_runner_reports_speculative_acceptance_and_gpu_wait() {
    let mut eng = MockEngine::new(MockEngineConfig {
        vocab_size: 1024,
        context_limit: 8192,
        spec_mode: SpecMode::Dflash2,
        mock_spec_accept: 3,
        ..Default::default()
    });
    let report = run_bench(
        &mut eng,
        &BenchConfig {
            prompt_len: 256,
            gen_len: 64,
            spec_mode: SpecMode::Dflash2,
            max_draft: 8,
            runs: 1,
        },
    )
    .unwrap();
    assert_eq!(report.prompt_len, 256);
    assert_eq!(report.gen_len, 64);
    assert!(report.mean_accepted_per_step > 3.0);
    assert!(report.gpu0_wait_us_per_step > 0.0);
    assert!(report.gpu1_wait_us_per_step > 0.0);
}

#[tokio::test]
async fn multi_replica_serves_concurrent_requests_and_reports_health() {
    let tok = Arc::new(MockTokenizer::new());
    let makers: Vec<_> = (0..2)
        .map(|_| {
            move || {
                Ok(MockEngine::new(MockEngineConfig {
                    vocab_size: 4096,
                    context_limit: 8192,
                    spec_mode: SpecMode::Dflash2,
                    ..Default::default()
                }))
            }
        })
        .collect();
    let engine = EngineHandle::spawn_replicas(
        makers,
        PrefixCacheConfig::default(),
        CacheContextFingerprint::mock(),
    )
    .unwrap();
    assert_eq!(engine.replica_count(), 2);

    let state = AppState::new(engine, tok, ServerConfig::default());
    let app = router(state);

    let (st, raw_h) = get_req(&app, "/health", None).await;
    assert_eq!(st, StatusCode::OK);
    let h: Value = serde_json::from_str(&raw_h).unwrap();
    assert_eq!(h["replicas"], 2);

    // Fire 4 concurrent chat completions across the 2 replicas
    let body = json!({
        "model": "Qwen4-35B-A3B",
        "messages": [{"role": "user", "content": "Hello replica test"}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": false
    });
    let (r0, r1, r2, r3) = tokio::join!(
        post_json(&app, "/v1/chat/completions", body.clone(), None),
        post_json(&app, "/v1/chat/completions", body.clone(), None),
        post_json(&app, "/v1/chat/completions", body.clone(), None),
        post_json(&app, "/v1/chat/completions", body.clone(), None),
    );
    for (status, raw) in [r0, r1, r2, r3] {
        assert_eq!(status, StatusCode::OK);
        let resp: Value = serde_json::from_str(&raw).unwrap();
        assert!(resp["usage"]["completion_tokens"].as_u64().unwrap() > 0);
    }
}

#[tokio::test]
async fn overlay_models_router_and_selection() {
    let tok = Arc::new(MockTokenizer::new());
    let engine = EngineHandle::spawn(
        || {
            Ok(MockEngine::new(MockEngineConfig {
                vocab_size: 4096,
                context_limit: 8192,
                ..Default::default()
            }))
        },
        PrefixCacheConfig::default(),
        CacheContextFingerprint::mock(),
    )
    .unwrap();
    let cfg = ServerConfig {
        lm_head_overlays: vec!["styletune".into()],
        writer_overlays: vec![
            ("uncensored".into(), 1.8),
            ("openuncensored".into(), 1.0),
        ],
        ..Default::default()
    };
    let state = AppState::new(engine, tok, cfg);
    let app = router(state);

    // 1. /props reports router mode when overlays are present
    let (s, raw_props) = get_req(&app, "/props", None).await;
    assert_eq!(s, StatusCode::OK);
    let pj: Value = serde_json::from_str(&raw_props).unwrap();
    assert_eq!(pj["role"], "router");

    // 2. /v1/models lists base + all single & combined virtual overlay IDs as loaded
    let (s, raw_models) = get_req(&app, "/v1/models", None).await;
    assert_eq!(s, StatusCode::OK);
    let mj: Value = serde_json::from_str(&raw_models).unwrap();
    let ids: Vec<String> = mj["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap().to_string())
        .collect();
    assert_eq!(
        ids,
        vec![
            "Qwen4-35B-A3B",
            "Qwen4-35B-A3B:styletune",
            "Qwen4-35B-A3B:uncensored",
            "Qwen4-35B-A3B:openuncensored",
            "Qwen4-35B-A3B:styletune+uncensored",
            "Qwen4-35B-A3B:styletune+openuncensored",
        ]
    );
    assert_eq!(mj["data"][4]["status"]["value"], "loaded");

    // 3. Valid combined model ID works with both `:` and legacy `+` syntax + scale override
    for m in [
        "Qwen4-35B-A3B:styletune+uncensored=1.4",
        "Qwen4-35B-A3B+styletune+uncensored:1.4",
    ] {
        let (s, _) = post_json(
            &app,
            "/v1/chat/completions",
            json!({
                "model": m,
                "messages": [{"role": "user", "content": "Hello"}],
                "max_tokens": 8
            }),
            None,
        )
        .await;
        assert_eq!(s, StatusCode::OK);
    }

    // 4. Unknown overlay returns 400 Bad Request
    let (s, _) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": "Qwen4-35B-A3B+nonexistent",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 8
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn tool_choice_gating_and_parallel_tool_call_control() {
    let literal_tool_reply = "Use <tool_call>\n<function=demo>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call> in prose.<|im_end|>";
    let two_tools_reply = "Running.<tool_call>\n<function=a>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=b>\n<parameter=y>\n2\n</parameter>\n</function>\n</tool_call><|im_end|>";
    let app = build_test_app(
        vec![literal_tool_reply, literal_tool_reply, two_tools_reply, two_tools_reply],
        None,
    );

    // 1. Without tools, <tool_call> stays literal text
    let (s, text) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Show tag syntax"}],
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {text}");
    let j: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(j["choices"][0]["finish_reason"], "stop");
    assert!(j["choices"][0]["message"].get("tool_calls").is_none());
    assert!(j["choices"][0]["message"]["content"].as_str().unwrap().contains("<tool_call>"));

    // 2. With tools + tool_choice="none", <tool_call> stays literal text
    let tools = json!([
        {"type": "function", "function": {"name": "a", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "b", "parameters": {"type": "object"}}}
    ]);
    let (s, text) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Do not call tools"}],
            "tools": tools,
            "tool_choice": "none",
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {text}");
    let j: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(j["choices"][0]["finish_reason"], "stop");
    assert!(j["choices"][0]["message"].get("tool_calls").is_none());

    // 3. OpenAI parallel_tool_calls=false emits only the first tool call
    let (s, text) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Call tools"}],
            "tools": tools,
            "parallel_tool_calls": false,
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {text}");
    let j: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
    let tcs = j["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0]["function"]["name"], "a");

    // 4. Anthropic disable_parallel_tool_use=true emits only the first tool_use
    let (s, text) = post_json(
        &app,
        "/v1/messages",
        json!({
            "messages": [{"role": "user", "content": "Call tools"}],
            "tools": [
                {"name": "a", "input_schema": {"type": "object"}},
                {"name": "b", "input_schema": {"type": "object"}}
            ],
            "thinking": {"type": "disabled"},
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": true},
            "max_tokens": 256,
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {text}");
    let j: Value = serde_json::from_str(&text).unwrap();
    assert_eq!(j["stop_reason"], "tool_use");
    let tool_uses: Vec<&Value> = j["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .collect();
    assert_eq!(tool_uses.len(), 1);
    assert_eq!(tool_uses[0]["name"], "a");

    // 5. Unknown named tool_choice returns 400
    let (s, _) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": tools,
            "tool_choice": {"type": "function", "function": {"name": "missing"}},
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn vision_multi_turn_prefix_cache_hits_same_image_and_isolates_different_image() {
    let tok = Arc::new(MockTokenizer::new());
    let scripted: VecDeque<Vec<u32>> = vec![
        "It is red.<|im_end|>",
        "Still red.<|im_end|>",
        "Now blue.<|im_end|>",
    ]
    .into_iter()
    .map(|r| tok.encode_with_special(r))
    .collect();
    let mcfg = MockEngineConfig {
        vocab_size: 512,
        context_limit: 16384,
        supports_vision: true,
        scripted_replies: scripted,
        ..Default::default()
    };
    let cache_cfg = PrefixCacheConfig {
        max_sessions: 4,
        budget_bytes: 64 * 1024 * 1024,
        anchor_stride: 32,
        ..Default::default()
    };
    let engine = EngineHandle::spawn(
        move || Ok(MockEngine::new(mcfg)),
        cache_cfg,
        CacheContextFingerprint::mock(),
    )
    .unwrap();
    let state = AppState::new(
        engine,
        tok,
        ServerConfig {
            model_name: "Qwen4-35B-A3B".into(),
            ctx: 16384,
            ..Default::default()
        },
    );
    let app = router(state);
    // Two distinct synthetic payloads (MockEngine doesn't decode image bytes, only hashes them for cache keying)
    let img_a = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII=";
    let img_b = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

    let (s, r1) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [
                {"role": "system", "content": "You inspect images accurately."},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img_a}},
                    {"type": "text", "text": "What color is this?"}
                ]}
            ],
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {r1}");
    let j1: Value = serde_json::from_str(&r1).unwrap();
    assert_eq!(j1["usage"]["prompt_cache_hit_tokens"], 0);

    // Turn 2 with the SAME image in history must hit the prefix cache!
    let (s, r2) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [
                {"role": "system", "content": "You inspect images accurately."},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img_a}},
                    {"type": "text", "text": "What color is this?"}
                ]},
                {"role": "assistant", "content": "It is red."},
                {"role": "user", "content": "Are you sure?"}
            ],
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {r2}");
    let j2: Value = serde_json::from_str(&r2).unwrap();
    let hit2 = j2["usage"]["prompt_cache_hit_tokens"].as_u64().unwrap();
    assert!(hit2 > 0, "expected multi-turn vision prefix cache hit, got: {r2}");

    // Turn 3 with a DIFFERENT image at the same position must NOT alias img_a's cached prefix!
    let (s, r3) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "messages": [
                {"role": "system", "content": "You inspect images accurately."},
                {"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": img_b}},
                    {"type": "text", "text": "What color is this?"}
                ]}
            ],
            "reasoning_effort": "off",
            "temperature": 0.0
        }),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {r3}");
    let j3: Value = serde_json::from_str(&r3).unwrap();
    let hit3 = j3["usage"]["prompt_cache_hit_tokens"].as_u64().unwrap();
    let prompt3 = j3["usage"]["prompt_tokens"].as_u64().unwrap();
    assert!(
        hit3 < prompt3 / 2,
        "different image must not match past the image token (hit3={hit3}, prompt3={prompt3})"
    );
}

#[tokio::test]
async fn attn_overlay_routing_composition_and_cache_isolation() {
    let tok = Arc::new(MockTokenizer::new());
    let scripted: VecDeque<Vec<u32>> = vec![
        "Base answer.<|im_end|>",
        "Swift answer.<|im_end|>",
        "Swift answer again.<|im_end|>",
        "Swift combo.<|im_end|>",
    ]
    .into_iter()
    .map(|r| tok.encode_with_special(r))
    .collect();
    let mcfg = MockEngineConfig {
        vocab_size: 512,
        context_limit: 16384,
        scripted_replies: scripted,
        ..Default::default()
    };
    let cache_cfg = PrefixCacheConfig {
        max_sessions: 4,
        budget_bytes: 64 * 1024 * 1024,
        anchor_stride: 32,
        ..Default::default()
    };
    let engine = EngineHandle::spawn(
        move || Ok(MockEngine::new(mcfg)),
        cache_cfg,
        CacheContextFingerprint::mock(),
    )
    .unwrap();
    let state = AppState::new(
        engine,
        tok,
        ServerConfig {
            model_name: "Qwen4-35B-A3B".into(),
            ctx: 16384,
            attn_overlays: vec!["swift".into()],
            lm_head_overlays: vec!["styletune".into()],
            writer_overlays: vec![("uncensored".into(), 1.8)],
            ..Default::default()
        },
    );
    let app = router(state);

    // 1. /health lists base, singles, pairs, and triple composition
    let (s, hbody) = get_req(&app, "/health", None).await;
    assert_eq!(s, StatusCode::OK);
    let hj: Value = serde_json::from_str(&hbody).unwrap();
    let models: Vec<&str> = hj["models"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert!(models.contains(&"Qwen4-35B-A3B:swift"), "models: {models:?}");
    assert!(models.contains(&"Qwen4-35B-A3B:swift+styletune"), "models: {models:?}");
    assert!(models.contains(&"Qwen4-35B-A3B:swift+uncensored"), "models: {models:?}");
    assert!(models.contains(&"Qwen4-35B-A3B:swift+styletune+uncensored"), "models: {models:?}");

    // 2. Same prompt on base vs :swift must NOT share prefix cache!
    let msgs = json!([
        {"role": "system", "content": "You are a concise coding assistant."},
        {"role": "user", "content": "Explain why attention overlays isolate prefix caches cleanly."}
    ]);
    let (s, r1) = post_json(
        &app,
        "/v1/chat/completions",
        json!({"model": "Qwen4-35B-A3B", "messages": msgs, "reasoning_effort": "off", "temperature": 0.0}),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {r1}");

    let (s, r2) = post_json(
        &app,
        "/v1/chat/completions",
        json!({"model": "Qwen4-35B-A3B:swift", "messages": msgs, "reasoning_effort": "off", "temperature": 0.0}),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {r2}");
    let j2: Value = serde_json::from_str(&r2).unwrap();
    assert_eq!(j2["usage"]["prompt_cache_hit_tokens"], 0, "base cache must not leak into :swift: {r2}");

    // 3. Second :swift call with same prompt (via explicit attn_overlay field) MUST hit :swift's cache!
    let (s, r3) = post_json(
        &app,
        "/v1/chat/completions",
        json!({"model": "Qwen4-35B-A3B", "attn_overlay": "swift", "messages": msgs, "reasoning_effort": "off", "temperature": 0.0}),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {r3}");
    let j3: Value = serde_json::from_str(&r3).unwrap();
    assert!(
        j3["usage"]["prompt_cache_hit_tokens"].as_u64().unwrap() > 0,
        "second :swift call should hit :swift cache: {r3}"
    );

    // 4. Composed triple route succeeds
    let (s, r4) = post_json(
        &app,
        "/v1/chat/completions",
        json!({"model": "Qwen4-35B-A3B:swift+styletune+uncensored", "messages": msgs, "reasoning_effort": "off", "temperature": 0.0}),
        None,
    )
    .await;
    assert_eq!(s, StatusCode::OK, "body: {r4}");
}
