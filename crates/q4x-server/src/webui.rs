//! llama.cpp's chat app (`ui/apps/chat`, MIT), prebuilt in `webui/dist` and embedded directly
//! into the `q4x` binary via `rust-embed` (served at `/`), plus llama.cpp compatible endpoints:
//! `/props`, `/slots`, `/v1/tools`, `/v1/streams`.
//!
//! If `--webui-dir <DIR>` is explicitly provided, files are served from that directory instead.

use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::extract::{Query, State};
use axum::http::{HeaderValue, StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use rust_embed::RustEmbed;
use serde::Deserialize;
use serde_json::json;

use crate::engine::SpecMode;
use crate::http::AppState;

#[derive(RustEmbed)]
#[folder = "webui/dist"]
struct EmbeddedAssets;

/// Resolve an explicit `--webui-dir` override if supplied and valid.
/// When `None`, the server serves the embedded llama.cpp WebUI compiled into the binary.
pub fn resolve_webui_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    explicit.filter(|p| p.is_dir()).map(Path::to_path_buf)
}

/// Serve a static WebUI file: from `--webui-dir` when explicitly configured, otherwise directly
/// from the embedded llama.cpp WebUI assets compiled into the binary.
pub async fn asset(State(st): State<Arc<AppState>>, uri: Uri) -> Response {
    let rel = uri.path().trim_start_matches('/');
    let rel = if rel.is_empty() { "index.html" } else { rel };

    if let Some(root) = st.cfg.webui_dir.as_deref() {
        return serve_from_disk(root, rel).await;
    }

    serve_embedded(rel)
}

fn serve_embedded(rel: &str) -> Response {
    let (file, name) = match EmbeddedAssets::get(rel) {
        Some(f) => (f, rel),
        None if !rel.contains('.') => match EmbeddedAssets::get("index.html") {
            Some(f) => (f, "index.html"),
            None => return StatusCode::NOT_FOUND.into_response(),
        },
        None => return StatusCode::NOT_FOUND.into_response(),
    };
    let mut res = file.data.into_owned().into_response();
    let h = res.headers_mut();
    if let Ok(v) = HeaderValue::from_str(file.metadata.mimetype()) {
        h.insert(header::CONTENT_TYPE, v);
    }
    let cache = if name.starts_with("_app/immutable/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    res
}

async fn serve_from_disk(root: &Path, rel: &str) -> Response {
    let Some(safe_path) = sanitize_join(root, rel) else {
        return StatusCode::BAD_REQUEST.into_response();
    };
    let (target, name) = if safe_path.is_file() {
        (safe_path, rel)
    } else if !rel.contains('.') {
        let idx = root.join("index.html");
        if idx.is_file() {
            (idx, "index.html")
        } else {
            return StatusCode::NOT_FOUND.into_response();
        }
    } else {
        return StatusCode::NOT_FOUND.into_response();
    };

    let Ok(bytes) = tokio::fs::read(&target).await else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let mut res = bytes.into_response();
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static(mime_for(name)));
    let cache = if name.starts_with("_app/immutable/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static(cache));
    res
}

fn sanitize_join(root: &Path, rel: &str) -> Option<PathBuf> {
    let mut out = root.to_path_buf();
    for comp in Path::new(rel).components() {
        match comp {
            Component::Normal(p) => out.push(p),
            Component::CurDir => {}
            _ => return None,
        }
    }
    Some(out)
}

fn mime_for(name: &str) -> &'static str {
    let ext = Path::new(name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match ext.as_str() {
        "html" => "text/html; charset=utf-8",
        "js" | "mjs" => "application/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" | "webmanifest" => "application/json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "wasm" => "application/wasm",
        _ => "application/octet-stream",
    }
}

#[derive(Debug, Deserialize, Default)]
pub struct PropsQuery {
    #[serde(default)]
    pub model: Option<String>,
}

/// llama.cpp's `/props` endpoint consumed by the WebUI for model name, context, and sampling defaults.
/// When overlays are loaded, advertises `"role": "router"` so llama.cpp's WebUI exposes a native
/// Model Selector dropdown populated from `/v1/models` with all overlay combinations pre-loaded.
pub async fn props(State(st): State<Arc<AppState>>, Query(q): Query<PropsQuery>) -> Response {
    let c = &st.cfg;
    let is_spec = st.engine.spec_mode() != SpecMode::None;
    let alias = q
        .model
        .as_deref()
        .filter(|m| !m.is_empty())
        .unwrap_or(&c.model_name);
    let role = if c.has_overlays() && q.model.is_none() {
        "router"
    } else {
        "model"
    };
    let is_styletune = alias.to_ascii_lowercase().contains("styletune");
    let def_temp = if is_styletune { 1.0 } else { c.default_thinking_temperature };
    let def_pp = if is_styletune { 0.25 } else { 0.0 };
    axum::Json(json!({
        "default_generation_settings": {
            "id": 0,
            "id_task": -1,
            "n_ctx": c.ctx,
            "speculative": is_spec,
            "is_processing": st.engine.pending() > 0,
            "params": {
                "n_predict": -1,
                "seed": -1,
                "temperature": def_temp,
                "top_k": c.default_top_k,
                "top_p": c.default_thinking_top_p,
                "min_p": 0.0,
                "presence_penalty": def_pp,
                "max_tokens": c.default_max_tokens,
                "stream": true,
                "stop": [],
                "samplers": ["top_k", "top_p", "temperature"],
                "chat_format": "Qwen4",
                "reasoning_format": "qwen4",
                "reasoning_in_content": false,
                "timings_per_token": false,
                "lora": []
            },
            "prompt": ""
        },
        "total_slots": 1,
        "model_path": alias,
        "model_alias": alias,
        "role": role,
        "modalities": {
            "vision": st.engine.supports_vision(),
            "audio": false,
            "video": false
        },
        "chat_template": "",
        "bos_token": "<|im_start|>",
        "eos_token": "<|im_end|>",
        "build_info": concat!("q4x ", env!("CARGO_PKG_VERSION")),
        "ui_settings": if c.has_overlays() {
            json!({
                "showRawModelNames": true,
                "showModelQuantization": true,
                "groupModelsByFamily": false
            })
        } else {
            json!({})
        }
    }))
    .into_response()
}

/// Router-mode no-op load/unload endpoints (all overlay combinations are permanently VRAM-resident).
pub async fn models_load() -> Response {
    axum::Json(json!({ "success": true })).into_response()
}

pub async fn models_unload() -> Response {
    axum::Json(json!({ "success": true })).into_response()
}

/// Router-mode keep-alive SSE stream for llama.cpp WebUI model status subscription.
pub async fn models_sse() -> Response {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<axum::body::Bytes, std::convert::Infallible>>(4);
    tokio::spawn(async move {
        if tx
            .send(Ok(axum::body::Bytes::from_static(b": connected\n\n")))
            .await
            .is_err()
        {
            return;
        }
        loop {
            tokio::time::sleep(Duration::from_secs(30)).await;
            if tx
                .send(Ok(axum::body::Bytes::from_static(b": keepalive\n\n")))
                .await
                .is_err()
            {
                break;
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let mut res = Response::new(Body::from_stream(stream));
    let h = res.headers_mut();
    h.insert(header::CONTENT_TYPE, HeaderValue::from_static("text/event-stream"));
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    res
}

/// llama.cpp's `/slots` endpoint, extended with real-time `live` streaming telemetry.
pub async fn slots(State(st): State<Arc<AppState>>) -> Response {
    let live = st.live.snapshot();
    axum::Json(json!([{
        "id": 0,
        "n_ctx": st.cfg.ctx,
        "is_processing": st.engine.pending() > 0 || live.state != "idle",
        "speculative": st.engine.spec_mode() != SpecMode::None,
        "spec_mode": st.engine.spec_mode().as_str(),
        "live": {
            "state": live.state,
            "prompt_tokens": live.prompt_tokens,
            "cached_prompt_tokens": live.cached_prompt_tokens,
            "cache_hit_pct": live.cache_hit_pct,
            "decoded_tokens": live.decoded_tokens,
            "prefill_tok_per_sec": live.prefill_tok_per_sec,
            "decode_tok_per_sec": live.decode_tok_per_sec,
            "instant_tok_per_sec": live.instant_tok_per_sec,
            "last_decode_tok_per_sec": live.last_decode_tok_per_sec,
            "last_prefill_tok_per_sec": live.last_prefill_tok_per_sec,
            "last_cache_hit_pct": live.last_cache_hit_pct,
            "total_tokens_served": live.total_tokens_served,
            "total_requests": live.total_requests,
        }
    }]))
    .into_response()
}

pub async fn no_tools() -> Response {
    (
        StatusCode::FORBIDDEN,
        axum::Json(json!({"error": {"message": "server tools are not enabled", "type": "forbidden"}})),
    )
        .into_response()
}

pub async fn no_streams() -> Response {
    axum::Json(json!([])).into_response()
}
