//! HTTP server state, router assembly, health endpoint, and shared request helpers.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine as _;
use serde_json::json;

use crate::chat::ChatTokenizer;
use crate::engine::{DEFAULT_KEEPALIVE, EngineHandle, ImageInput};
use crate::{anthropic, auth, openai, webui};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Proto {
    OpenAi,
    Anthropic,
}

pub fn proto_for(path: &str) -> Proto {
    if path.starts_with("/v1/messages") {
        Proto::Anthropic
    } else {
        Proto::OpenAi
    }
}

#[derive(Debug, Clone)]
pub struct ServerConfig {
    pub model_name: String,
    pub ctx: usize,
    pub default_max_tokens: usize,
    pub default_thinking_temperature: f32,
    pub default_thinking_top_p: f32,
    pub default_top_k: usize,
    pub api_key: Option<String>,
    pub keepalive: Duration,
    pub webui_dir: Option<PathBuf>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            model_name: "Qwen4-35B-A3B".into(),
            ctx: 262_144,
            default_max_tokens: 8192,
            default_thinking_temperature: 1.0,
            default_thinking_top_p: 0.95,
            default_top_k: 20,
            api_key: None,
            keepalive: DEFAULT_KEEPALIVE,
            webui_dir: None,
        }
    }
}

pub struct AppState {
    pub engine: EngineHandle,
    pub tok: Arc<dyn ChatTokenizer>,
    pub cfg: ServerConfig,
}

impl AppState {
    pub fn new(
        engine: EngineHandle,
        tok: Arc<dyn ChatTokenizer>,
        mut cfg: ServerConfig,
    ) -> Arc<Self> {
        if cfg.api_key.as_deref().is_some_and(|k| k.trim().is_empty()) {
            tracing::warn!("api key is empty; running unauthenticated");
            cfg.api_key = None;
        }
        if let Some(k) = &cfg.api_key {
            tracing::info!("api key authentication enabled ({} chars)", k.len());
        } else {
            tracing::info!("api key authentication disabled (open)");
        }
        Arc::new(Self { engine, tok, cfg })
    }
}

/// Build the full axum `Router` with OpenAI, Anthropic, llama.cpp WebUI, and health endpoints.
pub fn router(state: Arc<AppState>) -> Router {
    let api = Router::new()
        .route("/v1/models", get(openai::list_models))
        .route("/v1/chat/completions", post(openai::chat_completions))
        .route("/v1/responses", post(openai::responses))
        .route("/v1/messages", post(anthropic::messages))
        .route("/props", get(webui::props))
        .route("/slots", get(webui::slots))
        .route("/v1/tools", get(webui::no_tools))
        .route("/v1/streams", get(webui::no_streams))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth::require_key,
        ));

    Router::new()
        .merge(api)
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .fallback(get(webui::asset))
        .with_state(state)
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    (
        StatusCode::OK,
        axum::Json(json!({
            "status": "ok",
            "model": st.cfg.model_name,
            "ctx": st.cfg.ctx,
            "pending": st.engine.pending(),
            "vision": st.engine.supports_vision(),
            "spec_mode": st.engine.spec_mode().as_str()
        })),
    )
        .into_response()
}

/// Request timing tracker for llama.cpp WebUI compatible `timings` SSE payload.
#[derive(Debug, Clone)]
pub struct RequestTiming {
    pub start: Instant,
    pub first_token: Option<Instant>,
    pub last_token: Option<Instant>,
    pub predicted_n: usize,
    pub cached_prompt_n: usize,
}

impl RequestTiming {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
            first_token: None,
            last_token: None,
            predicted_n: 0,
            cached_prompt_n: 0,
        }
    }

    pub fn record_token(&mut self) {
        let now = Instant::now();
        self.first_token.get_or_insert(now);
        self.last_token = Some(now);
        self.predicted_n += 1;
    }

    /// llama.cpp WebUI compatible `timings` JSON object.
    pub fn to_json(&self, prompt_n: usize) -> serde_json::Value {
        let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64() * 1e3;
        let prompt_ms = self.first_token.map_or(0.0, |f| ms(self.start, f));
        let predicted_ms = match (self.first_token, self.last_token) {
            (Some(f), Some(l)) => ms(f, l),
            _ => 0.0,
        };
        let eval_prompt = prompt_n.saturating_sub(self.cached_prompt_n);
        let decode_n = self.predicted_n.saturating_sub(1);
        json!({
            "cache_n": self.cached_prompt_n,
            "prompt_n": prompt_n,
            "prompt_ms": prompt_ms,
            "prompt_per_second": if prompt_ms > 0.0 { eval_prompt.max(1) as f64 * 1e3 / prompt_ms } else { 0.0 },
            "predicted_n": self.predicted_n,
            "predicted_ms": predicted_ms,
            "predicted_per_second": if predicted_ms > 0.0 { decode_n as f64 * 1e3 / predicted_ms } else { 0.0 },
        })
    }
}

pub fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Decode a `data:<mime>;base64,<data>` URL into an `ImageInput`.
pub fn decode_data_url(url: &str) -> anyhow::Result<ImageInput> {
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| anyhow::anyhow!("only base64 data: URLs are supported for inline images"))?;
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| anyhow::anyhow!("malformed data URL"))?;
    if !meta.ends_with(";base64") {
        anyhow::bail!("data URL must be base64-encoded");
    }
    let mime_type = meta
        .strip_suffix(";base64")
        .unwrap_or("application/octet-stream")
        .to_string();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(data.trim())
        .map_err(|e| anyhow::anyhow!("invalid base64 image payload: {e}"))?;
    Ok(ImageInput {
        bytes,
        mime_type,
        token_offset: None,
    })
}

pub fn openai_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        axum::Json(json!({
            "error": {
                "message": message.into(),
                "type": err_type,
                "param": serde_json::Value::Null,
                "code": serde_json::Value::Null
            }
        })),
    )
        .into_response()
}

pub fn anthropic_error(status: StatusCode, err_type: &str, message: impl Into<String>) -> Response {
    (
        status,
        axum::Json(json!({
            "type": "error",
            "error": {
                "type": err_type,
                "message": message.into()
            }
        })),
    )
        .into_response()
}
