//! HTTP server state, router assembly, health endpoint, and shared request helpers.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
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

#[derive(Debug, Clone, Default)]
pub struct LiveTelemetry {
    pub state: &'static str,
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub cache_hit_pct: f64,
    pub decoded_tokens: usize,
    pub prefill_tok_per_sec: f64,
    pub decode_tok_per_sec: f64,
    pub instant_tok_per_sec: f64,
    pub last_decode_tok_per_sec: f64,
    pub last_prefill_tok_per_sec: f64,
    pub last_cache_hit_pct: f64,
    pub total_tokens_served: u64,
    pub total_requests: u64,
}

pub struct LiveStats(Mutex<LiveTelemetry>);

impl LiveStats {
    pub fn new() -> Arc<Self> {
        Arc::new(Self(Mutex::new(LiveTelemetry {
            state: "idle",
            ..Default::default()
        })))
    }

    pub fn snapshot(&self) -> LiveTelemetry {
        self.0.lock().map(|g| g.clone()).unwrap_or_default()
    }

    pub fn update(&self, f: impl FnOnce(&mut LiveTelemetry)) {
        if let Ok(mut g) = self.0.lock() {
            f(&mut g);
        }
    }
}

pub struct AppState {
    pub engine: EngineHandle,
    pub tok: Arc<dyn ChatTokenizer>,
    pub cfg: ServerConfig,
    pub live: Arc<LiveStats>,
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
        Arc::new(Self {
            engine,
            tok,
            cfg,
            live: LiveStats::new(),
        })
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
            "replicas": st.engine.replica_count(),
            "pending": st.engine.pending(),
            "vision": st.engine.supports_vision(),
            "spec_mode": st.engine.spec_mode().as_str()
        })),
    )
        .into_response()
}

/// Request timing tracker for llama.cpp WebUI compatible `timings` SSE payload
/// and live `/slots` streaming tok/s telemetry.
pub struct RequestTiming {
    pub start: Instant,
    pub first_token: Option<Instant>,
    pub last_token: Option<Instant>,
    pub predicted_n: usize,
    pub cached_prompt_n: usize,
    prompt_n: usize,
    recent: VecDeque<Instant>,
    live: Option<Arc<LiveStats>>,
}

impl RequestTiming {
    pub fn new() -> Self {
        Self {
            start: Instant::now(),
            first_token: None,
            last_token: None,
            predicted_n: 0,
            cached_prompt_n: 0,
            prompt_n: 0,
            recent: VecDeque::new(),
            live: None,
        }
    }

    pub fn for_request(live: Arc<LiveStats>, prompt_n: usize) -> Self {
        live.update(|s| {
            s.state = "prefill";
            s.prompt_tokens = prompt_n;
            s.cached_prompt_tokens = 0;
            s.cache_hit_pct = 0.0;
            s.decoded_tokens = 0;
            s.decode_tok_per_sec = 0.0;
            s.instant_tok_per_sec = 0.0;
        });
        Self {
            start: Instant::now(),
            first_token: None,
            last_token: None,
            predicted_n: 0,
            cached_prompt_n: 0,
            prompt_n,
            recent: VecDeque::with_capacity(128),
            live: Some(live),
        }
    }

    pub fn record_prefill(&mut self, cached_prompt_tokens: usize) {
        self.cached_prompt_n = cached_prompt_tokens.min(self.prompt_n);
        let dt_s = self.start.elapsed().as_secs_f64();
        let eval_prompt = self.prompt_n.saturating_sub(self.cached_prompt_n);
        let pf_tps = if dt_s > 1e-4 {
            eval_prompt.max(1) as f64 / dt_s
        } else {
            0.0
        };
        let hit_pct = if self.prompt_n > 0 {
            100.0 * (self.cached_prompt_n as f64) / (self.prompt_n as f64)
        } else {
            0.0
        };
        if let Some(live) = &self.live {
            live.update(|s| {
                s.cached_prompt_tokens = self.cached_prompt_n;
                s.cache_hit_pct = hit_pct;
                s.prefill_tok_per_sec = pf_tps;
                s.last_prefill_tok_per_sec = pf_tps;
                s.last_cache_hit_pct = hit_pct;
            });
        }
    }

    pub fn record_token(&mut self) {
        let now = Instant::now();
        self.first_token.get_or_insert(now);
        self.last_token = Some(now);
        self.predicted_n += 1;
        self.recent.push_back(now);
        while self
            .recent
            .front()
            .is_some_and(|t| now.saturating_duration_since(*t) > Duration::from_millis(600))
        {
            self.recent.pop_front();
        }
        if let Some(live) = &self.live {
            let decode_n = self.predicted_n.saturating_sub(1);
            let req_dt = self
                .first_token
                .map_or(0.0, |f| now.saturating_duration_since(f).as_secs_f64());
            let req_tps = if decode_n > 0 && req_dt > 1e-4 {
                decode_n as f64 / req_dt
            } else {
                0.0
            };
            let inst_tps = if self.recent.len() >= 2 {
                let span = now
                    .saturating_duration_since(*self.recent.front().unwrap())
                    .as_secs_f64();
                if span > 1e-4 {
                    (self.recent.len() - 1) as f64 / span
                } else {
                    req_tps
                }
            } else {
                req_tps
            };
            live.update(|s| {
                s.state = "decode";
                s.decoded_tokens = self.predicted_n;
                s.decode_tok_per_sec = req_tps;
                s.instant_tok_per_sec = inst_tps;
                if req_tps > 0.0 {
                    s.last_decode_tok_per_sec = req_tps;
                }
            });
        }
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

impl Drop for RequestTiming {
    fn drop(&mut self) {
        if let Some(live) = &self.live {
            let decode_n = self.predicted_n.saturating_sub(1);
            let req_dt = match (self.first_token, self.last_token) {
                (Some(f), Some(l)) => l.saturating_duration_since(f).as_secs_f64(),
                _ => 0.0,
            };
            let final_tps = if decode_n > 0 && req_dt > 1e-4 {
                decode_n as f64 / req_dt
            } else {
                0.0
            };
            live.update(|s| {
                s.state = "idle";
                s.instant_tok_per_sec = 0.0;
                if final_tps > 0.0 {
                    s.decode_tok_per_sec = final_tps;
                    s.last_decode_tok_per_sec = final_tps;
                }
                s.total_tokens_served += self.predicted_n as u64;
                s.total_requests += 1;
            });
        }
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
