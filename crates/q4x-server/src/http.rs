//! HTTP server state, router assembly, health endpoint, and shared request helpers.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::middleware;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use base64::Engine as _;
use serde_json::json;

use crate::chat::ChatTokenizer;
use crate::engine::{DEFAULT_KEEPALIVE, EngineHandle, ImageInput, OverlaySelection};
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
    /// Loaded dense attention overlay names (e.g. `["swift"]`).
    pub attn_overlays: Vec<String>,
    /// Loaded `lm_head` overlay names (e.g. `["styletune"]`).
    pub lm_head_overlays: Vec<String>,
    /// Loaded writer-projection overlay `(name, default_scale)` pairs (e.g. `[("uncensored", 1.8)]`).
    pub writer_overlays: Vec<(String, f32)>,
    /// Whether Burst Speculative Editing (`--burst-edit`) is enabled by default.
    pub burst_edit: bool,
    pub moe_top_k: usize,
    /// Whether to preserve `<think>` blocks from earlier user turns (`false` strips prior user turns'
    /// thinking while keeping interleaved thinking within the current user turn).
    pub preserve_thinking: bool,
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
            attn_overlays: Vec::new(),
            lm_head_overlays: Vec::new(),
            writer_overlays: Vec::new(),
            burst_edit: false,
            moe_top_k: 8,
            preserve_thinking: false,
        }
    }
}

impl ServerConfig {
    pub fn has_overlays(&self) -> bool {
        !self.attn_overlays.is_empty()
            || !self.lm_head_overlays.is_empty()
            || !self.writer_overlays.is_empty()
    }

    /// Enumerate virtual model IDs advertised via `/v1/models` (base + all valid single & combined overlays).
    /// Uses `<model>:<overlay>[+<overlay>]` so llama.cpp's WebUI displays each overlay combo as an
    /// explicit badge alongside the model name (`Qwen4 [35B-A3B] [swift+styletune+uncensored]`).
    pub fn available_models(&self) -> Vec<String> {
        let mut out = vec![self.model_name.clone()];
        // Singles first: attn, lm_head, writer
        for at in &self.attn_overlays {
            out.push(format!("{}:{}", self.model_name, at));
        }
        for lm in &self.lm_head_overlays {
            out.push(format!("{}:{}", self.model_name, lm));
        }
        for (wr, _) in &self.writer_overlays {
            out.push(format!("{}:{}", self.model_name, wr));
        }
        // Pairs: lm+wr, attn+lm, attn+wr
        for lm in &self.lm_head_overlays {
            for (wr, _) in &self.writer_overlays {
                out.push(format!("{}:{}+{}", self.model_name, lm, wr));
            }
        }
        for at in &self.attn_overlays {
            for lm in &self.lm_head_overlays {
                out.push(format!("{}:{}+{}", self.model_name, at, lm));
            }
            for (wr, _) in &self.writer_overlays {
                out.push(format!("{}:{}+{}", self.model_name, at, wr));
            }
            for lm in &self.lm_head_overlays {
                for (wr, _) in &self.writer_overlays {
                    out.push(format!("{}:{}+{}+{}", self.model_name, at, lm, wr));
                }
            }
        }
        out
    }

    fn find_attn(&self, name: &str) -> Option<&str> {
        self.attn_overlays
            .iter()
            .find(|n| n.eq_ignore_ascii_case(name))
            .map(String::as_str)
    }

    fn find_lm_head(&self, name: &str) -> Option<&str> {
        self.lm_head_overlays
            .iter()
            .find(|n| n.eq_ignore_ascii_case(name))
            .map(String::as_str)
    }

    fn find_writer(&self, name: &str) -> Option<(&str, f32)> {
        self.writer_overlays
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(n, s)| (n.as_str(), *s))
    }

    /// Resolve active `lm_head` + writer-projection overlays from the requested `model` name
    /// (e.g. `Qwen4-35B-A3B+styletune+uncensored` or `+uncensored:1.4`) plus optional JSON overrides
    /// (`"overlays": ["styletune", "uncensored"]` or `{"styletune": true, "uncensored": 1.4}`).
    pub fn resolve_overlays(
        &self,
        model: &str,
        overlays_json: Option<&serde_json::Value>,
        attn_override: Option<&str>,
        lm_head_override: Option<&str>,
        writer_override: Option<&str>,
        writer_scale_override: Option<f32>,
    ) -> anyhow::Result<OverlaySelection> {
        let mut sel = OverlaySelection::default();

        // 1. Parse overlay suffix from model ID — supports both `<base>:<ov1>[+<ov2>]` (WebUI badge syntax)
        //    and `<base>+<ov1>[+<ov2>]` (with optional scale via `=1.4`, `@1.4`, or `:1.4`).
        let overlay_suffix: Option<&str> = match (model.find(':'), model.find('+')) {
            (Some(ci), Some(pi)) if ci < pi => Some(&model[ci + 1..]),
            (Some(ci), None) => Some(&model[ci + 1..]),
            (_, Some(pi)) => Some(&model[pi + 1..]),
            (None, None) => None,
        };
        if let Some(suffix) = overlay_suffix {
            for raw_tok in suffix.split('+') {
                let tok = raw_tok.trim();
                if tok.is_empty() || tok.eq_ignore_ascii_case("base") {
                    continue;
                }
                let (name, scale_opt) = if let Some((n, sc)) = tok
                    .split_once('=')
                    .or_else(|| tok.split_once('@'))
                    .or_else(|| tok.split_once(':'))
                {
                    let v: f32 = sc.parse().map_err(|_| {
                        anyhow::anyhow!("invalid overlay scale in model token {tok:?}")
                    })?;
                    (n.trim(), Some(v))
                } else {
                    (tok, None)
                };
                if let Some(at) = self.find_attn(name) {
                    if sel.attn.is_some() {
                        anyhow::bail!("cannot combine multiple attn overlays in {model:?}");
                    }
                    sel.attn = Some(at.to_string());
                } else if let Some(lm) = self.find_lm_head(name) {
                    if sel.lm_head.is_some() {
                        anyhow::bail!("cannot combine multiple lm_head overlays in {model:?}");
                    }
                    sel.lm_head = Some(lm.to_string());
                } else if let Some((wr, _def_sc)) = self.find_writer(name) {
                    if sel.writer.is_some() {
                        anyhow::bail!("cannot combine multiple writer overlays in {model:?}");
                    }
                    sel.writer = Some(wr.to_string());
                    if let Some(sc) = scale_opt {
                        sel.writer_scale = Some(sc);
                    }
                } else {
                    anyhow::bail!(
                        "unknown overlay {name:?} in model {model:?}; available attn={:?}, lm_head={:?}, writer={:?}",
                        self.attn_overlays,
                        self.lm_head_overlays,
                        self.writer_overlays.iter().map(|(n, _)| n).collect::<Vec<_>>()
                    );
                }
            }
        }

        // 2. Apply optional `"overlays"` JSON array or object.
        if let Some(ov) = overlays_json {
            match ov {
                serde_json::Value::Array(items) => {
                    for item in items {
                        let Some(s) = item.as_str() else {
                            anyhow::bail!("`overlays` array entries must be strings");
                        };
                        let (name, scale_opt) = match s.split_once(':') {
                            Some((n, sc)) => (
                                n.trim(),
                                Some(sc.parse::<f32>().map_err(|_| {
                                    anyhow::anyhow!("invalid scale in overlay {s:?}")
                                })?),
                            ),
                            None => (s.trim(), None),
                        };
                        if let Some(at) = self.find_attn(name) {
                            sel.attn = Some(at.to_string());
                        } else if let Some(lm) = self.find_lm_head(name) {
                            sel.lm_head = Some(lm.to_string());
                        } else if let Some((wr, _)) = self.find_writer(name) {
                            sel.writer = Some(wr.to_string());
                            if let Some(sc) = scale_opt {
                                sel.writer_scale = Some(sc);
                            }
                        } else {
                            anyhow::bail!("unknown overlay {name:?} in `overlays`");
                        }
                    }
                }
                serde_json::Value::Object(map) => {
                    for (k, v) in map {
                        let enabled_scale: Option<Option<f32>> = match v {
                            serde_json::Value::Bool(true) => Some(None),
                            serde_json::Value::Bool(false) | serde_json::Value::Null => None,
                            serde_json::Value::Number(n) => {
                                let sc = n.as_f64().unwrap_or(0.0) as f32;
                                if sc == 0.0 { None } else { Some(Some(sc)) }
                            }
                            _ => anyhow::bail!("invalid value for overlay {k:?}: expected bool or number"),
                        };
                        if let Some(at) = self.find_attn(k) {
                            if enabled_scale.is_some() {
                                sel.attn = Some(at.to_string());
                            } else if sel.attn.as_deref() == Some(at) {
                                sel.attn = None;
                            }
                        } else if let Some(lm) = self.find_lm_head(k) {
                            if enabled_scale.is_some() {
                                sel.lm_head = Some(lm.to_string());
                            } else if sel.lm_head.as_deref() == Some(lm) {
                                sel.lm_head = None;
                            }
                        } else if let Some((wr, _)) = self.find_writer(k) {
                            if let Some(sc_opt) = enabled_scale {
                                sel.writer = Some(wr.to_string());
                                sel.writer_scale = sc_opt;
                            } else if sel.writer.as_deref() == Some(wr) {
                                sel.writer = None;
                                sel.writer_scale = None;
                            }
                        } else {
                            anyhow::bail!("unknown overlay {k:?} in `overlays`");
                        }
                    }
                }
                serde_json::Value::Null => {}
                _ => anyhow::bail!("`overlays` must be an array of names or an object map"),
            }
        }

        // 3. Apply explicit single-field overrides if provided.
        if let Some(at) = attn_override {
            if at.is_empty() || at.eq_ignore_ascii_case("base") || at.eq_ignore_ascii_case("none") {
                sel.attn = None;
            } else if let Some(found) = self.find_attn(at) {
                sel.attn = Some(found.to_string());
            } else {
                anyhow::bail!("unknown `attn_overlay` {at:?}");
            }
        }
        if let Some(lm) = lm_head_override {
            if lm.is_empty() || lm.eq_ignore_ascii_case("base") || lm.eq_ignore_ascii_case("none") {
                sel.lm_head = None;
            } else if let Some(found) = self.find_lm_head(lm) {
                sel.lm_head = Some(found.to_string());
            } else {
                anyhow::bail!("unknown `lm_head_overlay` {lm:?}");
            }
        }
        if let Some(wr) = writer_override {
            if wr.is_empty() || wr.eq_ignore_ascii_case("base") || wr.eq_ignore_ascii_case("none") {
                sel.writer = None;
                sel.writer_scale = None;
            } else if let Some((found, _)) = self.find_writer(wr) {
                sel.writer = Some(found.to_string());
            } else {
                anyhow::bail!("unknown `writer_overlay` {wr:?}");
            }
        }
        if let Some(sc) = writer_scale_override {
            sel.writer_scale = Some(sc);
        }

        Ok(sel)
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
        .route("/models/load", post(webui::models_load))
        .route("/models/unload", post(webui::models_unload))
        .route("/models/sse", get(webui::models_sse))
        .route("/tools", get(webui::no_tools))
        .route("/v1/tools", get(webui::no_tools))
        .route("/v1/streams", get(webui::no_streams))
        .route("/v1/streams/lookup", post(webui::no_streams))
        .route_layer(middleware::from_fn_with_state(
            state.clone(),
            auth::require_key,
        ));

    Router::new()
        .merge(api)
        .route("/health", get(health))
        .route("/v1/health", get(health))
        .fallback(get(webui::asset))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .with_state(state)
}

async fn health(State(st): State<Arc<AppState>>) -> Response {
    (
        StatusCode::OK,
        axum::Json(json!({
            "status": "ok",
            "model": st.cfg.model_name,
            "models": st.cfg.available_models(),
            "ctx": st.cfg.ctx,
            "replicas": st.engine.replica_count(),
            "pending": st.engine.pending(),
            "vision": st.engine.supports_vision(),
            "spec_mode": st.engine.spec_mode().as_str(),
            "moe_top_k": st.cfg.moe_top_k,
            "burst_edit": st.cfg.burst_edit,
            "preserve_thinking": st.cfg.preserve_thinking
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

fn sniff_image_mime(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "image/png"
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        "image/jpeg"
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "image/webp"
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        "image/gif"
    } else if bytes.starts_with(b"BM") {
        "image/bmp"
    } else {
        "application/octet-stream"
    }
}

/// Decode a vLLM/OpenAI-compatible image URL (`data:<mime>;base64,<data>` or `http://`/`https://`)
/// into an `ImageInput`.
pub fn decode_data_url(url: &str) -> anyhow::Result<ImageInput> {
    let trimmed = url.trim();
    if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
        let fetch = || -> anyhow::Result<Vec<u8>> {
            let out = std::process::Command::new("curl")
                .args([
                    "-fsSL",
                    "--max-time",
                    "20",
                    "--max-filesize",
                    "26214400",
                    "--proto",
                    "=http,https",
                    "--",
                    trimmed,
                ])
                .output()
                .map_err(|e| anyhow::anyhow!("failed to invoke curl for image URL: {e}"))?;
            if !out.status.success() {
                let err = String::from_utf8_lossy(&out.stderr);
                anyhow::bail!("failed to fetch image URL {trimmed}: {}", err.trim());
            }
            if out.stdout.is_empty() {
                anyhow::bail!("fetched empty image body from {trimmed}");
            }
            Ok(out.stdout)
        };
        let bytes = if tokio::runtime::Handle::try_current().is_ok() {
            tokio::task::block_in_place(fetch)?
        } else {
            fetch()?
        };
        let mime_type = sniff_image_mime(&bytes).to_string();
        return Ok(ImageInput {
            bytes,
            mime_type,
            token_offset: None,
        });
    }

    let rest = trimmed
        .strip_prefix("data:")
        .ok_or_else(|| anyhow::anyhow!("image URL must be a base64 data: URL or http(s):// URL"))?;
    let (meta, data) = rest
        .split_once(',')
        .ok_or_else(|| anyhow::anyhow!("malformed data URL"))?;
    let meta_parts: Vec<&str> = meta.split(';').collect();
    if !meta_parts.iter().any(|p| p.eq_ignore_ascii_case("base64")) {
        anyhow::bail!("data URL must be base64-encoded");
    }
    let cleaned: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(&cleaned)
        .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(&cleaned))
        .map_err(|e| anyhow::anyhow!("invalid base64 image payload: {e}"))?;
    let mime_type = meta_parts
        .first()
        .copied()
        .filter(|s| !s.is_empty() && !s.eq_ignore_ascii_case("base64"))
        .map(str::to_string)
        .unwrap_or_else(|| sniff_image_mime(&bytes).to_string());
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
