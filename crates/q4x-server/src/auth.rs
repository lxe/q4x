//! Optional `--api-key` authentication middleware (`Authorization: Bearer <key>` or `x-api-key: <key>`).
//!
//! `/health`, `/v1/health`, and WebUI static assets stay unauthenticated so health checks and
//! browser asset loading work without custom headers.

use std::net::SocketAddr;
use std::sync::Arc;

use axum::extract::{ConnectInfo, Request, State};
use axum::http::{HeaderMap, HeaderValue, StatusCode, header};
use axum::middleware::Next;
use axum::response::{IntoResponse, Response};
use serde_json::json;

use crate::http::{AppState, Proto, proto_for};

const X_API_KEY: &str = "x-api-key";
const AUTHORIZATION: &str = "authorization";

pub async fn require_key(State(st): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let Some(key) = st.cfg.api_key.as_deref() else {
        return next.run(req).await;
    };
    let presented = presented_key(req.headers());
    if presented.is_some_and(|p| constant_time_eq(p.as_bytes(), key.as_bytes())) {
        return next.run(req).await;
    }

    let peer = req.extensions().get::<ConnectInfo<SocketAddr>>().map(|c| c.0);
    let client = req
        .headers()
        .get("cf-connecting-ip")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
        .or_else(|| peer.map(|p| p.to_string()))
        .unwrap_or_else(|| "-".into());
    tracing::warn!(
        path = %req.uri().path(),
        client = %client,
        failure = if presented.is_some() { "wrong key" } else { "no key" },
        "rejected unauthenticated API request"
    );
    deny(proto_for(req.uri().path()))
}

pub fn presented_key(h: &HeaderMap) -> Option<&str> {
    let header_val = |name: &str| {
        h.get(name)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
    };
    if let Some(k) = header_val(X_API_KEY) {
        return Some(k);
    }
    let v = h.get(AUTHORIZATION)?.to_str().ok()?.trim();
    let (scheme, key) = v.split_once(' ')?;
    let key = key.trim();
    if scheme.eq_ignore_ascii_case("bearer") && !key.is_empty() {
        Some(key)
    } else {
        None
    }
}

pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let diff = a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y));
    std::hint::black_box(diff) == 0
}

fn deny(proto: Proto) -> Response {
    const MESSAGE: &str = "invalid or missing api key";
    let body = match proto {
        Proto::OpenAi => json!({
            "error": {
                "message": MESSAGE,
                "type": "invalid_request_error",
                "code": "invalid_api_key"
            }
        }),
        Proto::Anthropic => json!({
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": MESSAGE
            }
        }),
    };
    let mut res = (StatusCode::UNAUTHORIZED, axum::Json(body)).into_response();
    res.headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_headers(pairs: &[(&'static str, &str)]) -> HeaderMap {
        let mut h = HeaderMap::new();
        for (k, v) in pairs {
            h.append(*k, HeaderValue::from_str(v).unwrap());
        }
        h
    }

    #[test]
    fn extracts_bearer_and_x_api_key() {
        assert_eq!(presented_key(&mk_headers(&[("x-api-key", "sk-123")])), Some("sk-123"));
        assert_eq!(
            presented_key(&mk_headers(&[("authorization", "Bearer sk-123")])),
            Some("sk-123")
        );
        assert_eq!(
            presented_key(&mk_headers(&[("authorization", "bearer  sk-123 ")])),
            Some("sk-123")
        );
        assert_eq!(
            presented_key(&mk_headers(&[
                ("x-api-key", "one"),
                ("authorization", "Bearer two")
            ])),
            Some("one")
        );
        assert_eq!(presented_key(&mk_headers(&[("authorization", "Basic abc")])), None);
        assert_eq!(presented_key(&mk_headers(&[("authorization", "Bearer   ")])), None);
        assert_eq!(presented_key(&mk_headers(&[])), None);
    }

    #[test]
    fn constant_time_equality() {
        assert!(constant_time_eq(b"secret", b"secret"));
        assert!(!constant_time_eq(b"secret", b"secreu"));
        assert!(!constant_time_eq(b"sec", b"secret"));
    }
}
