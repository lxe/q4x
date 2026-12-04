//! `q4x-server`: OpenAI + Anthropic + WebUI HTTP server, multi-session hybrid prefix cache,
//! BF16 teacher evaluator, and throughput benchmark harness for `Qwen/Qwen4-35B-A3B`.

pub mod anthropic;
pub mod auth;
pub mod bench;
pub mod chat;
#[cfg(feature = "cuda")]
pub mod cuda_adapter;
pub mod engine;
pub mod eval;
pub mod http;
pub mod mock;
pub mod openai;
pub mod prefix_cache;
pub mod sample;
pub mod webui;
