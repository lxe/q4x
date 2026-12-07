//! `q4x-core`: Model config, sharded safetensors & `Q4X` v1 container I/O, exact Qwen4
//! segment tokenizer/encoder, PLE host-RAM gather engine, Q8/Trellis helpers, and CPU reference ops.

pub mod config;
pub mod cpu_ref;
pub mod cvec;
pub mod format;
pub mod overlay;
pub mod ple;
pub mod q8;
pub mod safetensors;
pub mod tokenizer;
pub mod trellis;

pub fn crate_ready() -> bool {
    true
}
