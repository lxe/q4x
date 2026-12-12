//! `q4x-cuda`: Native CUDA Driver + SM86 kernels + Dual Asymmetric RTX 3090 inference engine
//! for `Qwen/Qwen4-35B-A3B` + `RadixArk/Qwen4-35B-A3B-Dflash2`.

pub mod handoff;
pub mod spec;

#[cfg(feature = "cuda")]
pub mod gpu;
#[cfg(feature = "cuda")]
pub mod model;
#[cfg(feature = "cuda")]
pub mod state;
#[cfg(feature = "cuda")]
pub mod vision;
#[cfg(feature = "cuda")]
pub mod weights;

pub use handoff::{Topology, MAX_BURST_VERIFY_TOKENS, MAX_EXCHANGE_TOKENS, MAX_VERIFY_TOKENS};
pub use q4x_core::cvec::CvecMode;
pub use q4x_core::overlay::{
    AttnOverlaySpec, LmHeadOverlaySpec, WriterOverlaySpec, parse_attn_overlay_spec,
    parse_lm_head_overlay_spec, parse_writer_overlay_spec,
};
pub use spec::{
    lossless_verify, numeric_progression_draft, prompt_lookup_draft, BurstDrafter, BurstSource,
    SamplerParams, SpecMode, SpecStepOut, SuffixDrafter, BURST_SENTINEL,
};

#[cfg(feature = "cuda")]
pub use model::{
    self_test_trellis, DebugLayerDump, EngineStats, ImageInput, Q4xEngine, Q4xEngineConfig,
};
#[cfg(feature = "cuda")]
pub use state::{EngineSnapshot, KvMode};

pub fn cuda_enabled() -> bool {
    cfg!(feature = "cuda")
}
