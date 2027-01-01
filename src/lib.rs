pub mod memory;
pub mod host_attn;
pub mod term;
pub mod calibrate;

/// `--ctx` when it was given on the command line, else 0. The models outside the main engine (Inkling 2, Hy4, GLM,
/// DeepSeek, Gemma 4) read it through [`ctx_limit`].
pub static CTX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Prompt plus reply limit of a model outside the main engine: `--ctx`, else the trained context from the GGUF.
pub fn ctx_limit(trained: usize) -> usize {
    match CTX.load(std::sync::atomic::Ordering::Relaxed) { 0 => trained, n => n }
}
pub mod config;
pub mod spark;
pub mod gguf;
pub mod quant;
pub mod weights;
pub mod ops;
pub mod sampling;
pub mod grammar;
pub mod tokenizer;
pub mod model;
pub mod backend;
pub mod gpu_arena;
pub mod cuda;
mod crew;
pub mod vulkan;
pub mod hip;
#[cfg(target_os = "macos")]
pub mod metal;
pub mod gpu_model;
pub mod prompt_cache;
pub mod cpu_moe;
pub mod expert_cache;
pub mod cpu_worker;
pub mod serve;
pub mod chat;
pub mod vision;
pub mod speech;
pub mod hf;
pub mod update;
pub mod mcp;
pub mod sandbox;
pub mod chats;
pub mod deepseek;
pub mod gemma4;
pub mod glm;
pub mod hy4;
pub mod mellum;
pub mod gigachat4;
pub mod kolibri;
pub mod nemochonk;
pub mod cascade;
pub mod inkling2;
pub mod ngram;
pub mod raon;
pub mod muse_glimmer;
pub mod kv_turbo;
#[cfg(feature = "cvec")]
pub mod cvec;
pub mod kv_stream;
pub mod kv_bus;
pub mod kv_pool;
pub mod kv_runtime;

/// Fixtures shared by the unit tests (a tiny GGUF built in a temp file).
#[cfg(test)]
mod testutil;
#[cfg(test)]
mod testutil_lora;
