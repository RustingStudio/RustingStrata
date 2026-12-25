//! Mellum 2 / 2.1 architecture-specific configuration, CPU policy selection, and GGUF tests.

pub mod config;
pub(crate) mod cpu;
pub mod gpu;
#[cfg(test)]
pub(crate) mod gguf;
