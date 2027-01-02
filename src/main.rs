use clap::{Args, Parser, Subcommand};
use anyhow::Context;
mod score;
mod voice;
use rusting_strata::{spark, memory};
use rusting_strata::calibrate::{self, KnobSpec, Knobs, Measurement, Objective, SearchConfig, Workload};
use std::cell::RefCell;
use std::process::{Command, Stdio};
use std::sync::atomic::AtomicUsize;
use rusting_strata::{detail, say, term};
use rusting_strata::model::{Model, State};
use rusting_strata::{backend, gpu_model::{GpuModel, WeightStreamConfig, WeightStreamMode, rpc::Remote}};
use rusting_strata::{config::ModelConfig, gguf::{Gguf, PleRows}, hf, ops, ops::{Sampler, dry_breakers, seed}, quant::GgmlType, serve, tokenizer::Tokenizer};
use rusting_strata::chat::{Hold, Jinja, Msg, Template, Think};
use rusting_strata::vision::{self, VisionProjector};
use serde_json::json;
use std::io::{BufRead, BufReader, Read, Write};
use std::{collections::BTreeMap, net::{TcpListener, TcpStream}, sync::atomic::Ordering::Relaxed, path::{Path, PathBuf}, time::{Duration, Instant, SystemTime}};

mod stream_cli;
#[cfg(test)]
mod pipe_tests;

#[derive(Parser)]
#[command(name = "rustingstrata", version, about = "Rust inference engine for Qwen3.5/3.6-family GGUF models")]
struct Cli {
    /// Arm the RAM watchdog and working-set governor (opt-in SSD-wear protection; default off). When armed, the
    /// watchdog hard-exits (code 3) if available RAM collapses toward the STRATA_RAM_FLOOR_MB floor (default
    /// 2048 MiB) before pagefile spill can wear the SSD; the governor sheds clean file pages under pressure.
    /// Library embedding: call `rusting_strata::memory::enable_ram_guards()` instead.
    #[arg(long, global = true)]
    watchdog: bool,
    /// Without a command, strata serves the chat page on 127.0.0.1:8080 on the GPU (else the CPU) and opens it in
    /// the browser.
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

/// A clap parser for a sampling number in `lo..=hi` (`lo` excluded when `open`), the ranges `serve` checks per
/// request: a repeat penalty of 0 or a min-p above 1 otherwise ends every reply in "NaN or infinite logits".
fn range(lo: f32, hi: f32, open: bool) -> impl Fn(&str) -> Result<f32, String> + Clone + Send + Sync + 'static {
    move |s| {
        let f: f32 = s.parse().map_err(|e| format!("{e}"))?;
        let ok = f.is_finite() && (if open { f > lo } else { f >= lo }) && f <= hi;
        if ok { Ok(f) } else if hi == f32::MAX { Err(format!("must be a number >= {lo}")) } else { Err(format!("must be a number in {}{lo}, {hi}]", if open { "(" } else { "[" })) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChunkArg { Dynamic, Fixed(usize) }

impl std::str::FromStr for ChunkArg {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.eq_ignore_ascii_case("dynamic") { return Ok(ChunkArg::Dynamic); }
        s.parse::<usize>().map(ChunkArg::Fixed).map_err(|_| format!("`{s}`: expected a token count or `dynamic`"))
    }
}

fn auto_min_chunk(ctx: usize) -> usize {
    std::env::var("STRATA_CHUNK_MIN").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 64).unwrap_or(256).min(ctx.max(64))
}

fn auto_max_chunk() -> usize {
    std::env::var("STRATA_CHUNK_MAX").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&n| n >= 64).unwrap_or(16384)
}

/// `--chunk` for NemoChonk's own forward; `None` is no `--chunk`, whatever a calibration file says.
fn nemo_chunk(c: Option<ChunkArg>) -> rusting_strata::nemochonk::forward::Chunk {
    use rusting_strata::nemochonk::forward::Chunk;
    match c {
        None => Chunk::Unset,
        Some(ChunkArg::Fixed(n)) => Chunk::Fixed(n),
        Some(ChunkArg::Dynamic) => Chunk::Dynamic(auto_max_chunk()),
    }
}

/// Whether a calibration file's chunk applies to NemoChonk: `--chunk` wins over the file, and in fast mode on Vulkan and HIP the
/// chunk follows the card's room, which a size measured on the default path must not replace.
fn nemo_takes_calibration(chunk: Option<ChunkArg>, backend: &str, fast: bool) -> bool {
    chunk.is_none() && !(fast && matches!(backend, "vulkan" | "hip"))
}

#[derive(Args, Clone)]
struct Engine {
    #[arg(skip)]
    notes: Vec<String>,
    /// Render the inline progress panel and live metrics instead of the default timestamped speed logs.
    #[arg(long)]
    pretty: bool,
    /// Inline status refresh interval (100ms..=5s; default 500ms).
    #[arg(long, value_parser = parse_status_interval)]
    status_interval: Option<Duration>,
    /// Show a Braille graph of recent prefill and decode speed. Requires --pretty.
    #[arg(long, requires = "pretty")]
    graph: bool,
    /// Run on the GPU (experts that do not fit in VRAM run on the CPU) instead of the CPU reference.
    #[arg(long)]
    gpu: bool,
    /// Accelerate CPU generation using Q8_K activations. This can change logits and generated tokens.
    #[arg(long)]
    fast_cpu: bool,
    /// Load model weights into anonymous RAM when they fit with 6 GiB to spare. Pin for CUDA transfers when possible.
    /// Qwen4 and the other MoE models of the main engine on a discrete Vulkan card: the experts, as many as fit, then
    /// move to RAM the GPU copies from directly.
    /// NemoChonk on Vulkan and HIP and main-engine MoE models on HIP keep as many experts as fit in RAM.
    #[arg(long)]
    arena: bool,
    /// Pin CPU expert workers to physical cores and reserve the first core for the GPU driver thread (Linux).
    #[arg(long)]
    pin: bool,
    /// Compute some experts missing from VRAM on the CPU during prompt prefill. Can change prompt numerics.
    #[arg(long)]
    prefill_cpu: bool,
    /// Fix the CPU share of missing prefill experts between 0 and 1. By default the share adapts.
    #[arg(long, value_parser = parse_cpu_frac)]
    cpu_frac: Option<f64>,
    /// Let CUDA compute one expert from pinned host RAM when at least N experts miss VRAM. Requires --arena. Default 0 disables it.
    #[arg(long, default_value_t = 0, value_name = "N", value_parser = parse_host_share)]
    host_share: i32,
    /// Use the two-pass CPU expert path for decode and prefill.
    #[arg(long)]
    no_fused: bool,
    /// GPU context length (KV cache size) in tokens. Spark V1, Inkling 2, Hy4, GLM, DeepSeek and Gemma 4: the prompt plus reply
    /// limit, the model's trained context when not given (their caches grow with the text).
    #[arg(long, default_value_t = 4096)]
    ctx: usize,
    /// Prefill chunk in tokens (GPU; 0 = token by token; `dynamic` = the prompt's own buffer in the expert arena)
    /// [default: calibrated, else 4096].
    #[arg(long)]
    chunk: Option<ChunkArg>,
    /// VRAM left free on each device, in MB [default: 512 for the expert slots]. Given, it is also a floor every later
    /// allocation keeps; not given, the engine sizes its buffers as before. One value applies to every device; `512,256`
    /// gives one per device in `--device` order, and `0:512,1:256` gives one per GPU index.
    #[arg(long, value_delimiter = ',')]
    vram_margin: Vec<String>,
    /// Speculative decoding with the model's MTP draft head, N drafts per step (GPU; sampling keeps its distribution, greedy output can differ at a near tie)
    /// [default: calibrated, else 0].
    #[arg(long, value_name = "N", default_missing_value = "1", num_args = 0..=1)]
    mtp: Option<usize>,
    /// Standalone MTP draft head GGUF (e.g. ~/models-local/mtp-Q8_0.gguf).
    #[arg(long)]
    mtp_model: Option<PathBuf>,
    /// External speculative draft model GGUF socket (e.g. future DFlash/EAGLE draft).
    #[arg(long)]
    draft_model: Option<PathBuf>,
    /// Speculative context-lookup drafter type(s), comma-separated: none, suffix, ngram-simple, ngram-map-k,
    /// ngram-map-k4v, ngram-mod, ngram-cache (combines with --mtp/--mtp-model/--draft-model in hybrid cascade).
    #[arg(long, default_value = "none")]
    spec_type: String,
    /// Maximum number of speculative draft tokens verified per step (1..=16).
    #[arg(long, default_value_t = 16)]
    spec_draft_n_max: usize,
    /// N-gram lookup key length in tokens (for ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod).
    #[arg(long, default_value_t = 12)]
    spec_ngram_size_n: usize,
    /// N-gram draft window length in tokens (for ngram-simple, ngram-map-k, ngram-map-k4v).
    #[arg(long, default_value_t = 48)]
    spec_ngram_size_m: usize,
    /// Minimum hit count before drafting (for ngram-map-k, ngram-map-k4v).
    #[arg(long, default_value_t = 1)]
    spec_ngram_min_hits: u16,
    /// Static lookup cache file (llama.cpp binary ngram cache or UTF-8 text scaffold corpus).
    #[arg(long)]
    lookup_cache_static: Option<PathBuf>,
    /// Dynamic lookup cache file loaded at startup and updated/saved across requests.
    #[arg(long)]
    lookup_cache_dynamic: Option<PathBuf>,
    /// Persistent disk cache file or directory for KV and recurrent prefix states (Warm Start across requests,
    /// model switches and restarts). A directory stores one `<model>-<hash>.stratapc` file per model; a non-existent
    /// directory path must end with `/`.
    #[arg(long, value_name = "PATH")]
    prompt_cache: Option<PathBuf>,
    /// Sampling temperature; 0 is greedy [default: the GGUF's `general.sampling.temp`, else 0].
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    temp: Option<f32>,
    /// Sampling temperature while the model is inside `<think>` (unset: `--temp`). A request may override it.
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    think_temp: Option<f32>,
    /// Sampling temperature after `</think>` (unset: `--temp`). A request may override it.
    #[arg(long, value_parser = range(0.0, f32::MAX, false))]
    answer_temp: Option<f32>,
    /// Sample only from the K most likely tokens (0 = all) [default: the GGUF's `general.sampling.top_k`, else 0].
    #[arg(long)]
    top_k: Option<usize>,
    /// Top-p [default: the GGUF's `general.sampling.top_p`, else 1].
    #[arg(long, value_parser = range(0.0, 1.0, true))]
    top_p: Option<f32>,
    /// Drop the tokens whose probability is below this times the best one's (llama.cpp min-p; 0 = off)
    /// [default: the GGUF's `general.sampling.min_p`, else 0].
    #[arg(long, value_parser = range(0.0, 1.0, false))]
    min_p: Option<f32>,
    /// Default presence penalty (OpenAI `presence_penalty`); needs --temp > 0. Qwen recommends 1.5 against loops.
    #[arg(long, default_value_t = 0.0, value_parser = range(-2.0, 2.0, false), allow_negative_numbers = true)]
    presence_penalty: f32,
    /// Default frequency penalty (OpenAI `frequency_penalty`); needs --temp > 0.
    #[arg(long, default_value_t = 0.0, value_parser = range(-2.0, 2.0, false), allow_negative_numbers = true)]
    frequency_penalty: f32,
    /// Repeat penalty (llama.cpp `repeat_penalty`; 1 = off, 1.1 is a usual value) on the tokens among the last
    /// --penalty-last-n of the reply. Needs --temp > 0 [default: the GGUF's `general.sampling.penalty_repeat`, else 1].
    #[arg(long, value_parser = range(0.0, 5.0, true))]
    repeat_penalty: Option<f32>,
    /// How many of the reply's last tokens the repeat, presence and frequency penalties look at (0 = off, -1 = the whole reply)
    /// [default: the GGUF's `general.sampling.penalty_last_n`, else 64].
    #[arg(long, allow_negative_numbers = true)]
    penalty_last_n: Option<i32>,
    /// DRY multiplier (0 = off; 0.8 is the usual value): penalizes a token that would repeat a sequence the reply
    /// already wrote, more the longer the repeat. Stops paragraph loops that a presence penalty does not. Needs --temp > 0.
    #[arg(long, default_value_t = 0.0, value_parser = range(0.0, 5.0, false))]
    dry_multiplier: f32,
    #[arg(long, default_value_t = 1.75, value_parser = range(1.0, 4.0, true))]
    dry_base: f32,
    /// Repeats up to this many tokens long are free.
    #[arg(long, default_value_t = 2)]
    dry_allowed_length: usize,
    /// Random seed for sampling [default: from the clock].
    #[arg(long)]
    seed: Option<u64>,
    /// `serve`: ignore the sampling fields of requests (temperature, top_k, top_p, min_p, the penalties, DRY), so the
    /// flags above hold for clients that send their own and cannot be told not to.
    #[arg(long)]
    force_sampling: bool,
    /// CPU threads for expert work [default: calibrated, else physical cores with --gpu or --fast-cpu (Linux, Windows, macOS), else all logical cores].
    #[arg(long)]
    threads: Option<usize>,
    /// Match llama.cpp's CPU numerics on the GPU (q8_K activations, f32 prefill attention, f16 decode attention
    /// accumulator) for parity runs; attention gets much slower.
    #[arg(long)]
    llama_numerics: bool,
    /// Enable verbose developer output.
    #[arg(long)]
    verbose: bool,
    /// Place experts in layer order and never move them, ignoring and keeping the routing profile, so parity runs
    /// repeat exactly.
    #[arg(long)]
    fixed_experts: bool,
    /// Decode faster on a card that holds few experts by not running some of them: an expert outside VRAM that a token
    /// ranks at R or lower among its picks (0-based, by routed weight; in a verify window, every token that picked
    /// it) is neither read nor computed, and its weight is dropped. Experts in VRAM and prompts are unchanged, but the
    /// answers differ from the model's (PolyStrata's route tail skip). 0 is off; main engine and Inkling 2 (there not
    /// with `--fixed-experts`), not with `--parallel`.
    #[arg(long, default_value_t = 0, value_name = "R")]
    tail_skip: usize,
    /// Qwen3.8 Flash-Next: the GGUF that holds the n-gram table (`per_layer_token_embd`), for a model file without it
    /// (`-noPLE`) or to use another quant of the table. Without it, a model with no table takes the one file next to
    /// it whose name has "PLE" in it (`STRATA_PLE`). Also the shard of a split model that is in another folder. With
    /// a table from `--ple`, one missing shard of a split model (the one that held the old table) is skipped.
    #[arg(long)]
    ple: Option<PathBuf>,
    /// Where the rows of the n-gram table (Qwen4's last shard, Qwen3.8 Flash-Next's `--ple`) are read from. `ram`: the
    /// table is read into the page cache in the background at load (when the model and the table fit in RAM with 4 GB
    /// to spare) and rows come from there. `disk`: every row is read from the drive with O_DIRECT, so the table takes no
    /// RAM and leaves it to other programs, for slower decoding (Linux only, elsewhere rows go through the page cache).
    /// `auto`: the page cache keeps what fits (O_DIRECT on ZFS when the model does not fit in RAM). Without the flag
    /// `STRATA_DIRECT_ROWS` and `STRATA_PRELOAD_PLE` decide.
    #[arg(long, value_name = "auto|ram|disk", value_parser = ["auto", "ram", "disk"])]
    ple_rows: Option<String>,
    /// Host RAM left free for the OS, in MB. The cap is `total RAM - margin` and bounds memory the process owns
    /// (baked tensors, LoRA factors, `--cache-ram`); the mmapped model is evictable page cache and is not counted.
    #[arg(long, default_value_t = 512)]
    ram_margin: usize,
    /// Absolute host RAM cap in MB; overrides `--ram-margin`. 0 uses the margin.
    #[arg(long, default_value_t = 0)]
    max_ram: usize,
    /// Host memory in MB for conversation states that a request with another history replaced (GPU): a later request
    /// that continues one of them takes it back instead of prefilling it again. 0 keeps none.
    #[arg(long, default_value_t = 4096)]
    cache_ram: usize,
    /// Context checkpoints per slot (GPU, models with recurrent layers): while a prompt is prefilled, its state is
    /// saved to host memory every `--checkpoint-min-step` tokens at least, so a request that keeps only an earlier
    /// part of a conversation resumes from there instead of from its system prompt. They live in `--cache-ram`
    /// with the parked conversation states, which take precedence. 0 keeps none.
    #[arg(long, default_value_t = rusting_strata::gpu_model::CK_DEFAULT)]
    ctx_checkpoints: usize,
    /// Minimum spacing between context checkpoints, in tokens (`--ctx-checkpoints`).
    #[arg(long, default_value_t = rusting_strata::gpu_model::CK_STEP, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    checkpoint_min_step: usize,
    /// GGUF LoRA adapter(s) to apply at runtime as "path:scale" (repeatable; CPU and GPU).
    #[arg(long, value_name = "PATH:SCALE", action = clap::ArgAction::Append)]
    lora: Vec<String>,
    /// GGUF control vector(s) to apply on the residual stream at runtime (scale 1.0; repeatable).
    #[cfg(feature = "cvec")]
    #[arg(long = "control-vector", value_name = "FILE", action = clap::ArgAction::Append)]
    control_vector: Vec<String>,
    /// Scaled GGUF control vector(s) as "FILE:SCALE" (repeatable or comma-separated).
    #[cfg(feature = "cvec")]
    #[arg(long = "control-vector-scaled", value_name = "FILE:SCALE", action = clap::ArgAction::Append)]
    control_vector_scaled: Vec<String>,
    /// Inclusive layer range `FIRST LAST` for `--control-vector*` (default: 1 .. last layer).
    #[cfg(feature = "cvec")]
    #[arg(long = "control-vector-layer-range", num_args = 2, value_names = ["FIRST", "LAST"])]
    control_vector_layer_range: Vec<usize>,
    /// How `--control-vector*` modifies the residual stream: `add` (llama.cpp default) or `project`.
    #[cfg(feature = "cvec")]
    #[arg(long = "cvec-mode", default_value = "add", value_parser = rusting_strata::cvec::parse_cvec_mode)]
    cvec_mode: rusting_strata::cvec::CvecMode,
    /// Direction source per layer for `--control-vector*`: `per-layer` or `single:<layer>`.
    #[cfg(feature = "cvec")]
    #[arg(long = "cvec-dir", default_value = "per-layer", value_parser = rusting_strata::cvec::parse_cvec_dir)]
    cvec_dir: rusting_strata::cvec::CvecDir,
    /// Load `--control-vector*` in the OFF state at startup (requests or `/api/cvec` can enable it at runtime).
    #[cfg(feature = "cvec")]
    #[arg(long = "cvec-off")]
    cvec_off: bool,
    /// Keep the think block of earlier replies in the prompt (Qwen3.5/3.6 templates' `preserve_thinking`; a request
    /// can set it in `chat_template_kwargs`). The template drops it from replies before the last user message, so
    /// each new user message changes the earlier text and the whole conversation is prefilled again; with this, a
    /// coding agent's long history stays cached across user messages. `--preserve-thinking false` follows the
    /// template's default.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    preserve_thinking: bool,
    /// Think before answering in chat and serve, and in generate for SparkV1.1.
    /// Enabled by default. Use --think false to disable.
    /// A request's chat_template_kwargs.enable_thinking overrides this in serve.
    #[arg(long = "think", default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1, default_missing_value = "true")]
    think_default: bool,
    #[arg(skip)]
    spark_think_prefix: Option<String>,
    /// A Jinja chat template file to build the prompt with instead of the model's (chat and `serve`), as llama.cpp's
    /// `--chat-template-file`. Tool calls and thinking still follow the model's own format.
    #[arg(long, value_name = "FILE")]
    chat_template: Option<PathBuf>,
    /// Build the prompt with the model's own chat template as written, through the Jinja engine, instead of the
    /// built-in renderer (chat and `serve`).
    #[arg(long)]
    jinja: bool,
    /// Cap tokens inside `<think>` in `chat` and `serve`, then insert the template’s closing `</think>` tag (0 = unlimited). A request's `thinking_budget` overrides it.
    #[arg(long, default_value_t = 0)]
    thinking_budget: usize,
    /// `serve`: the reasoning effort of a request that names none, as its `reasoning_effort`: none, off, minimal,
    /// low, medium, high, xhigh, max, or a number from 0 to 0.99 (Inkling 2). A request's own value wins. `chat` of
    /// NemoChonk Nano reads it too.
    #[arg(long, value_parser = parse_effort)]
    reasoning_effort: Option<String>,
    /// KV cache format: f32 (CPU default), f16 (GPU default), or GPU quantized modes q8, q5, q4, q2,
    /// turbo4/3/2 (or a "K-V" pair like f16-q8).
    #[arg(long, default_value = "auto", value_parser = parse_kv_arg)]
    kv: String,
    /// K cache type; overrides the K half of `--kv`. Supported: f16, f32 (CPU), q8, q5, q4, q2, turbo4, turbo3, turbo2.
    #[arg(long, value_parser = ["f16", "f32", "q8", "q5", "q4", "q2", "turbo4", "turbo3", "turbo2"])]
    k: Option<String>,
    /// V cache type; overrides the V half of `--kv`. Supported: f16, f32 (CPU), q8, q5, q4, q2, turbo4, turbo3, turbo2.
    #[arg(long, value_parser = ["f16", "f32", "q8", "q5", "q4", "q2", "turbo4", "turbo3", "turbo2"])]
    v: Option<String>,
    /// KV cache in host RAM: `all` for every attention layer, or N for the layers from block N on (counted from 0).
    /// The VRAM it frees holds expert slots (docs/USAGE.md, "KV cache in host RAM"). Overrides `STRATA_KV_HOST`.
    #[arg(long, value_name = "all|N", value_parser = parse_kv_host)]
    kv_host: Option<String>,
    /// Page and stream the KV cache between host RAM and VRAM: a fixed VRAM-resident pool pages in from pinned
    /// host RAM over the copy engine, so a context far larger than VRAM runs without OOM. Off by default; a nonzero
    /// `--kv-resident-mib` also turns it on. The two budgets size the resident pool (0 = auto-size from free VRAM).
    #[arg(long)]
    kv_stream: bool,
    /// VRAM MiB the paged KV pool keeps resident for prefill (used with `--kv-stream`; 0 = auto-size).
    #[arg(long, default_value_t = 0)]
    kv_resident_mib: usize,
    /// VRAM MiB the paged KV pool keeps resident for decode (used with `--kv-stream`; 0 = auto-size).
    #[arg(long, default_value_t = 0)]
    kv_resident_mib_decode: usize,
    /// Page the MTP draft head's KV into the paged pool too (used with `--kv-stream`; the flag also turns it on).
    /// Off by default: the graphed contiguous head decodes faster at 450K+ context. The pool saves the head's
    /// full-context cache (~512 MB at ctx 524288 q8 hd 256) for the expert cache instead.
    #[arg(long)]
    kv_stream_mtp: bool,
    /// GPU backend (cuda, vulkan, hip or metal). Defaults to Metal on macOS, otherwise CUDA then Vulkan.
    #[arg(long)]
    backend: Option<String>,
    /// GPU index, or several separated by commas (such as 0,1) to split the layers over those GPUs in proportion to
    /// their free VRAM.
    #[arg(long, default_value = "0", value_delimiter = ',')]
    device: Vec<usize>,
    /// Share of the layers per device of a `--device 0,1` split, in `--device` order (such as 30,70 to give a card
    /// on a slow PCIe link fewer layers) [default: in proportion to free VRAM].
    #[arg(long)]
    split: Option<String>,
    /// Run the first layers on RustingStrata workers at HOST:PORT (see docs/RPC.md).
    #[arg(long, value_delimiter = ',')]
    rpc: Vec<String>,
    /// Prompts shorter than this skip the batched prefill [default: from `strata calibrate`, else 32].
    #[arg(long)]
    short: Option<usize>,
    /// Dense layer streaming (GPU): keep the first N layers resident in VRAM and stream the rest from host RAM.
    #[arg(long, value_name = "N")]
    resident_layers: Option<usize>,
    /// Dense weight streaming mode, used with `--resident-layers N`.
    /// With no flag or calibrated mode, uses one-buffer async on supported GPUs and one-buffer sync otherwise.
    /// Explicit async defaults to two buffers. Explicit sync waits for each upload.
    #[arg(long, value_name = "sync|async", value_parser = stream_cli::parse_weight_stream_arg)]
    weight_stream: Option<WeightStreamMode>,
    /// Opt-in complete-layer placement strategy (`cpu`, `gpu`, `mixed`, `adaptive`).
    /// Independent of `--resident-layers`/`--weight-stream` (Dense Streaming).
    #[arg(long, value_name = "cpu|gpu|mixed|adaptive", value_parser = parse_layer_placement_arg)]
    layer_placement: Option<rusting_strata::gpu_arena::PlacementStrategy>,
    /// Opt-in complete-layer GPU prefix limit for mixed/adaptive execution (0..=n_layer).
    #[arg(long, value_name = "N")]
    gpu_layers: Option<usize>,
    /// Opt-in artificial GPU memory budget in MiB for deterministic placement testing.
    #[arg(long, value_name = "MB")]
    gpu_budget_mb: Option<usize>,
    /// Opt-in independent output projection (`lm_head`) placement (`auto`, `cpu`, `gpu`).
    #[arg(long, value_name = "auto|cpu|gpu", value_parser = parse_output_head_arg)]
    output_head: Option<rusting_strata::gpu_arena::OutputHeadPolicy>,
    /// Print complete-layer placement and migration diagnostics.
    #[arg(long)]
    placement_diag: bool,
    #[arg(skip)]
    loaded_stream_config: Option<WeightStreamConfig>,
    /// Run on the CPU when no GPU backend opens (the bare `strata` launch).
    #[arg(skip)]
    cpu_fallback: bool,
    /// Sequences in GPU memory at once (`serve --parallel`).
    #[arg(skip)]
    parallel: usize,
    /// `mtp_model` was found next to the model, not given: drafts stay at the calibrated count, else 0.
    #[arg(skip)]
    mtp_auto: bool,
    /// Multimodal projector (mmproj) GGUF used by `--image` (default: an `mmproj*.gguf` next to the model; `none`
    /// loads no projector).
    #[arg(long)]
    mmproj: Option<PathBuf>,
    /// `serve`: the projector and n-gram table the page chose for a model, by model file (`Engine::set_aux`).
    #[arg(skip)]
    aux: BTreeMap<PathBuf, (Option<PathBuf>, Option<PathBuf>)>,
    /// The sampling values the loaded GGUF's `general.sampling.*` supplied (`Sampling`, set before its sampler is
    /// built); empty for a model that has none or a command with no GGUF.
    #[arg(skip)]
    sampling: rusting_strata::sampling::Sampling,
}

/// Resolve the independent K and V cache types. `--kv` supplies both unless `--k`/`--v` override a half.
fn parse_kv_arg(s: &str) -> Result<String, String> {
    let valid = |x: &str| matches!(x, "f16" | "f32" | "q8" | "q5" | "q4" | "q2" | "turbo4" | "turbo3" | "turbo2" | "4" | "3" | "2");
    if s == "auto" || valid(s) || s.split_once('-').is_some_and(|(a, b)| valid(a) && valid(b)) { Ok(s.to_string()) }
    else { Err(format!("unsupported --kv {s} (f16, f32, q8, q5, q4, q2, turbo4/3/2 or a pair like f16-q8)")) }
}

fn parse_kv_host(s: &str) -> Result<String, String> {
    if s == "all" || s.parse::<usize>().is_ok() { Ok(s.to_string()) }
    else { Err(format!("--kv-host must be `all` or a block number from 0, not {s}")) }
}

#[cfg(test)]
mod kv_host_tests {
    use super::parse_kv_host;
    #[test]
    fn kv_host_switches_back_to_the_environment() {
        use rusting_strata::host_attn::{on_host, set_kv_host};
        let before = on_host(0);
        set_kv_host(Some("all"));
        assert!(on_host(0));
        set_kv_host(Some("2"));
        assert!(!on_host(1) && on_host(2));
        set_kv_host(None);
        assert_eq!(on_host(0), before);
    }

    #[test]
    fn kv_host_values() {
        assert_eq!(parse_kv_host("all"), Ok("all".into()));
        assert_eq!(parse_kv_host("0"), Ok("0".into()));
        assert!(parse_kv_host("ALL").is_err());
        assert!(parse_kv_host("-1").is_err());
    }
}

fn effective_kv(kv: &str, k: Option<&str>, v: Option<&str>) -> anyhow::Result<(String, String)> {
    let valid = |s: &str| matches!(s, "f16" | "f32" | "q8" | "q5" | "q4" | "q2" | "turbo4" | "turbo3" | "turbo2");
    fn canon(s: &str) -> &str { match s { "4" => "turbo4", "3" => "turbo3", "2" => "turbo2", other => other } }
    let base = match if kv == "auto" { "f16" } else { kv } {
        // "a-b" is a K/V pair, validated side by side below: "f16-q8", the legacy "turbo4-3" (short V names).
        s => match s.split_once('-') { Some((a, b)) => (canon(a), canon(b)), None => (canon(s), canon(s)) },
    };
    let (k, v) = match (k, v) {
        (None, None) => base,
        (Some(k), None) => (k, base.1),
        (None, Some(v)) => (base.0, v),
        (Some(k), Some(v)) => (k, v),
    };
    anyhow::ensure!(valid(k) && valid(v), "unsupported KV combination K={k}, V={v}");
    Ok((k.to_string(), v.to_string()))
}

/// Publish the resolved types to both backends. `STRATA_KV_K`/`STRATA_KV_V` are independent; `STRATA_KV` is
/// kept as a symmetric-only alias for code paths that have not been split yet (serve/Vulkan).
fn set_kv_env(k: &str, v: &str) {
    unsafe {
        std::env::set_var("STRATA_KV_K", k);
        std::env::set_var("STRATA_KV_V", v);
        if k == v { std::env::set_var("STRATA_KV", k); }
        else { std::env::remove_var("STRATA_KV"); }
        if k == "q8" || v == "q8" { std::env::set_var("STRATA_KV_Q8", "1"); }
        else { std::env::remove_var("STRATA_KV_Q8"); }
    }
}

/// A failed load restores the exact environment, including unset compatibility aliases.
struct KvEnv([Option<std::ffi::OsString>; 4]);

impl KvEnv {
    const KEYS: [&'static str; 4] = ["STRATA_KV_K", "STRATA_KV_V", "STRATA_KV", "STRATA_KV_Q8"];

    fn capture() -> Self { Self(Self::KEYS.map(std::env::var_os)) }

    fn restore(self) {
        // Loads are serialized, and any backend from the failed attempt has been dropped.
        for (key, value) in Self::KEYS.into_iter().zip(self.0) {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn validate_gpu_kv(k: &str, v: &str) -> anyhow::Result<()> {
    anyhow::ensure!(k != "f32" && v != "f32",
        "GPU KV cache does not support f32 (requested K={k}, V={v}); use f16, q8, q5, q4, q2, or turbo4/3/2");
    Ok(())
}

/// Resolve the CPU KV-cache precision (`f16` or `f32`); explicitly rejects GPU-only quantized or mixed modes so
/// CPU execution never claims a precision it does not allocate.
fn resolve_cpu_kv(kv: &str, k: Option<&str>, v: Option<&str>) -> anyhow::Result<rusting_strata::model::CpuKvPrecision> {
    let (kk, vv) = effective_kv(if kv == "auto" { "f32" } else { kv }, k, v)?;
    match (kk.as_str(), vv.as_str()) {
        ("f16", "f16") => Ok(rusting_strata::model::CpuKvPrecision::F16),
        ("f32", "f32") => Ok(rusting_strata::model::CpuKvPrecision::F32),
        _ => anyhow::bail!("CPU KV cache supports f16 and f32 only (requested K={kk}, V={vv}); use --kv f16 or --kv f32"),
    }
}

fn set_kv_env_for(kv: &str, k: Option<&str>, v: Option<&str>) -> anyhow::Result<()> {
    let (k, v) = effective_kv(kv, k, v)?;
    validate_gpu_kv(&k, &v)?;
    set_kv_env(&k, &v);
    Ok(())
}

/// Publish the paged-KV streaming config to the backends (read by the HIP paged path in Phase 2). The first three
/// are set only when `--kv-stream` is on; the two MiB budgets size the VRAM-resident pool (0 = auto-size from free
/// VRAM). `STRATA_KV_STREAM_MTP` pages the MTP draft head's KV into the pool too (opt-in `--kv-stream-mtp`).
fn set_kv_stream_env(stream: bool, mib: usize, mib_decode: usize, mtp: bool) {
    unsafe {
        if stream {
            std::env::set_var("STRATA_KV_STREAM", "1");
            std::env::set_var("STRATA_KV_RESIDENT_MIB", mib.to_string());
            std::env::set_var("STRATA_KV_RESIDENT_MIB_DECODE", mib_decode.to_string());
            if mtp { std::env::set_var("STRATA_KV_STREAM_MTP", "1"); } else { std::env::remove_var("STRATA_KV_STREAM_MTP"); }
        } else {
            std::env::remove_var("STRATA_KV_STREAM");
            std::env::remove_var("STRATA_KV_RESIDENT_MIB");
            std::env::remove_var("STRATA_KV_RESIDENT_MIB_DECODE");
            std::env::remove_var("STRATA_KV_STREAM_MTP");
        }
    }
}

/// Flags of the other commands that `calibrate` hands to every measurement, so it tunes the run that is used later.
#[derive(clap::Args, Clone, Debug, Default)]
struct CalibSetup {
    /// K cache type, as `--k` of the other commands.
    #[arg(long, value_parser = ["f16", "q8", "q4", "q5", "q2", "turbo4", "turbo3", "turbo2"])]
    k: Option<String>,
    /// V cache type, as `--v` of the other commands.
    #[arg(long, value_parser = ["f16", "q8", "q4", "q5", "q2", "turbo4", "turbo3", "turbo2"])]
    v: Option<String>,
    /// Place the KV cache in host RAM for all layers or from block N on.
    #[arg(long, value_name = "all|N", value_parser = parse_kv_host)]
    kv_host: Option<String>,
    /// The GGUF with the n-gram table, or the shard that is in another folder, as `--ple` of the other commands.
    #[arg(long)]
    ple: Option<PathBuf>,
    /// Where the n-gram table's rows are read from, as `--ple-rows` of the other commands.
    #[arg(long, value_name = "auto|ram|disk", value_parser = ["auto", "ram", "disk"])]
    ple_rows: Option<String>,
    /// CPU threads for expert work, as `--threads` of the other commands.
    #[arg(long)]
    threads: Option<usize>,
    /// As `--cache-ram` of the other commands, in MB.
    #[arg(long)]
    cache_ram: Option<usize>,
    /// As `--ram-margin` of the other commands, in MB.
    #[arg(long)]
    ram_margin: Option<usize>,
    /// As `--max-ram` of the other commands, in MB.
    #[arg(long)]
    max_ram: Option<usize>,
    /// As `--arena` of the other commands.
    #[arg(long)]
    arena: bool,
    /// As `--pin` of the other commands.
    #[arg(long)]
    pin: bool,
    /// As `--prefill-cpu` of the other commands.
    #[arg(long)]
    prefill_cpu: bool,
    /// As `--cpu-frac` of the other commands.
    #[arg(long, value_parser = parse_cpu_frac)]
    cpu_frac: Option<f64>,
    /// As `--host-share` of the other commands.
    #[arg(long, value_name = "N", value_parser = parse_host_share)]
    host_share: Option<i32>,
    /// Dense layer streaming (GPU): fix the first N layers resident in VRAM and stream the rest from host RAM.
    #[arg(long, value_name = "N")]
    resident_layers: Option<usize>,
    /// Fixes the mode for dense streaming calibration. Async searches one and two buffers unless pinned.
    #[arg(long, value_name = "sync|async", value_parser = stream_cli::parse_weight_stream_arg)]
    weight_stream: Option<WeightStreamMode>,
}

impl CalibSetup {
    /// The flags as `bench` takes them. `--ple` is not here: the measurements inherit `STRATA_PLE`.
    fn args(&self) -> Vec<String> {
        let mut a = vec![];
        let mut val = |flag: &str, v: Option<String>| if let Some(v) = v { a.extend([flag.to_string(), v]); };
        val("--k", self.k.clone());
        val("--v", self.v.clone());
        val("--kv-host", self.kv_host.clone());
        val("--ple-rows", self.ple_rows.clone());
        val("--threads", self.threads.map(|n| n.to_string()));
        val("--cache-ram", self.cache_ram.map(|n| n.to_string()));
        val("--ram-margin", self.ram_margin.map(|n| n.to_string()));
        val("--max-ram", self.max_ram.map(|n| n.to_string()));
        val("--cpu-frac", self.cpu_frac.map(|n| n.to_string()));
        val("--host-share", self.host_share.map(|n| n.to_string()));
        for (flag, on) in [("--arena", self.arena), ("--pin", self.pin), ("--prefill-cpu", self.prefill_cpu)] {
            if on { a.push(flag.to_string()); }
        }
        a
    }
}

/// `serve` options for a server that other people use (docs/HOSTING.md).
#[derive(clap::Args, Clone, Debug)]
struct Hosting {
    /// Experimental Qwen4 shared KV cache codec (.kvb). CUDA or Vulkan, including local layer splits. One slot, text only.
    #[arg(long, value_name = "FILE", requires = "model", conflicts_with = "router")]
    kv_codec: Option<PathBuf>,
    /// File of customer keys, one `name key` pair a line (`#` comments). These keys reach only the chat APIs and
    /// the model list, and each key's cached conversations are kept apart from the others'. `--api-key` stays
    /// the admin key for every route. A changed file is read again before the next request.
    #[arg(long)]
    api_keys: Option<PathBuf>,
    /// Append one JSON line per chat request (time, key name, token counts, timings, how it finished) to this file.
    #[arg(long)]
    usage_log: Option<PathBuf>,
    /// Open connections (being read, generated or queued, health checks included); more get `503` with `Retry-After`
    /// [default: no limit, requests wait in the queue].
    #[arg(long)]
    max_waiting: Option<usize>,
    /// Requests one customer key may have read, generated or queued at once; more get `429` with `Retry-After`
    /// [default: no limit besides `--max-waiting`].
    #[arg(long)]
    max_per_key: Option<usize>,
    /// Extra `Host` header names accepted by the chat page, model list and stats, comma-separated. Needed when the
    /// server is reached through a LAN name while bound to `0.0.0.0`. [default: $STRATA_ALLOWED_HOSTS]
    #[arg(long, value_delimiter = ',')]
    allowed_hosts: Vec<String>,
    /// Origins whose web pages may call the server from a browser (CORS), comma-separated, or `*` for any. The
    /// responses then carry `Access-Control-Allow-*` headers and a preflight `OPTIONS` gets `204` without a key; every
    /// other request still needs the key. [default: none, no CORS headers]
    #[arg(long, value_delimiter = ',', value_name = "ORIGIN")]
    cors_origin: Vec<String>,
    /// No chat page at `/`: it answers `404` like any unknown path (only the API is served).
    #[arg(long)]
    no_webui: bool,
    /// Most reply tokens a request may ask for (and the default when it asks for none) [default: what the context
    /// leaves].
    #[arg(long)]
    max_tokens: Option<usize>,
    /// Largest HTTP request body in MiB. Saved chats (`/api/chat`, 256 MiB) and sandbox files
    /// (`/api/sandbox/file`, 48 MiB) keep at least their own limits.
    #[arg(long, value_name = "MIB", default_value_t = serve::MAX_BODY >> 20)]
    max_body: usize,
    /// Requests answered at once (GPU): each gets its own slot of `--ctx` tokens of KV cache, and the
    /// slots that decode share each forward, up to 4 at a time. Between the chunks of a prompt's prefill the others
    /// decode for as long as the chunk took (a smaller `--chunk` gives shorter pauses). MTP drafting is off.
    #[arg(long, default_value_t = 1)]
    parallel: usize,
    /// Free the model (its VRAM and its memory in this process) after this many seconds without a chat request. The
    /// next chat request loads it again, with the same options, and is answered after the load.
    #[arg(long, value_name = "SECONDS")]
    auto_unload: Option<u64>,
    /// The model name in `/v1/models` and in the replies, whatever file is loaded [default: the file name]. Clients
    /// configured for this name keep working when another model is loaded.
    #[arg(long)]
    alias: Option<String>,
    /// Folder for `POST /slots/{id}?action=save|restore` (llama-server's endpoints, admin key): a slot's cached
    /// prompt is written to a file there and read back later, also by another server run of the same model and
    /// `--kv`. Without it the endpoints answer 501.
    #[arg(long, value_name = "DIR")]
    slot_save_path: Option<PathBuf>,
}

enum TextModel<'a> {
    Standard(Model<'a>),
    Spark(&'a Gguf),
}

impl TextModel<'_> {
    fn vocab(&self) -> usize {
        match self { Self::Standard(m) => m.cfg.n_vocab, Self::Spark(g) => spark::vocab(g) }
    }
}

/// `Own`: a model outside the main engine (`config::OWN_ARCHS`). Its chat answers a request whole, so the token
/// methods below do not apply to it.
enum Runner<'a> {
    Spark(Box<spark::Spark<'a>>),
    Cpu(&'a Model<'a>, State),
    Gpu(Box<GpuModel<'a>>),
    Mixed(Box<rusting_strata::gpu_model::mixed::MixedGpuModel<'a>>),
    Slot(Client),
    Own(serve::Own<'a>),
}

impl Runner<'_> {
    fn step(&mut self, t: u32) -> anyhow::Result<Vec<f32>> {
        match self {
            Runner::Spark(m) => m.prefill(&[t]),
            Runner::Cpu(m, st) => Ok(m.step(st, t)),
            Runner::Gpu(g) => g.step(t),
            Runner::Mixed(g) => g.step(t),
            Runner::Slot(c) => Ok(c.step(t, true)?.1),
            Runner::Own(_) => anyhow::bail!("step on a model outside the main engine"),
        }
    }
    /// Feed a prompt; returns the logits after its last token.
    fn prefill(&mut self, ts: &[u32]) -> anyhow::Result<Vec<f32>> {
        match self {
            Runner::Spark(m) => m.prefill_with(ts, term::prefilled),
            Runner::Cpu(m, st) => Ok(m.prefill(st, ts, &mut term::prefilled)),
            Runner::Gpu(g) => g.prefill(ts),
            Runner::Mixed(g) => g.prefill(ts),
            Runner::Slot(_) | Runner::Own(_) => anyhow::bail!("prefill on a slot or a model outside the main engine"),
        }
    }
    /// Feed a chat prompt as a fresh sequence, reusing the earlier request's state for the shared message history
    /// (GPU; `h` is the prompt without the assistant header, `system` its system and tools block, kept for
    /// later requests that rewrite the history). Returns the logits and the number of tokens reused.
    /// `ids`, `h`, `s`: the prompt, the history and the system block, tokenized.
    fn chat(&mut self, ids: Vec<u32>, h: &[u32], s: &[u32], live: &mut term::Live) -> anyhow::Result<(Vec<u32>, Vec<f32>, usize)> {
        let keep = if ids.starts_with(h) { h.len() } else {
            let at = ids.iter().zip(h).position(|(a, b)| a != b).unwrap_or(ids.len().min(h.len()));
            crate::detail!("chat: no history prefix ({} prompt ids, {} history ids, first difference at {at}): nothing is reused or saved", ids.len(), h.len());
            0
        };
        let sys = if ids.starts_with(s) && s.len() <= keep { s.len() } else {
            if keep > 0 { crate::detail!("chat: no system prefix ({} system ids, {keep} history ids)", s.len()); }
            0
        };
        live.prefill_total(ids.len().saturating_sub(keep));
        live.prefill_cached(keep);
        let (logits, reused) = match self {
            Runner::Spark(m) => {
                let reused = m.reuse_prefix(&ids);
                term::reused(reused);
                (m.prefill_with(&ids[reused..], term::prefilled)?, reused)
            }
            Runner::Gpu(g) => g.prefill_cached(&ids, sys, keep)?,
            Runner::Slot(c) => c.chat(&ids, sys, keep)?,
            _ => { self.reset()?; term::reused(0); (self.prefill(&ids)?, 0) }
        };
        live.prefill_cached(reused);
        detail!("prompt cache: {reused} of {} tokens reused, history {keep}", ids.len());
        Ok((ids, logits, reused))
    }
    /// Feed a prompt that contains image embeddings as a fresh sequence; on the GPU it reuses the earlier request's
    /// state as `chat` does, by `p`'s rows and each image's hash (`hashes`), and keeps the state after `keep` rows.
    /// Returns the logits and the rows reused.
    fn chat_image(&mut self, p: &vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize, live: &mut term::Live) -> anyhow::Result<(Vec<f32>, usize)> {
        live.prefill_total(p.ids.len());
        let (logits, reused) = match self {
            Runner::Spark(_) => anyhow::bail!("Spark V1 is text only"),
            Runner::Cpu(m, st) => { st.reset(&m.cfg); Ok((vision::feed_prompt(m, st, p, embs)?, 0)) }
            Runner::Gpu(g) => g.prefill_image_cached_with(p, embs, hashes, sys, keep, &mut |_| Ok(())),
            Runner::Mixed(_) => anyhow::bail!("image input is not supported with --layer-placement mixed/adaptive"),
            Runner::Slot(c) => c.chat_image(p, embs, hashes, sys, keep),
            Runner::Own(_) => anyhow::bail!("image input on a model outside the main engine"),
        }?;
        live.prefill_cached(reused);
        Ok((logits, reused))
    }
    /// Number of prefix rows `chat_image` would reuse for `keys` and `keep`, without mutating state.
    fn cached_image_prefix(&self, keys: &[u32], keep: usize) -> usize {
        match self {
            Runner::Gpu(g) => g.cached_image_prefix(keys, keep),
            _ => 0,
        }
    }
    /// Temporarily ensure GPU 0 has at least `need` bytes of VRAM free while `f` runs.
    fn with_vram_room<T>(&mut self, need: usize, f: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<T> {
        match self {
            Runner::Gpu(g) => g.with_vram_room(need, f),
            // The request's own thread uses the card here, not the model's.
            Runner::Slot(c) => {
                c.check()?;
                anyhow::ensure!(!c.failing.load(Relaxed), "a card failed and is being cleared: send the request again");
                f()
            }
            _ => f(),
        }
    }
    /// Forget the sequence so far.
    fn reset(&mut self) -> anyhow::Result<()> {
        match self {
            Runner::Spark(m) => { m.reset(); Ok(()) }
            Runner::Cpu(m, st) => { st.reset(&m.cfg); Ok(()) }
            Runner::Gpu(g) => g.reset(),
            Runner::Mixed(g) => g.reset(),
            Runner::Slot(_) | Runner::Own(_) => Ok(()),
        }
    }
    /// Seconds spent waiting on CPU experts so far (GPU only).
    fn cpu_secs(&self) -> f64 { if let Runner::Gpu(g) = self { g.parts().map(|p| p.cpu_time.as_secs_f64()).sum() } else { 0.0 } }
    /// Bytes of routed-expert weights one decode token reads from the cache (0 without an expert cache).
    fn expert_bytes_per_token(&self) -> usize {
        if let Runner::Gpu(g) = self { g.parts().map(|p| p.expert_bytes_per_token()).sum() } else { 0 }
    }
    /// Split model: seconds per part but the last (forward until its GPU is done, copy to the next part).
    fn split_secs(&self) -> Vec<(f64, f64)> {
        let Runner::Gpu(g) = self else { return vec![] };
        let mut v: Vec<_> = g.parts().map(|p| (p.split_time.0.as_secs_f64(), p.split_time.1.as_secs_f64())).collect();
        v.pop();
        v
    }
    /// Backend name of the first part (`"cpu"` on the CPU, `"slot"` for a serve slot).
    fn backend_name(&self) -> &'static str {
        match self {
            Runner::Spark(m) if m.is_cuda() => "cuda",
            Runner::Cpu(..) | Runner::Spark(_) => "cpu",
            Runner::Gpu(g) => g.parts().next().map_or("cpu", |p| p.gpu.name()),
            Runner::Mixed(g) => g.backend_name(),
            Runner::Slot(_) => "slot",
            Runner::Own(_) => "own",
        }
    }
    /// Expert-cache counters summed over the parts, for `finish()` and the benchmark JSON (`None` off the GPU).
    fn expert_stats(&self) -> Option<ExpertStats> {
        let Runner::Gpu(g) = self else { return None };
        let sum = |f: &dyn Fn(&GpuModel) -> usize| g.parts().map(f).sum::<usize>();
        let parts: Vec<_> = g.parts().collect();
        let cached: Vec<_> = parts.iter().filter(|p| p.cache.is_some()).collect();
        Some(ExpertStats {
            hits: sum(&|p| p.hits),
            misses: sum(&|p| p.misses),
            swaps: sum(&|p| p.cache.as_ref().map_or(0, |c| c.swaps)),
            resident: sum(&|p| p.cache.as_ref().map_or(0, |c| c.resident_count())),
            total: sum(&|p| p.cache.as_ref().map_or(0, |c| c.total_experts())),
            bytes_per_token: sum(&|p| p.expert_bytes_per_token()),
            cached: !cached.is_empty(),
            all_fast: cached.iter().all(|p| p.expert_fast_path()),
        })
    }
    /// The same counters, but only when an expert cache exists (the benchmark record's top-level `expert`).
    fn expert_summary(&self) -> Option<ExpertStats> {
        self.expert_stats().filter(|s| s.cached)
    }
    fn finish(&mut self) -> anyhow::Result<()> {
        let st = self.expert_stats();
        if let Runner::Gpu(g) = self {
            let sum = |f: &dyn Fn(&GpuModel) -> usize| g.parts().map(f).sum::<usize>();
            let st = st.expect("Runner::Gpu has expert stats");
            if g.drafts.0 > 0 {
                term::quality(None, Some(g.drafts));
                let kind = gpu_draft_kind(g);
                say!("{kind} drafts accepted {}/{} ({:.1}%)", g.drafts.1, g.drafts.0, 100.0 * g.drafts.1 as f64 / g.drafts.0 as f64);
            }
            term::quality(Some((st.hits, st.misses)), None);
            if st.cached { say!("expert hit rate {:.1}% ({} misses), cache swaps {}", 100.0 * st.hits as f64 / (st.hits + st.misses).max(1) as f64, st.misses, st.swaps); }
            // With STRATA_VERBOSE a fully resident run prints a measured 0, not an absent line. `tokens` counts the
            // token forwards the worker could have been asked about.
            let tokens = sum(&|p| p.tokens);
            let busy: f64 = g.parts().map(|p| p.cpu_time.as_secs_f64()).sum();
            let stalls = sum(&|p| p.resumed.get());
            // Stalls are a problem the user can act on (see docs/SUPPORTED_GPUS.md#amd-gpus), so a run that had some says so.
            if stalls > 0 || term::verbose() { say!("worker busy {:.1} µs/token, worker stalls {stalls}", if tokens > 0 { 1e6 * busy / tokens as f64 } else { 0.0 }); }
            let mode = if !st.cached { "no expert cache".to_string() }
                else if st.all_fast { format!("fast path on, {}/{} experts resident", st.resident, st.total) }
                else { format!("fast path off, {}/{} experts resident", st.resident, st.total) };
            detail!("mailbox traffic: {} GPU writes, {} host routing reads ({mode})", sum(&|p| p.mailbox_writes.get()), sum(&|p| p.mailbox_reads.get()));
            for (i, snap) in g.ledger_snapshots().iter().enumerate() {
                detail!("device {i}: {}", snap.detail_summary());
            }
            stream_cli::log_transfer_stats(g);
            if let Err(e) = g.sync_saved_to_prompt_cache() {
                say!("warning: could not save prompt cache: {e:#}");
            }
            for p in g.parts() { if let Some(c) = &p.cache { c.save_profile()?; } }
        } else if let Runner::Mixed(g) = self {
            let line = g.placement_diagnostics().summary_line();
            if g.diagnostics_enabled() {
                say!("{line}");
            } else {
                detail!("{line}");
            }
        }
        Ok(())
    }
}

fn gpu_draft_kind(g: &GpuModel) -> &'static str {
    let model = if g.has_dflash() {
        serve::DraftModel::DFlash
    } else if g.has_ext_draft() {
        serve::DraftModel::External
    } else {
        serve::DraftModel::Mtp
    };
    serve::draft_kind(model, serve::ngram_enabled(g.ngram.as_ref()))
}

/// Chunk variables an `own_calib` call set, with the value each had before it. `serve` loads several models in one
/// process; without restoring them, a model with no calibration runs with the previous model's chunk.
static CALIB_ENV: std::sync::Mutex<Vec<(&'static str, Option<std::ffi::OsString>)>> = std::sync::Mutex::new(Vec::new());

/// Undo the chunk variables set by the previous `own_calib` call, before a new model applies its own calibration.
fn restore_calib_env() {
    let saved = std::mem::take(&mut *CALIB_ENV.lock().unwrap_or_else(|e| e.into_inner()));
    for (key, old) in saved {
        // SAFETY: called before a model is loaded, before any thread of that model reads these variables.
        unsafe { match old { Some(v) => std::env::set_var(key, v), None => std::env::remove_var(key) } }
    }
}

fn parse_cpu_frac(value: &str) -> Result<f64, String> {
    value.parse().ok().filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| "CPU fraction must be between 0 and 1".into())
}

/// `--reasoning-effort`: a level name, or Inkling 2's number from 0 to 0.99 (what a request may send).
fn parse_effort(value: &str) -> Result<String, String> {
    const NAMES: [&str; 8] = ["none", "off", "minimal", "low", "medium", "high", "xhigh", "max"];
    let v = value.trim();
    if NAMES.contains(&v) || v.parse::<f32>().is_ok_and(|n| (0.0..=0.99).contains(&n)) { return Ok(v.to_string()); }
    Err(format!("reasoning effort must be one of {} or a number from 0 to 0.99", NAMES.join(", ")))
}

fn parse_host_share(value: &str) -> Result<i32, String> {
    value.parse().ok().filter(|&n| n == 0 || n >= 2)
        .ok_or_else(|| "host share must be 0 or at least 2".into())
}

fn parse_layer_placement_arg(value: &str) -> Result<rusting_strata::gpu_arena::PlacementStrategy, String> {
    rusting_strata::gpu_arena::PlacementStrategy::parse(value).map_err(|e| e.to_string())
}

fn parse_output_head_arg(value: &str) -> Result<rusting_strata::gpu_arena::OutputHeadPolicy, String> {
    rusting_strata::gpu_arena::OutputHeadPolicy::parse(value).map_err(|e| e.to_string())
}

impl Engine {
    fn status_options(&self) -> anyhow::Result<(Duration, bool, bool)> {
        let interval = configured_status_interval(self.status_interval, std::env::var("STRATA_STATUS_INTERVAL").ok().as_deref(), self.pretty)?;
        Ok((interval, self.pretty, self.graph))
    }

    // Spark's template ignores enable_thinking. Apply the checkpoint's control
    // text to this turn before rendering, counting tokens or checking the cache.
    fn prepare_thinking(&self, msgs: &mut [Msg], requested: Option<bool>) -> bool {
        let think = requested.unwrap_or(self.think_default);
        if think && let Some(prefix) = &self.spark_think_prefix
            && let Some(user) = msgs.iter_mut().rev().find(|m| m.role == "user")
            && !user.content.starts_with(prefix) {
            user.content.insert_str(0, prefix);
        }
        think
    }

    fn open_model(&mut self, path: &Path) -> anyhow::Result<Gguf> {
        self.open_model_with_defer(path, false)
    }

    /// Whether `--arena` leaves the file of the model at `path` mapped, because the model takes care of its experts: NemoChonk moves them to
    /// host memory the GPU copies from (`nemochonk::forward::expert_homes`) on a card whose backend has such memory, and on HIP the MoE models
    /// of the main engine hold them in the file (`weights::HeldPages`).
    fn arena_moves(&self, path: &Path) -> bool {
        if !self.arena { return false; }
        let nemo = Gguf::arch(path).as_deref() == Some(rusting_strata::nemochonk::ARCH);
        let kind = if nemo {
            if std::env::var("STRATA_DS_GPU").as_deref() == Ok("0") { return false; }
            self.backend.clone().or_else(|| std::env::var("STRATA_DS_BACKEND").ok())
        } else {
            if !self.gpu || self.backend.as_deref() != Some("hip") || !Gguf::head(path).is_ok_and(|g| rusting_strata::config::is_main_moe(&g)) { return false; }
            self.backend.clone()
        };
        self.device.first().and_then(|&d| backend::open(kind.as_deref(), d).ok())
            .is_some_and(|b| if nemo { matches!(b.alloc_host_mapped(1 << 20), Ok(Some(_))) } else { b.copies_from_file() })
    }

    fn install_placement_controls(&self) -> anyhow::Result<rusting_strata::gpu_arena::PlacementControls> {
        let gpu_budget_bytes = match self.gpu_budget_mb {
            Some(mb) => Some(mb.checked_shl(20).ok_or_else(|| anyhow::anyhow!("--gpu-budget-mb overflow"))?),
            None => None,
        };
        let cli_controls = rusting_strata::gpu_arena::PlacementControls {
            strategy: self.layer_placement,
            gpu_layers: self.gpu_layers,
            gpu_budget_bytes,
            output_head: self.output_head,
            diagnostics: self.placement_diag,
        };
        if cli_controls.is_active() || cli_controls.diagnostics {
            rusting_strata::gpu_arena::set_process_placement_controls(Some(cli_controls));
        } else {
            rusting_strata::gpu_arena::set_process_placement_controls(None);
        }
        let eff = rusting_strata::gpu_arena::effective_placement_controls()?;
        if eff.is_active() {
            anyhow::ensure!(
                self.resident_layers.is_none() && self.weight_stream.is_none(),
                "--layer-placement / --gpu-layers / --gpu-budget-mb / --output-head cannot be combined with --resident-layers or --weight-stream (Dense Streaming)"
            );
            anyhow::ensure!(
                !(eff.strategy == Some(rusting_strata::gpu_arena::PlacementStrategy::Cpu)
                    && eff.resolved_output_head() == rusting_strata::gpu_arena::OutputHeadPolicy::Gpu),
                "conflicting placement flags: --layer-placement cpu cannot be combined with --output-head gpu (use --layer-placement mixed --gpu-layers 0 --output-head gpu)"
            );
        }
        Ok(eff)
    }

    fn open_model_with_defer(&mut self, path: &Path, defer_preload: bool) -> anyhow::Result<Gguf> {
        self.validate_streaming_cli()?;
        let _ = self.install_placement_controls()?;
        // Before the load: with `--arena` it runs on rayon's pool, which is sized once.
        if Gguf::arch(path).as_deref() == Some(rusting_strata::nemochonk::ARCH) { self.ds_threads(); }
        let g = Gguf::open_with_moe_options(path, rusting_strata::gguf::MoeOptions {
            arena: self.arena, arena_moves: self.arena_moves(path), pin: self.pin, prefill_cpu: self.prefill_cpu,
            cpu_frac: self.cpu_frac, host_share: self.host_share, no_fused: self.no_fused,
            defer_preload, ple_rows: self.ple_rows(),
        })?;
        self.validate_streaming_model(&g)?;
        self.spark_think_prefix = if spark::arch(&g) == spark::ARCH11 {
            Some(g.get("spark11.think_prefix")?.as_str().filter(|s| !s.is_empty())
                .context("invalid spark11.think_prefix")?.to_owned())
        } else { None };
        if spark::is(&g) {
            self.ctx = rusting_strata::ctx_limit(spark::default_ctx(&g));
            anyhow::ensure!(self.rpc.is_empty() && self.aux_model_path().is_none() && self.lora.is_empty()
                && self.mtp.unwrap_or(0) == 0, "Spark V1 does not support RPC, speculative decoding or LoRA");
            if self.gpu && spark::arch(&g) == spark::ARCH { say!("Spark V1 runs on CPU"); self.gpu = false; }
            if self.gpu {
                anyhow::ensure!(self.backend.as_deref().is_none_or(|b| b == "cuda") && self.device.len() <= 1, "SparkV1.1 supports a single CUDA device or CPU");
            }
            return Ok(g);
        }
        if !self.rpc.is_empty() && g.get("general.architecture").ok().and_then(|v| v.as_str()).is_some_and(|a| rusting_strata::config::OWN_ARCHS.contains(&a)) {
            anyhow::bail!("--rpc needs a Qwen-family model");
        }
        // A model without an MTP head takes the head file next to it, unless a draft file is given, `--mtp 0`, or `--resident-layers`.
        // NemoChonk drafts only when `--mtp` asks for it, on the CPU too.
        let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
        let looks = if arch == rusting_strata::nemochonk::ARCH { self.mtp.is_some_and(|n| n > 0) && !has_nextn_block(&g) }
            else { self.gpu && self.mtp != Some(0) && !model_has_mtp(&g, false) && !arch.is_empty() && !rusting_strata::config::OWN_ARCHS.contains(&arch) };
        let given = if arch == rusting_strata::nemochonk::ARCH { self.nemo_head_path() } else { self.aux_model_path() };
        if looks && self.resident_layers.is_none() && given.is_none()
            && let Some(p) = find_mtp_head(path, &g) {
            say!("MTP head: {}", p.display());
            self.mtp_model = Some(p);
            self.mtp_auto = true;
        }
        // PTQ1 repacking and tokenization can start Rayon before runner gets control.
        if self.fast_cpu && !self.gpu && g.get("general.architecture").ok().and_then(|v| v.as_str())
            .is_some_and(|arch| !rusting_strata::config::OWN_ARCHS.contains(&arch)) {
            let path_cal = calibration_path(path, "cuda", &self.device);
            let cal = read_calibration(path, &path_cal, "cuda", false);  // `runner` reads it again and says why it is ignored
            if let Some(n) = self.worker_threads(&cal, true) { global_pool(n); }
        }
        // `has_avx_vnni` caches the first read, so the calibration choice has to land before model load.
        self.apply_calibrated_avx_vnni(path);
        Ok(g)
    }

    fn worker_threads(&self, cal: &serde_json::Value, memory_bound: bool) -> Option<usize> {
        // `threads` 0 in a calibration file means unset.
        self.threads.or_else(|| cal["threads"].as_u64().map(|n| n as usize).filter(|&n| n > 0))
            .or_else(|| if memory_bound { physical_cores() } else { None })
    }

    /// The n-gram table for `model`: the page's choice for it, else `--ple` (a `--router` section's `ple`).
    fn ple_for(&self, model: &Path) -> Option<&Path> {
        self.aux.get(model).and_then(|a| a.1.as_deref()).or(self.ple.as_deref())
    }

    /// The projector for `model`: the page's choice for it, else `--mmproj`, else an `mmproj*.gguf` next to it, else
    /// the model itself when it embeds the vision tower; `none` gives none.
    fn mmproj_for(&self, model: &Path) -> Option<PathBuf> {
        match self.aux.get(model).and_then(|a| a.0.as_ref()).or(self.mmproj.as_ref()) {
            Some(p) if p.as_os_str() == "none" => None,
            Some(p) => Some(p.clone()),
            None => vision::find_sibling(model).or_else(|| vision::embedded(model)),
        }
    }

    fn media_path(&self, model: &Path, tok: &Tokenizer, sources: &[String]) -> anyhow::Result<PathBuf> {
        if sources.iter().any(|s| vision::audio::is_audio(s)) {
            anyhow::ensure!(tok.is_minicpm_o55(), "audio input requires MiniCPM-o 5.5");
            if sources.iter().all(|s| vision::audio::is_audio(s)) {
                return vision::audio::sibling(model);
            }
        }
        self.mmproj_for(model).context("image or video input needs --mmproj")
    }

    /// Whether `--vram-margin` was given (or sent by `/api/load`). The floor and the reserves only apply then; a run
    /// without it keeps the 512 MB of slot margin and budgets it had before them.
    fn margin_given(&self) -> bool { !self.vram_margin.is_empty() }

    /// The `--vram-margin` value as the engine reads it: the 512 MB default when the flag was not given.
    fn margin_spec(&self) -> Vec<String> {
        if self.margin_given() { self.vram_margin.clone() } else { vec!["512".into()] }
    }

    /// Applies the calibration file's `avx_vnni` choice before the first kernel dispatch.
    ///
    /// A calibration child and an explicit `STRATA_NO_AVXVNNI` keep the environment they were given.
    fn apply_calibrated_avx_vnni(&self, model: &Path) {
        if std::env::var_os("STRATA_CALIB_CHILD").is_some() || std::env::var_os("STRATA_NO_AVXVNNI").is_some() {
            return;
        }
        // An explicit `--backend` names the calibration file without opening the device: with no file there, this
        // startup probe costs no backend open (and no kernel compile).
        if let Some(name) = self.backend.as_deref().filter(|_| self.gpu) {
            if !calibration_path(model, name, &self.device).exists() { return; }
        }
        let backend = if self.gpu {
            self.device.first().and_then(|&d| backend::open(self.backend.as_deref(), d).ok()).map(|b| b.name().to_string())
        } else {
            None
        };
        let backend = backend.as_deref().unwrap_or("cuda");
        let path = calibration_path(model, backend, &self.device);
        let v = read_calibration(model, &path, backend, false);
        if v.is_null() { return; }
        if self.gpu && !calibration_devices_fit(&v, &self.device, &device_names(backend, &self.device)) { return; }
        apply_calibrated_avx_vnni(&v);
    }

    /// Update the vision encoder's GPU target and VRAM margin (the first `--device` and its margin, or 0 when
    /// `--vram-margin` was not given). Called at startup (`ds_env`) and before each `/api/load` (`serve_model`).
    fn vision_gpu(&self) -> anyhow::Result<()> {
        if self.gpu {
            // The vision encoder's GPU is the first `--device`, and keeps that device's margin free: it opens its own
            // backend instance, which nothing else sets the margin on.
            let mb = if self.margin_given() { vram_margins(&self.vram_margin, &self.device)? } else { vec![0] };
            vision::use_gpu(self.backend.clone(), self.device.first().copied().unwrap_or(0), mb.first().copied().unwrap_or(0) << 20);
        }
        Ok(())
    }

    /// Hand `--backend`, `--device`, `--kv` and `--vram-margin` (the vision encoder's and the `deepseek::mat` models')
    /// to the DeepSeek, GLM, Gemma 4, Inkling 2 and the other own-forward paths.
    fn ds_env(&self) -> anyhow::Result<()> {
        let given = DEVICE_GIVEN.load(std::sync::atomic::Ordering::Relaxed)
            || std::env::args().any(|a| a == "--device" || a.starts_with("--device="));
        self.ds_env_with(given)
    }

    /// As `ds_env`, with whether `--device` was explicitly set for this engine (e.g. from `--preset` or `--router`).
    fn ds_env_with(&self, device_given: bool) -> anyhow::Result<()> {
        let _ = self.install_placement_controls()?;
        self.vision_gpu()?;
        // SAFETY: called at the start of a command or between loads, before any thread reads these variables.
        if let Some(b) = &self.backend { unsafe { std::env::set_var("STRATA_DS_BACKEND", b) } }
        if let Some(ChunkArg::Fixed(c)) = self.chunk && c > 0 && std::env::var_os("STRATA_MUSE_CHUNK").is_none() {
            unsafe { std::env::set_var("STRATA_MUSE_CHUNK", c.to_string()) }
        }
        // An explicit `--device 0` is kept too: DeepSeek runs on every CUDA device when the flag is absent.
        if self.device != [0] || device_given { unsafe { std::env::set_var("STRATA_DS_DEVICES", self.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",")) } }
        if self.fixed_experts { unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") } }  // Hy4: every expert on the GPU
        // `--k`/`--v` must take effect even when `--kv` is left at its f16 default; otherwise an Inkling 2
        // mixed layout silently degrades to plain f16.
        if (self.kv != "auto" && self.kv != "f16" || self.k.is_some() || self.v.is_some()) && std::env::var_os("STRATA_KV_K").is_none() {
            let (k, v) = effective_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
            // This setup also runs before the standard CPU runner.
            if validate_gpu_kv(&k, &v).is_ok() { set_kv_env(&k, &v); }
        }
        self.own_margin()
    }

    fn prepare_own_kv(&self, load_kv: bool) -> anyhow::Result<()> {
        let (k, v) = effective_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
        validate_gpu_kv(&k, &v)?;
        if load_kv { set_kv_env(&k, &v); }
        Ok(())
    }

    /// DeepSeek's and NemoChonk's rayon pool: `--threads`, else one thread a physical core. The CPU computes the experts VRAM
    /// misses, memory-bound work that SMT siblings only slow (as on the main engine). Before the first rayon use.
    fn ds_threads(&self) {
        if let Some(n) = self.threads.or_else(physical_cores) { global_pool(n); }
    }

    /// `--vram-margin` for the models that keep their VRAM state in `deepseek::mat` (DeepSeek, GLM, Gemma 4, Hy4,
    /// Kolibri, GigaChat 4, Raon and Inkling 2). Given: the weight budget leaves that much of every device free and
    /// every later allocation keeps it free (`Backend::set_vram_margin`). Not given: no margin and no floor, and
    /// `own_reserve` hands Inkling 2 and GigaChat 4, the two that always took it, the 512 MB default. Before the model
    /// opens the GPUs, so the budget is computed with it. The main engine's `GpuModel` takes the flag through
    /// `load_split_margins`. Also sets `--tail-skip`, which Inkling 2's CPU worker reads (it answers one request at a
    /// time).
    fn own_margin(&self) -> anyhow::Result<()> {
        rusting_strata::backend::set_margin_floor(self.margin_given());
        let mb = if self.margin_given() { vram_margins(&self.vram_margin, &self.device)? } else { vec![] };
        rusting_strata::deepseek::mat::dev_set_margin_mb(&mb);
        rusting_strata::cpu_worker::set_tail_skip(self.tail_skip);
        Ok(())
    }

    /// The VRAM a model's own forward needs beyond its weight budget and `--vram-margin`: the K/V cache, the state and
    /// the prompt scratch, which are allocated after the budget fills. `deepseek::mat::reserve_for` turns `--ctx` and
    /// the prefill chunk into a size; 0 for the architectures without a measurement. Only when `--vram-margin` was
    /// given: without it the budget is the fraction's, as before the floor, but for NemoChonk's prompt path on Vulkan and HIP,
    /// whose chunk scratch grows with `--chunk` past what the fraction leaves free. Called where the architecture is
    /// known, before its forward opens the GPUs; so it also hands NemoChonk its `--chunk`.
    fn own_reserve(&self, g: &Gguf) {
        let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) else { return };
        if !rusting_strata::config::OWN_ARCHS.contains(&arch) { return; }
        // What the engines read: `--ctx` through `crate::ctx_limit`, else the trained context (Hy4 and Raon default to
        // 32768 when the file does not say).
        let trained = g.meta.get(&format!("{arch}.context_length")).and_then(|v| v.as_u64()).map(|v| v as usize)
            .unwrap_or(if arch == rusting_strata::hy4::ARCH || arch == rusting_strata::raon::ARCH { 32768 } else { self.ctx });
        let ctx = rusting_strata::ctx_limit(trained);
        // NemoChonk's rows on the card grow with the tokens a session holds, not with the trained context (1M tokens,
        // 15 GB of reserve): `--ctx` when given, else at most 65536 tokens.
        let ctx_vk = if rusting_strata::CTX.load(std::sync::atomic::Ordering::Relaxed) == 0 { ctx.min(1 << 16) } else { ctx };
        if arch == rusting_strata::nemochonk::ARCH { rusting_strata::nemochonk::forward::set_chunk(nemo_chunk(self.chunk)); }
        let hip = self.backend.as_deref() == Some("hip");
        let reserve_vk = rusting_strata::deepseek::mat::reserve_vulkan_for(arch, ctx_vk, rusting_strata::nemochonk::forward::lends(hip, g.moe.arena));
        if !self.margin_given() {
            // Inkling 2 and GigaChat 4 always sized their pool and budget with the 512 MB default; the others had none.
            if rusting_strata::inkling2::is_arch(arch) || arch == rusting_strata::gigachat4::ARCH {
                if let Ok(mb) = vram_margins(&self.margin_spec(), &self.device) { rusting_strata::deepseek::mat::dev_set_margin_mb(&mb); }
            }
            rusting_strata::deepseek::mat::dev_set_reserve_vulkan(reserve_vk);
            return;
        }
        rusting_strata::deepseek::mat::dev_set_reserve(rusting_strata::deepseek::mat::reserve_for(arch, ctx, own_chunk(arch)));
        rusting_strata::deepseek::mat::dev_set_reserve_vulkan(reserve_vk);
    }

    /// Models on their own code path never call `Engine::runner`, the only place that reads a calibration file.
    /// Apply the measured chunk through the environment those engines actually read. Context and threads are not
    /// searched (they are memory choices), so this never touches the global CTX: doing that once made an explicit
    /// --ctx look implicit to the main engine's runner.
    fn own_calib(&self, model: &Path) {
        restore_calib_env();
        // The header only: a full open maps the other shards and `--ple` and says so, and `open_model` says it again.
        let Some(arch) = Gguf::arch(model) else { return };
        if !rusting_strata::config::OWN_ARCHS.contains(&arch.as_str()) { return; }
        // A CPU-only DeepSeek run has no GPU chunk to calibrate. Avoid opening a device
        // and compiling its kernels just to look for a calibration file.
        if arch == "deepseek41" && std::env::var("STRATA_DS_GPU").as_deref() == Ok("0") { return; }
        // Like `runner`, look up the file under the backend that really opened: with no --backend, CUDA may fall
        // back to Vulkan, and `calibrate` writes the file under that name.
        let Some(&d) = self.device.first() else { return };
        // An explicit `--backend` names the file without opening the device: with no file there, this startup probe
        // costs no backend open (and no kernel compile).
        if let Some(name) = self.backend.as_deref() {
            if !calibration_path(model, name, &self.device).exists() { return; }
        }
        let Ok(b) = backend::open(self.backend.as_deref(), d) else { return };
        let path = calibration_path(model, b.name(), &self.device);
        let v = read_calibration(model, &path, b.name(), true);
        if v.is_null() { return; }
        let mut names = vec![b.device()];
        names.extend(device_names(b.name(), &self.device[1..]));
        if !calibration_devices_fit(&v, &self.device, &names) {
            say!("warning: {} was measured on a different GPU setup, ignoring it", path.display());
            return;
        }
        if v["bytes"].as_u64().is_some_and(|n| std::fs::metadata(model).is_ok_and(|m| m.len() != n)) { return; }
        // GLM reads its own variable, Gemma 4 its own, the others read STRATA_DS_CHUNK. Explicit values win.
        if let Some(n) = v["chunk"].as_u64() {
            let mut saved = CALIB_ENV.lock().unwrap_or_else(|e| e.into_inner());
            let nemo = nemo_takes_calibration(self.chunk, b.name(), rusting_strata::nemochonk::forward::fast());
            for (k, value) in chunk_env_updates(n as usize, |k| std::env::var_os(k).is_some() || k == "STRATA_NEMO_CHUNK" && !nemo) {
                saved.push((k, std::env::var_os(k)));
                unsafe { std::env::set_var(k, value); }
            }
        }
    }

    /// Fills settings not given on the command line from the model's calibration file, else built-in defaults.
    fn ram_cap(&self) -> Option<u64> { memory::ram_cap((self.ram_margin as u64) << 20, (self.max_ram as u64) << 20) }
    /// A copy with the load options of an `/api/load` body applied (`ctx`, `kv`, `cache_ram`, `vram_margin`, `mtp`,
    /// `chunk`, `ple_rows`); a field that is absent or null keeps its value. `vram_margin` takes a number of MB for every device,
    /// as before, or the flag's per-device string (`512,256`, `0:512,1:256`).
    fn with(&self, v: &serde_json::Value) -> anyhow::Result<Engine> {
        let num = |k: &str, lo: u64, hi: u64| -> anyhow::Result<Option<usize>> {
            if v[k].is_null() { return Ok(None); }
            let n = v[k].as_u64().filter(|n| (lo..=hi).contains(n)).with_context(|| format!("{k} must be a whole number from {lo} to {hi}"))?;
            Ok(Some(n as usize))
        };
        let mut e = self.clone();
        if let Some(n) = num("ctx", 256, 1 << 20)? { e.ctx = n; }
        if let Some(n) = num("cache_ram", 0, 1 << 20)? { e.cache_ram = n; }
        if let Some(n) = num("mtp", 0, 8)? { e.mtp = Some(n); }
        if v["chunk"].as_str().is_some_and(|s| s.eq_ignore_ascii_case("dynamic")) { e.chunk = Some(ChunkArg::Dynamic); } else if let Some(n) = num("chunk", 0, 1 << 20)? { e.chunk = Some(ChunkArg::Fixed(n)); }
        // 0 is the server's own; `serve` puts `--threads` back for it.
        if let Some(n) = num("threads", 0, 1024)? { e.threads = (n > 0).then_some(n); }
        if let Some(n) = num("parallel", 1, 255)? {
            // A load with several slots turned MTP off (`resolve_flags`); with one slot again it takes its default back.
            if e.parallel > 1 && n == 1 && v["mtp"].is_null() { e.mtp = None; }
            e.parallel = n;
        }
        if let Some(n) = num("resident_layers", 0, 1024)? { e.resident_layers = Some(n); }
        if !v["weight_stream"].is_null() {
            let s = v["weight_stream"].as_str().context("weight_stream must be \"sync\" or \"async\"")?;
            e.weight_stream = Some(WeightStreamMode::parse(s)?);
        }
        if !v["device"].is_null() {
            // As `--device` takes it: `0` or `0,1`.
            e.device = v["device"].as_str().and_then(|s| s.split(',').map(|d| d.trim().parse().ok()).collect::<Option<Vec<usize>>>())
                .context("device must be GPU indexes separated by commas, such as 0 or 0,1")?;
        }
        // After `device`: a per-device margin is checked against the devices this load will use, whether it came from
        // this request or was carried over from an earlier one; a carried `--split` is checked against the new count.
        if let Some(spec) = load_margin(&v["vram_margin"], &e.device)? {
            e.vram_margin = spec;
        } else if !v["device"].is_null() && e.margin_given() {
            vram_margins(&e.vram_margin, &e.device)?;
        }
        if let Some(n) = num("resident_layers", 0, 1024)? { e.resident_layers = Some(n); }
        if !v["weight_stream"].is_null() {
            let s = v["weight_stream"].as_str().context("weight_stream must be \"sync\" or \"async\"")?;
            e.weight_stream = Some(WeightStreamMode::parse(s)?);
        }
        if !v["device"].is_null() { let _ = split_arg(e.split.as_deref(), e.device.len())?; }
        if !v["kv"].is_null() {
            // The values of `--kv`. A new `kv` replaces a `--k`/`--v` pair of the command line.
            e.kv = v["kv"].as_str().filter(|k| effective_kv(k, None, None).is_ok()).context("kv must be one of the --kv values, such as f16, q8, q5, q4, q2 or turbo4")?.into();
            (e.k, e.v) = (None, None);
        }
        if !v["status_interval"].is_null() {
            e.status_interval = Some(parse_status_interval(v["status_interval"].as_str().context("status_interval must be a duration string")?).map_err(anyhow::Error::msg)?);
        }
        if !v["pretty"].is_null() { e.pretty = v["pretty"].as_bool().context("pretty must be true or false")?; }
        if !v["graph"].is_null() {
            e.graph = v["graph"].as_bool().context("graph must be true or false")?;
        } else if !v["status_graph"].is_null() {
            // Accept the old key in API load bodies for existing clients.
            e.graph = v["status_graph"].as_bool().context("status_graph must be true or false")?;
        }
        if !v["ple_rows"].is_null() {
            // As `--ple-rows`; "" is the server's own, which `serve` puts back for it.
            let r = v["ple_rows"].as_str().filter(|r| ["", "auto", "ram", "disk"].contains(r))
                .context("ple_rows must be auto, ram, disk or \"\" (the server's own)")?;
            e.ple_rows = (!r.is_empty()).then(|| r.to_string());
        }
        Ok(e)
    }

    /// The `mmproj` and `ple` of an `/api/load` body, kept for `model` only: a GGUF file by its full path, `""` for
    /// the server's default (the flag, else a file next to the model) and, for `mmproj`, `"none"`.
    fn set_aux(&mut self, v: &serde_json::Value, model: &Path) -> anyhow::Result<()> {
        let mut a = self.aux.get(model).cloned().unwrap_or_default();
        for (k, slot) in [("mmproj", &mut a.0), ("ple", &mut a.1)] {
            if v[k].is_null() { continue; }
            let s = v[k].as_str().with_context(|| format!("{k} must be a path"))?.trim();
            *slot = match s {
                "" => None,
                "none" if k == "mmproj" => Some("none".into()),
                _ => { let p = PathBuf::from(s); gguf_file(&p)?; Some(p) }
            };
        }
        if a == (None, None) { self.aux.remove(model); } else { self.aux.insert(model.to_path_buf(), a); }
        Ok(())
    }

    fn open_gpu_with_kv<T>(&self, use_gpu: bool, open: impl FnOnce() -> anyhow::Result<T>) -> anyhow::Result<Option<T>> {
        if !use_gpu { return Ok(None); }
        let (k, v) = effective_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
        let layout = validate_gpu_kv(&k, &v);
        if !self.cpu_fallback && layout.is_err() { return layout.map(|()| None); }

        let previous = KvEnv::capture();
        // A CPU-only format can still fall back if no device opens. Probe with a supported layout.
        if layout.is_ok() { set_kv_env(&k, &v); } else { set_kv_env("f16", "f16"); }
        match open() {
            Ok(gpu) if layout.is_ok() => Ok(Some(gpu)),
            Ok(gpu) => {
                drop(gpu);
                previous.restore();
                layout.map(|()| None)
            }
            Err(e) => {
                previous.restore();
                if !self.cpu_fallback || self.resident_layers.is_some() { return Err(e); }
                say!("no GPU backend ({e:#}), running on the CPU");
                Ok(None)
            }
        }
    }

    fn runner<'a>(&mut self, m: &'a Model<'a>, model: &Path) -> anyhow::Result<Runner<'a>> {
        // RAM guards (watchdog + working-set governor): opt-in via --watchdog
        // (or memory::enable_ram_guards() for library embedding); no-op unless
        // enabled. When enabled, armed at runner entry — before fill, prefill
        // and decode, independent of bounded mode, projection registration,
        // window state or the bounded latch (the watchdog is the last-resort
        // disk guard; see memory::arm_ram_guards). Spawn is once-per-process;
        // generate-class commands also arm at run() entry so models that never
        // reach a runner (own-arch/Spark CPU paths) are covered too.
        rusting_strata::memory::arm_ram_guards();
        let use_gpu = check_runner_admission(&m.cfg, self.gpu, self.cpu_fallback)?;
        self.validate_streaming_cli()?;
        if self.resident_layers.is_none() && let Some(cap) = self.ram_cap() {
            let used = m.ram_estimate() as u64;
            anyhow::ensure!(used <= cap, "model needs ~{} MB of host RAM (baked tensors, LoRA), over the {} MB cap; lower --ram-margin or raise --max-ram", used >> 20, cap >> 20);
            let want = (self.cache_ram as u64) << 20;
            let room = cap - used;
            if want > room {
                say!("RAM cap: clamping --cache-ram from {} MB to {} MB", self.cache_ram, room >> 20);
                self.cache_ram = (room >> 20) as usize;
            }
        }
        if self.llama_numerics { unsafe { std::env::set_var("STRATA_LLAMA_NUMERICS", "1") } }  // read by Gpu::new
        rusting_strata::host_attn::set_kv_host(self.kv_host.as_deref());
        if self.kv_stream || self.kv_resident_mib > 0 || self.kv_resident_mib_decode > 0 || self.kv_stream_mtp {
            set_kv_stream_env(true, self.kv_resident_mib, self.kv_resident_mib_decode, self.kv_stream_mtp);  // omitted flags leave STRATA_KV_STREAM* from the environment intact
        }
        let bk = self.open_runner_backends(use_gpu)?;
        let default_kv = if bk.is_some() { "f16" } else { "f32" };
        let path = calibration_path(model, bk.as_ref().map_or("cuda", |b| b[0].name()), &self.device);
        let mut v = read_calibration(model, &path, bk.as_ref().map_or("cuda", |b| b[0].name()), true);
        if !v.is_null() && let Some(cards) = &bk
            && !calibration_devices_fit(&v, &self.device, &cards.iter().map(|b| b.device()).collect::<Vec<_>>()) {
            say!("warning: {} does not match the current GPU order, ignoring it", path.display());
            v = serde_json::Value::Null;
        }
        if !v.is_null() { say!("calibration: {}", path.display()); }
        else if let Some(b) = &bk {
            let devices = self.device.iter().map(usize::to_string).collect::<Vec<_>>().join(",");
            let device = if devices.is_empty() { String::new() } else { format!(" --device {devices}") };
            say!("note: using defaults. In the same shell as serve (same PATH and STRATA_NVRTC), run `rustingstrata calibrate --model \"{}\" --backend {}{device}`", model.display(), b[0].name());
        }
        apply_calibrated_avx_vnni(&v);
        let get = |k: &str| v[k].as_u64().map(|x| x as usize);
        if let Some(dp) = &self.draft_model {
            anyhow::ensure!(dp.exists(), "draft model path does not exist: {}", dp.display());
            say!("draft model socket: registered candidate {}", dp.display());
        }
        let mut ngram_cfg = self.ngram_config()?;
        ngram_cfg.n_vocab = m.cfg.n_vocab;
        if m.cfg.arch == "minicpm5_moe" {
            anyhow::ensure!(
                self.mtp_model.is_none()
                    && (m.cfg.dflash.is_some() || self.draft_model.is_none()),
                "MiniCPM5 speculative decoding supports only a DFlash draft model (--draft-model with a DFlash file); MTP and standalone draft models are not implemented for it");
        }
        let auto_given = self.chunk == Some(ChunkArg::Dynamic);
        let auto_chunk = self.chunk.is_none() || self.chunk == Some(ChunkArg::Dynamic);
        let (mtp_given, short_given, threads_given) = (self.mtp.is_some(), self.short.is_some(), self.threads.is_some());
        let mut mtp_cal = false;
        let (chunk_cal, short_cal, stream_short) = if let Some((chunk_cal, short_cal, short)) = self.apply_stream_calibration(&v, m.cfg.n_layer) {
            (chunk_cal, short_cal, Some(short))
        } else {
            self.chunk.get_or_insert_with(|| ChunkArg::Fixed(get("chunk").unwrap_or(4096)));
            (get("chunk").is_some(), get("short").is_some(), None)
        };
        // The draft count was measured with this draft file (`calibrate --mtp-model/--draft-model`), or with none.
        let aux = self.aux_model_path().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned());
        let cal_mtp = get("mtp").filter(|_| v["aux"].as_str() == aux.as_deref());
        if aux.is_some() && self.mtp.is_none() { self.mtp = cal_mtp; mtp_cal = cal_mtp.is_some(); }
        if let Some(df) = &m.cfg.dflash {
            if self.mtp.is_none() {
                self.mtp = Some(df.block_size.saturating_sub(1).max(1));
            }
        } else if m.draft_model.is_some() && self.mtp.is_none() {
            self.mtp = Some(4);
        } else if (self.mtp_model.is_some() || self.draft_model.is_some()) && !self.mtp_auto && self.mtp.is_none() {
            self.mtp = Some(1);
        } else if ngram_cfg.is_enabled() && self.mtp.is_none() {
            self.mtp = Some(0);
        } else if self.resident_layers.is_some() {
            self.mtp = Some(0);
        } else if self.mtp.is_none() {
            self.mtp = Some(cal_mtp.unwrap_or(0));
            mtp_cal = cal_mtp.is_some();
        }
        let short = stream_short.unwrap_or_else(|| self.short.unwrap_or_else(|| get("short").unwrap_or(32)));
        // The global pool can be built once; a model loaded later by `serve` keeps the first one's threads.
        // GPU expert work is memory-bound, so SMT siblings only add contention (6 threads beat 12 on the reference
        // 6-core/12-thread Ryzen). `--fast-cpu` is memory-bound the same way (Qwen4-35B-A3B IQ4_XS on a 16-core/32-thread
        // Ryzen 9 7945HX: 14.5 tok/s on 16 threads, 11.8 on 32). The F32 reference keeps every logical core.
        let fast_cpu = self.fast_cpu && !self.gpu;
        let threads = self.worker_threads(&v, bk.is_some() || fast_cpu);
        // Every tuning value and where it came from, so a run says what it uses.
        let settings = |e: &Self, chunk: usize, mtp: usize| {
            // The `--kv` flag alone lies when `--k`/`--v` override a half: say the resolved combination.
            let kv = match effective_kv(if e.kv == "auto" { default_kv } else { &e.kv }, e.k.as_deref(), e.v.as_deref()) {
                Ok((k, v)) if k == v => k,
                Ok((k, v)) => format!("{k}/{v}"),
                Err(_) => e.kv.clone(),
            };
            say!("settings: ctx {}, kv {}, chunk {chunk} ({}), mtp {mtp} ({}), short {short} ({}), threads {} ({}), cache-ram {} MB, ctx-checkpoints {} (step {})",
            e.ctx, kv, setting_source("chunk", !auto_chunk || auto_given, chunk_cal), setting_source("mtp", mtp_given, mtp_cal),
            setting_source("short", short_given, short_cal),
            threads.map_or("all".into(), |n| n.to_string()), setting_source("threads", threads_given, get("threads").is_some()), e.cache_ram,
            e.ctx_checkpoints, e.checkpoint_min_step);
            if rusting_strata::cpu_moe::avx_vnni_supported() {
                let vnni_on = std::env::var("STRATA_NO_AVXVNNI").as_deref() != Ok("1");
                let src = if get("avx_vnni").is_some() { "calibration" } else if !vnni_on { "flag" } else { "default" };
                say!("avx-vnni {} ({src})", if vnni_on { "on" } else { "off" });
            }
        };
        if !fast_cpu && let Some(n) = threads { global_pool(n); }
        let placement_controls = self.install_placement_controls()?;
        if placement_controls.is_active() {
            anyhow::ensure!(
                self.parallel <= 1,
                "--layer-placement / --gpu-layers does not support --parallel > 1"
            );
            anyhow::ensure!(
                self.rpc.is_empty(),
                "--layer-placement / --gpu-layers does not support --rpc"
            );
            anyhow::ensure!(
                self.device.len() <= 1,
                "--layer-placement / --gpu-layers currently supports a single GPU device"
            );
            anyhow::ensure!(
                self.kv_host.is_none() && !self.kv_stream,
                "--layer-placement / --gpu-layers does not support --kv-host or --kv-stream"
            );
            let strat = placement_controls.resolved_strategy();
            let head_policy = placement_controls.resolved_output_head();
            let bk_one: Option<Box<dyn backend::Backend>> = match strat {
                rusting_strata::gpu_arena::PlacementStrategy::Cpu => {
                    anyhow::ensure!(
                        head_policy != rusting_strata::gpu_arena::OutputHeadPolicy::Gpu,
                        "conflicting placement flags: --layer-placement cpu cannot be combined with --output-head gpu"
                    );
                    None
                }
                rusting_strata::gpu_arena::PlacementStrategy::Gpu
                | rusting_strata::gpu_arena::PlacementStrategy::Mixed => {
                    let mut bks = bk.ok_or_else(|| {
                        anyhow::anyhow!(
                            "--layer-placement {} (output_head={}) requires an available GPU backend (pass --gpu)",
                            strat.as_str(),
                            head_policy.as_str()
                        )
                    })?;
                    let b = bks.remove(0);
                    let types = rusting_strata::gpu_model::gpu_weight_types(&m.w.g);
                    b.preflight(&types, false)?;
                    Some(b)
                }
                rusting_strata::gpu_arena::PlacementStrategy::Adaptive => {
                    if let Some(mut bks) = bk {
                        let b = bks.remove(0);
                        let types = rusting_strata::gpu_model::gpu_weight_types(&m.w.g);
                        b.preflight(&types, false)?;
                        Some(b)
                    } else {
                        anyhow::ensure!(
                            head_policy != rusting_strata::gpu_arena::OutputHeadPolicy::Gpu,
                            "--output-head gpu requires an available GPU backend (pass --gpu)"
                        );
                        None
                    }
                }
            };
            rusting_strata::backend::set_margin_floor(self.margin_given());
            let margins = vram_margins(&self.margin_spec(), &self.device)?
                .into_iter()
                .map(|mb| mb << 20)
                .collect::<Vec<_>>();
            let margin_bytes = margins.first().copied().unwrap_or(512 << 20);
            let cpu_kv = resolve_cpu_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
            let reopen_spec = Some((self.backend.clone(), self.device.first().copied().unwrap_or(0)));
            self.mtp = Some(0);
            settings(self, self.chunk(), 0);
            let mixed = rusting_strata::gpu_model::mixed::MixedGpuModel::new(
                m,
                bk_one,
                reopen_spec,
                self.ctx,
                self.chunk(),
                short,
                margin_bytes,
                cpu_kv,
                placement_controls,
            )?;
            return Ok(Runner::Mixed(Box::new(mixed)));
        }
        let aux_heads = m.cfg.n_nextn.max(usize::from(m.cfg.dflash.is_some() || m.draft_model.is_some()));
        let Some(bk) = bk else {
            #[cfg(feature = "cvec")]
            if let Some(host) = m.cvec_host() {
                say!("control vector: {} ({})", host.summary, if host.default_on { "on" } else { "off" });
            }
            let cpu_kv = resolve_cpu_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
            let (notes, _, mtp) = resolve_flags(false, self.parallel, self.mtp(), aux_heads)?;
            self.notes = notes;
            for n in &self.notes { say!("{n}"); }
            self.mtp = Some(mtp);
            settings(self, 0, mtp);
            return Ok(Runner::Cpu(m, State::new_with_kv(&m.cfg, cpu_kv)));
        };
        let (notes, parallel, mtp) = resolve_flags(true, self.parallel, self.mtp(), aux_heads)?;
        self.notes = notes;
        for n in &self.notes { say!("{n}"); }
        (self.parallel, self.mtp) = (parallel, Some(mtp));
        // Under --parallel the slots share a step's experts, so one request's skips would depend on the others'.
        if self.tail_skip > 0 && parallel > 1 {
            say!("--tail-skip {} and --parallel {parallel}: not supported together, running every expert", self.tail_skip);
        }
        rusting_strata::cpu_worker::set_tail_skip(if parallel > 1 { 0 } else { self.tail_skip });
        if self.fixed_experts { unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") } }  // read by ExpertCache::new
        // Before the first weight is uploaded: fail if a pipeline these weight types need does not fit the device's
        // shared memory (Vulkan; a no-op elsewhere). No pipeline or model buffer exists yet.
        let mut types = rusting_strata::gpu_model::gpu_weight_types(&m.w.g);
        if let Some(dm) = &m.draft_model {
            for t in rusting_strata::gpu_model::gpu_weight_types(&dm.w.g) {
                if !types.contains(&t) {
                    types.push(t);
                }
            }
        }
        for b in &bk { b.preflight(&types, false)?; }
        rusting_strata::backend::set_margin_floor(self.margin_given());
        let margins = vram_margins(&self.margin_spec(), &self.device)?.into_iter().map(|mb| mb << 20).collect::<Vec<_>>();
        if (ngram_cfg.is_enabled() || m.cfg.dflash.is_some() || m.draft_model.is_some()) && self.parallel <= 1 {
            unsafe { std::env::set_var("STRATA_SPEC_SNAP", "1") };
        } else {
            unsafe { std::env::remove_var("STRATA_SPEC_SNAP") };
        }
        let mut mtp = mtp;
        let (ns, k) = if self.parallel > 1 { (self.parallel, 0) } else { (1, mtp) };
        // `--rpc`: the workers load the first layers, this machine the rest. Once: a local retry below keeps them.
        let (remotes, start, split) = if self.rpc.is_empty() {
            // The layer split: `--split`, else the one `calibrate` measured as fastest for these devices, else by free VRAM.
            let split = match split_arg(self.split.as_deref(), self.device.len())? {
                Some(s) => Some(s),
                None => calibrated_split(&v, &self.device, &bk.iter().map(|b| b.device()).collect::<Vec<_>>()),
            };
            (vec![], 0, split)
        } else {
            anyhow::ensure!(self.parallel <= 1, "--parallel does not work with --rpc");
            anyhow::ensure!(!auto_given, "--chunk dynamic does not work with --rpc");
            anyhow::ensure!(self.prompt_cache.is_none(), "--prompt-cache does not work with --rpc");
            self.rpc_load(m, &bk, k)?
        };
        let mut auto = auto_given.then(|| (auto_min_chunk(self.ctx), auto_max_chunk().max(auto_min_chunk(self.ctx))));
        let stream_cfg = if self.resident_layers.is_some() {
            self.resolve_stream_load_config(&v, &bk)?
        } else {
            None
        };
        let mut bk = Some(bk);
        let mut g = if let Some(res) = self.resident_layers {
            self.load_streaming(m, bk.take().unwrap(), margins[0], k, res, stream_cfg.unwrap_or_default())?
        } else {
            loop {
                match GpuModel::load_split_from(m, bk.take().unwrap(), self.ctx, self.chunk(), &margins, split.as_deref(), k, ns, auto, start) {
                    // The prefill scratch grows with the chunk: when the default or calibrated chunk runs VRAM out or
                    // leaves it under the margin, halve it (down to 512) and load again on freshly opened devices.
                    Err(e) if auto_chunk && vram_short(&e) => {
                        let mut retried = false;
                        if let Some((min, max)) = auto.as_mut() {
                            let next = ((*max / 2) / 256 * 256).max(*min);
                            if next < *max {
                                say!("prefill buffer for {max} tokens leaves too little VRAM, loading again with {next} (STRATA_CHUNK_MAX bounds it): {e:#}");
                                *max = next;
                                retried = true;
                            }
                        }
                        if !retried && self.load_chunk(m, ns) > 512 {
                            let half = self.load_chunk(m, ns) / 2;
                            say!("prefill chunk {} leaves too little VRAM, loading again with {half} (--chunk sets it)", self.load_chunk(m, ns));
                            self.chunk = Some(ChunkArg::Fixed(half));
                            auto = None;
                            retried = true;
                        }
                        if !retried { break Err(e).context(LOAD_HINT)? }
                        bk = Some(backend::open_all(self.backend.as_deref(), &self.device)?);
                    }
                    r => break r.context(LOAD_HINT)?,
                }
            }
        };
        match (auto_given, g.pf_chunk_bounds()) {
            (true, Some((min, max))) => say!("prefill chunk: dynamic, {min} tokens at rest and up to {max} for a prompt (STRATA_CHUNK_MIN/MAX bound it)"),
            (true, None) => say!("prefill chunk: dynamic was dropped, this load runs a {} token chunk", g.pf_chunk()),
            _ => {}
        }
        if !remotes.is_empty() {
            let line = remotes.iter().map(|(r, _, _)| format!("{}-{} on {}", r.range.start, r.range.end - 1, r.addr)).collect::<Vec<_>>().join(", ");
            say!("layers {line}, {start}-{} on this machine", m.cfg.n_layer - 1);
            let k = g.set_rpc(remotes);
            if k < mtp { mtp = k; self.mtp = Some(mtp); }
        }
        let post_capped = cap_default_mtp(mtp, mtp_given, mtp_cal, g.has_offloaded_experts());
        if post_capped < g.k {
            let actual = g.cap_k(post_capped);
            say!("--mtp: capping default {mtp} to {actual} (partially offloaded MoE; pass --mtp {mtp} to override)");
            mtp = actual;
            self.mtp = Some(mtp);
        }
        if ngram_cfg.is_enabled() && self.parallel <= 1 {
            let tok = Tokenizer::from_gguf(&m.w.g).ok();
            g.ngram = Some(rusting_strata::ngram::NgramDrafter::new(ngram_cfg, tok.as_ref())?);
        }
        // ponytail: no host copies of saved states with --rpc, the workers cannot take them back.
        if !self.rpc.is_empty() { self.cache_ram = 0; }
        #[cfg(feature = "cvec")]
        if let Some(host) = m.cvec_host() {
            say!("control vector: {} ({})", host.summary, if host.default_on { "on" } else { "off" });
            g.set_cvec(host)?;
        }
        settings(self, g.pf_chunk(), mtp);
        self.log_streaming_model(&g, m.cfg.n_layer, stream_cfg);
        g.short = short;
        g.cache_ram = self.cache_ram << 20;
        if self.prompt_cache.is_some() && g.cache_ram == 0 {
            g.cache_ram = 2048 << 20;
        }
        g.set_ctx_checkpoints(self.ctx_checkpoints, self.checkpoint_min_step);
        if let Some(p) = &self.prompt_cache {
            let path = prompt_cache_path(p, model);
            if let Err(e) = g.load_prompt_cache(&path) {
                say!("warning: could not load prompt cache {}: {e:#}", path.display());
            }
        }
        Ok(Runner::Gpu(Box::new(g)))
    }
    /// Connect to the `--rpc` workers and load the first layers on them, split with the local devices `bk` by
    /// `--split` (workers first) or by free VRAM. Returns the workers with their rollback snapshots and draft length,
    /// the first local layer, and the local devices' shares.
    #[allow(clippy::type_complexity)]
    fn rpc_load(&self, m: &Model<'_>, bk: &[Box<dyn backend::Backend>], k: usize) -> anyhow::Result<(Vec<(Remote, usize, usize)>, usize, Option<Vec<f64>>)> {
        rusting_strata::gpu_model::rpc::refuse(m)?;
        let hash = m.w.g.header_hash();
        let mut conns = vec![];
        for a in &self.rpc {
            let mut r = Remote::connect(a)?;
            say!("waiting for worker {a} to open its GPU (first-run kernel compilation can take several minutes)");
            let h = r.hello()?;
            rusting_strata::gpu_model::rpc::check_model(a, &h, hash)?;
            detail!("worker {a}: {} {} ({}), {} MB free", h.backend, h.device, h.n_layer, h.free_vram >> 20);
            conns.push((r, h.free_vram as f64));
        }
        let n = self.rpc.len() + bk.len();
        let share = match split_arg(self.split.as_deref(), n)? {
            Some(s) => s,
            None => {
                let mut free = conns.iter().map(|c| Ok(c.1)).chain(bk.iter().map(|b| Ok(b.mem_info()?.0 as f64))).collect::<anyhow::Result<Vec<_>>>()?;
                if !m.cfg.is_moe() { rusting_strata::gpu_model::rpc::dense_shares(m, &mut free)?; }
                free
            }
        };
        let ends = rusting_strata::gpu_model::split_ends(&share, m.cfg.n_layer);
        let start = ends[self.rpc.len()];
        anyhow::ensure!(start < m.cfg.n_layer, "this machine gets no layers (see --split)");
        let (kk, kv) = effective_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
        let snap = std::env::var_os("STRATA_SPEC_SNAP").is_some();
        let mut out = vec![];
        for (i, (mut r, _)) in conns.into_iter().enumerate() {
            let range = ends[i]..ends[i + 1];
            anyhow::ensure!(!range.is_empty(), "worker {} gets no layers (see --split)", r.addr);
            let (nsnap, rk) = r.load(range, self.ctx, self.chunk(), k, &format!("{kk}/{kv}"), self.llama_numerics, snap)?;
            out.push((r, nsnap, rk));
        }
        Ok((out, start, (bk.len() > 1).then(|| share[self.rpc.len()..].to_vec())))
    }

    fn ngram_config(&self) -> anyhow::Result<rusting_strata::ngram::NgramConfig> {
        let types = rusting_strata::ngram::SpecType::parse_list(&self.spec_type)?;
        anyhow::ensure!((1..=rusting_strata::cpu_worker::TMAX - 1).contains(&self.spec_draft_n_max),
            "--spec-draft-n-max {}: must be between 1 and {}", self.spec_draft_n_max, rusting_strata::cpu_worker::TMAX - 1);
        Ok(rusting_strata::ngram::NgramConfig {
            types,
            draft_max: self.spec_draft_n_max,
            size_n: self.spec_ngram_size_n.max(1),
            size_m: self.spec_ngram_size_m.max(1),
            min_hits: self.spec_ngram_min_hits.max(1),
            mod_n_match: self.spec_ngram_size_n.max(1),
            mod_n_min: 2,
            lookup_cache_static: self.lookup_cache_static.clone(),
            lookup_cache_dynamic: self.lookup_cache_dynamic.clone(),
            n_vocab: 0,
        })
    }
    fn sampler(&self) -> Sampler {
        let d = self.sampling_flags().resolve(&self.sampling).defaults;
        Sampler { temp: d.temp, top_k: d.top_k, top_p: d.top_p, min_p: d.min_p, rng: seed(self.seed), think_temp: self.think_temp, answer_temp: self.answer_temp,
            presence: self.presence_penalty, frequency: self.frequency_penalty, repeat: d.repeat,
            last_n: d.last_n, dry_mult: self.dry_multiplier,
            dry_base: self.dry_base, dry_allowed: self.dry_allowed_length, ..Sampler::greedy() }
    }
    /// The sampling flags that were given, for `Sampling::resolve` (the ones that were not keep `None`).
    fn sampling_flags(&self) -> rusting_strata::sampling::Sampling {
        rusting_strata::sampling::Sampling { temp: self.temp, top_k: self.top_k, top_p: self.top_p, min_p: self.min_p,
            repeat: self.repeat_penalty, last_n: self.penalty_last_n }
    }
    /// Take the sampling defaults of a loaded GGUF (`general.sampling.*`) for the samplers built from here on, and
    /// say so once. A GGUF that sets no temperature stays greedy unless a flag says otherwise (a note with
    /// `STRATA_VERBOSE`). Models with their own decoder (`config::OWN_ARCHS`, except Inkling 2, NemoChonk and Gemma 4) decode
    /// greedily and never read the sampler, so they print neither line.
    fn take_sampling(&mut self, g: &Gguf) {
        self.sampling = rusting_strata::sampling::Sampling::from_meta(&g.meta);
        let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
        if rusting_strata::config::OWN_ARCHS.contains(&arch) && !rusting_strata::inkling2::is_arch(arch) && arch != rusting_strata::nemochonk::ARCH && arch != "gemma4" { return; }
        if let Some(line) = self.sampling.describe() { say!("{line}"); }
        if let Some(line) = self.sampling_flags().resolve(&self.sampling).warning { rusting_strata::detail!("{line}"); }
    }
    fn chunk(&self) -> usize {
        match self.chunk { Some(ChunkArg::Fixed(n)) => n, Some(ChunkArg::Dynamic) => auto_min_chunk(self.ctx), None => 4096 }
    }
    /// The chunk a load of `m` starts from (see `GpuModel::load_part`): `--chunk dynamic` rests at its minimum when
    /// the model gets the arena, and loads the fixed chunk the loader substitutes when it does not.
    fn load_chunk(&self, m: &Model, ns: usize) -> usize {
        match self.chunk {
            Some(ChunkArg::Dynamic) if !GpuModel::arena_possible(m, ns) => auto_min_chunk(self.ctx).max(4096.min(self.ctx)),
            _ => self.chunk(),
        }
    }
    fn mtp(&self) -> usize { self.mtp.unwrap_or(0) }
    fn ple_rows(&self) -> Option<PleRows> {
        self.ple_rows.as_deref().map(|r| match r { "ram" => PleRows::Ram, "disk" => PleRows::Disk, _ => PleRows::Auto })
    }
    /// The file NemoChonk takes its MTP head from: the `--mtp-model` file (`open_model` sets it to the head next to a
    /// model without one), else the main file when `--mtp` asks for drafts and the file holds the head.
    fn nemo_head<'a>(&self, g: &'a Gguf, aux: &'a Option<Gguf>) -> Option<&'a Gguf> {
        aux.as_ref().or_else(|| (self.mtp.is_some_and(|n| n > 0) && has_nextn_block(g)).then_some(g))
    }
    /// The head file to open for NemoChonk: `--mtp-model` only, since `own_warn` says `--draft-model` is ignored.
    fn nemo_head_path(&self) -> Option<&Path> { self.mtp_model.as_deref() }
    /// The Gemma 4 drafter opened from `--mtp-model` and the drafts a step: `--mtp`, or 1.
    fn g4_mtp<'a>(&self, aux: &'a Option<Gguf>) -> rusting_strata::gemma4::Mtp<'a> { aux.as_ref().map(|d| (d, self.mtp.unwrap_or(1))) }
    /// The file `g4_mtp` takes: none with `--mtp 0`.
    fn g4_mtp_path(&self) -> Option<&Path> { self.mtp_model.as_deref().filter(|_| self.mtp != Some(0)) }
    fn aux_model_path(&self) -> Option<&Path> { self.draft_model.as_deref().or(self.mtp_model.as_deref()) }

    fn calib_aux(&self) -> Option<(&'static str, PathBuf)> {
        self.draft_model.clone().map(|p| ("--draft-model", p))
            .or_else(|| self.mtp_model.clone().map(|p| ("--mtp-model", p)))
    }

    /// The `CalibSetup` flags matching this `Engine`, so web-triggered calibration measures the same run `serve` loads.
    fn calib_setup(&self) -> CalibSetup {
        CalibSetup {
            k: self.k.clone(),
            v: self.v.clone(),
            kv_host: self.kv_host.clone(),
            ple: None, // `serve` sets `STRATA_PLE` before calibrating; `CalibSetup::args` does not emit `--ple`
            ple_rows: self.ple_rows.clone(),
            threads: self.threads,
            cache_ram: (self.cache_ram != 4096).then_some(self.cache_ram),
            ram_margin: (self.ram_margin != 512).then_some(self.ram_margin),
            max_ram: (self.max_ram != 0).then_some(self.max_ram),
            arena: self.arena,
            pin: self.pin,
            prefill_cpu: self.prefill_cpu,
            cpu_frac: self.cpu_frac,
            host_share: (self.host_share != 0).then_some(self.host_share),
            resident_layers: self.resident_layers,
            weight_stream: self.weight_stream,
        }
    }

    /// Says which draft options do nothing for a model outside the main engine (`config::OWN_ARCHS`).
    fn own_warn(&self, g: &Gguf) {
        let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) else { return };
        if !rusting_strata::config::OWN_ARCHS.contains(&arch) { return; }
        if !self.lora.is_empty() { say!("warning: '{arch}' models do not apply LoRA adapters: --lora is ignored"); }
        #[cfg(feature = "cvec")]
        if !matches!(arch, "gemma4" | "glm5-next" | "deepseek41" | rusting_strata::hy4::ARCH)
            && (!self.control_vector.is_empty() || !self.control_vector_scaled.is_empty())
        {
            say!("warning: '{arch}' models do not apply control vectors: --control-vector is ignored");
        }
        let mtp = self.mtp.is_some_and(|n| n > 0) || self.mtp_model.is_some();
        // GigaChat 4 drafts one token a step with the MTP block of its own file.
        if arch == rusting_strata::gigachat4::ARCH {
            rusting_strata::gigachat4::MTP.store(self.mtp.is_some_and(|n| n > 0), std::sync::atomic::Ordering::Relaxed);
            if self.mtp.is_some_and(|n| n > 1) { say!("warning: '{arch}' models draft one MTP token a step: --mtp counts as 1"); }
            if self.mtp_model.is_some() || self.draft_model.is_some() || self.spec_type != "none" {
                say!("warning: '{arch}' models draft only with the MTP block of the file: --mtp-model, --draft-model and --spec-type are ignored");
            }
            return;
        }
        // NemoChonk drafts one token a step with the MTP head of `--mtp-model`, or of the main file with `--mtp`.
        if arch == rusting_strata::nemochonk::ARCH {
            if self.mtp.is_some_and(|n| n > 1) { say!("warning: '{arch}' models draft one MTP token a step: --mtp counts as 1"); }
            if self.mtp_model.is_none() && self.mtp.is_some_and(|n| n > 0) && !has_nextn_block(g) {
                say!("warning: '{arch}' drafts only with an MTP head: there is none in the file or next to it, so --mtp is ignored");
            }
            if self.draft_model.is_some() || self.spec_type != "none" { say!("warning: '{arch}' models draft only with the MTP head: --draft-model and --spec-type are ignored"); }
            return;
        }
        // Gemma 4 drafts with the drafter of `--mtp-model`, up to three tokens a step.
        if arch == "gemma4" {
            if self.mtp.is_some_and(|n| n > 3) { say!("warning: '{arch}' models draft at most three MTP tokens a step: --mtp counts as 3"); }
            if self.mtp_model.is_none() && mtp { say!("warning: '{arch}' drafts only with a drafter file (--mtp-model): --mtp is ignored"); }
            if self.draft_model.is_some() || self.spec_type != "none" { say!("warning: '{arch}' models draft only with --mtp-model: --draft-model and --spec-type are ignored"); }
            return;
        }
        // Muse Glimmer drafts with its bundled DFlash2 file (`--draft-model`); it has no MTP head or n-grams.
        if arch == rusting_strata::muse_glimmer::ARCH {
            if mtp { say!("warning: '{arch}' models have no MTP drafts: --mtp and --mtp-model are ignored"); }
            if self.spec_type != "none" { say!("warning: '{arch}' models do not support --spec-type: ignored"); }
            return;
        }
        // Inkling 2 drafts with a DSpark file (`--draft-model`) and with n-grams (`--spec-type`); it has no MTP head.
        if rusting_strata::inkling2::is_arch(arch) {
            if mtp { say!("warning: '{arch}' models have no MTP drafts: --mtp and --mtp-model are ignored"); }
        } else if mtp || self.draft_model.is_some() || self.spec_type != "none" {
            say!("warning: '{arch}' models decode without drafts: --mtp, --mtp-model, --draft-model and --spec-type are ignored");
        }
    }
}

fn configured_status_interval(cli: Option<Duration>, env: Option<&str>, pretty: bool) -> anyhow::Result<Duration> {
    if let Some(interval) = cli { return Ok(interval); }
    // The plain speed lines keep the 2 s step they had before the panel.
    let default = Duration::from_millis(if pretty { 500 } else { 2000 });
    env.map(parse_status_interval).transpose().map(|v| v.unwrap_or(default)).map_err(anyhow::Error::msg)
}

fn parse_status_interval(s: &str) -> Result<Duration, String> {
    let (number, unit) = if let Some(v) = s.strip_suffix("ms") { (v, "ms") }
        else if let Some(v) = s.strip_suffix('s') { (v, "s") }
        else { return Err(format!("invalid status interval {s:?}: use milliseconds (e.g. 250ms) or seconds (e.g. 1s)")); };
    let n: u64 = number.parse().map_err(|_| format!("invalid status interval {s:?}: expected a positive duration"))?;
    let ms = if unit == "s" { n.checked_mul(1000).ok_or_else(|| "status interval is too large".to_string())? } else { n };
    if !(100..=5000).contains(&ms) { return Err(format!("status interval must be from 100ms to 5s; got {s:?}")); }
    Ok(Duration::from_millis(ms))
}

#[cfg(test)]
mod status_interval_tests {
    use super::{configured_status_interval, parse_status_interval};
    use std::time::Duration;

    #[test]
    fn parses_supported_intervals_and_rejects_out_of_range_values() {
        for (input, ms) in [("100ms", 100), ("250ms", 250), ("500ms", 500), ("1s", 1000), ("5s", 5000)] {
            assert_eq!(parse_status_interval(input).unwrap(), Duration::from_millis(ms));
        }
        for input in ["99ms", "5001ms", "", "1m", "250", "0s", "1.5s"] {
            assert!(parse_status_interval(input).is_err(), "{input:?}");
        }
    }

    #[test]
    fn defaults_to_500ms_with_the_panel_and_cli_overrides_the_environment() {
        assert_eq!(configured_status_interval(None, None, true).unwrap(), Duration::from_millis(500));
        assert_eq!(configured_status_interval(None, None, false).unwrap(), Duration::from_secs(2));
        assert_eq!(configured_status_interval(None, Some("1s"), false).unwrap(), Duration::from_secs(1));
        assert_eq!(configured_status_interval(Some(Duration::from_millis(250)), Some("bad"), false).unwrap(), Duration::from_millis(250));
    }
}

/// `/api/load`'s `vram_margin` option as a `--vram-margin` spec: a number for every device, or one of the flag's
/// per-device strings (`512,256`, `0:512,1:256`). `None` when absent or null, so the value stays.
fn load_margin(v: &serde_json::Value, devices: &[usize]) -> anyhow::Result<Option<Vec<String>>> {
    if v.is_null() { return Ok(None); }
    let spec = match v {
        serde_json::Value::Number(n) => {
            let mb = n.as_u64().context("vram_margin must be a whole number of MB from 0 to 1048576, or a string like `512,256` or `0:512,1:256`")?;
            anyhow::ensure!(mb <= 1 << 20, "vram_margin must be a whole number of MB from 0 to 1048576, or a string like `512,256` or `0:512,1:256`");
            vec![mb.to_string()]
        }
        serde_json::Value::String(s) => {
            let parts: Vec<String> = s.split(',').map(|p| p.trim().to_string()).collect();
            // An empty entry (`512,,256`, `512,`) is a typo; dropping it would load with other margins than were sent.
            anyhow::ensure!(parts.iter().all(|p| !p.is_empty()), "vram_margin `{s}` has an empty entry");
            parts
        }
        _ => anyhow::bail!("vram_margin must be a whole number of MB, or a string like `512,256` or `0:512,1:256`"),
    };
    anyhow::ensure!(!spec.is_empty(), "vram_margin: no value");
    // The same parser the flag uses, against the server's devices, so a bad value is refused when it is sent rather
    // than when the model loads.
    vram_margins(&spec, devices)?;
    Ok(Some(spec))
}

/// Per-device VRAM margins in MB from `--vram-margin`: one value for every device, one per device like `512,256`,
/// or one per GPU index like `0:512,1:256`. The result is in the order of `devices`.
fn vram_margins(spec: &[String], devices: &[usize]) -> anyhow::Result<Vec<usize>> {
    let parse = |s: &str| -> anyhow::Result<(Option<usize>, usize)> {
        let (idx, mb) = match s.split_once(':') {
            Some((i, m)) => (Some(i.trim().parse().with_context(|| format!("--vram-margin {s}: `{}` is not a GPU index", i.trim()))?), m),
            None => (None, s),
        };
        let mb = mb.trim().parse().with_context(|| format!("--vram-margin {s}: `{}` is not a value in MB", mb.trim()))?;
        Ok((idx, mb))
    };
    let vals = spec.iter().map(|s| parse(s)).collect::<anyhow::Result<Vec<_>>>()?;
    anyhow::ensure!(!vals.is_empty(), "--vram-margin needs at least one value");
    if vals.len() == 1 && vals[0].0.is_none() {
        return Ok(vec![vals[0].1; devices.len()]);
    }
    if vals.iter().all(|v| v.0.is_none()) {
        anyhow::ensure!(vals.len() == devices.len(), "--vram-margin {}: {} value(s) for {} device(s) (give one value, \
            or one per device in --device order)", spec.join(","), vals.len(), devices.len());
        return Ok(vals.into_iter().map(|v| v.1).collect());
    }
    anyhow::ensure!(vals.iter().all(|v| v.0.is_some()), "--vram-margin {}: mixing `IDX:MB` and plain MB values", spec.join(","));
    let mut out = vec![0; devices.len()];
    let mut seen = vec![false; devices.len()];
    for (idx, mb) in vals {
        let idx = idx.unwrap();
        let pos = devices.iter().position(|&d| d == idx)
            .with_context(|| format!("--vram-margin: GPU {idx} is not in --device"))?;
        anyhow::ensure!(!seen[pos], "--vram-margin: GPU {idx} is given twice");
        seen[pos] = true;
        out[pos] = mb;
    }
    if let Some(pos) = seen.iter().position(|&s| !s) {
        anyhow::bail!("--vram-margin: no value for GPU {} (give every device one)", devices[pos]);
    }
    Ok(out)
}

/// A projector opened once and the images encoded with it.
struct ImageInput {
    grids: Vec<(usize, usize)>,
    embeddings: Vec<Vec<Vec<f32>>>,
    /// Each image's source and projector, hashed: the prefix cache keys image rows by it.
    hashes: Vec<u64>,
}

/// Sizes rayon's global pool, which can be built once. Not from inside the pool of a `serve` load with the page's
/// `threads`: that size is for that load only.
fn global_pool(n: usize) {
    if rayon::current_thread_index().is_none() { let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global(); }
}

/// Physical cores, not SMT siblings: the CPU expert workers are memory-bound, and oversubscribing them with the
/// hyperthreads slows the CPU/GPU token loop. Linux reads the CPU topology, Windows asks for its processor cores,
/// macOS reads hw.physicalcpu; other platforms keep every logical CPU.
fn physical_cores() -> Option<usize> {
    #[allow(unused_mut, unused_assignments)]
    let mut groups = 0;
    #[cfg(target_os = "linux")]
    { groups = cpu_topology_groups(std::path::Path::new("/sys/devices/system/cpu")); }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLogicalProcessorInformationEx(relation: u32, buf: *mut u8, len: *mut u32) -> i32;
        }
        const RELATION_PROCESSOR_CORE: u32 = 0;
        let mut len = 0u32;
        unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, std::ptr::null_mut(), &mut len) };
        let mut buf = vec![0u8; len as usize];
        if len > 0 && unsafe { GetLogicalProcessorInformationEx(RELATION_PROCESSOR_CORE, buf.as_mut_ptr(), &mut len) } != 0 {
            groups = count_info_records(&buf[..(len as usize).min(buf.len())]);
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(name: *const std::ffi::c_char, oldp: *mut std::ffi::c_void, oldlenp: *mut usize,
                            newp: *mut std::ffi::c_void, newlen: usize) -> std::ffi::c_int;
        }
        let (mut cores, mut len) = (0i32, size_of::<i32>());
        // SAFETY: `cores` is an i32 and `len` its size, as hw.physicalcpu wants.
        let ok = unsafe { sysctlbyname(c"hw.physicalcpu".as_ptr(), (&raw mut cores).cast(), &mut len, std::ptr::null_mut(), 0) };
        if ok == 0 && cores > 0 { groups = cores as usize; }
    }
    let avail = std::thread::available_parallelism().map_or(0, |n| n.get());
    (groups > 0).then(|| if avail > 0 { groups.min(avail) } else { groups })
}

/// Records in a `GetLogicalProcessorInformationEx` buffer: each starts with its relationship and its size (two u32).
#[cfg_attr(not(windows), allow(dead_code))]
fn count_info_records(buf: &[u8]) -> usize {
    let (mut off, mut n) = (0, 0);
    while let Some(size) = buf.get(off + 4..off + 8).map(|b| u32::from_ne_bytes(b.try_into().unwrap()) as usize) {
        if size < 8 { break; }
        off += size;
        n += 1;
    }
    n
}

/// Distinct `thread_siblings_list` values under `dir` (one per physical core).
#[cfg(target_os = "linux")]
fn cpu_topology_groups(dir: &std::path::Path) -> usize {
    let groups: std::collections::BTreeSet<String> = std::fs::read_dir(dir).into_iter().flatten()
        .flatten()
        .filter_map(|e| {
            let name = e.file_name();
            let n = name.to_str()?.strip_prefix("cpu")?;
            if n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit()) { return None; }
            std::fs::read_to_string(e.path().join("topology/thread_siblings_list")).ok().map(|s| s.trim().to_string())
        })
        .collect();
    groups.len()
}

const IMAGE_CACHE_MAX_BYTES: usize = 512 << 20;
const GRID_CACHE_MAX: usize = 1024;

struct ImageCache {
    entries: std::collections::VecDeque<(u64, (usize, usize), std::sync::Arc<Vec<Vec<f32>>>, usize)>,
    bytes: usize,
    max_bytes: usize,
}

impl ImageCache {
    const fn with_max_bytes(max_bytes: usize) -> Self {
        Self { entries: std::collections::VecDeque::new(), bytes: 0, max_bytes }
    }

    fn get(&mut self, key: u64) -> Option<((usize, usize), std::sync::Arc<Vec<Vec<f32>>>)> {
        let i = self.entries.iter().position(|e| e.0 == key)?;
        let e = self.entries.remove(i).unwrap();
        let out = (e.1, std::sync::Arc::clone(&e.2));
        self.entries.push_front(e);
        Some(out)
    }

    fn insert(&mut self, key: u64, grid: (usize, usize), feats: std::sync::Arc<Vec<Vec<f32>>>) {
        let sz: usize = feats.iter().map(|r| r.len() * 4).sum();
        if sz > self.max_bytes { return; }
        if let Some(i) = self.entries.iter().position(|e| e.0 == key) {
            self.bytes -= self.entries.remove(i).unwrap().3;
        }
        self.bytes += sz;
        self.entries.push_front((key, grid, feats, sz));
        while self.bytes > self.max_bytes {
            if let Some(old) = self.entries.pop_back() { self.bytes -= old.3; } else { break; }
        }
    }
}

static IMAGE_CACHE: std::sync::Mutex<ImageCache> = std::sync::Mutex::new(ImageCache::with_max_bytes(IMAGE_CACHE_MAX_BYTES));
static GRID_CACHE: std::sync::Mutex<std::collections::VecDeque<(u64, (usize, usize))>> = std::sync::Mutex::new(std::collections::VecDeque::new());

fn image_key(mmproj: &Path, src: &str) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (mmproj, src).hash(&mut h);
    h.finish()
}

fn cache_grid(key: u64, grid: (usize, usize)) {
    let mut g = GRID_CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = g.iter().position(|e| e.0 == key) { g.remove(i); }
    g.push_front((key, grid));
    while g.len() > GRID_CACHE_MAX { g.pop_back(); }
}

/// The attachments of a request as the prompt sees them: one entry per image token span (an image is one span, a video
/// one per pair of frames), plus per source the stamps a video puts before its spans.
struct Media {
    grids: Vec<(usize, usize)>,
    hashes: Vec<u64>,
    /// The source (index into the request's images and videos) of each span, and the span's place within it.
    owner: Vec<usize>,
    group: Vec<usize>,
    /// Per source: a video's `<t seconds>` stamps, one per span; empty for an image.
    stamps: Vec<Vec<String>>,
    /// Per source: the bytes read while measuring it, so encoding decodes the same payload.
    raw: Vec<Option<Vec<u8>>>,
}

impl Media {
    /// The spans of the first `n` sources: grids and stamps for the prompt of a history.
    fn prefix(&self, n: usize) -> (ImageInput, &[Vec<String>]) {
        let spans = self.owner.iter().filter(|&&o| o < n).count();
        (ImageInput { grids: self.grids[..spans].to_vec(), embeddings: vec![], hashes: vec![] }, &self.stamps[..n])
    }
}

const VIDEO_LAYOUT_CACHE_MAX: usize = 32;
static VIDEO_LAYOUT_CACHE: std::sync::Mutex<std::collections::VecDeque<(u64, vision::video::VideoLayout)>> = std::sync::Mutex::new(std::collections::VecDeque::new());

/// The cache key of group `g` of the video keyed `key`: hashing the source once, not once a group.
fn video_group_key(key: u64, g: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (key, "video-group", g).hash(&mut h);
    h.finish()
}

/// Compute the merged token grid `(nx, ny)` and cache hash of every span of `images` without running the vision
/// encoder. An entry of `images` is an image, or a video (`chat::VIDEO_TAG`) that is probed, not decoded.
/// When `keep_raw` is true, each cold miss reads the source once and returns its raw bytes so encoding decodes
/// the exact same payload without re-fetching URLs or re-reading files.
fn media_grids(mmproj: &Path, images: &[String], keep_raw: bool) -> anyhow::Result<Media> {
    let mut projector = None;
    let mut m = Media { grids: vec![], hashes: vec![], owner: vec![], group: vec![], stamps: vec![], raw: vec![] };
    for (si, src) in images.iter().enumerate() {
        if vision::audio::is_audio(src) {
            let path = vision::audio::sibling(mmproj)?;
            let bytes = vision::load_remote_bytes(src, 1 << 20)?;
            m.grids.push((vision::audio::tokens(&bytes)?, 1));
            m.hashes.push(image_key(&path, src));
            m.owner.push(si);
            m.group.push(0);
            m.stamps.push(vec![]);
            m.raw.push(keep_raw.then_some(bytes));
            continue;
        }
        let key = image_key(mmproj, src);
        if let Some(url) = rusting_strata::chat::video_source(src) {
            let cached = {
                let mut c = VIDEO_LAYOUT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                c.iter().position(|e| e.0 == key).map(|i| { let e = c.remove(i).unwrap(); c.push_front(e.clone()); e.1 })
            };
            let (layout, bytes) = match cached {
                Some(l) => (l, None),
                None => {
                    let projector = match &mut projector { Some(p) => p, None => projector.insert(VisionProjector::open(mmproj)?) };
                    let bytes = vision::load_remote_bytes(url, vision::video::max_video_bytes()).context("video")?;
                    let layout = vision::video::layout(projector, &vision::VideoSource::Bytes(std::sync::Arc::from(bytes.as_slice())))?;
                    let mut c = VIDEO_LAYOUT_CACHE.lock().unwrap_or_else(|e| e.into_inner());
                    c.push_front((key, layout.clone()));
                    c.truncate(VIDEO_LAYOUT_CACHE_MAX);
                    (layout, keep_raw.then_some(bytes))
                }
            };
            for g in 0..layout.stamps.len() {
                m.grids.push(layout.grid);
                m.hashes.push(video_group_key(key, g));
                m.owner.push(si);
                m.group.push(g);
            }
            m.stamps.push(layout.stamps);
            m.raw.push(bytes);
            continue;
        }
        let hit = {
            let mut g = GRID_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(i) = g.iter().position(|e| e.0 == key) {
                let e = g.remove(i).unwrap();
                g.push_front(e);
                Some(e.1)
            } else {
                None
            }
        };
        let (grid, bytes) = match hit {
            Some(grid) => (grid, None),
            None => {
                let projector = match &mut projector { Some(p) => p, None => projector.insert(VisionProjector::open(mmproj)?) };
                let (w, h, bytes) = if keep_raw {
                    let bytes = vision::load_bytes(src)?;
                    let (w, h) = vision::dimensions_from_bytes(&bytes)?;
                    (w, h, Some(bytes))
                } else {
                    let (w, h) = vision::image_dimensions(src)?;
                    (w, h, None)
                };
                let grid = projector.count_tokens(w, h)?;
                cache_grid(key, grid);
                (grid, bytes)
            }
        };
        m.grids.push(grid);
        m.hashes.push(key);
        m.owner.push(si);
        m.group.push(0);
        m.stamps.push(vec![]);
        m.raw.push(bytes);
    }
    Ok(m)
}

/// Encode only the spans marked `needed` that are not already in `IMAGE_CACHE`, calling `reserve_vram` once with
/// the peak VRAM required (when GPU vision is enabled) so `--vram-margin 0` can still run on the GPU.
/// A video is decoded and encoded whole, once, and every one of its groups is cached.
fn encode_images_for<F>(
    mmproj: &Path,
    images: &[String],
    media: &Media,
    needed: &[bool],
    reserve_vram: F,
) -> anyhow::Result<Vec<Vec<Vec<f32>>>>
where
    F: FnOnce(usize, &mut dyn FnMut() -> anyhow::Result<()>) -> anyhow::Result<()>,
{
    let (grids, hashes) = (&media.grids, &media.hashes);
    let mut out: Vec<Vec<Vec<f32>>> = vec![Vec::new(); grids.len()];
    let mut missing: Vec<usize> = Vec::new();
    {
        let mut cache = IMAGE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        for (i, &key) in hashes.iter().enumerate() {
            if !needed[i] { continue; }
            if let Some((grid, feats)) = cache.get(key) {
                anyhow::ensure!(grid == grids[i] && feats.len() == grids[i].0 * grids[i].1,
                    "cached image grid {}x{} does not match prompt grid {}x{}", grid.0, grid.1, grids[i].0, grids[i].1);
                out[i] = (*feats).clone();
            } else {
                missing.push(i);
            }
        }
    }
    if missing.is_empty() { return Ok(out); }
    // Deduplicate missing images by cache key so repeated images in one prompt are encoded once.
    let mut unique: Vec<usize> = Vec::new();
    for &i in &missing {
        if !unique.iter().any(|&j| hashes[j] == hashes[i]) { unique.push(i); }
    }
    let projector = images.iter().any(|s| !vision::audio::is_audio(s)).then(|| VisionProjector::open(mmproj)).transpose()?;
    let vram_need = if vision::gpu_enabled() {
        unique.iter().map(|&i| match &projector {
            Some(p) if !vision::audio::is_audio(&images[media.owner[i]]) => p.vram_bytes(grids[i].0, grids[i].1),
            _ => 128 << 20,
        }).max().unwrap_or(0)
    } else {
        0
    };
    let mut encoded: Vec<(u64, (usize, usize), std::sync::Arc<Vec<Vec<f32>>>)> = Vec::with_capacity(unique.len());
    reserve_vram(vram_need, &mut || {
        let mut videos_done: Vec<usize> = Vec::new();
        for &i in &unique {
            let si = media.owner[i];
            if vision::audio::is_audio(&images[si]) {
                let bytes = media.raw[si].as_deref().context("missing audio bytes")?;
                let feats = vision::audio::encode(&vision::audio::sibling(mmproj)?, bytes)?;
                anyhow::ensure!(feats.len() == grids[i].0, "audio token count mismatch");
                encoded.push((hashes[i], grids[i], std::sync::Arc::new(feats)));
                continue;
            }
            let projector = projector.as_ref().context("missing vision projector")?;
            if let Some(url) = rusting_strata::chat::video_source(&images[si]) {
                if videos_done.contains(&si) { continue; }
                videos_done.push(si);
                let bytes = match media.raw.get(si).and_then(|b| b.as_deref()) {
                    Some(b) => b.to_vec(),
                    None => vision::load_remote_bytes(url, vision::video::max_video_bytes()).context("video")?,
                };
                let t0 = Instant::now();
                let video = vision::encode_video(projector, &vision::VideoSource::Bytes(std::sync::Arc::from(bytes)))?;
                // The spans of one source are consecutive: this video's first, then one for each group.
                let first = i - media.group[i];
                anyhow::ensure!(video.groups.len() == media.stamps[si].len() && video.groups.iter().all(|g| (g.nx, g.ny) == grids[first]),
                    "video changed between size check and encode ({} groups vs {})", video.groups.len(), media.stamps[si].len());
                say!("video: {} groups of {}x{} tokens encoded in {:.1} s", video.groups.len(), grids[first].0, grids[first].1, t0.elapsed().as_secs_f64());
                for (g, grp) in video.groups.into_iter().enumerate() {
                    encoded.push((hashes[first + g], grids[first + g], std::sync::Arc::new(grp.embeddings)));
                }
                continue;
            }
            let img = match media.raw.get(si).and_then(|b| b.as_deref()) {
                Some(bytes) => vision::decode_bytes(bytes)?,
                None => vision::load_image(&images[si])?,
            };
            let t0 = Instant::now();
            let (feats, nx, ny) = vision::encode_image(projector, &img)?;
            anyhow::ensure!((nx, ny) == grids[i] && feats.len() == grids[i].0 * grids[i].1,
                "image changed between size check and encode ({}x{} vs {}x{})", nx, ny, grids[i].0, grids[i].1);
            say!("image: {nx}x{ny} tokens encoded in {:.1} s", t0.elapsed().as_secs_f64());
            encoded.push((hashes[i], (nx, ny), std::sync::Arc::new(feats)));
        }
        Ok(())
    })?;
    {
        let mut cache = IMAGE_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        for &(key, grid, ref feats) in &encoded {
            cache.insert(key, grid, std::sync::Arc::clone(feats));
            cache_grid(key, grid);
        }
    }
    for i in missing {
        let key = hashes[i];
        if let Some((_, _, feats)) = encoded.iter().find(|e| e.0 == key) {
            out[i] = (**feats).clone();
        }
    }
    Ok(out)
}

// Keep MiniCPM media inside the user turn. A bare audio prefix can make the
// decoder emit the end-of-speech token immediately.
fn minicpm_user(text: &str, count: usize, video: bool) -> String {
    if video {
        if text.contains("<video>") { text.to_owned() } else { format!("<video>{text}") }
    } else if text.contains("<image>") {
        text.replace("<image>", rusting_strata::chat::IMAGE_MARK)
    } else {
        format!("{}{text}", rusting_strata::chat::IMAGE_MARK.repeat(count))
    }
}

fn wav_source(path: &Path) -> anyhow::Result<String> {
    use base64::Engine as _;
    anyhow::ensure!(path.metadata()?.len() <= 1 << 20, "WAV exceeds 1 MiB");
    let bytes = std::fs::read(path)?;
    vision::audio::tokens(&bytes)?;
    Ok(format!("data:audio/wav;base64,{}", base64::engine::general_purpose::STANDARD.encode(bytes)))
}

/// Decode and encode every `--image` with the projector at `mmproj`. Encodings are kept in a bounded LRU cache.
fn load_images(mmproj: &Path, images: &[String]) -> anyhow::Result<ImageInput> {
    let media = media_grids(mmproj, images, true)?;
    let needed = vec![true; media.grids.len()];
    let embeddings = encode_images_for(mmproj, images, &media, &needed, |_, f| f())?;
    Ok(ImageInput { grids: media.grids, embeddings, hashes: media.hashes })
}

/// Decode and encode one `--video` with the projector at `mmproj`. Each group's embeddings become one image span
/// (all groups reuse the `<|image_pad|>` id) and its stamp line, returned apart.
fn load_video(mmproj: &Path, path: &Path) -> anyhow::Result<(ImageInput, Vec<String>)> {
    let path = vision::video::check_local_path(&path.to_string_lossy())?;
    let projector = VisionProjector::open(mmproj)?;
    let t0 = Instant::now();
    let video = vision::encode_video(&projector, &vision::VideoSource::Path(path.clone()))?;
    let (nx, ny) = video.groups.first().map_or((0, 0), |g| (g.nx, g.ny));
    let input = ImageInput {
        grids: video.groups.iter().map(|g| (g.nx, g.ny)).collect(),
        embeddings: video.groups.iter().map(|g| g.embeddings.clone()).collect(),
        hashes: video.groups.iter().enumerate().map(|(g, _)| image_key(mmproj, &format!("{}#video{g}", path.display()))).collect(),
    };
    let stamps: Vec<String> = video.groups.iter().map(|g| g.stamp.clone()).collect();
    say!("video: {} groups of {nx}x{ny} tokens in {:.1} s", input.grids.len(), t0.elapsed().as_secs_f64());
    Ok((input, stamps))
}

/// Put each group's stamp and vision tokens where the prompt has `<video>` (before it without a placeholder).
fn build_video_prompt(tok: &Tokenizer, input: &ImageInput, stamps: &[String], prompt: &str) -> anyhow::Result<vision::Prompt> {
    let n_mark = prompt.matches("<video>").count();
    anyhow::ensure!(n_mark <= 1, "prompt has {n_mark} <video> placeholders for one --video");
    let (before, after) = prompt.split_once("<video>").unwrap_or(("", prompt));
    if tok.is_minicpm_o55() {
        let text = format!("{before}{}{after}", rusting_strata::chat::IMAGE_MARK);
        return vision::prompt::minicpm_prompt(tok, &text, &input.grids, &[stamps.to_vec()], &[]);
    }
    vision::video::video_prompt(tok, before, stamps, after, &input.grids)
}

/// Expand `<image>` placeholders into the projector's vision tokens and assign M-RoPE positions.
fn build_image_prompt(tok: &Tokenizer, input: &ImageInput, images: &[String], prompt: &str) -> anyhow::Result<vision::Prompt> {
    build_media_prompt(tok, input, &vec![Vec::new(); images.len()], images, prompt)
}

/// Like `build_image_prompt` for sources that may be videos: `stamps` has one entry per source, and a video's entry
/// puts each group's `<t seconds>` line before its vision tokens, as llama.cpp's mtmd lays out a Qwen3-VL video.
fn build_media_prompt(tok: &Tokenizer, input: &ImageInput, stamps: &[Vec<String>], sources: &[String], prompt: &str) -> anyhow::Result<vision::Prompt> {
    if tok.is_minicpm_o55() {
        return vision::prompt::minicpm_prompt(tok, prompt, &input.grids, stamps, sources);
    }
    let (start, end, pad) = (
        tok.token_id("<|vision_start|>").context("tokenizer has no <vision_start|>")?,
        tok.token_id("<|vision_end|>").context("tokenizer has no <vision_end|>")?,
        tok.token_id("<|image_pad|>").context("tokenizer has no <image_pad|>")?,
    );
    let tokens = "<|vision_start|><|image_pad|><|vision_end|>";
    let unit = |s: &Vec<String>| if s.is_empty() { tokens.to_string() } else { s.iter().map(|t| format!("{t}{tokens}")).collect() };
    let mark = rusting_strata::chat::image_mark(prompt);
    let n_mark = if stamps.is_empty() { 0 } else { prompt.matches(mark).count() };
    // The text around each attachment is tokenized apart from it, as mtmd does with its chunks: a space before a
    // stamp must not merge with the stamp's `<`.
    let mut ids = Vec::new();
    if n_mark == 0 {
        for s in stamps { ids.extend(tok.encode(&unit(s))?); }
        ids.extend(tok.encode(prompt)?);
    } else {
        anyhow::ensure!(n_mark == stamps.len(), "prompt has {n_mark} <image> placeholder(s) for {} --image(s)", stamps.len());
        for (i, part) in prompt.split(mark).enumerate() {
            if i > 0 { ids.extend(tok.encode(&unit(&stamps[i - 1]))?); }
            ids.extend(tok.encode(part)?);
        }
    }
    vision::expand_images(&ids, start, end, pad, &input.grids)
}

/// The negative log-likelihood of `tok` under `logits`, and in `row` the log-probabilities as llama-perplexity stores
/// them: scale and minimum as two f32, then each logit as a u16 step over the 16 nats below the largest (0 below
/// that), padded to an even count. Same arithmetic as its `log_softmax`.
fn log_probs(logits: &[f32], tok: u32, row: &mut Vec<u16>) -> f64 {
    let max = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let min = logits.iter().fold(f32::INFINITY, |a, &b| a.min(b)).max(max - 16.0);
    let lse = logits.iter().map(|&x| (x - max).exp() as f64).sum::<f64>().ln() as f32;
    let scale = (max - min) / 65535.0;
    row.clear();
    for f in [scale, min - max - lse] { let b = f.to_bits(); row.extend([b as u16, (b >> 16) as u16]); }
    row.extend(logits.iter().map(|&x| if scale != 0.0 && x > min { ((x - min) * (1.0 / scale)).round_ties_even() as u16 } else { 0 }));
    if logits.len() % 2 == 1 { row.push(0); }
    (max + lse - logits[tok as usize]) as f64
}

/// A chunk as `perplexity` runs it: with a BOS id, BOS in place of its first token, as llama-perplexity does where the
/// vocabulary asks for one.
fn ppl_chunk(c: &[u32], bos: Option<u32>) -> Vec<u32> {
    let mut c = c.to_vec();
    if let (Some(b), Some(t)) = (bos, c.first_mut()) { *t = b; }
    c
}

/// Whether a load failed for VRAM: the driver's out-of-memory error (CUDA, HIP, Vulkan) or `GpuModel::load`'s check
/// that the loaded model leaves the margin free.
fn vram_short(e: &anyhow::Error) -> bool {
    let s = format!("{e:#}").to_lowercase();
    ["out_of_memory", "out of memory", "outofmemory", "out_of_device_memory", "of vram free, under the"].iter().any(|k| s.contains(k))
}
const LOAD_HINT: &str = "loading the model onto the GPU failed (if VRAM ran out: lower --ctx, add --kv q8, or close programs using VRAM)";

/// Default speculative draft cap when routed MoE experts are partially offloaded: verifying 4 tokens (1 + 3 drafts)
/// avoids the ~2x host expert miss jump seen at 8 tokens (1 + 7 drafts) on CUDA while keeping explicit `--mtp` and
/// calibrated values intact (applies to MTP, DFlash, and standalone draft models).
const PARTIAL_MOE_DEFAULT_MTP: usize = 3;

fn cap_default_mtp(mtp: usize, mtp_given: bool, mtp_cal: bool, offloaded_moe: bool) -> usize {
    if !mtp_given && !mtp_cal && offloaded_moe { mtp.min(PARTIAL_MOE_DEFAULT_MTP) } else { mtp }
}

/// Settle the flag combinations that cannot all take effect: an invalid request (`--parallel` outside 1..=255) is an
/// error; a feature that cannot run is turned off with one message naming the flag and the reason. `parallel` 0 means
/// "not set" (commands other than `serve`), treated as one slot. Returns the notices, the slots in effect and the MTP
/// drafts in effect.
fn resolve_flags(gpu: bool, parallel: usize, mtp: usize, n_nextn: usize) -> anyhow::Result<(Vec<String>, usize, usize)> {
    let p = parallel.max(1);
    anyhow::ensure!((1..=255).contains(&p), "--parallel {parallel}: 1 to 255 slots");
    let mut notes = vec![];
    if !gpu {
        if p > 1 { notes.push(format!("--parallel {p}: requires --gpu (the CPU answers one request at a time)")); }
        if mtp > 0 { notes.push(format!("--mtp {mtp}: requires --gpu: decoding without drafts")); }
        return Ok((notes, p, 0));
    }
    if p > 1 && mtp > 0 {
        notes.push(format!("--parallel {p} and --mtp {mtp}: not supported together, decoding without MTP drafts"));
        return Ok((notes, p, 0));
    }
    let why = if mtp == 0 { None }
        else if n_nextn == 0 { Some("this model has no MTP head") }
        else { None };
    let mut k = mtp;
    if let Some(why) = why { notes.push(format!("--mtp {mtp}: {why}: decoding without drafts")); k = 0; }
    Ok((notes, p, k))
}

/// Calibration file for `model` on `backend` and `devices`; CUDA keeps the original name, and a run on several
/// devices has its own file (`-dev0-1`), so it does not replace the one-GPU calibration.
fn calibration_path(model: &Path, backend: &str, devices: &[usize]) -> PathBuf {
    let stem = model.file_stem().and_then(|s| s.to_str()).unwrap_or("model");
    let mut sfx = if backend == "cuda" { String::new() } else { format!("-{backend}") };
    if devices.len() > 1 { sfx += &format!("-dev{}", devices.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("-")); }
    rusting_strata::expert_cache::cache_dir().join(format!("strata-{stem}{sfx}.json"))
}

fn sanitize_cache_stem(raw: &str) -> String {
    const MAX_BYTES: usize = 120;
    let mut out = String::with_capacity(raw.len().min(MAX_BYTES));
    for ch in raw.chars() {
        let safe = if ch.is_control() || matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*') {
            '_'
        } else {
            ch
        };
        if out.len() + safe.len_utf8() > MAX_BYTES {
            break;
        }
        out.push(safe);
    }
    let trimmed = out.trim_matches(|c: char| c == '.' || c.is_whitespace());
    if trimmed.is_empty() {
        "model".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Resolve `--prompt-cache PATH` for `model`: an existing directory or a path ending in a directory separator holds one
/// `<model>-<hash>.stratapc` file per model path (issue #327); any other path stays a single file.
fn prompt_cache_path(cache: &Path, model: &Path) -> PathBuf {
    let is_dir = cache.is_dir() || {
        let bytes = cache.as_os_str().as_encoded_bytes();
        bytes.ends_with(b"/") || (cfg!(windows) && bytes.ends_with(b"\\"))
    };
    if !is_dir {
        return cache.to_path_buf();
    }
    let safe = sanitize_cache_stem(&stem(model));
    let id_path = std::fs::canonicalize(model).unwrap_or_else(|_| model.to_path_buf());
    let hash = rusting_strata::gguf::fnv1a64(id_path.as_os_str().as_encoded_bytes());
    cache.join(format!("{safe}-{hash:016x}.stratapc"))
}

/// The calibration file at `path`, or null when it was measured on another file with the model's name (`warn` says so).
fn read_calibration(model: &Path, path: &Path, backend: &str, warn: bool) -> serde_json::Value {
    let v: serde_json::Value = std::fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    if let Some(other) = v["backend"].as_str().filter(|&b| b != backend) {
        if warn { say!("warning: {} measured on {other}, ignoring for {backend}", path.display()); }
        return serde_json::Value::Null;
    }
    if let Some(n) = v["bytes"].as_u64().filter(|&n| std::fs::metadata(model).is_ok_and(|m| m.len() != n)) {
        if warn { say!("warning: {} was measured on another file with this name ({n} bytes): ignored", path.display()); }
        return serde_json::Value::Null;
    }
    v
}

/// The layer shares of `--split` or, without the flag, of `STRATA_SPLIT`, for `n` devices (`None`: not given, or one
/// device).
fn split_arg(flag: Option<&str>, n: usize) -> anyhow::Result<Option<Vec<f64>>> {
    let Some(s) = flag.map(String::from).or_else(|| std::env::var("STRATA_SPLIT").ok()).filter(|s| !s.is_empty() && n > 1) else { return Ok(None) };
    rusting_strata::gpu_model::split_shares(&s, n).map(Some)
}

/// The layers per device that `calibrate` chose, if file `v` has them for these devices: the same GPU indices and
/// names (`Backend::device`) in the same `--device` order.
fn calibrated_split(v: &serde_json::Value, devices: &[usize], gpus: &[String]) -> Option<Vec<f64>> {
    let s = &v["split"];
    if s["devices"] != json!(devices) || s["gpus"] != json!(gpus) { return None; }
    let l: Vec<f64> = s["layers"].as_array()?.iter().filter_map(|x| x.as_f64()).filter(|&x| x > 0.0).collect();
    (l.len() == devices.len()).then_some(l)
}

/// Whether calibration file `v` may be used on `gpu` (`Backend::device`). A file names the GPU it was measured on;
/// one without a name (written before that was recorded, or the driver gave none) is accepted.
fn calibration_fits(v: &serde_json::Value, gpu: &str) -> bool {
    v["gpu"].as_str().is_none_or(|g| g.is_empty() || gpu.is_empty() || g == gpu)
}

/// Values a calibrated chunk may write to the environment. An explicit value set by the user must win, so the
/// caller skips names that are already present.
/// OpenAI stream deltas for tool calls (issue 122): a call not sent yet goes out with its id and name, then the part
/// of its arguments past what `sent` holds. Arguments that do not start with what was sent add nothing.
fn call_deltas(calls: &[(String, String)], sent: &mut Vec<String>) -> Vec<serde_json::Value> {
    let mut v = Vec::new();
    for (k, (f, a)) in calls.iter().enumerate() {
        if k == sent.len() {
            v.push(json!({"index": k, "id": serve::call_id(), "type": "function", "function": {"name": f, "arguments": ""}}));
            sent.push(String::new());
        }
        if a.len() > sent[k].len() && a.starts_with(sent[k].as_str()) {
            v.push(json!({"index": k, "function": {"arguments": &a[sent[k].len()..]}}));
            sent[k] = a.clone();
        }
    }
    v
}

/// Turns a calibration `avx_vnni` value into the process override the kernels read.
///
/// `0` forces the stock AVX2 path. `1` leaves the runtime default (VNNI on when the CPU has it).
/// A missing key leaves the environment unchanged. `STRATA_CALIB_CHILD` and an already-set
/// `STRATA_NO_AVXVNNI` win, so a measurement sample and a user override are not rewritten.
fn apply_calibrated_avx_vnni(v: &serde_json::Value) {
    if std::env::var_os("STRATA_CALIB_CHILD").is_some() || std::env::var_os("STRATA_NO_AVXVNNI").is_some() {
        return;
    }
    if v["avx_vnni"].as_u64() == Some(0) {
        // SAFETY: called during model open, before worker threads read the kernels' OnceLock.
        unsafe { std::env::set_var("STRATA_NO_AVXVNNI", "1"); }
    }
}

/// Writes `avx_vnni` when this run measured it, and drops a stale value when it did not.
fn set_calibrated_avx_vnni(v: &mut serde_json::Value, knobs: &Knobs) {
    match knobs.i("avx_vnni") {
        Some(n) => v["avx_vnni"] = json!(n),
        None => { if let Some(o) = v.as_object_mut() { o.remove("avx_vnni"); } }
    }
}

/// Picks AVX-VNNI unless the stock AVX2 path beats it by [`calibrate::MIN_GAIN`].
///
/// The default without a calibration file is VNNI on, so AVX2 has to clear the same 2 % bar as a
/// thread-count change. A missing or non-positive score keeps the default.
fn pick_avx_vnni(vnni: f64, avx2: f64) -> usize {
    if vnni > 0.0 && avx2 > vnni * calibrate::MIN_GAIN { 0 } else { 1 }
}

fn chunk_env_updates(n: usize, present: impl Fn(&str) -> bool) -> Vec<(&'static str, String)> {
    if !(1..=(1 << 20)).contains(&n) { return vec![]; }
    ["STRATA_DS_CHUNK", "STRATA_GLM_CHUNK", "STRATA_G4_CHUNK", "STRATA_NEMO_CHUNK"].into_iter()
        .filter(|k| !present(k))
        .map(|k| (k, n.to_string()))
        .collect()
}

impl Engine {
    fn load_text_model<'a>(&self, g: &'a Gguf, aux: Option<&'a Gguf>) -> anyhow::Result<TextModel<'a>> {
        if spark::is(g) { return Ok(TextModel::Spark(g)); }
        self.load_inference_model(g, aux).map(TextModel::Standard)
    }

    fn text_runner<'a>(&mut self, model: &'a TextModel<'a>, path: &Path) -> anyhow::Result<Runner<'a>> {
        match model {
            TextModel::Standard(m) => self.runner(m, path),
            TextModel::Spark(g) => Ok(Runner::Spark(Box::new(if self.gpu {
                spark::Spark::new_cuda(g, self.ctx, self.device.first().copied().unwrap_or(0))?
            } else { spark::Spark::new(g, self.ctx)? }))),
        }
    }

    fn load_inference_model<'a>(&self, g: &'a Gguf, aux: Option<&'a Gguf>) -> anyhow::Result<Model<'a>> {
        #[cfg_attr(not(feature = "cvec"), allow(unused_mut))]
        let mut m = if self.gpu && backend::adds_adapters(self.backend.as_deref()) { Model::load_for_gpu(g, aux, &self.lora_specs())? }
            else { Model::load_with_matvec(g, aux, &self.lora_specs(), self.fast_cpu && !self.gpu)? };
        #[cfg(feature = "cvec")]
        if let Some(spec) = self.cvec_spec()? {
            let host = rusting_strata::cvec::CvecHost::load(&spec, m.cfg.n_layer, m.cfg.n_embd, &m.cfg.arch)?;
            m.set_cvec(host);
        }
        Ok(m)
    }

    #[cfg(feature = "cvec")]
    fn install_own_cvec(&self, arch: &str) -> anyhow::Result<Option<rusting_strata::cvec::ActiveGuard>> {
        if matches!(arch, "gemma4" | "glm5-next" | "deepseek41" | rusting_strata::hy4::ARCH) {
            Ok(self.cvec_spec()?.map(rusting_strata::cvec::install_spec))
        } else {
            Ok(None)
        }
    }

    pub fn lora_specs(&self) -> Vec<(String, f32)> {
        self.lora.iter().map(|s| {
            if let Some(idx) = s.rfind(':') {
                if let Ok(scale) = s[idx+1..].parse::<f32>() {
                    return (s[..idx].to_string(), scale);
                }
            }
            (s.clone(), 1.0)
        }).collect()
    }

    #[cfg(feature = "cvec")]
    fn cvec_spec(&self) -> anyhow::Result<Option<rusting_strata::cvec::CvecSpec>> {
        if self.control_vector.is_empty() && self.control_vector_scaled.is_empty() {
            return Ok(None);
        }
        let mut files = Vec::new();
        for f in &self.control_vector {
            files.push((f.clone(), 1.0f32));
        }
        for raw in &self.control_vector_scaled {
            if raw.contains(',') {
                let parts: Vec<&str> = raw.split(',').collect();
                let parsed: anyhow::Result<Vec<_>> = parts.iter().map(|p| rusting_strata::cvec::parse_scaled_item(p)).collect();
                if let Ok(items) = parsed {
                    files.extend(items);
                    continue;
                }
            }
            files.push(rusting_strata::cvec::parse_scaled_item(raw)?);
        }
        let first = self.control_vector_layer_range.first().copied();
        let last = self.control_vector_layer_range.get(1).copied();
        Ok(Some(rusting_strata::cvec::CvecSpec {
            files,
            first,
            last,
            mode: self.cvec_mode,
            dir: self.cvec_dir.clone(),
            default_on: !self.cvec_off,
        }))
    }
}

/// Expert-cache counters summed over the GPU parts (`Runner::finish` and the benchmark JSON share them).
#[derive(Debug, Clone, Copy, PartialEq)]
struct ExpertStats {
    hits: usize,
    misses: usize,
    swaps: usize,
    resident: usize,
    total: usize,
    bytes_per_token: usize,
    /// At least one part has an expert cache.
    cached: bool,
    /// Every part with a cache takes the fully-resident fast path.
    all_fast: bool,
}

/// Round to the one decimal the text block prints, so the JSON carries exactly those digits (no second, different
/// rounding of the raw float).
fn round1(x: f64) -> f64 {
    format!("{x:.1}").parse().unwrap_or(x)
}

/// Mean/min/max of a benchmark series. The text block and the JSON record both read these fields, so the numbers
/// cannot drift apart.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Stat {
    mean: f64,
    min: f64,
    max: f64,
}

impl Stat {
    fn of(v: &[f64]) -> Self {
        if v.is_empty() { return Self { mean: 0.0, min: 0.0, max: 0.0 }; }
        // The same fold as the text block always used, so formatting cannot change any printed digit.
        let (lo, hi) = v.iter().fold((f64::INFINITY, 0f64), |(a, b), &x| (a.min(x), b.max(x)));
        Self { mean: round1(v.iter().sum::<f64>() / v.len() as f64), min: round1(lo), max: round1(hi) }
    }
    /// The `MEAN (MIN-MAX)` field of the `pp …` line.
    fn text(&self) -> String { format!("{:.1} ({:.1}-{:.1})", self.mean, self.min, self.max) }
}

/// The run-wide values of a `strata bench` invocation (`strata.bench.v1`).
struct BenchMeta<'a> {
    backend: &'a str,
    backend_arg: Option<&'a str>,
    device: &'a [usize],
    model: &'a Path,
    ctx: usize,
    chunk: usize,
    kv: &'a str,
    mtp: usize,
    tg: usize,
    reps: usize,
}

/// One `--pp` length: the two `Stat`s the text prints and what the expert record needs.
struct BenchResult {
    pp: usize,
    prefill: Stat,
    decode: Stat,
    /// Bytes of expert weights one decode token reads (0 without an expert cache: no `expert` object).
    bytes_per_token: usize,
    /// The same median decode rate the `expert traffic:` line prints.
    decode_median: f64,
}

/// The `strata.bench.v1` record. Pure so it can be tested without a model or a GPU.
fn bench_record(meta: &BenchMeta, results: &[BenchResult], expert: Option<&ExpertStats>, unix_time: u64) -> serde_json::Value {
    let mut v = json!({
        "schema": "strata.bench.v1",
        "unix_time": unix_time,
        "backend": meta.backend,
        "device": meta.device,
        "model": {
            "path": meta.model.display().to_string(),
            "name": meta.model.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
        },
        "ctx": meta.ctx,
        "chunk": meta.chunk,
        "kv": meta.kv,
        "mtp": meta.mtp,
        "tg": meta.tg,
        "reps": meta.reps,
    });
    if let Some(b) = meta.backend_arg { v["backend_arg"] = json!(b); }
    let results: Vec<_> = results.iter().map(|r| {
        let mut o = json!({
            "pp": r.pp,
            "prefill_tok_s": {"mean": r.prefill.mean, "min": r.prefill.min, "max": r.prefill.max},
            "decode_tok_s": {"mean": r.decode.mean, "min": r.decode.min, "max": r.decode.max},
        });
        if r.bytes_per_token > 0 {
            o["expert"] = json!({
                "bytes_per_token": r.bytes_per_token,
                "mb_per_token": round1(r.bytes_per_token as f64 / 1048576.0),
                "gb_per_s": round1(r.bytes_per_token as f64 * r.decode_median / 1e9),
                "at_decode_tok_s": round1(r.decode_median),
            });
        }
        o
    }).collect();
    v["results"] = json!(results);
    if let Some(e) = expert {
        v["expert"] = json!({
            "hit_rate_pct": if e.hits + e.misses == 0 { 100.0 } else { round1(100.0 * e.hits as f64 / (e.hits + e.misses) as f64) },
            "misses": e.misses,
            "swaps": e.swaps,
            "resident": e.resident,
            "total": e.total,
            "bytes_per_token": e.bytes_per_token,
            "mb_per_token": round1(e.bytes_per_token as f64 / 1048576.0),
        });
    }
    v
}

/// `--json-out` values: a file path, never `-` (stdout keeps the text block).
fn json_out_path(s: &str) -> Result<PathBuf, String> {
    if s == "-" {
        Err("`-` is not a file: stdout carries the text block, give a path".into())
    } else {
        Ok(PathBuf::from(s))
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// MiniCPM-o speech synthesis or live duplex audio over stdin/stdout.
    Voice {
        #[command(flatten)]
        voice: voice::Options,
        #[command(flatten)]
        engine: Engine,
    },
    /// Serve layers of a model to another machine.
    RpcWorker {
        #[arg(long)]
        model: PathBuf,
        /// Address to listen on. 0.0.0.0:50052 takes other machines.
        #[arg(long, default_value = "127.0.0.1:50052")]
        addr: String,
        #[command(flatten)]
        engine: Engine,
    },
    /// Print model config and tensor type histogram.
    Info {
        #[arg(long)]
        model: PathBuf,
    },
    /// Encode text with the model's native GGUF tokenizer and print JSON `{"tokens": [...]}`.
    Tokenize {
        #[arg(long)]
        model: PathBuf,
        /// Input text ("-" reads stdin).
        #[arg(long)]
        input: String,
        /// Prepend the model's BOS token when the vocabulary requests one (added special tokens such as `<|im_start|>` are always parsed).
        #[arg(long)]
        parse_special: bool,
    },
    /// Teacher-force token ids; print argmax and top-5 logprobs for each continuation position.
    /// Input JSON: {"prompt": [ids], "continuation": [ids]} ("-" reads stdin).
    /// With --full-logits PATH, writes raw FP32 little-endian logits [n_positions, vocab] row-major
    /// in continuation position order (0..continuation.len()) and GGUF vocabulary order (0..vocab).
    Score {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        input: String,
        /// Optional path to write full raw FP32 little-endian logits ([n_positions, vocab], row-major).
        /// Fails without modifying an existing file.
        #[arg(long)]
        full_logits: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Interactive chat on stdin (samples with the GGUF's general.sampling defaults, greedy if it has none or with
    /// --temp 0; on the GPU each turn prefills only what follows the previous turn's messages).
    Chat {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        system: Option<String>,
        /// Max tokens per reply.
        #[arg(short, default_value_t = 2048)]
        n: usize,
        /// Image path, data URL or http(s) URL (repeatable), attached to the conversation. Needs --mmproj (or a
        /// sibling mmproj next to the model).
        #[arg(long, action = clap::ArgAction::Append)]
        image: Vec<String>,
        /// Video file (one per run, not with --image), attached to the conversation. Needs --mmproj (or a sibling
        /// mmproj next to the model) and a Qwen3-VL or MiniCPM-o 5.5 projector.
        #[arg(long)]
        video: Option<PathBuf>,
        /// MiniCPM-o 5.5 audio input, mono 16 kHz PCM16 WAV up to 30 seconds.
        #[arg(long, conflicts_with = "video")]
        audio: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Print the tokens `serve` answered, by model and by API key name, over all runs. The totals are kept in
    /// usage.json next to the default models folder; delete that file to start again.
    #[command(alias = "statistics")]
    Stats,
    /// Replace this binary with the newest GitHub release (Linux and Windows x86_64). The old one is kept as
    /// `<name>.old`.
    Update {
        /// Only say whether a newer release is out.
        #[arg(long)]
        check: bool,
    },
    /// OpenAI-compatible HTTP server: POST /v1/chat/completions (streaming or not), GET /v1/models, and the Anthropic
    /// POST /v1/messages. One request at a time unless `--parallel`; temperature, top_k, top_p and seed are honored;
    /// left out, the flags and then the GGUF's general.sampling defaults apply (greedy if neither sets a temperature).
    /// A request that
    /// extends the previous one's messages prefills only the new part (usage.prompt_tokens_details.cached_tokens);
    /// one that keeps only the system prompt and tools (a compacted conversation) starts after them.
    /// GET / is a chat page that can also switch between the models in `--models-dir` (POST /api/load), so the
    /// server can start without `--model`.
    Serve {
        #[arg(long)]
        model: Option<PathBuf>,
        /// Folder of .gguf models the chat page offers [default: $XDG_DATA_HOME/rusting_strata/models,
        /// %LOCALAPPDATA%\rusting_strata\models on Windows, else ~/.local/share/rusting_strata/models].
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Serve the models of FILE, one loaded at a time: the `name = value` lines above the first section are flags for
        /// the server and every model (as `--preset`), each `[name]` section is a model, `model = PATH` (relative to FILE's
        /// folder) or a Hugging Face `owner/repo/file.gguf` or `owner/repo:Q4_K_M` (downloaded into the models folder at
        /// startup), and the model flags that replace the shared ones for it. A chat request whose `model` is a section
        /// name loads that model; the models folder is offered too. Flags given here win over the file. A sampling flag
        /// (`temp`, `top_k`, ...) set in the file or here also wins over the same field of a chat request, for the models
        /// of the file.
        #[arg(long, value_name = "FILE", conflicts_with_all = ["model", "alias"])]
        router: Option<PathBuf>,
        /// With `--router`: the section NAME of FILE (or a model file, as `model` in a section) that the server loads at
        /// startup, instead of loading none until a chat request names one. Above the first section it is `default-model = NAME`.
        #[arg(long, value_name = "NAME", requires = "router")]
        default_model: Option<String>,
        #[arg(long, default_value = "127.0.0.1:8080")]
        addr: String,
        /// Open the chat page in the browser (if the address is taken, open it and exit: strata already runs there).
        #[arg(long)]
        open: bool,
        /// Require `Authorization: Bearer <key>` on every request [default: $STRATA_API_KEY, which keeps the key out
        /// of the process list].
        #[arg(long)]
        api_key: Option<String>,
        /// MCP servers whose tools the chat page may call: a JSON file `{"mcpServers": {"name": {"command": ..,
        /// "args": [..], "env": {..}} | {"url": .., "headers": {..}}}}` [default: $STRATA_MCP, else mcp.json beside the
        /// default models folder]. The servers start when the page first asks for them.
        #[arg(long)]
        mcp: Option<PathBuf>,
        #[command(flatten)]
        host: Hosting,
        #[command(flatten)]
        engine: Engine,
    },
    /// Benchmark a budgeted search over prefill chunk, MTP drafts and the short-prompt threshold on this machine,
    /// and write the best point to the model's calibration file, which later runs read unless flags override.
    Calibrate {
        /// Render the inline calibration progress and metrics instead of the default timestamped speed logs.
        #[arg(long)]
        pretty: bool,
        /// Inline status refresh interval (100ms..=5s; default 500ms).
        #[arg(long, value_parser = parse_status_interval)]
        status_interval: Option<Duration>,
        /// Show a Braille graph of recent calibration speeds. Requires --pretty.
        #[arg(long, requires = "pretty")]
        graph: bool,
        /// The GGUF to calibrate, or a folder: every model in it (and its subfolders, as the chat page lists them)
        /// is calibrated in turn. With the `spec` subcommand this may be omitted in favour of its own --model.
        #[arg(long)]
        model: Option<PathBuf>,
        /// GPU context length used while measuring and assumed for the results.
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        /// VRAM left free per device, as `--vram-margin` (not given: not passed on to the runs).
        #[arg(long, value_delimiter = ',')]
        vram_margin: Vec<String>,
        #[arg(long)]
        backend: Option<String>,
        /// GPU index, or several separated by commas (such as 0,1) to calibrate the layer split over those GPUs.
        #[arg(long, default_value = "0", value_delimiter = ',')]
        device: Vec<usize>,
        /// Share of the layers per device, as `--split` of the other commands: calibrate with this split and do not
        /// measure others.
        #[arg(long)]
        split: Option<String>,
        /// Accepted for consistency with the other commands; calibration always uses the base model.
        #[arg(long, value_name = "PATH:SCALE", action = clap::ArgAction::Append)]
        lora: Vec<String>,
        /// KV cache format to calibrate with (q8/q4/q2 leave more VRAM for experts), as `--kv` of the runs that use it.
        #[arg(long, default_value = "f16", value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo4-3", "turbo4-2", "turbo3", "turbo2", "turbo3-2"])]
        kv: String,
        #[command(flatten)]
        setup: CalibSetup,
        /// Accepted for symmetry with the other commands: calibration always runs on the GPU.
        #[arg(long, hide = true)]
        gpu: bool,
        /// Standalone MTP head GGUF, as `--mtp-model` of the runs: calibrate the drafts with it.
        #[arg(long)]
        mtp_model: Option<PathBuf>,
        /// Draft model (DFlash, EAGLE3 or a small model of the same vocabulary), as `--draft-model` of the runs:
        /// calibrate the drafts with it.
        #[arg(long)]
        draft_model: Option<PathBuf>,

        /// Hard cap on benchmark samples: the search stops when this many have been taken, or earlier when it has
        /// converged. One sample benchmarks the whole workload matrix (all --pp lengths of one task).
        #[arg(long, default_value_t = 24)]
        samples: usize,
        /// Benchmark repetitions inside each sample; their mean is used and run-to-run spread is reported.
        #[arg(long, default_value_t = 2, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        reps: usize,
        /// Extra discarded run before each sample (off by default: it loads the model a second time).
        #[arg(long, default_value_t = 0)]
        warmup: usize,
        /// Prompt depths of the workload matrix, comma-separated.
        #[arg(long, value_delimiter = ',', default_value = "128,512,2048", value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        pp: Vec<usize>,
        /// Tokens greedily decoded per workload.
        #[arg(long, default_value_t = 64)]
        tg: usize,
        /// Prefill chunk sizes to search, comma-separated. [default: 256,512,1024,2048,4096]
        #[arg(long, value_delimiter = ',', value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        chunk_values: Option<Vec<usize>>,
        /// Enable dense weight streaming calibration (auto-derives feasible --resident-layers candidates from VRAM budget).
        #[arg(long)]
        dense_stream: bool,
        /// Resident dense layer counts to search, comma-separated (activates dense streaming calibration).
        #[arg(long, value_delimiter = ',')]
        resident_layers_values: Option<Vec<usize>>,
        /// Extra task corpus: `user:PATH` (a prompt file), `coding` or `prose`. Repeatable.
        #[arg(long)]
        task: Vec<String>,
        /// Deterministic seed for the low-discrepancy coarse sweep and the search.
        #[arg(long, default_value_t = 1)]
        seed: u64,
        /// Print the derived knob space, workload matrix and sample plan, then exit without benchmarking.
        #[arg(long)]
        dry_run: bool,
        /// Per-sample time limit in seconds (0 = no limit). A timeout is recorded as a failed sample.
        #[arg(long, default_value_t = 0)]
        timeout: u64,
        /// Time limit of the search in minutes (0 = none): no sample starts after it, and the best point so far is
        /// written. The baseline comes before it.
        #[arg(long, default_value_t = 30)]
        minutes: u64,
        /// Keep the full benchmark report and sample trace in this directory.
        #[arg(long)]
        out: Option<PathBuf>,
        /// Sweep spec-type and draft settings for different tasks instead of tuning the engine knobs.
        #[command(subcommand)]
        sub: Option<CalibrateSub>,
    },
    /// Check that every Vulkan pipeline this model needs fits the device's `maxComputeSharedMemorySize`, naming the
    /// kernel, specialization, bytes needed and limit when one does not; exits non-zero on overflow. No model is
    /// loaded, no weight uploaded and no pipeline created: it is SPIR-V plus spec-constant arithmetic only.
    Check {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, default_value_t = 0)]
        device: usize,
    },
    /// Speed test: for each prompt length, prefill that many tokens of prose, then greedily decode `tg` more at that
    /// depth. Prints prefill and decode tok/s as mean (min-max) over `reps` runs. `--ctx` grows to fit.
    /// `--json-out PATH` also writes the same numbers as one `strata.bench.v1` JSON object plus a newline (`-` is
    /// rejected: stdout keeps the text block).
    Bench {
        #[arg(long)]
        model: PathBuf,
        /// Prompt lengths in tokens. Defaults to 512,4096 or 32,384 for Spark V1.
        #[arg(long, value_delimiter = ',', value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        pp: Vec<usize>,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value_t = 3, value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
        reps: usize,
        #[arg(long, value_parser = json_out_path)]
        json_out: Option<PathBuf>,
        /// Prefill this text file instead of the built-in paragraph (repeated when shorter than `--pp`). The built-in
        /// prose routes few experts; a real prompt shows what a first request costs.
        #[arg(long)]
        prompt_file: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Perplexity over a text file as llama-perplexity computes it: chunks of `ctx-len` tokens, each from an empty
    /// context, scored over their second half (the first half prefilled, the rest decoded token by token).
    /// `--kld-base` writes the log-probabilities in llama-perplexity's format, so
    /// `llama-perplexity -m MODEL --kl-divergence --kl-divergence-base FILE` compares llama.cpp's logits with these
    /// (KLD, top-token agreement and both perplexities) on the same tokens.
    Perplexity {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        file: PathBuf,
        #[arg(long, default_value_t = 512)]
        ctx_len: usize,
        /// Score only the first N chunks.
        #[arg(long)]
        chunks: Option<usize>,
        #[arg(long)]
        kld_base: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
    /// Ask for the model, the mode and the main settings in the terminal, then run the command they make.
    Interface {
        /// Folder of .gguf models to list, as `--models-dir` of `serve`.
        #[arg(long)]
        models_dir: Option<PathBuf>,
    },
    /// Text generation (the GGUF's general.sampling defaults, greedy if it has none or with --temp 0).
    Generate {
        #[arg(long)]
        model: PathBuf,
        /// Prompt text ("-" reads stdin; long prompts exceed the 128 KiB argument limit).
        #[arg(long)]
        prompt: String,
        #[arg(short, default_value_t = 32)]
        n: usize,
        /// Image path, data URL or http(s) URL (repeatable). Each is inserted where the prompt has `<image>`;
        /// without placeholders all images are prepended. Needs --mmproj (or a sibling mmproj next to the model).
        #[arg(long, action = clap::ArgAction::Append)]
        image: Vec<String>,
        /// Video file (one per run, not with --image); goes where the prompt has `<video>`, else before it. Needs
        /// --mmproj and a Qwen3-VL or MiniCPM-o 5.5 projector.
        #[arg(long)]
        video: Option<PathBuf>,
        /// MiniCPM-o 5.5 audio input, mono 16 kHz PCM16 WAV up to 30 seconds.
        #[arg(long, conflicts_with = "video")]
        audio: Option<PathBuf>,
        #[command(flatten)]
        engine: Engine,
    },
}

/// `rustingstrata calibrate spec …`: sweep speculative-decoding settings per task.
#[derive(Subcommand, Clone, Debug)]
enum CalibrateSub {
    /// Measure every combination of spec type, draft count and n-gram size on each task corpus, and store the best
    /// per task in the calibration file. Inkling 2 uses these with (or instead of) a DSpark draft; the main engine
    /// combines them with its MTP head.
    Spec {
        /// The model to sweep (a folder is not accepted: the sweep writes one calibration file).
        #[arg(long)]
        model: PathBuf,
        /// Tasks: `prose`, `coding`, `user:PATH` (a prompt file). Repeatable.
        #[arg(long, value_delimiter = ',', default_value = "prose,coding")]
        tasks: Vec<String>,
        /// Spec types: none, suffix, ngram-simple, ngram-map-k, ngram-map-k4v, ngram-mod, ngram-cache.
        #[arg(long, value_delimiter = ',', default_value = "none,ngram-simple,ngram-mod,ngram-cache")]
        spec_types: Vec<String>,
        /// Maximum drafts verified per step.
        #[arg(long, value_delimiter = ',', default_value = "4,8,16")]
        draft_max: Vec<usize>,
        /// N-gram lookup key lengths.
        #[arg(long, value_delimiter = ',', default_value = "3,6,12")]
        ngram_n: Vec<usize>,
        /// MTP draft counts to combine with the lookup (main engine only).
        #[arg(long, value_delimiter = ',', default_value = "0,2")]
        mtp: Vec<usize>,
        #[arg(long)]
        draft_model: Option<PathBuf>,
        #[arg(long)]
        backend: Option<String>,
        #[arg(long, value_delimiter = ',', default_value = "0")]
        device: Vec<usize>,
        #[arg(long, default_value_t = 4096)]
        ctx: usize,
        #[arg(long, value_delimiter = ',')]
        vram_margin: Vec<String>,
        #[arg(long, value_parser = ["f16", "q8", "q4", "q2", "turbo4", "turbo4-3", "turbo4-2", "turbo3", "turbo2", "turbo3-2"], default_value = "f16")]
        kv: String,
        #[command(flatten)]
        setup: CalibSetup,
        #[arg(long, default_value_t = 512)]
        pp: usize,
        #[arg(long, default_value_t = 128)]
        tg: usize,
        #[arg(long, default_value_t = 3)]
        reps: usize,
        #[arg(long, default_value_t = 24)]
        samples: usize,
        #[arg(long, default_value_t = 1)]
        seed: u64,
        #[arg(long)]
        out: Option<PathBuf>,
        #[arg(long)]
        dry_run: bool,
    },
}
// Print the version to stderr after every bench, so stdout stays parseable.
fn print_bench_build() {
    eprintln!("\nRustingStrata {}", env!("CARGO_PKG_VERSION"));
}

// Private exit status for a calibration bench child. Preserve the typed GPU error
// across the process boundary without matching a filename or log message.
const BENCH_GPU_LOST: i32 = 73;

fn main() {
    no_power_throttling();
    let r = start();
    // The shared device lives in a static. Join its Vulkan driver workers before process
    // teardown unloads the shader compiler, including when a command returns an error.
    rusting_strata::deepseek::mat::dev_free();
    if let Some(line) = rusting_strata::cpu_worker::tail_skip_report() { say!("{line}"); }
    if let Err(e) = r {
        say!("error: {e:#}");
        if std::env::var_os("STRATA_CALIB_CHILD").is_some() && serve::gpu_dead(&e) {
            std::process::exit(BENCH_GPU_LOST);
        }
        std::process::exit(1);
    }
}

/// Windows 11 runs a process whose console window is not in front in "efficiency mode" (EcoQoS): lower clocks,
/// efficiency cores and coarse timers, so decode slowed down whenever the terminal was in the background. Opt out
/// of execution speed throttling and of the timer resolution being ignored.
#[cfg(windows)]
fn no_power_throttling() {
    #[repr(C)]
    struct State { version: u32, control: u32, state: u32 }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn SetProcessInformation(p: *mut core::ffi::c_void, class: i32, info: *mut core::ffi::c_void, size: u32) -> i32;
    }
    // ProcessPowerThrottling = 4; PROCESS_POWER_THROTTLING_EXECUTION_SPEED 1 | IGNORE_TIMER_RESOLUTION 4, state 0 = off.
    // Fails harmlessly before Windows 10 1709 (execution speed) and Windows 11 (timer resolution).
    let mut s = State { version: 1, control: 1 | 4, state: 0 };
    if unsafe { SetProcessInformation(GetCurrentProcess(), 4, (&raw mut s).cast(), size_of::<State>() as u32) } == 0 {
        s.control = 1;
        unsafe { SetProcessInformation(GetCurrentProcess(), 4, (&raw mut s).cast(), size_of::<State>() as u32) };
    }
}
#[cfg(not(windows))]
fn no_power_throttling() {}

/// `--preset FILE` of any command, and the flags it set that the command line did not (`settings_line`).
static PRESET: std::sync::OnceLock<(PathBuf, Vec<String>)> = std::sync::OnceLock::new();

/// A `[name]` section of `serve --router FILE`: its alias, its `model` value, and the engine of the command line,
/// the section and the lines above the first section, in that order of precedence.
#[derive(Clone)]
struct RouterEntry { alias: String, model: String, engine: Engine, ctx_given: bool, device_given: bool, forced: Vec<String> }

/// `serve --router FILE`: the file and its model sections (`expand_router`).
struct RouterFile { path: PathBuf, entries: Vec<RouterEntry> }

/// The `--router` file `start` read.
static ROUTER: std::sync::OnceLock<RouterFile> = std::sync::OnceLock::new();

/// Whether `--device` was explicitly set by the command line, `--preset`, or `--router` top-level flags.
static DEVICE_GIVEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether a lower-precedence flag `id` is overridden by `higher`: either given directly, or `k`/`v` when `higher`
/// sets `kv` (which replaces both halves unless `higher` also sets its own `k`/`v`).
fn shadowed(id: &clap::Id, higher: &[clap::Id]) -> bool {
    higher.iter().any(|h| h == id) || ((id == "k" || id == "v") && higher.iter().any(|h| h == "kv"))
}

/// Whether `a` and `b` refer to the same file on disk (tolerating relative paths, `.`/`..`, and symlinks).
fn same_file(a: &Path, b: &Path) -> bool {
    a == b || std::fs::canonicalize(a).ok().zip(std::fs::canonicalize(b).ok()).is_some_and(|(a, b)| a == b)
}

/// The flag `--k` of `c`, by its long name or an alias.
fn find_flag(c: &clap::Command, k: &str) -> Option<clap::Arg> {
    c.get_arguments().find(|a| a.get_long() == Some(k) || a.get_all_aliases().is_some_and(|v| v.contains(&k))).cloned()
}

/// The ids of the flags of `c` that `args` give as `--name` or `--name=value`.
fn given_flags(c: &clap::Command, args: &[String]) -> Vec<clap::Id> {
    args.iter().filter_map(|a| a.strip_prefix("--")).filter_map(|a| find_flag(c, a.split('=').next().unwrap_or(a))).map(|a| a.get_id().clone()).collect()
}

/// A preset line as flags of `a`: `--key=value` per value for a flag that takes values, `--key` for `true`, none for
/// `false`; None when a switch has another value.
fn preset_flag(a: &clap::Arg, key: &str, vals: &[String]) -> Option<Vec<std::ffi::OsString>> {
    if a.get_action().takes_values() { return Some(vals.iter().map(|v| format!("--{key}={v}").into()).collect()) }
    match vals { [v] if v == "true" => Some(vec![format!("--{key}").into()]), [v] if v == "false" => Some(vec![]), _ => None }
}

/// `--preset FILE`: the preset's flags, put before the command line's own, which win over them. A preset has
/// `name = value` lines with the names of the flags (`ctx = 32768`, `kv = "q8"`, `fixed_experts = true`,
/// `device = [0, 1]`) and `#` comments. A key that is a flag of another command is skipped, so one preset serves
/// `serve`, `chat` and `calibrate`; a key that is no flag at all is an error.
/// Index of the subcommand token in argv (after argv0 and any global flags such as `--watchdog`), if present.
fn subcommand_at(s: &[String]) -> Option<usize> {
    let root = <Cli as clap::CommandFactory>::command();
    s.iter().enumerate().skip(1).find(|(_, a)| root.find_subcommand(*a).is_some()).map(|(i, _)| i)
}

fn expand_preset(args: Vec<std::ffi::OsString>) -> anyhow::Result<Vec<std::ffi::OsString>> {
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    let Some(i) = s.iter().position(|a| a == "--preset" || a.starts_with("--preset=")) else { return Ok(args) };
    let path = PathBuf::from(match s[i].strip_prefix("--preset=") { Some(p) => p, None => s.get(i + 1).context("--preset needs a file")? });
    let root = <Cli as clap::CommandFactory>::command();
    let at = subcommand_at(&s)
        .with_context(|| format!("--preset goes after a command, as in `rustingstrata serve --preset {}`", path.display()))?;
    let sub = root.find_subcommand(&s[at]).expect("subcommand_at found a subcommand");
    let given = given_flags(sub, &s[at + 1..]);
    let text = std::fs::read_to_string(&path).with_context(|| format!("--preset {}", path.display()))?;
    let (mut out, mut set) = (args[..=at].to_vec(), vec![]);
    for (n, k, vals) in parse_preset(&text).with_context(|| path.display().to_string())? {
        let key = k.replace('_', "-");
        anyhow::ensure!(key != "router", "{}:{n}: `router` cannot go in a preset: give --router on the command line", path.display());
        let Some(a) = find_flag(sub, &key) else {
            anyhow::ensure!(root.get_subcommands().any(|c| find_flag(c, &key).is_some()), "{}:{n}: `{k}` is not a flag of any command", path.display());
            continue
        };
        if shadowed(a.get_id(), &given) { continue }
        out.extend(preset_flag(&a, &key, &vals).with_context(|| format!("{}:{n}: `{k}` is true or false", path.display()))?);
        set.push(key);
    }
    out.extend_from_slice(&args[at + 1..]);
    let _ = PRESET.set((path, set));
    Ok(out)
}

/// `serve --router FILE`: the command line with the flags above the first section put before its own (which win), and
/// each model section's engine, parsed from the command line, the section and those flags (in that order of precedence).
fn expand_router(args: Vec<std::ffi::OsString>) -> anyhow::Result<(Vec<std::ffi::OsString>, Option<RouterFile>)> {
    let s: Vec<String> = args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
    let Some(sub_at) = subcommand_at(&s).filter(|&i| s[i] == "serve") else { return Ok((args, None)) };
    let Some(i) = s.iter().position(|a| a == "--router" || a.starts_with("--router=")) else { return Ok((args, None)) };
    let path = PathBuf::from(match s[i].strip_prefix("--router=") { Some(p) => p, None => s.get(i + 1).context("--router needs a file")? });
    anyhow::ensure!(!s.iter().any(|a| a == "--preset" || a.starts_with("--preset=")), "--router holds the flags of every model above its first section: give it without --preset");
    let text = std::fs::read_to_string(&path).with_context(|| format!("--router {}", path.display()))?;
    let (top, sections) = parse_router(&text).with_context(|| path.display().to_string())?;
    anyhow::ensure!(!sections.is_empty(), "{}: no [name] section with a model", path.display());
    let root = <Cli as clap::CommandFactory>::command();
    let serve = root.find_subcommand("serve").expect("serve is a command");
    let engine_flags = <Engine as clap::Args>::augment_args(clap::Command::new("engine"));
    let given = given_flags(serve, &s[sub_at + 1..]);
    let at = |n: usize| format!("{}:{n}", path.display());
    // Above the first section: flags of serve, for the server and every model.
    let mut star: Vec<(clap::Id, Vec<std::ffi::OsString>)> = vec![];
    for (n, k, vals) in &top {
        let key = k.replace('_', "-");
        anyhow::ensure!(key != "preset", "{}: `preset` cannot go in a --router file: it holds the flags itself", at(*n));
        anyhow::ensure!(!["model", "alias", "router", "ple", "draft-model", "mtp-model", "mmproj", "lora"].contains(&key.as_str()), "{}: `{k}` cannot go above the first [name]: it belongs to one model, and each [name] section is a model and its alias", at(*n));
        let a = find_flag(serve, &key).with_context(|| format!("{}: `{k}` is not a flag of serve", at(*n)))?;
        star.push((a.get_id().clone(), preset_flag(&a, &key, vals).with_context(|| format!("{}: `{k}` is true or false", at(*n)))?));
    }
    let mut out = args[..=sub_at].to_vec();
    out.extend(star.iter().filter(|(id, _)| !shadowed(id, &given)).flat_map(|x| x.1.iter().cloned()));
    out.extend_from_slice(&args[sub_at + 1..]);
    let mut entries = vec![];
    for (line, alias, lines) in &sections {
        let (mut model, mut own) = (None, Vec::<(clap::Id, Vec<std::ffi::OsString>)>::new());
        for (n, k, vals) in lines {
            let key = k.replace('_', "-");
            anyhow::ensure!(key != "preset", "{}: `preset` cannot go in a --router file: it holds the flags itself", at(*n));
            if key == "model" {
                anyhow::ensure!(model.is_none() && vals.len() == 1, "{}: one `model` per section", at(*n));
                model = Some(vals[0].clone());
                continue;
            }
            // Model flags only: the status panel, the GPU, backend, pinning and VRAM margin are the server's, with the
            // rest of serve's flags, and are set above the first section.
            let Some(a) = find_flag(&engine_flags, &key).filter(|_| !["pretty", "status-interval", "graph", "gpu", "backend", "pin", "vram-margin"].contains(&key.as_str())) else {
                anyhow::ensure!(find_flag(serve, &key).is_none(), "{}: `{k}` is a flag of the server: put it above the first [name]", at(*n));
                anyhow::bail!("{}: `{k}` is not a flag of serve", at(*n));
            };
            own.push((a.get_id().clone(), preset_flag(&a, &key, vals).with_context(|| format!("{}: `{k}` is true or false", at(*n)))?));
        }
        let model = model.with_context(|| format!("{}: [{alias}] needs `model = PATH` or a Hugging Face `owner/repo/file.gguf`", at(*line)))?;
        let own_ids: Vec<clap::Id> = own.iter().map(|o| o.0.clone()).collect();
        let mut argv = args[..=sub_at].to_vec();
        argv.extend(star.iter().filter(|(id, _)| !shadowed(id, &given) && !shadowed(id, &own_ids)).flat_map(|x| x.1.iter().cloned()));
        argv.extend(own.iter().filter(|(id, _)| !shadowed(id, &given)).flat_map(|x| x.1.iter().cloned()));
        argv.extend_from_slice(&args[sub_at + 1..]);
        let m = cli_command().try_get_matches_from(&argv).map_err(|e| anyhow::anyhow!("{}: [{alias}]: {e}", at(*line)))?;
        let ctx_given = m.subcommand_matches("serve").is_some_and(|sm| sm.value_source("ctx") == Some(clap::parser::ValueSource::CommandLine));
        let device_given = m.subcommand_matches("serve").is_some_and(|sm| sm.value_source("device") == Some(clap::parser::ValueSource::CommandLine));
        // The sampling flags that the command line, `[name]` or the lines above it set win over a request's own fields.
        let forced = ["temp", "think_temp", "answer_temp", "top_k", "top_p", "min_p", "presence_penalty", "frequency_penalty", "repeat_penalty", "penalty_last_n", "dry_multiplier", "dry_base", "dry_allowed_length"]
            .into_iter().filter(|k| m.subcommand_matches("serve").is_some_and(|sm| sm.value_source(k) == Some(clap::parser::ValueSource::CommandLine))).map(String::from).collect();
        let Some(Cmd::Serve { engine, .. }) = <Cli as clap::FromArgMatches>::from_arg_matches(&m)?.cmd else { unreachable!("the arguments start with serve") };
        entries.push(RouterEntry { alias: alias.clone(), model, engine, ctx_given, device_given, forced });
    }
    Ok((out, Some(RouterFile { path, entries })))
}

/// The lines of a preset: (line number, name, values). A value is a number, `true`/`false`, a word, a string in `"`
/// (with `\\` and `\"`) or `'`, or a list of them in `[...]`.
fn parse_preset(text: &str) -> anyhow::Result<Vec<(usize, String, Vec<String>)>> {
    let mut out = vec![];
    for (n, l) in text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())) {
        if l.is_empty() || l.starts_with('#') { continue }
        out.push(preset_line(n, l)?);
    }
    Ok(out)
}

/// One `name = value` line `l` (trimmed, line number `n`) of a preset.
fn preset_line(n: usize, l: &str) -> anyhow::Result<(usize, String, Vec<String>)> {
    let (k, v) = l.split_once('=').with_context(|| format!("line {n}: `name = value`, not {l:?}"))?;
    let k = k.trim();
    anyhow::ensure!(!k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b"_-".contains(&b)), "line {n}: bad name {k:?}");
    let vals = preset_values(v.trim()).with_context(|| format!("line {n}: bad value {:?}", v.trim()))?;
    Ok((n, k.to_string(), vals))
}

/// The lines of a `--router` file: those above the first section, and the sections as (header line, name, its lines).
/// A line is as `parse_preset` gives it. A header is `[name]` or `["name"]`/`['name']`, optionally followed by a `#`
/// comment.
fn parse_router(text: &str) -> anyhow::Result<(Vec<(usize, String, Vec<String>)>, Vec<(usize, String, Vec<(usize, String, Vec<String>)>)>)> {
    let (mut top, mut out): (Vec<_>, Vec<(usize, String, Vec<(usize, String, Vec<String>)>)>) = (vec![], vec![]);
    for (n, l) in text.lines().enumerate().map(|(n, l)| (n + 1, l.trim())) {
        if l.is_empty() || l.starts_with('#') { continue }
        // A key never starts with `[`, so a line that does is a header, even with `=` in its name or comment.
        if l.starts_with('[') {
            let bad = || anyhow::anyhow!("line {n}: `[name]`, not {l:?}");
            let (name, rest) = l[1..].split_once(']').ok_or_else(bad)?;
            let rest = rest.trim();
            anyhow::ensure!(rest.is_empty() || rest.starts_with('#'), "line {n}: `[name]`, not {l:?}");
            let name = name.trim();
            let name = ['"', '\''].iter().find_map(|q| name.strip_prefix(*q).and_then(|x| x.strip_suffix(*q))).unwrap_or(name);
            anyhow::ensure!(!name.is_empty() && !name.chars().any(char::is_control), "line {n}: bad section name {name:?}");
            anyhow::ensure!(!out.iter().any(|x| x.1 == name), "line {n}: [{name}] is given twice");
            out.push((n, name.to_string(), vec![]));
            continue;
        }
        let line = preset_line(n, l)?;
        match out.last_mut() { Some(s) => s.2.push(line), None => top.push(line) }
    }
    Ok((top, out))
}

fn preset_values(v: &str) -> Option<Vec<String>> {
    let mut c = v.chars().peekable();
    let array = c.next_if_eq(&'[').is_some();
    let mut out = vec![];
    loop {
        while c.next_if(|ch| ch.is_whitespace() || array && *ch == ',').is_some() {}
        match c.peek().copied() {
            Some(']') if array => { c.next(); break }
            None | Some('#') if !array => break,
            None | Some('#') => return None,
            Some(q @ ('"' | '\'')) => {
                c.next();
                let mut s = String::new();
                loop {
                    match c.next()? {
                        ch if ch == q => break,
                        '\\' if q == '"' => s.push(c.next()?),
                        ch => s.push(ch),
                    }
                }
                out.push(s);
            }
            Some(_) => out.push(std::iter::from_fn(|| c.next_if(|ch| !ch.is_whitespace() && !"],#".contains(*ch))).collect()),
        }
        if !array { break }
    }
    while c.next_if(|ch| ch.is_whitespace()).is_some() {}
    (c.peek().is_none_or(|&ch| ch == '#') && (array || out.len() == 1 && !out[0].is_empty())).then_some(out)
}

/// `text` with each `key = value` line of `set` replaced, or added at the end (`calibrate --preset`).
fn set_preset_keys(text: &str, set: &[(&str, String)]) -> String {
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    for (k, v) in set {
        let line = format!("{k} = {v}");
        let same = |l: &String| l.split_once('=').is_some_and(|(a, _)| a.trim().replace('-', "_") == k.replace('-', "_") && !a.trim_start().starts_with('#'));
        match lines.iter().position(same) { Some(i) => lines[i] = line, None => lines.push(line) }
    }
    lines.join("\n") + "\n"
}

/// Where a tuning value came from, for `settings_line`.
fn setting_source(key: &str, given: bool, calibrated: bool) -> &'static str {
    if given { if PRESET.get().is_some_and(|(_, k)| k.iter().any(|k| k == key)) { "preset" } else { "flag" } }
    else if calibrated { "calibration" } else { "default" }
}

/// The command line, with `--preset` on every command (`expand_preset` has read it).
fn cli_command() -> clap::Command {
    <Cli as clap::CommandFactory>::command().mut_subcommands(|c| c.arg(clap::Arg::new("preset").long("preset").value_name("FILE")
        .help("Read flags from FILE (`name = value` lines, see docs/USAGE.md); flags given here win")))
}

fn verbose_requested(m: &clap::ArgMatches) -> bool {
    m.try_get_one::<bool>("verbose").ok().flatten() == Some(&true)
        || m.subcommand().is_some_and(|(_, sub)| verbose_requested(sub))
}

#[test]
fn verbose_is_known_before_loading_a_model() {
    for args in [vec!["serve", "--verbose"], vec!["generate", "--model", "unused.gguf", "--prompt", "test", "--verbose"]] {
        let m = cli_command().try_get_matches_from(std::iter::once("rustingstrata").chain(args)).unwrap();
        assert!(verbose_requested(&m));
    }
    assert!(!verbose_requested(&cli_command().try_get_matches_from(["rustingstrata", "serve"]).unwrap()));
}

fn start() -> anyhow::Result<()> {
    let (args, router) = expand_router(std::env::args_os().collect())?;
    if let Some(r) = router { let _ = ROUTER.set(r); }
    let m = cli_command().get_matches_from(expand_preset(args)?);
    // Own decoders bypass Engine::runner. Enable diagnostics before the loader and worker threads start.
    if verbose_requested(&m) {
        unsafe { std::env::set_var("STRATA_VERBOSE", "1") };
    }
    if let Some((_, sm)) = m.subcommand() && let Ok(Some(&n)) = sm.try_get_one::<usize>("ctx")
        && sm.value_source("ctx") == Some(clap::parser::ValueSource::CommandLine) {
        rusting_strata::CTX.store(n, std::sync::atomic::Ordering::Relaxed);
    }
    if let Some((_, sm)) = m.subcommand() && sm.ids().any(|id| id == "device")
        && sm.value_source("device") == Some(clap::parser::ValueSource::CommandLine) {
        DEVICE_GIVEN.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // Read by `Gguf::open`, which every command calls before it looks at its engine flags.
    if let Some((_, sm)) = m.subcommand()
        && let Some(p) = [Some(sm), sm.subcommand().map(|x| x.1)].into_iter().flatten().find_map(|a| a.try_get_one::<PathBuf>("ple").ok().flatten()) {
        // SAFETY: no other thread runs yet.
        unsafe { std::env::set_var("STRATA_PLE", p) };
    }
    let cli = <Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap_or_else(|e| e.exit());
    if let Some(Cmd::Serve { host, .. }) = &cli.cmd && host.kv_codec.is_some() {
        // Compaction replaces F16 buffers captured by CUDA graphs.
        // SAFETY: like the CLI overrides above, this runs before worker threads.
        unsafe { std::env::set_var("STRATA_NO_GRAPH", "1") };
    }
    // Opt-in RAM guards (default off): enable before run() on every path,
    // including the no-subcommand default-serve fallback below (which
    // re-parses from scratch and would lose the original argv flag).
    if cli.watchdog {
        rusting_strata::memory::enable_ram_guards();
    }
    let Some(cmd) = cli.cmd else {
        // Started without arguments, as by a double click: keep the window open on an error so it can be read.
        let Some(Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, mut engine }) = Cli::parse_from(["rustingstrata", "serve", "--gpu", "--open"]).cmd else { unreachable!() };
        engine.cpu_fallback = true;
        let r = run(Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, engine });
        if let Err(e) = &r {
            say!("error: {e:#}\npress Enter to close");
            let _ = std::io::stdin().read_line(&mut String::new());
            std::process::exit(1);
        }
        return r;
    };
    run(cmd)
}

fn run(cmd: Cmd) -> anyhow::Result<()> {
    // The CPU kernels are chosen at compile time. A build without AVX2 (RUSTFLAGS in the environment replaces
    // .cargo/config.toml's target-cpu=native) runs MoE experts that miss the VRAM cache about 10x slower (#44).
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    if std::arch::is_x86_feature_detected!("avx2") {
        say!("warning: this binary was built without AVX2 but this CPU has it: CPU work is about 10x slower. Rebuild with \
                   RUSTFLAGS=\"-C target-cpu=native\" (or x86-64-v3), or use a release binary.");
    }
    // Arm the RAM guards (watchdog + working-set governor) for every
    // generate-class command, all architectures — opt-in via --watchdog
    // (enable_ram_guards() for library embedding), once-per-process and a
    // no-op unless enabled: models that never reach Engine::runner
    // (own-arch/Spark CPU paths) still get spill protection when armed.
    // Info/tokenize/stats/update/check/interface/calibrate do not arm.
    if matches!(&cmd, Cmd::Voice { .. } | Cmd::RpcWorker { .. } | Cmd::Score { .. } | Cmd::Generate { .. } | Cmd::Perplexity { .. } | Cmd::Bench { .. } | Cmd::Chat { .. } | Cmd::Serve { .. }) {
        rusting_strata::memory::arm_ram_guards();
    }
    match cmd {
        Cmd::Voice { voice, engine } => voice::run(voice, engine)?,
        Cmd::Stats => {
            let f = usage_file();
            let u = serve::Usage::load(&f)?;
            if u.models.is_empty() { println!("no requests recorded yet in {}", f.display()); }
            else { print!("{}", u.table()); println!("({})", f.display()); }
        }
        Cmd::Update { check } => rusting_strata::update::run(check)?,
        Cmd::RpcWorker { model, addr, mut engine } => {
            anyhow::ensure!(engine.resident_layers.is_none() && engine.weight_stream.is_none(), "--resident-layers/--weight-stream are not supported with rpc-worker");
            anyhow::ensure!(engine.device.len() == 1, "rpc-worker uses one GPU");
            anyhow::ensure!(engine.rpc.is_empty(), "rpc-worker does not take --rpc");
            engine.gpu = true;
            let g = engine.open_model(&model)?;
            anyhow::ensure!(g.get("general.architecture").ok().and_then(|v| v.as_str()).is_none_or(|a| !rusting_strata::config::OWN_ARCHS.contains(&a)),
                "--rpc needs a Qwen-family model");
            #[cfg(feature = "cvec")]
            if !engine.control_vector.is_empty() || !engine.control_vector_scaled.is_empty() {
                say!("warning: rpc-worker receives control vectors from the main node; --control-vector* on the worker is ignored");
                engine.control_vector.clear();
                engine.control_vector_scaled.clear();
            }
            let m = engine.load_inference_model(&g, None)?;
            rusting_strata::gpu_model::rpc::refuse(&m)?;
            if engine.llama_numerics { unsafe { std::env::set_var("STRATA_LLAMA_NUMERICS", "1") } }
            if engine.fixed_experts { unsafe { std::env::set_var("STRATA_FIXED_EXPERTS", "1") } }
            let (k, v) = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            validate_gpu_kv(&k, &v)?;
            set_kv_env(&k, &v);
            if let Some(n) = engine.threads.or_else(physical_cores) { global_pool(n); }
            rusting_strata::backend::set_margin_floor(engine.margin_given());
            let margin = vram_margins(&engine.margin_spec(), &engine.device)?[0] << 20;
            let types = rusting_strata::gpu_model::gpu_weight_types(&m.w.g);
            let (kind, dev) = (engine.backend.clone(), engine.device[0]);
            let open = || -> anyhow::Result<Box<dyn backend::Backend>> {
                let b = backend::open(kind.as_deref(), dev)?;
                b.preflight(&types, false)?;
                Ok(b)
            };
            let l = std::net::TcpListener::bind(&addr).with_context(|| format!("cannot listen on {addr}"))?;
            say!("listening on {}", l.local_addr()?);
            if !l.local_addr()?.ip().is_loopback() && rusting_strata::gpu_model::rpc::key().is_empty() {
                say!("warning: no STRATA_RPC_KEY, so anyone who can reach this port can use the GPU. Set the same key on both machines.");
            }
            let opts = rusting_strata::gpu_model::rpc::WorkerOpts { kv: format!("{k}/{v}"), llama_numerics: engine.llama_numerics,
                fixed_experts: engine.fixed_experts, vram_margin: margin };
            rusting_strata::gpu_model::rpc::serve_worker(&m, &open, &opts, l)?;
        }
        Cmd::Info { model } => {
            let g = Gguf::open(&model)?;
            if spark::is(&g) {
                let ns = spark::arch(&g);
                println!("Spark {ns} {}\n{}", g.get(&format!("{ns}.variant"))?.as_str().unwrap_or(""), g.get(&format!("{ns}.model_json"))?.as_str().context("Spark model_json")?);
            } else if g.get("general.architecture")?.as_str() == Some(rusting_strata::cascade::ARCH) {
                println!("{:#?}", rusting_strata::cascade::Config::from_gguf(&g)?);
            } else { println!("{:#?}", ModelConfig::from_gguf(&g)?); }
            let mut hist = BTreeMap::<String, usize>::new();
            for t in g.tensors.values() {
                let name = if spark::is(&g) && t.ty == 24 { "F8_E4M3FN".into() } else {
                    GgmlType::from_u32(t.ty).map(|ty| ty.name().to_string()).unwrap_or(format!("type{}", t.ty))
                };
                *hist.entry(name).or_default() += 1;
            }
            for (ty, n) in hist { println!("{n:5} {ty}"); }
        }
        Cmd::Tokenize { model, input, parse_special } => {
            let text = if input == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s).context("reading stdin for tokenize --input")?;
                s
            } else {
                input
            };
            let g = Gguf::open(&model)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let ids = tok.encode_special(&text, parse_special)?;
            println!("{}", serde_json::json!({"tokens": ids}));
        }
        Cmd::Score { model, input, full_logits, mut engine } => {
            let parsed = score::read_score_input(&input)?;
            score::ScoreWriter::preflight(full_logits.as_deref())?;
            let (prompt, cont) = (parsed.prompt, parsed.continuation);
            let g = engine.open_model(&model)?;
            // Models with their own forwards take the continuation one token at a time.
            macro_rules! score_tokenwise { ($chat:path, $model:path) => {{
                use $chat as chat; use $model as Fwd;
                engine.prepare_own_kv(false)?;
                engine.ds_env()?;
                engine.own_reserve(&g);
                chat::gpu_defaults();
                let mut m = Fwd::new(&g)?;
                let mut writer = score::ScoreWriter::create(full_logits.as_deref())?;
                let (mut argmax, mut top5) = (Vec::new(), Vec::new());
                let mut logits = m.prefill(&prompt).ran()?;
                for i in 0..cont.len() {
                    if i > 0 { logits = m.step(cont[i - 1]).ran()?; }
                    writer.record_position(&logits, &mut argmax, &mut top5)?;
                }
                writer.finish()?;
                println!("{}", serde_json::json!({"argmax": argmax, "top5": top5}));
                return Ok(());
            }} }
            let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
            if arch == rusting_strata::hy4::ARCH {
                let cfg = rusting_strata::hy4::Hy4Config::from_gguf(&g)?;
                anyhow::ensure!(prompt.len() + cont.len() - 1 <= cfg.n_ctx, "score input exceeds context");
                anyhow::ensure!(prompt.iter().chain(&cont).all(|&id| (id as usize) < cfg.n_vocab), "token outside Hy4 vocabulary");
                score_tokenwise!(rusting_strata::hy4::chat, rusting_strata::hy4::forward::Hy4Model)
            }
            if arch == rusting_strata::cascade::ARCH {
                let cfg = rusting_strata::cascade::Config::from_gguf(&g)?;
                anyhow::ensure!(prompt.len() + cont.len() - 1 <= cfg.n_ctx, "score input exceeds context");
                anyhow::ensure!(prompt.iter().chain(&cont).all(|&id| (id as usize) < cfg.vocab), "token outside Cascade vocabulary");
                score_tokenwise!(rusting_strata::cascade::chat, rusting_strata::cascade::Cascade)
            }
            if arch == rusting_strata::kolibri::ARCH { score_tokenwise!(rusting_strata::kolibri::chat, rusting_strata::kolibri::forward::KolibriModel) }
            if arch == rusting_strata::gigachat4::ARCH { score_tokenwise!(rusting_strata::gigachat4::chat, rusting_strata::gigachat4::forward::GigaChat4Model) }
            if arch == rusting_strata::nemochonk::ARCH { score_tokenwise!(rusting_strata::nemochonk::chat, rusting_strata::nemochonk::forward::NemoModel) }
            if rusting_strata::inkling2::is_arch(arch) { score_tokenwise!(rusting_strata::inkling2::chat, rusting_strata::inkling2::forward::Inkling2Model) }
            if arch == rusting_strata::muse_glimmer::ARCH { score_tokenwise!(rusting_strata::muse_glimmer, rusting_strata::muse_glimmer::forward::MuseModel) }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_text_model(&g, aux_g.as_ref())?;
            if let Some(&t) = prompt.iter().chain(&cont).find(|&&t| t as usize >= m.vocab()) {
                anyhow::bail!("token id {t} out of range (vocabulary has {} tokens)", m.vocab());
            }
            let mut r = engine.text_runner(&m, &model)?;
            let mut writer = score::ScoreWriter::create(full_logits.as_deref())?;
            let feed: Vec<u32> = prompt.iter().chain(&cont[..cont.len() - 1]).copied().collect();
            let (mut argmax, mut top5) = (Vec::new(), Vec::new());
            let mut logits = r.prefill(&prompt)?;
            for i in prompt.len() - 1..feed.len() {
                if i >= prompt.len() { logits = r.step(feed[i])?; }
                writer.record_position(&logits, &mut argmax, &mut top5)?;
            }
            writer.finish()?;
            r.finish()?;
            println!("{}", serde_json::json!({"argmax": argmax, "top5": top5}));
        }
        Cmd::Generate { model, prompt, n, mut image, video, audio, mut engine } => {
            if let Some(path) = audio {
                image.push(wav_source(&path)?);
            }
            anyhow::ensure!(engine.rpc.is_empty() || (image.is_empty() && video.is_none()), "images do not work with --rpc");
            let (interval, pretty, graph) = engine.status_options()?;
            term::live(true, interval, pretty, graph);
            engine.own_calib(&model);
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            engine.ds_env()?;
            let g = engine.open_model(&model)?;
            engine.take_sampling(&g);
            engine.own_reserve(&g);
            engine.own_warn(&g);
            if g.get("general.architecture").ok().and_then(|v| v.as_str()).is_some_and(|a| rusting_strata::config::OWN_ARCHS.contains(&a)) {
                engine.prepare_own_kv(false)?;
            }
            #[cfg(feature = "cvec")]
            let _cvec_own = engine.install_own_cvec(g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or(""))?;
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("gemma4") {
                anyhow::ensure!(video.is_none(), "--video is not supported for gemma4");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let aux_g = open_mtp_gguf(engine.g4_mtp_path())?;
                let mtp = engine.g4_mtp(&aux_g);
                let _live = term::Live::start();
                if image.is_empty() { return rusting_strata::gemma4::generate(&g, &prompt, n, engine.sampler(), mtp); }
                let mmproj = engine.mmproj_for(&model);
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                let input = load_images(mmproj, &image)?;
                return rusting_strata::gemma4::generate_image(&g, &prompt, &input.grids, &input.embeddings, n, engine.sampler(), mtp);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::muse_glimmer::ARCH) {
                anyhow::ensure!(video.is_none(), "--video is not supported for muse-glimmer");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let input = if image.is_empty() { None } else {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                let _live = term::Live::start();
                return rusting_strata::muse_glimmer::generate(&g, &prompt, n, input.as_ref().map(|i| (&i.grids[..], &i.embeddings[..])), engine.draft_model.as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                anyhow::ensure!(image.is_empty(), "--image is not supported for glm5-next");
                anyhow::ensure!(video.is_none(), "--video is not supported for glm5-next");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::glm::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                anyhow::ensure!(video.is_none(), "--video is not supported for deepseek41");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                engine.ds_threads();
                return rusting_strata::deepseek::chat::generate_images(&g, &prompt, n, &image, engine.mmproj_for(&model).as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::hy4::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for hy_v4_flash");
                anyhow::ensure!(video.is_none(), "--video is not supported for hy_v4_flash");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::hy4::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::gigachat4::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for gigachat4");
                anyhow::ensure!(video.is_none(), "--video is not supported for gigachat4");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::gigachat4::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::cascade::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for Cascade");
                anyhow::ensure!(video.is_none(), "--video is not supported for Cascade");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::cascade::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::kolibri::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for kolibri1");
                anyhow::ensure!(video.is_none(), "--video is not supported for kolibri1");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::kolibri::chat::generate(&g, &prompt, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::nemochonk::ARCH) {
                anyhow::ensure!(video.is_none(), "--video is not supported for nemochonk");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                let aux_g = open_mtp_gguf(engine.nemo_head_path())?;
                return rusting_strata::nemochonk::chat::generate(&g, &prompt, n, engine.sampler(), engine.nemo_head(&g, &aux_g), &image, engine.mmproj_for(&model).as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::raon::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for raon1");
                anyhow::ensure!(video.is_none(), "--video is not supported for raon1");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                return rusting_strata::raon::chat::generate(&g, &prompt, n, engine.draft_model.as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) .is_some_and(rusting_strata::inkling2::is_arch) {
                anyhow::ensure!(video.is_none(), "--video is not supported for inkling2");
                let prompt = if prompt == "-" { let mut s = String::new(); std::io::stdin().read_to_string(&mut s)?; s } else { prompt };
                let _live = term::Live::start();
                let max_ctx = 0;
                let mmproj = engine.mmproj_for(&model);
                let opts = rusting_strata::inkling2::chat::Inkling2Opts {
                    max_ctx,
                    sampler: engine.sampler(),
                    seed: engine.seed,
                    thinking_budget: engine.thinking_budget,
                    think_default: engine.think_default,
                    mmproj: mmproj.clone(),
                    draft_model: engine.draft_model.clone(),
                    ngram_cfg: engine.ngram_config()?,
                };
                if image.is_empty() {
                    return rusting_strata::inkling2::chat::generate_opts(&g, &prompt, n, opts);
                }
                let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                let input = load_images(mmproj, &image)?;
                return rusting_strata::inkling2::chat::generate_image_opts(&g, &prompt, Some((&input.grids, &input.embeddings)), n, opts);
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_text_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let prompt = if prompt == "-" {
                let mut s = String::new();
                std::io::stdin().read_to_string(&mut s)?;
                s
            } else { prompt };
            let prompt = if tok.is_minicpm_o55() && (!image.is_empty() || video.is_some()) && !prompt.contains("<|im_start|>") {
                let (tpl, jinja) = template(&g, &engine)?;
                let msg = Msg::new("user", &minicpm_user(&prompt, image.len(), video.is_some()));
                tpl.prompt(jinja.as_ref(), &[msg], &[], engine.think_default, engine.preserve_thinking, true)?
            } else if let Some(prefix) = &engine.spark_think_prefix && engine.think_default {
                if let Some((before, user)) = prompt.rsplit_once("<|user|>") {
                    format!("{before}<|user|>{prefix}{}", user.trim_start_matches(prefix.as_str()))
                } else {
                    let (tpl, jinja) = template(&g, &engine)?;
                    let mut msgs = [Msg::new("user", &prompt)];
                    engine.prepare_thinking(&mut msgs, None);
                    tpl.prompt(jinja.as_ref(), &msgs, &[], true, engine.preserve_thinking, true)?
                }
            } else { prompt };
            let vision_prompt = if image.is_empty() && video.is_none() {
                None
            } else {
                anyhow::ensure!(image.is_empty() || video.is_none(), "--video and --image cannot be combined");
                let path = engine.media_path(&model, &tok, &image)?;
                let mmproj = path.as_path();
                if let Some(v) = &video {
                    let (input, stamps) = load_video(mmproj, v)?;
                    Some((build_video_prompt(&tok, &input, &stamps, &prompt)?, input))
                } else {
                    let input = load_images(mmproj, &image)?;
                    Some((build_image_prompt(&tok, &input, &image, &prompt)?, input))
                }
            };
            let ids = tok.encode(&prompt)?;
            anyhow::ensure!(!ids.is_empty() || vision_prompt.is_some(), "empty prompt");
            // The CPU state grows past --ctx; refuse the prompt the same way the GPU does.
            let n_in = vision_prompt.as_ref().map_or(ids.len(), |(p, _)| p.ids.len());
            anyhow::ensure!(n_in <= engine.ctx, "the prompt is {n_in} tokens, more than --ctx {}; raise --ctx", engine.ctx);
            let mut r = engine.text_runner(&m, &model)?;
            let mut _live = term::Live::start();
            _live.prefill_total(vision_prompt.as_ref().map_or(ids.len(), |(p, _)| p.ids.len()));
            let t0 = Instant::now();
            let (logits, n_prompt) = match vision_prompt {
                None => (r.prefill(&ids)?, ids.len()),
                Some((p, input)) => (r.chat_image(&p, &input.embeddings, &[], 0, 0, &mut _live)?.0, p.ids.len()),
            };
            let t1 = Instant::now();
            let (cpu0, split0) = (r.cpu_secs(), r.split_secs());
            let cap = room(&engine, n_prompt, n);
            let tpl = Template::detect(g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()));
            let think_cap = Some((prompt.trim_end().ends_with("<think>"), engine.thinking_budget, tpl.think_close_newlines()));
            let (out, _) = decode(&mut r, &tok, engine.mtp() > 0, &mut engine.sampler(), logits, cap, think_cap, &mut |t| { print!("{t}"); std::io::stdout().flush()?; Ok(false) })?;
            let (pp, tg) = ((t1 - t0).as_secs_f64(), t1.elapsed().as_secs_f64());
            if out.len() == cap && cap < n { eprint!("\n(stopped: the context is full at {} tokens; raise --ctx)", engine.ctx); }
            say!("\nprompt {} tok {:.2} tok/s | gen {} tok {:.2} tok/s", n_prompt, n_prompt as f64 / pp, out.len(), out.len() as f64 / tg);
            if r.expert_stats().is_some_and(|s| s.cached) { say!("experts on the CPU: {:.1}% of the gen time", 100.0 * (r.cpu_secs() - cpu0) / tg); }
            let ms = |s: f64| 1e3 * s / out.len().max(1) as f64;
            for (i, ((a, b), (a0, b0))) in r.split_secs().into_iter().zip(split0).enumerate() {
                say!("device {i}: {:.2} ms/token forward, {:.2} ms/token copy to the next device", ms(a - a0), ms(b - b0));
            }
            if !r.split_secs().is_empty() { say!("gen total {:.2} ms/token", ms(tg)); }
            r.finish()?;
        }
        Cmd::Perplexity { model, file, ctx_len: n, chunks, kld_base, mut engine } => {
            let g = engine.open_model(&model)?;
            let tok = Tokenizer::from_gguf(&g)?;
            let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
            // ponytail: no BOS at chunk starts (llama-perplexity adds one where the vocabulary asks for it; Qwen does not).
            // NemoChonk and Cascade score llama-perplexity's tokens: their vocabularies ask for BOS, so the text starts with BOS and each
            // chunk runs with BOS in place of its first token, and `--kld-base` compares the same contexts as llama.cpp.
            let bos = if matches!(arch, rusting_strata::nemochonk::ARCH | rusting_strata::cascade::ARCH) { tok.bos() } else { None };
            let text = std::fs::read_to_string(&file).with_context(|| format!("--file {}", file.display()))?;
            let ids = tok.encode_special(&text, bos.is_some())?;
            let n_chunk = (ids.len() / n).min(chunks.unwrap_or(usize::MAX));
            anyhow::ensure!(n >= 4 && n_chunk > 0, "{} tokens: need at least one chunk of --ctx-len {n} (>= 4)", ids.len());
            engine.ctx = engine.ctx.max(n);
            // Inkling 2, Muse Glimmer, Cascade and NemoChonk run their own forwards (`Model` does not load those architectures);
            // they score the same way, so `--kld-base` compares them with another build the same as it compares
            // llama.cpp with the others.
            if rusting_strata::config::OWN_ARCHS.contains(&arch) { engine.prepare_own_kv(false)?; }
            let mut ink = if rusting_strata::inkling2::is_arch(arch) {
                rusting_strata::inkling2::chat::gpu_defaults();
                engine.ds_env()?;
                engine.own_reserve(&g);
                Some(rusting_strata::inkling2::forward::Inkling2Model::new_with_ctx(&g, n)?)
            } else {
                None
            };
            let mut muse = if arch == rusting_strata::muse_glimmer::ARCH {
                rusting_strata::muse_glimmer::gpu_defaults();
                engine.ds_env()?;
                engine.own_reserve(&g);
                let mut mu = rusting_strata::muse_glimmer::forward::MuseModel::new(&g)?;
                mu.cfg.n_ctx = mu.cfg.n_ctx.max(n);
                Some(mu)
            } else {
                None
            };
            let mut nemo = if arch == rusting_strata::nemochonk::ARCH {
                rusting_strata::nemochonk::chat::gpu_defaults();
                engine.ds_env()?;
                engine.own_reserve(&g);
                let nm = rusting_strata::nemochonk::forward::NemoModel::new(&g)?;
                anyhow::ensure!(n <= nm.cfg.n_ctx, "--ctx-len {n} is past the context of {} tokens (--ctx)", nm.cfg.n_ctx);
                Some(nm)
            } else {
                None
            };
            let mut cascade = if arch == rusting_strata::cascade::ARCH {
                engine.ds_env()?;
                engine.own_reserve(&g);
                rusting_strata::cascade::chat::gpu_defaults();
                let model = rusting_strata::cascade::Cascade::new(&g)?;
                anyhow::ensure!(n <= model.cfg.n_ctx, "--ctx-len exceeds Cascade context");
                Some(model)
            } else { None };
            let own = ink.is_some() || muse.is_some() || nemo.is_some() || cascade.is_some();
            let aux_g = if !own { open_mtp_gguf(engine.aux_model_path())? } else { None };
            let m = if !own { Some(engine.load_text_model(&g, aux_g.as_ref())?) } else { None };
            let mut r = match &m { Some(m) => Some(engine.text_runner(m, &model)?), None => None };
            let nv = match (&ink, &muse, &nemo, &cascade, &m) {
                (Some(im), ..) => im.cfg.n_vocab,
                (_, Some(mu), ..) => mu.cfg.n_vocab,
                (_, _, Some(nm), ..) => nm.cfg.n_vocab,
                (_, _, _, Some(cm), _) => cm.cfg.vocab,
                (.., Some(m)) => m.vocab(),
                _ => unreachable!(),
            };
            let mut out = kld_base.map(|p| std::fs::File::create(p).map(std::io::BufWriter::new)).transpose()?;
            if let Some(o) = &mut out {
                o.write_all(b"_logits_")?;
                for v in [n, nv, n_chunk] { o.write_all(&(v as u32).to_le_bytes())?; }
                for &t in &ids[..n_chunk * n] { o.write_all(&t.to_le_bytes())?; }
            }
            let (mut nll, mut count, mut row) = (0f64, 0usize, Vec::new());
            let first = n / 2;
            for c in ids.chunks_exact(n).take(n_chunk) {
                let c = &ppl_chunk(c, bos);
                let mut logits = match (&mut ink, &mut muse, &mut nemo, &mut cascade, &mut r) {
                    (Some(im), ..) => { im.reset(); im.prefill(&c[..=first]) }
                    (_, Some(mu), ..) => { mu.reset(); mu.prefill(&c[..=first]) }
                    (_, _, Some(nm), ..) => { nm.reset(); nm.prefill(&c[..=first])? }
                    (_, _, _, Some(cm), _) => { cm.reset(); cm.prefill(&c[..=first]) }
                    (.., Some(run)) => { run.reset()?; run.prefill(&c[..=first])? }
                    _ => unreachable!(),
                };
                for i in first..n - 1 {
                    if i > first {
                        logits = match (&mut ink, &mut muse, &mut nemo, &mut cascade, &mut r) {
                            (Some(im), ..) => im.step(c[i]),
                            (_, Some(mu), ..) => mu.step(c[i]),
                            (_, _, Some(nm), ..) => nm.step(c[i])?,
                            (_, _, _, Some(cm), _) => cm.step(c[i]),
                            (.., Some(run)) => run.step(c[i])?,
                            _ => unreachable!(),
                        };
                    }
                    anyhow::ensure!(logits.len() == nv, "{} logits, vocabulary {nv}", logits.len());
                    nll += log_probs(&logits, c[i + 1], &mut row);
                    if let Some(o) = &mut out { for v in &row { o.write_all(&v.to_le_bytes())?; } }
                    count += 1;
                }
                eprint!("[{}]{:.4},", count / (n - 1 - first), (nll / count as f64).exp());
            }
            if let Some(o) = &mut out { o.flush()?; }
            println!("\nPPL = {:.4} over {n_chunk} chunks of {n} tokens ({count} scored)", (nll / count as f64).exp());
            if let Some(run) = &mut r { run.finish()?; }
        }
        Cmd::Bench { model, pp, tg, reps, json_out, prompt_file, mut engine } => {
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            // The live status (prefill and decode speed every --status-interval, 2 s by default) as generate, chat and serve have it.
            let (interval, pretty, graph) = engine.status_options()?;
            term::live(true, interval, pretty, graph);
            if let Some(f) = &prompt_file {
                let text = std::fs::read_to_string(f).with_context(|| format!("--prompt-file {}", f.display()))?;
                anyhow::ensure!(!text.trim().is_empty(), "--prompt-file {} is empty", f.display());
                let _ = BENCH_TEXT.set(text);
            }
            let g = engine.open_model(&model)?;
            engine.own_warn(&g);
            let _live = term::Live::start();
            let pp = if !pp.is_empty() { pp } else if spark::is(&g) { vec![32, 384] } else { vec![512, 4096] };
            let needed = pp.iter().max().unwrap().checked_add(tg).context("benchmark context overflow")?;
            engine.ctx = engine.ctx.max(needed);
            if let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str()) {
                if arch == "deepseek41" || arch == "glm5-next" || arch == "gemma4" || arch == rusting_strata::hy4::ARCH || arch == rusting_strata::cascade::ARCH || arch == rusting_strata::kolibri::ARCH || arch == rusting_strata::gigachat4::ARCH || arch == rusting_strata::raon::ARCH || arch == rusting_strata::nemochonk::ARCH || arch == rusting_strata::muse_glimmer::ARCH || rusting_strata::inkling2::is_arch(arch) {
                    engine.prepare_own_kv(false)?;
                    engine.ds_env()?;
                    // A --ctx below the test grows to fit it, as on the main engine.
                    if rusting_strata::CTX.load(std::sync::atomic::Ordering::Relaxed) != 0 { rusting_strata::CTX.store(engine.ctx, std::sync::atomic::Ordering::Relaxed); }
                    // After the context is final: the reserve is sized from the `--ctx` this run really uses.
                    engine.own_reserve(&g);
                    #[cfg(feature = "cvec")]
                    let _cvec_own = engine.install_own_cvec(arch)?;
                    let r = if arch == "deepseek41" {
                        bench_deepseek(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == "gemma4" {
                        bench_gemma4(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::hy4::ARCH {
                        bench_hy4(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::cascade::ARCH {
                        bench_cascade(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::kolibri::ARCH {
                        bench_kolibri(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::gigachat4::ARCH {
                        bench_gigachat4(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::nemochonk::ARCH {
                        bench_nemochonk(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::raon::ARCH {
                        bench_raon(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if arch == rusting_strata::muse_glimmer::ARCH {
                        bench_muse(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else if rusting_strata::inkling2::is_arch(arch) {
                        bench_inkling2(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    } else {
                        bench_glm(&g, &model, &pp, tg, reps, json_out, &mut engine)
                    };
                    // What the weight budget holds at the end: the VRAM peak less the desktop and this is what the
                    // engine allocated outside the budget, the reserve `deepseek::mat::reserve_for` has to leave.
                    if let Some((_, slots, bytes)) = rusting_strata::deepseek::mat::dev_info() {
                        say!("gpu: {} MiB in the weight budget ({slots} expert slots), {} MiB of it left", bytes >> 20,
                            rusting_strata::deepseek::mat::budget_left() >> 20);
                    }
                    print_bench_build();
                    return r;
                }
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_text_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let mut r = engine.text_runner(&m, &model)?;
            let mut results = Vec::with_capacity(pp.len());
            let mut runs = Vec::new();
            for (depth, n) in pp.into_iter().enumerate() {
                let ids = prose(&tok, n)?;
                // Match the model-specific benches. Keep first-use work out of the samples.
                if depth == 0 {
                    r.reset()?;
                    r.prefill(&ids)?;
                }
                let (mut p, mut d) = (Vec::new(), Vec::new());
                for _ in 0..reps {
                    r.reset()?;
                    let t = Instant::now();
                    let l = r.prefill(&ids)?;
                    p.push(n as f64 / t.elapsed().as_secs_f64());
                    let t = Instant::now();
                    let output = if let Runner::Spark(m) = &mut r {
                        // Time exactly tg forward steps, including after a marker.
                        let mut logits = l;
                        let mut tokens = Vec::with_capacity(tg);
                        for _ in 0..tg {
                            let id = ops::argmax(&logits) as u32;
                            logits = m.prefill(&[id])?;
                            tokens.push(id);
                        }
                        tokens
                    } else {
                        decode(&mut r, &tok, engine.mtp() > 0, &mut Sampler::greedy(), l, tg, None, &mut |_| Ok(false))?.0
                    };
                    d.push(output.len() as f64 / t.elapsed().as_secs_f64());
                    if json_out.is_some() {
                        // Count actual tokens (EOS may stop early) and fingerprint the
                        // output outside the timed section, without storing user text.
                        let hash = |ts: &[u32]| {
                            let bytes: Vec<_> = ts.iter().flat_map(|t| t.to_le_bytes()).collect();
                            format!("{:016x}", rusting_strata::gguf::fnv1a64(&bytes))
                        };
                        runs.push(json!({"pp":n, "prompt_fnv1a64":hash(&ids), "generated":output.len(),
                            "output_fnv1a64":hash(&output), "prefill_tok_s":p.last(), "decode_tok_s":d.last()}));
                    }
                }
                let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
                println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
                // R3: the attained expert-read bandwidth (bytes per token x tokens per second), against the ~900 GB/s
                // of the V100, for the prefetch decision the window records.
                let eb = r.expert_bytes_per_token();
                let mid = if eb > 0 {
                    let mid = { let mut v = d.clone(); v.sort_by(f64::total_cmp); v[v.len() / 2] };
                    say!("expert traffic: {:.1} MB/token -> {:.1} GB/s at {mid:.1} tok/s", eb as f64 / 1048576.0, eb as f64 * mid / 1e9);
                    mid
                } else { 0.0 };
                results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: eb, decode_median: mid });
            }
            r.finish()?;
            // After `finish()`: the expert counters are final, and the record cannot reorder `save_profile()`.
            if let Some(path) = json_out {
                let device: &[usize] = if r.backend_name() == "cpu" { &[] } else { &engine.device };
                let meta = BenchMeta {
                    backend: r.backend_name(),
                    backend_arg: engine.backend.as_deref(),
                    device,
                    model: &model,
                    ctx: engine.ctx,
                    chunk: engine.chunk(),
                    kv: if engine.kv == "auto" { if r.backend_name() == "cpu" { "f32" } else { "f16" } } else { &engine.kv },
                    mtp: engine.mtp(),
                    tg,
                    reps,
                };
                let unix_time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                let mut record = bench_record(&meta, &results, r.expert_summary().as_ref(), unix_time);
                // The arch-specific benchners print this; putting it in the JSON too gives tools one reliable source.
                let drafts = if let Runner::Gpu(g) = &r { g.drafts } else { (0, 0) };
                record["runs"] = json!(runs);
                record["drafts"] = json!({"made": drafts.0, "accepted": drafts.1});
                stream_cli::add_bench_json(&mut record, &engine, &r, &m);
                if let Runner::Mixed(g) = &r {
                    record["layer_placement"] = g.placement_diagnostics().to_json();
                }
                let mut line = serde_json::to_string(&record)?;
                line.push('\n');
                std::fs::write(&path, line).with_context(|| format!("writing the JSON record to {}", path.display()))?;
            }
            print_bench_build();
        }
        Cmd::Calibrate { status_interval, pretty, graph, model, ctx, vram_margin, backend, device, split, kv, setup, lora, gpu: _, mtp_model, draft_model,
                         samples, reps, warmup, pp, tg, chunk_values, dense_stream, resident_layers_values, task, seed,
                         dry_run, timeout, minutes, out, sub } => {
            let interval = configured_status_interval(status_interval, std::env::var("STRATA_STATUS_INTERVAL").ok().as_deref(), pretty)?;
            term::live(false, interval, pretty, graph);
            set_kv_env_for(&kv, setup.k.as_deref(), setup.v.as_deref())?;  // read by Gpu::new and Vk::new; expands turbo pair aliases
            anyhow::ensure!(PRESET.get().is_none() || !model.as_ref().is_some_and(|m| m.is_dir()), "--preset holds the tuning of one model: give --model a file, not a folder");
            if !lora.is_empty() { say!("note: --lora is ignored by calibrate; calibration uses the base model"); }
            if split.is_some() { say!("note: --split is ignored by calibrate; measurements use the free-VRAM split"); }

            if let Some(CalibrateSub::Spec { model, tasks, spec_types, draft_max, ngram_n, mtp, draft_model, backend,
                                             device, ctx, vram_margin, kv, setup, pp, tg, reps, samples, seed, out, dry_run }) = sub {
                anyhow::ensure!(setup.resident_layers.is_none() && setup.weight_stream.is_none(), "calibrate spec is not supported with dense weight streaming");
                set_kv_env_for(&kv, setup.k.as_deref(), setup.v.as_deref())?;
                let mut s = CalibSettings::new(model);
                s.extra = setup.args();
                s.backend = backend; s.device = device; s.vram_margin = vram_margin; s.kv = kv;
                s.ctx = ctx; s.tasks = tasks; s.spec_types = spec_types; s.draft_max = draft_max; s.ngram_n = ngram_n;
                s.mtp_values = mtp; s.pp = vec![pp]; s.tg = tg; s.reps = reps; s.samples = samples;
                s.seed = seed; s.out = out; s.dry_run = dry_run;
                s.aux = draft_model.map(|p| ("--draft-model", p));
                ensure_spec_defaults(&mut s);
                return calibrate_spec(&s);
            }

            let Some(model) = model else { anyhow::bail!("--model PATH is required (or use `calibrate spec --model PATH`)") };
            let mut settings = CalibSettings::new(model.clone());
            settings.backend = backend;
            settings.device = device;
            settings.vram_margin = vram_margin;
            settings.kv = kv;
            settings.extra = setup.args();
            settings.apply_cli_search_options(&setup, dense_stream, resident_layers_values, chunk_values)?;
            settings.ctx = ctx;
            settings.aux = draft_model.map(|p| ("--draft-model", p)).or_else(|| mtp_model.map(|p| ("--mtp-model", p)));
            settings.samples = samples; settings.reps = reps; settings.warmup = warmup; settings.pp = pp;
            settings.tg = tg; settings.tasks = task;
            settings.seed = seed; settings.dry_run = dry_run; settings.timeout = timeout; settings.minutes = minutes; settings.out = out;
            if settings.pp.is_empty() || settings.pp.iter().any(|&n| n == 0) { anyhow::bail!("--pp needs at least one positive prompt depth"); }
            if settings.samples == 0 { anyhow::bail!("--samples must be positive"); }
            if !model.is_dir() { return calibrate_v2(&settings); }
            let list = rusting_strata::serve::list_models(&model);
            anyhow::ensure!(!list.is_empty(), "no .gguf models in {}", model.display());
            anyhow::ensure!(settings.aux.is_none(), "--mtp-model and --draft-model belong to one model: give --model a file");
            let mut failed = vec![];
            for (k, (id, path, _)) in list.iter().enumerate() {
                say!("calibrate {}/{}: {id}", k + 1, list.len());
                settings.model = path.clone();
                if let Err(e) = calibrate_v2(&settings) {
                    if serve::gpu_dead(&e) { return Err(e); }
                    say!("calibrate {id}: failed: {e:#}");
                    failed.push(id.as_str());
                }
            }
            anyhow::ensure!(failed.is_empty(), "calibration failed for {}", failed.join(", "));
        }
        Cmd::Check { model, backend, device } => {
            let g = Gguf::open(&model)?;
            if spark::is(&g) {
                let cuda = backend.as_deref() == Some("cuda") && spark::arch(&g) == spark::ARCH11;
                let mut m = if cuda {
                    spark::Spark::new_cuda(&g, spark::default_ctx(&g), device)?
                } else { spark::Spark::new(&g, spark::default_ctx(&g))? };
                let tok = Tokenizer::from_gguf(&g)?;
                m.prefill(&tok.encode("Hello")?)?;
                println!("check: {} {} ok, {} tensors, tokenizer and forward verified", spark::arch(&g), if cuda { "CUDA" } else { "CPU" }, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) .is_some_and(rusting_strata::inkling2::is_arch) {
                let m = rusting_strata::inkling2::forward::Inkling2Model::new(&g)?;
                println!("check: inkling2 ok: {} layers ({} layer runs a token), {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_slot(), m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::hy4::ARCH) {
                let m = rusting_strata::hy4::forward::Hy4Model::new(&g)?;
                println!("check: hy_v4_flash ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::gigachat4::ARCH) {
                let m = rusting_strata::gigachat4::forward::GigaChat4Model::new(&g)?;
                println!("check: gigachat4 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::kolibri::ARCH) {
                let m = rusting_strata::kolibri::forward::KolibriModel::new(&g)?;
                println!("check: kolibri1 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture")?.as_str() == Some(rusting_strata::cascade::ARCH) {
                let m = rusting_strata::cascade::Cascade::new(&g)?;
                println!("check: nemotron_h_moe ok: {} layers, {} experts, {} tensors", m.cfg.n_layer, m.cfg.n_expert, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::nemochonk::ARCH) {
                let m = rusting_strata::nemochonk::forward::NemoModel::new(&g)?;
                println!("check: nemochonk ok: {} layers ({} recurrent), {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, (0..m.cfg.n_layer).filter(|&il| m.cfg.recurrent(il)).count(), m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::raon::ARCH) {
                let m = rusting_strata::raon::forward::RaonModel::new(&g)?;
                println!("check: raon1 ok: {} layers, {} experts ({} used), {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_expert, m.cfg.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::muse_glimmer::ARCH) {
                let m = rusting_strata::muse_glimmer::forward::MuseModel::new(&g)?;
                println!("check: muse-glimmer ok: {} layers, {} heads ({} kv), hidden {}, {} tensors, every tensor of the forward is present", m.cfg.n_layer, m.cfg.n_head, m.cfg.n_head_kv, m.cfg.n_embd, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                let c = rusting_strata::deepseek::DsConfig::from_gguf(&g)?;
                c.validate(&g)?;
                println!("check: deepseek41 ok: {} layers, {} experts ({} used), {} tensors, tensor table valid", c.n_layer, c.n_expert, c.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                let c = rusting_strata::glm::GlmConfig::from_gguf(&g)?;
                c.validate(&g)?;
                println!("check: glm5-next ok: {} layers ({} KDA, {} DSA) + {} NextN, {} experts ({} used), {} tensors, tensor table valid", c.n_layer, c.n_kda(), c.n_dsa(), c.n_nextn, c.n_expert, c.n_used, g.tensors.len());
                return Ok(());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("flint") {
                let c = ModelConfig::from_gguf(&g)?;
                let n_moe = c.layers.iter().enumerate().filter(|&(il, _)| c.is_moe_layer(il)).count();
                println!("check: flint ok: {} layers ({} dense, {} MoE), {} experts ({} used), {}/{} sliding-window / no-RoPE layers, {} tensors", c.n_layer, c.n_dense, n_moe, c.n_expert, c.n_expert_used, c.swa.iter().filter(|&&s| s).count(), c.rope_layer.iter().filter(|&&r| !r).count(), g.tensors.len());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("sensenova_loop") {
                let c = ModelConfig::from_gguf(&g)?;
                let phys_layers = c.phys_layer.iter().copied().collect::<std::collections::BTreeSet<_>>().len();
                let n_delta = c.layers.iter().filter(|&&k| k == rusting_strata::config::LayerKind::Delta).count();
                let n_attn = c.layers.len() - n_delta;
                println!("check: sensenova_loop ok: {} virtual layers ({phys_layers} physical, mhc_streams={}, {} DeltaNet, {} Attn), {} tensors", c.n_layer, c.mhc_streams, n_delta, n_attn, g.tensors.len());
            }
            let types = rusting_strata::gpu_model::gpu_weight_types(&g);
            let b = backend::open(backend.as_deref(), device)?;
            if b.name() != "vulkan" {
                say!("check: the shared-memory preflight is Vulkan-only; nothing to check on {}", b.name());
                return Ok(());
            }
            b.preflight(&types, true)?;
        }
        Cmd::Interface { models_dir } => {
            println!("{}", term::paint(term::out(), "1", concat!("RustingStrata ", env!("CARGO_PKG_VERSION"))));
            // The models picked in earlier runs come first, the last one at the top (issue #82).
            let hist = rusting_strata::expert_cache::cache_dir().join("interface-models.txt");
            let old: Vec<PathBuf> = std::fs::read_to_string(&hist).unwrap_or_default().lines().map(PathBuf::from).filter(|p| p.is_file()).collect();
            let mut models: Vec<_> = old.iter().map(|p| {
                let name = p.file_name().map_or_else(|| p.to_string_lossy(), |n| n.to_string_lossy()).into_owned();
                (name, p.clone(), std::fs::metadata(p).map_or(0, |m| m.len()))
            }).collect();
            let found = serve::list_models(&models_dir.clone().unwrap_or_else(models_dir_default)).into_iter().chain(serve::cached_models());
            for m in found {
                let p = m.1.canonicalize().unwrap_or_else(|_| m.1.clone());
                if !models.iter().any(|x| x.1 == p) { models.push(m); }
            }
            let mut args = interface_args(&mut std::io::stdin().lock(), models, rusting_strata::cuda::device_uuids().len())?;
            if let Ok(p) = std::path::Path::new(&args[2]).canonicalize() {
                let keep: Vec<_> = std::iter::once(&p).chain(old.iter().filter(|&o| *o != p)).take(10).map(|p| p.to_string_lossy()).collect();
                let _ = std::fs::create_dir_all(hist.parent().unwrap()).and_then(|_| std::fs::write(&hist, keep.join("\n") + "\n"));
            }
            if let Some(d) = models_dir.filter(|_| args[0] == "serve") { args.extend(["--models-dir".into(), d.to_string_lossy().into()]); }
            let shown: Vec<_> = args.iter().map(|a| if a.contains(' ') { format!("\"{a}\"") } else { a.clone() }).collect();
            println!("\n{} rustingstrata {}\n", term::paint(term::out(), "2", "running:"), shown.join(" "));
            // The same process image runs the command, so it behaves as if it were typed.
            let mut cmd = std::process::Command::new(std::env::current_exe()?);
            cmd.args(&args);
            #[cfg(unix)]
            return Err(std::os::unix::process::CommandExt::exec(&mut cmd).into());
            #[cfg(not(unix))]
            std::process::exit(cmd.status()?.code().unwrap_or(1));
        }
        Cmd::Chat { model, system, n, mut image, video, audio, mut engine } => {
            if let Some(path) = audio {
                image.push(wav_source(&path)?);
            }
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            let (interval, pretty, graph) = engine.status_options()?;
            term::live(false, interval, pretty, graph);
            engine.own_calib(&model);
            engine.ds_env()?;
            let g = engine.open_model(&model)?;
            let think = engine.think_default;
            engine.take_sampling(&g);
            engine.own_reserve(&g);
            engine.own_warn(&g);
            if g.get("general.architecture").ok().and_then(|v| v.as_str()).is_some_and(|a| rusting_strata::config::OWN_ARCHS.contains(&a)) {
                engine.prepare_own_kv(false)?;
            }
            let (tpl, jinja) = template(&g, &engine)?;
            #[cfg(feature = "cvec")]
            let _cvec_own = engine.install_own_cvec(g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or(""))?;
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("gemma4") {
                anyhow::ensure!(video.is_none(), "--video is not supported for gemma4");
                let input = if image.is_empty() { None } else {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                let aux_g = open_mtp_gguf(engine.g4_mtp_path())?;
                let mtp = engine.g4_mtp(&aux_g);
                let _live = term::Live::start();
                return match &input {
                    Some(i) => rusting_strata::gemma4::chat(&g, system, n, think, Some((&i.grids, &i.embeddings)), engine.sampler(), mtp),
                    None => rusting_strata::gemma4::chat(&g, system, n, think, None, engine.sampler(), mtp),
                };
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::muse_glimmer::ARCH) {
                anyhow::ensure!(video.is_none(), "--video is not supported for muse-glimmer");
                let input = if image.is_empty() { None } else {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                let _live = term::Live::start();
                return rusting_strata::muse_glimmer::chat(&g, system, n, think, input.as_ref().map(|i| (&i.grids[..], &i.embeddings[..])), engine.draft_model.as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("glm5-next") {
                anyhow::ensure!(image.is_empty(), "--image is not supported for glm5-next");
                anyhow::ensure!(video.is_none(), "--video is not supported for glm5-next");
                let _live = term::Live::start();
                return rusting_strata::glm::chat(&g, system, n);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some("deepseek41") {
                anyhow::ensure!(video.is_none(), "--video is not supported for deepseek41");
                let _live = term::Live::start();
                engine.ds_threads();
                return rusting_strata::deepseek::chat::chat_images(&g, system, n, think, &image, engine.mmproj_for(&model).as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::hy4::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for hy_v4_flash");
                anyhow::ensure!(video.is_none(), "--video is not supported for hy_v4_flash");
                let _live = term::Live::start();
                return rusting_strata::hy4::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::gigachat4::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for gigachat4");
                anyhow::ensure!(video.is_none(), "--video is not supported for gigachat4");
                let _live = term::Live::start();
                return rusting_strata::gigachat4::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::cascade::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for Cascade");
                anyhow::ensure!(video.is_none(), "--video is not supported for Cascade");
                let _live = term::Live::start();
                return rusting_strata::cascade::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::kolibri::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for kolibri1");
                anyhow::ensure!(video.is_none(), "--video is not supported for kolibri1");
                let _live = term::Live::start();
                return rusting_strata::kolibri::chat::chat(&g, system, n, think);
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::nemochonk::ARCH) {
                anyhow::ensure!(video.is_none(), "--video is not supported for nemochonk");
                let _live = term::Live::start();
                let effort = rusting_strata::nemochonk::chat::effort(Some(think), engine.reasoning_effort.as_deref());
                let aux_g = open_mtp_gguf(engine.nemo_head_path())?;
                return rusting_strata::nemochonk::chat::chat(&g, system, n, effort, engine.sampler(), engine.thinking_budget, engine.nemo_head(&g, &aux_g), &image, engine.mmproj_for(&model).as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) == Some(rusting_strata::raon::ARCH) {
                anyhow::ensure!(image.is_empty(), "--image is not supported for raon1");
                anyhow::ensure!(video.is_none(), "--video is not supported for raon1");
                let _live = term::Live::start();
                return rusting_strata::raon::chat::chat(&g, system, n, think, engine.draft_model.as_deref());
            }
            if g.get("general.architecture").ok().and_then(|v| v.as_str()) .is_some_and(rusting_strata::inkling2::is_arch) {
                anyhow::ensure!(video.is_none(), "--video is not supported for inkling2");
                let max_ctx = 0;
                let mmproj = engine.mmproj_for(&model);
                let opts = rusting_strata::inkling2::chat::Inkling2Opts {
                    max_ctx,
                    sampler: engine.sampler(),
                    seed: engine.seed,
                    thinking_budget: engine.thinking_budget,
                    think_default: think,
                    mmproj: mmproj.clone(),
                    draft_model: engine.draft_model.clone(),
                    ngram_cfg: engine.ngram_config()?,
                };
                let input = if image.is_empty() {
                    None
                } else {
                    let mmproj = mmproj.as_deref().context("--image needs --mmproj")?;
                    Some(load_images(mmproj, &image)?)
                };
                let _live = term::Live::start();
                return match &input {
                    Some(i) => rusting_strata::inkling2::chat::chat_image_opts(&g, system, n, Some((&i.grids, &i.embeddings)), opts),
                    None => rusting_strata::inkling2::chat::chat_opts(&g, system, n, opts),
                };
            }
            let aux_g = open_mtp_gguf(engine.aux_model_path())?;
            let m = engine.load_text_model(&g, aux_g.as_ref())?;
            let tok = Tokenizer::from_gguf(&g)?;
            let image_input = if image.is_empty() { None } else {
                let path = engine.media_path(&model, &tok, &image)?;
                let mmproj = path.as_path();
                Some(load_images(mmproj, &image)?)
            };
            anyhow::ensure!(image_input.is_none() || video.is_none(), "--video and --image cannot be combined");
            let (video_input, video_stamps) = match &video {
                Some(v) => {
                    let mmproj = engine.mmproj_for(&model);
                    let mmproj = mmproj.as_deref().context("--video needs --mmproj")?;
                    let (input, stamps) = load_video(mmproj, v)?;
                    (Some(input), stamps)
                }
                None => (None, Vec::new()),
            };
            // The video belongs to the first user turn: `<video>` goes in front of that line.
            let omni_media = tok.is_minicpm_o55() && !image.is_empty();
            let mut video_pending = video_input.is_some();
            let mut r = engine.text_runner(&m, &model)?;
            let mut smp = engine.sampler();
            // The video's vision tokens (nx * ny a group), stamps and markers sit in every prompt, so they count against --ctx.
            let video_cost = match &video_input {
                Some(v) => v.grids.iter().map(|&(nx, ny)| nx * ny).sum::<usize>()
                    + video_stamps.iter().map(|t| tok.encode(t).map_or(0, |ids| ids.len())).sum::<usize>() + 2 * v.grids.len(),
                None => 0,
            };
            anyhow::ensure!(video_cost + n.min(engine.ctx / 4).max(1) < engine.ctx,
                "the video takes {video_cost} tokens of --ctx {}; raise --ctx", engine.ctx);
            let mut msgs: Vec<Msg> = system.iter().map(|s| Msg::new("system", s)).collect();
            let stdin = std::io::stdin();
            'turn: loop {
                print!("{}", rusting_strata::term::prompt());
                std::io::stdout().flush()?;
                let mut line = String::new();
                if stdin.lock().read_line(&mut line)? == 0 { break; }
                if line.trim().is_empty() { continue; }
                let text = if omni_media && msgs.len() == system.is_some() as usize {
                    minicpm_user(line.trim_end(), image.len(), false)
                } else if video_pending {
                    video_pending = false;
                    format!("<video>{}", line.trim_end())
                } else { line.trim_end().to_string() };
                msgs.push(Msg::new("user", &text));
                engine.prepare_thinking(&mut msgs, None);
                // Keep room for a reply: drop the oldest user/assistant pairs (never the system message) while the
                // prompt would leave less than `n` (at most a quarter of --ctx) free. ponytail: text tokens only, an
                // image prompt can still run into "context full".
                let (first, reserve) = (system.is_some() as usize, n.min(engine.ctx / 4).max(1));
                let over = |m: &[Msg]| -> anyhow::Result<bool> { Ok(tok.encode(&tpl.prompt(jinja.as_ref(), m, &[], think, engine.preserve_thinking, true)?)?.len() + video_cost + reserve > engine.ctx) };
                let alone: Vec<Msg> = msgs[..first].iter().chain(msgs.last()).cloned().collect();
                if over(&alone)? {
                    eprintln!("(this message is too long for --ctx {}; raise --ctx)", engine.ctx);
                    msgs.pop();
                    continue;
                }
                // Keep the first exchange when it carries media and drop the next oldest instead.
                let keep = first + if video_input.is_some() || omni_media { 2 } else { 0 };
                let mut dropped = 0;
                while over(&msgs)? {
                    if msgs.len() < keep + 3 {
                        eprintln!("(the video and this message do not fit --ctx {}; raise --ctx)", engine.ctx);
                        msgs.pop();
                        continue 'turn;
                    }
                    msgs.drain(keep..keep + 2);
                    dropped += 1;
                }
                if dropped > 0 { eprintln!("(context: dropped the {dropped} oldest exchange(s) to stay within --ctx {})", engine.ctx); }
                let mut _live = term::Live::start();
                let prompt = tpl.prompt(jinja.as_ref(), &msgs, &[], think, engine.preserve_thinking, true)?;
                let (ids, logits) = match &image_input {
                    Some(input) => {
                        let p = build_image_prompt(&tok, input, &image, &prompt)?;
                        let ids = p.ids.clone();
                        let logits = r.chat_image(&p, &input.embeddings, &[], 0, 0, &mut _live)?.0;
                        (ids, logits)
                    }
                    None => match &video_input {
                        Some(input) => {
                            let p = build_video_prompt(&tok, input, &video_stamps, &prompt)?;
                            let ids = p.ids.clone();
                            let logits = r.chat_image(&p, &input.embeddings, &[], 0, 0, &mut _live)?.0;
                            (ids, logits)
                        }
                        None => {
                            let (ids, logits, _) = r.chat(tok.encode(&prompt)?, &tok.encode(&tpl.prompt(jinja.as_ref(), &msgs, &[], think, engine.preserve_thinking, false)?)?, &[], &mut _live)?;
                            (ids, logits)
                        }
                    },
                };
                let think_cap = Some((prompt.trim_end().ends_with("<think>"), engine.thinking_budget, tpl.think_close_newlines()));
                smp.hist.clear();  // the penalties count this reply only, not the earlier turns
                // The reasoning is dim on a terminal; it starts in the prompt when the template opens the block itself.
                let dim = term::out();
                if dim && think_cap.is_some_and(|c| c.0) { print!("\x1b[2m"); }
                let (h0, t0) = (r.expert_summary(), Instant::now());
                let cap = room(&engine, ids.len(), n);
                let (out, _) = decode(&mut r, &tok, engine.mtp() > 0, &mut smp, logits, cap, think_cap, &mut |t| {
                    if dim { print!("{}", t.replace("<think>", "\x1b[2m<think>").replace("</think>", "</think>\x1b[0m")); } else { print!("{t}"); }
                    std::io::stdout().flush()?;
                    Ok(false)
                })?;
                println!("{}", if dim { "\x1b[0m" } else { "" });
                if out.len() == cap && cap < n { eprintln!("(stopped: the context is full at {} tokens; raise --ctx)", engine.ctx); }
                // One status line a reply: its decode speed and, with an expert cache, its own expert hit rate.
                let hit = match (h0, r.expert_summary()) {
                    (Some(a), Some(b)) if b.hits + b.misses > a.hits + a.misses =>
                        format!(", expert hit rate {:.1}%", 100.0 * (b.hits - a.hits) as f64 / (b.hits + b.misses - a.hits - a.misses) as f64),
                    _ => String::new(),
                };
                say!("decode: {:.1} tok/s, {} tok{hit}", out.len() as f64 / t0.elapsed().as_secs_f64().max(1e-9), out.len());
                msgs.push(Msg::new("assistant", &answer(&tok.decode(&out)?)));
            }
            r.finish()?;
        }
        Cmd::Serve { model, models_dir, router, default_model, addr, api_key, mcp, open, host, mut engine } => {
            rusting_strata::update::notice();
            let kv_codec = host.kv_codec.as_deref().map(|file| {
                anyhow::ensure!(host.parallel == 1 && engine.mtp() == 0 && engine.rpc.is_empty()
                    && engine.aux_model_path().is_none() && engine.lora.is_empty()
                    && matches!(engine.kv.as_str(), "auto" | "f16" | "q8" | "q4") && engine.k.is_none() && engine.v.is_none()
                    && !engine.kv_stream && matches!(engine.backend.as_deref(), None | Some("cuda" | "vulkan"))
                    && (engine.kv_host.is_none() || engine.backend.as_deref()!=Some("vulkan")),
                    "--kv-codec needs local CUDA or Vulkan devices, --parallel 1, F16, Q8 or Q4 KV and no adapters or drafts");
                engine.gpu = true;
                engine.cpu_fallback = false;
                if engine.kv == "auto" { engine.kv = "q8".into(); }
                engine.mtp = Some(0);
                rusting_strata::gpu_model::qwen4_codec::Codec::load(file)
                    .with_context(|| format!("loading --kv-codec {}", file.display()))
            }).transpose()?;
            let (interval, pretty, graph) = engine.status_options()?;
            let _server_status = term::server_status(interval, pretty, graph);
            let _ = effective_kv(&engine.kv, engine.k.as_deref(), engine.v.as_deref())?;
            engine.ds_env()?;
            // What `ds_env` set, so a `--router` load can start from it again.
            let env0: Vec<(&str, Option<std::ffi::OsString>)> = ["STRATA_DS_BACKEND", "STRATA_DS_DEVICES", "STRATA_FIXED_EXPERTS"].into_iter().map(|k| (k, std::env::var_os(k))).collect();
            anyhow::ensure!(host.auto_unload != Some(0), "--auto-unload must be at least 1 second");
            engine.parallel = host.parallel;
            // Before the model is loaded: a slot count outside 1..=255 is an invalid request, not a downgrade.
            anyhow::ensure!((1..=255).contains(&engine.parallel), "--parallel {}: 1 to 255 slots", engine.parallel);
            let dir = models_dir.unwrap_or_else(models_dir_default);
            // `--router`: find each model's file, downloading what is not on disk, before the server listens.
            let mut routed = Vec::new();
            let mut load = None;
            if router.is_some() && let Some(RouterFile { path: file, entries }) = ROUTER.get() {
                for r in entries {
                    let mut e = r.engine.clone();
                    e.parallel = host.parallel;
                    e.validate_streaming_cli().with_context(|| format!("{}: [{}]", file.display(), r.alias))?;
                    let _ = effective_kv(&e.kv, e.k.as_deref(), e.v.as_deref()).with_context(|| format!("{}: [{}]", file.display(), r.alias))?;
                    let path = resolve_model(&r.model, file.parent().unwrap_or(Path::new("")), &dir).with_context(|| format!("{}: [{}]", file.display(), r.alias))?;
                    say!("router: {} = {}", r.alias, path.display());
                    routed.push(Routed { alias: r.alias.clone(), path, engine: e, ctx_given: r.ctx_given, device_given: r.device_given, forced: r.forced.clone() });
                }
                if let Some(m) = &default_model {
                    let p = default_target(m, &routed, file.parent().unwrap_or(Path::new("")), &dir)
                        .with_context(|| format!("{}: default-model = {m}", file.display()))?;
                    say!("router: default-model = {}", p.path.display());
                    load = Some(p);
                }
            }
            let routed = std::sync::Arc::new(routed);
            let api_key = api_key.or_else(|| std::env::var("STRATA_API_KEY").ok());
            anyhow::ensure!(api_key.as_ref().is_none_or(|k| !k.is_empty()), "empty API key");
            let no_webui = host.no_webui;
            let mut allowed_hosts = host.allowed_hosts.clone();
            if allowed_hosts.is_empty() && let Ok(v) = std::env::var("STRATA_ALLOWED_HOSTS") {
                allowed_hosts.extend(v.split(',').map(str::trim).filter(|h| !h.is_empty()).map(str::to_owned));
            }
            let mut keys_time = host.api_keys.as_ref().and_then(|f| std::fs::metadata(f).and_then(|m| m.modified()).ok());
            let users = match &host.api_keys {
                Some(f) => serve::Keys::parse(&std::fs::read_to_string(f).with_context(|| format!("reading {}", f.display()))?)
                    .with_context(|| format!("in {}", f.display()))?,
                None => vec![],
            };
            anyhow::ensure!(!users.iter().any(|u| api_key.as_ref() == Some(&u.1)), "the admin key is also a customer key");
            // An empty key file would leave the server open to anyone.
            anyhow::ensure!(host.api_keys.is_none() || !users.is_empty() || api_key.is_some(), "the key file has no keys");
            let keys = std::sync::Arc::new(std::sync::RwLock::new(serve::Keys { admin: api_key, users }));
            // Beside the default models folder (its parent), whatever --models-dir says.
            let mcp = mcp.or_else(|| std::env::var_os("STRATA_MCP").map(PathBuf::from)).unwrap_or_else(|| models_dir_default().with_file_name("mcp.json"));
            // The page's chats (`chats/`) and the sandbox's files (`workspaces/`) go beside the MCP file.
            let store = std::sync::Arc::new(mcp.parent().map_or_else(PathBuf::new, PathBuf::from));
            let hub = std::sync::Arc::new(rusting_strata::mcp::Hub::new(mcp));
            let keys_file = host.api_keys.clone();
            let usage = match &host.usage_log {
                Some(f) => Some(std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(f)
                    .with_context(|| format!("opening {}", f.display()))?)),
                None => None,
            };
            if !host.cors_origin.is_empty() { let _ = serve::CORS_ORIGINS.set(host.cors_origin.clone()); }
            let max_waiting = host.max_waiting.map_or(usize::MAX, |n| n.max(1));
            anyhow::ensure!(host.max_per_key != Some(0), "--max-per-key must be at least 1");
            anyhow::ensure!(host.max_body >= 1, "--max-body must be at least 1 MiB");
            let max_body = host.max_body.checked_mul(1 << 20).context("--max-body is too large")?;
            let url = format!("http://{addr}/");
            let listener = match TcpListener::bind(&addr) {
                Err(e) if open && e.kind() == std::io::ErrorKind::AddrInUse => { open_browser(&url); return Ok(()); }
                l => l?,
            };
            // Connections are read on their own threads, so a client that is slow to send its request does not hold
            // up the others; complete requests run one at a time, in arrival order.
            let (tx, rx) = std::sync::mpsc::channel();
            let open_conns = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let waiting = open_conns.clone();
            let stats = std::sync::Arc::new(std::sync::Mutex::new(serve::Stats::default()));
            let (st, a, k, allowed, t0) = (stats.clone(), addr.clone(), keys.clone(), allowed_hosts.clone(), Instant::now());
            let extra = std::sync::Arc::new(std::sync::Mutex::new(load.iter().filter(|m| m.section.is_none()).map(|m| m.path.clone()).collect::<Vec<_>>()));
            let offer = std::sync::Arc::new((dir.clone(), model.clone(), extra.clone(), routed.clone(), engine.gpu && !engine.cpu_fallback));
            let (per_key, held) = (host.max_per_key, serve::Open::default());
            let stop = on_sigterm();
            // SIGTERM (systemctl stop or restart): new requests get 503, the requests accepted before it finish, then
            // the server exits. The model thread does that itself, after saving the expert profile (`Serving::stopped`);
            // this thread covers a server with no model or one loading. Two looks 0.2 s apart cover a connection counted
            // just before the signal, and the model thread gets 3 s to save first.
            let oc = open_conns.clone();
            std::thread::spawn(move || loop {
                std::thread::sleep(Duration::from_millis(200));
                if !stop.load(Relaxed) { continue; }
                let n = oc.load(Relaxed);
                if n == 0 { std::thread::sleep(Duration::from_millis(200)); if oc.load(Relaxed) == 0 { std::thread::sleep(Duration::from_secs(3)); say!("stopped"); std::process::exit(0); } }
                else { say!("stopping: {n} requests to finish"); std::thread::sleep(Duration::from_secs(5)); }
            });
            std::thread::spawn(move || for (i, conn) in listener.incoming().enumerate() {
                let mut c = match conn { Ok(c) => c, Err(e) => { say!("request {i}: {e:#}"); continue } };
                // The peer of a connection that fails before its request is read: a probe or a scanner, not the
                // client, and `netstat -ano` maps the port to the process that opened it.
                let peer = c.peer_addr().map(|p| p.to_string()).unwrap_or_else(|_| "?".into());
                if stop.load(Relaxed) {
                    let b = json!({"error": {"message": "server is stopping, retry later", "type": "overloaded_error"}}).to_string();
                    let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
                    let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 5\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = c.shutdown(std::net::Shutdown::Write);
                    continue;
                }
                // ponytail: one cap on connections read or queued (each may hold an 8 MB body), not one per key.
                if open_conns.fetch_add(1, Relaxed) >= max_waiting {
                    open_conns.fetch_sub(1, Relaxed);
                    say!("request {i}: {max_waiting} requests already waiting, answered 503");
                    let b = json!({"error": {"message": "server busy, retry later", "type": "overloaded_error"}}).to_string();
                    let _ = c.set_write_timeout(Some(Duration::from_secs(5)));
                    let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 2\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len());
                    let _ = c.shutdown(std::net::Shutdown::Write);
                    continue;
                }
                // A changed key file takes effect from the next request; one that does not parse keeps the old keys.
                if let Some(f) = &keys_file && let Ok(t) = std::fs::metadata(f).and_then(|m| m.modified()) && Some(t) != keys_time {
                    keys_time = Some(t);
                    let mut kw = k.write().unwrap();
                    match std::fs::read_to_string(f).map_err(Into::into).and_then(|t| serve::Keys::parse(&t)) {
                        Ok(u) if u.iter().any(|u| kw.admin.as_ref() == Some(&u.1)) => say!("{}: an API key matches the admin key, keeping the old keys", f.display()),
                        // An empty file (or one caught mid-write) would leave the server open.
                        Ok(u) if u.is_empty() && kw.admin.is_none() => say!("{}: no keys, keeping the old keys", f.display()),
                        Ok(u) => { say!("{}: {} keys", f.display(), u.len()); kw.users = u; }
                        Err(e) => say!("{}: {e:#}, keeping the old keys", f.display()),
                    }
                }
                let (tx, oc, st, a, k, allowed, held, hub, offer, store) = (tx.clone(), open_conns.clone(), st.clone(), a.clone(), k.clone(), allowed.clone(), held.clone(), hub.clone(), offer.clone(), store.clone());
                std::thread::spawn(move || {
                    // The guard of the MCP, sandbox and chat routes (see below). `local`: without keys only this
                    // computer, not through a proxy; `tools_ok`: that, the Host (or a key), an admin key, and JSON for a
                    // POST. It also decides who may send the larger bodies of a saved chat or a sandbox file.
                    let local = |r: &serve::Request| k.read().unwrap().any()
                        || (c.peer_addr().is_ok_and(|p| p.ip().to_canonical().is_loopback()) && !r.proxied && serve::host_ok(&r.host, "", &[]));
                    let tools_ok = |r: &serve::Request| local(r) && (r.method == "GET" || r.json) && {
                        let k = k.read().unwrap();
                        (k.any() || serve::host_ok(&r.host, &a, &allowed)) && k.who(&r.auth).is_some_and(|w| w.admin)
                    };
                    let q = c.set_write_timeout(Some(Duration::from_secs(30))).map_err(Into::into)
                        .and_then(|_| serve::read_request_limited(&mut BufReader::new(serve::Deadline::new(&c, Instant::now() + serve::REQUEST_TIME)), max_body, &tools_ok));
                    let reply = |v: serde_json::Value, status: &str| {
                        let b = v.to_string();
                        let _ = write!(&c, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&c));
                        oc.fetch_sub(1, Relaxed);
                    };
                    // `--cors-origin`: every response head carries the CORS lines, and a browser's preflight is
                    // answered before the key check (it carries no key); the request after it still needs the key.
                    if let Ok(r) = &q { serve::cors_keep(&c, r); }
                    if let Ok(r) = &q && r.method == "OPTIONS" && serve::CORS_ORIGINS.get().is_some() {
                        let _ = serve::cors(&c);
                        let _ = write!(&c, "HTTP/1.1 204 No Content\r\n{}Content-Length: 0\r\nConnection: close\r\n\r\n", serve::cors_lines(&r.origin, &r.cors_headers));
                        oc.fetch_sub(1, Relaxed);
                        return;
                    }
                    // For load balancers: no key, no Host check, and an answer while a reply is generated.
                    if let Ok(r) = &q && r.method == "GET" && r.path == "/health" {
                        let (model, loading, slots, unloaded, name, max_context, notes, last_error) = { let g = st.lock().unwrap();
                            (g.model.is_some() && !g.loading, g.loading, g.slots, g.unloaded,
                             g.model.clone().unwrap_or_else(|| g.file.clone()), g.ctx, g.notes.clone(), g.last_error) };
                        let waiting = oc.load(Relaxed) - 1;
                        // A model that `--auto-unload` freed still answers chats (after its load), so it is "ok".
                        return if let Some(error) = last_error.filter(|_| !loading && !unloaded) {
                            reply(json!({"status":"degraded","service":"rustingstrata","model":name,"max_context":max_context,"last_error":error,"waiting":waiting,"slots":slots,"notes":notes}), "503 Service Unavailable")
                        } else if unloaded { reply(json!({"status": "ok", "service": "rustingstrata", "model": name, "max_context": max_context, "unloaded": true, "waiting": waiting}), "200 OK") }
                            else if model { reply(json!({"status": "ok", "service": "rustingstrata", "model": name, "max_context": max_context, "waiting": waiting, "slots": slots, "notes": notes}), "200 OK") }
                            else { reply(json!({"status": if loading { "loading" } else { "no model" }}), "503 Service Unavailable") };
                    }
                    // The page's side panel is answered here, so it stays current while a reply is generated or a
                    // model loads. A bad Host or key falls through to `handle`, which refuses it.
                    if let Ok(r) = &q && r.method == "GET" && matches!(r.path.as_str(), "/api/stats" | "/metrics") && let k = k.read().unwrap().clone()
                        && (k.any() || serve::host_ok(&r.host, &a, &allowed)) && k.who(&r.auth).is_some_and(|w| w.admin) {
                        if r.path == "/metrics" {
                            let b = st.lock().unwrap().prometheus(oc.load(Relaxed) - 1, t0.elapsed().as_secs());
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&c));
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        let mut g = st.lock().unwrap();
                        g.refresh_live();
                        let mut v = json!(*g);
                        drop(g);
                        (v["system"], v["uptime_s"]) = (serve::system(), t0.elapsed().as_secs().into());
                        return reply(v, "200 OK");
                    }
                    // MCP tools, the sandbox and the stored chats of the page (one guard for all three). Answered here:
                    // a tool or a command can run for minutes and must not hold the model's queue. The checks are those
                    // of `handle`: Host (or a key), admin, and JSON for a POST (a form post from another site needs no
                    // CORS preflight, a JSON one does and gets no answer). A request that fails one falls through to
                    // `handle`, which refuses it.
                    // Without keys only this computer may use them: on `--addr 0.0.0.0` a tool call from the network
                    // would otherwise need nothing but a matching Host header. Behind a reverse proxy or a tunnel on
                    // this computer every peer is loopback, so a proxy's header or a Host that is not a loopback
                    // name is refused too. A proxy that sends neither cannot be told apart from a local browser:
                    // docs/USAGE.md says to set a key there.
                    if let Ok(r) = &q && let route = r.path.split('?').next().unwrap_or_default()
                        && (matches!((r.method.as_str(), route), ("GET", "/api/mcp") | ("POST", "/api/mcp/reload" | "/api/mcp/call"))
                            || rusting_strata::sandbox::route(&r.method, route) || rusting_strata::chats::route(&r.method, route)) {
                        if !local(r) {
                            return reply(json!({"error": {"message": "tools and saved chats need an API key (--api-key) for requests from another computer or through a proxy", "type": "forbidden"}}), "403 Forbidden");
                        }
                        if tools_ok(r) {
                            if rusting_strata::chats::route(&r.method, route) {
                                let (status, v) = rusting_strata::chats::answer(&store, &r.method, &r.path, &r.body);
                                return reply(v, status);
                            }
                            if rusting_strata::sandbox::route(&r.method, route) {
                                if route == "/api/sandbox/run" { say!("request {i}: run a command"); }
                                if route == "/api/sandbox/setup" { say!("request {i}: making the sandbox image, this takes minutes"); }
                                let (status, head, b) = rusting_strata::sandbox::answer(&store, &r.method, &r.path, &r.body, &|| serve::gone(&c));
                                if status.starts_with('5') { say!("request {i}: {}", serde_json::from_slice::<serde_json::Value>(&b).unwrap_or_default()["error"]["message"].as_str().unwrap_or(status)); }
                                let _ = write!(&c, "HTTP/1.1 {status}\r\n{head}Cache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n", b.len(), cors = serve::cors(&c));
                                let _ = c.write_all(&b);
                                oc.fetch_sub(1, Relaxed);
                                return;
                            }
                            if route != "/api/mcp/call" { return reply(hub.list(r.method == "POST"), "200 OK"); }
                            let v: serde_json::Value = serde_json::from_slice(&r.body).unwrap_or_default();
                            let (server, tool) = (v["server"].as_str().unwrap_or_default(), v["tool"].as_str().unwrap_or_default());
                            say!("request {i}: mcp {server} {tool}");
                            return match hub.call(server, tool, if v["arguments"].is_object() { v["arguments"].clone() } else { json!({}) }) {
                                Ok(v) => reply(v, "200 OK"),
                                Err(e) => { say!("request {i}: mcp {server} {tool}: {e:#}"); reply(json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}), "502 Bad Gateway") }
                            };
                        }
                    }
                    // A malformed request, a wrong key, the page and the model list are answered here, not in the queue,
                    // where without `--parallel` they would wait for the reply being generated (`handle` checks the key
                    // again: the keys may change meanwhile). The page holds no secret, so it loads without the key (it
                    // asks for it); without keys the Host check stops DNS rebinding.
                    let who = q.as_ref().ok().and_then(|r| k.read().unwrap().who(&r.auth));
                    match &q {
                        Err(e) => {
                            say!("request {i} from {peer}: {e:#}");
                            let (status, cors, drain_cap) = match e.downcast_ref::<serve::BodyTooLarge>() {
                                Some(big) => ("413 Content Too Large", serve::cors_lines(&big.origin, ""), big.limit.saturating_mul(2).clamp(serve::DRAIN_BYTES, 512 << 20)),
                                None => ("400 Bad Request", String::new(), serve::DRAIN_BYTES),
                            };
                            let b = json!({"error": {"message": format!("{e:#}"), "type": "invalid_request_error"}}).to_string();
                            let resp = format!(
                                "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}",
                                b.len()
                            );
                            if c.write_all(resp.as_bytes()).is_ok() && e.downcast_ref::<std::io::Error>().is_none() {
                                let _ = c.flush();
                                serve::drain_before_close(&c, drain_cap, serve::DRAIN_TIME, serve::DRAIN_IDLE);
                            } else {
                                let _ = c.shutdown(std::net::Shutdown::Write);
                            }
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        Ok(r) if r.method == "GET" && r.path == "/" && !no_webui && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed)) => {
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nX-Frame-Options: DENY\r\nContent-Security-Policy: frame-ancestors 'none'\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{PAGE}", PAGE.len(), cors = serve::cors(&c));
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        // The KaTeX files of the page (math in replies), under /katex/ with the same checks as the page.
                        // The files never change with the server running, so the browser may keep them.
                        Ok(r) if r.method == "GET" && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed))
                            && let Some(file) = r.path.strip_prefix("/katex/")
                            && let Some((_, ty, b)) = serve::KATEX.iter().find(|&(n, _, _)| *n == file) => {
                            let _ = write!(&c, "HTTP/1.1 200 OK\r\nContent-Type: {ty}\r\nCache-Control: max-age=31536000, immutable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", b.len());
                            let _ = c.write_all(b);
                            oc.fetch_sub(1, Relaxed);
                            return;
                        }
                        Ok(_) if who.is_none() =>
                            return reply(json!({"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}}), "401 Unauthorized"),
                        // Clients list the models often; a model still loading is listed, as its chats wait for the load.
                        Ok(r) if r.method == "GET" && r.path.split('?').next().is_some_and(|p| p == "/v1/models" || p.starts_with("/v1/models/")) && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed)) => {
                            let created = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
                            let (m, file, n_ctx, n_ctx_train, efforts) = {
                                let state = st.lock().unwrap();
                                (state.model.clone(), state.file.clone(), state.ctx, state.ctx_train, state.efforts.clone())
                            };
                            let mut data: Vec<_> = m.iter().map(|id| json!({
                                "id": id, "object": "model", "created": created, "owned_by": "strata",
                                "reasoning_efforts": efforts,
                                "meta": {"n_ctx": n_ctx, "n_ctx_train": n_ctx_train, "reasoning_effort": efforts}
                            })).collect();
                            // An admin key also sees the other models the server offers, by file name: a chat request
                            // that names one loads it (`Serving::other`). Customer keys may not load models.
                            // ponytail: the folders are read for every list; cache the names if a client polls hard.
                            if who.as_ref().is_some_and(|w| w.admin) {
                                let mut seen: Vec<String> = m.into_iter().collect();
                                for (id, p, _) in offered(&offer.0, offer.1.as_ref(), &offer.2.lock().unwrap(), &offer.3, offer.4) {
                                    let id = if p.section.is_some() { id } else {
                                        let id = stem(&p.path);
                                        if id == file { continue; }
                                        id
                                    };
                                    if !seen.contains(&id) { data.push(json!({"id": id, "object": "model", "created": created, "owned_by": "strata"})); seen.push(id); }
                                }
                            }
                            if let Some(id) = r.path.split('?').next().unwrap_or_default().strip_prefix("/v1/models/") {
                                let model = percent_encoding::percent_decode_str(id).decode_utf8().ok()
                                    .and_then(|id| data.into_iter().find(|m| m["id"] == id.as_ref()));
                                return match model {
                                    Some(model) => reply(model, "200 OK"),
                                    None => reply(json!({"error":{"type":"model_not_found","message":"unknown model"}}), "404 Not Found"),
                                };
                            }
                            return reply(json!({"object": "list", "data": data}), "200 OK");
                        }
                        // llama-server's server properties: clients with a llama.cpp provider (maki, issue #131) read
                        // the context length here.
                        Ok(r) if r.method == "GET" && r.path.split('?').next() == Some("/props") && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed)) => {
                            let state = st.lock().unwrap();
                            let alias = state.model.clone().unwrap_or_else(|| state.file.clone());
                            let b = json!({"role": "model", "model_alias": alias, "model_path": state.file, "total_slots": state.slots.max(1),
                                "default_generation_settings": {"n_ctx": state.ctx, "params": {}}, "n_ctx_train": state.ctx_train,
                                "build_info": concat!("rustingstrata ", env!("CARGO_PKG_VERSION"))});
                            drop(state);
                            return reply(b, "200 OK");
                        }
                        // `GET /slots` (gputaskman polls it) is answered here from the model thread's last snapshot, so it can answer during prefill.
                        Ok(r) if r.method == "GET" && r.path.split('?').next() == Some("/slots")
                            && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed)) => {
                            let (status, body) = {
                                let mut st = st.lock().unwrap();
                                if st.slot_list.len() == 1 && st.state == "reading" {
                                    st.refresh_live();
                                    let read = st.live_prompt_read;
                                    st.slot_list[0].advance(read);
                                }
                                serve::inline_slots_reply(&st, who.as_ref())
                            };
                            return reply(body, status);
                        }
                        _ => {}
                    }
                    // A customer key over `--max-per-key` is refused here, before it takes a place in the queue.
                    let hold = match (who.as_ref(), per_key) {
                        (Some(w), Some(cap)) if !w.admin => match serve::Hold::take(&held, w.id, cap) {
                            Some(h) => Some(h),
                            None => {
                                say!("request {i}: {} already has {cap} requests open, answered 429", w.name);
                                let b = json!({"error": {"message": format!("this key already has {cap} requests open, retry later"), "type": "rate_limit_error"}}).to_string();
                                let _ = write!(&c, "HTTP/1.1 429 Too Many Requests\r\nRetry-After: 1\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&c));
                                oc.fetch_sub(1, Relaxed);
                                return;
                            }
                        },
                        _ => None,
                    };
                    // A streamed chat for a model that answers one request at a time gets its head while it waits.
                    let mut q = q;
                    if let Ok(r) = &mut q && st.lock().unwrap().own && r.method == "POST" && r.path == "/v1/chat/completions" && who.is_some()
                        && (k.read().unwrap().any() || serve::host_ok(&r.host, &a, &allowed))
                        && serde_json::from_slice::<serde_json::Value>(&r.body).is_ok_and(|v| v["stream"] == true) {
                        r.queued = serve::Queued::start(&c).ok();
                    }
                    let _ = tx.send((c, q, i, hold));
                });
            });
            let s = Serving { kv_codec, rx: rx.into(), waiting, stop, addr, allowed_hosts, keys, usage, max_tokens: host.max_tokens.unwrap_or(usize::MAX), dir, model: model.clone(), extra,
                dl: Default::default(), stats, opts: Default::default(), idle: host.auto_unload.map(Duration::from_secs).into(), asleep: Default::default(), parked: Default::default(), alias: host.alias,
                slot_dir: host.slot_save_path, #[cfg(feature = "cvec")] cvec_on: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(!engine.cvec_off)), #[cfg(feature = "cvec")] cvec_meta: Default::default(), routed, base: engine.clone() };
            // The model to load next and the /api/load request waiting for the outcome (none for --model).
            let mut next = model.map(ModelTarget::file).or(load).map(|p| (p, None));
            // The user's own STRATA_PLE (or --ple, which start put there): the table of a model with no --ple and none chosen on the page.
            let ple0 = std::env::var_os("STRATA_PLE");
            // `--threads`, which sizes rayon's global pool: the page's `threads` 0 takes it back.
            let threads0 = engine.threads;
            // `--router`: `--ctx` as given on the command line or above the first section.
            let ctx0 = rusting_strata::CTX.load(Relaxed);
            say!("listening on {} (models folder: {})", term::hl(&url), s.dir.display());
            // Chats wait while a model loads; the page shows at once.
            if open { open_browser(&url); }
            loop {
                let (target, mut w) = match next.take() {
                    Some(x) => x,
                    None => match s.serve(None, &engine) {
                        // Another model replaces the one `--auto-unload` freed.
                        Next::Load(p, w) => { *s.asleep.lock().unwrap() = None; (p, Some(w)) }
                        Next::Wake(p) => (p, None),
                        Next::Unload(w) => {
                            let model = s.asleep.lock().unwrap().as_ref().map(|(t, _)| s.name(t));
                            send_unload_reply(w, model.as_deref());
                            continue;
                        }
                        _ => return Ok(()),
                    },
                };
                let p = &target.path;
                // The page's load options stay for later loads; a load that fails takes the old ones back.
                let (old, old_ctx, old_ds_devices) = (engine.clone(), rusting_strata::CTX.load(Relaxed), std::env::var_os("STRATA_DS_DEVICES"));
                let old_kv = KvEnv::capture();
                let o = s.opts.lock().unwrap().take();
                let load_kv = !s.routed.is_empty() || !o.is_null();
                // `--router`: each load starts from its model's flags (its section over the shared ones), or from the shared ones and the command line for
                // a model without a section; this load's options from the page go on top. The page's projector choices stay.
                let mut prep = Ok(());
                if !s.routed.is_empty() {
                    let r = target.route(&s.routed);
                    let aux = std::mem::take(&mut engine.aux);
                    engine = r.map_or_else(|| s.base.clone(), |r| r.engine.clone());
                    engine.aux = aux;
                    // SAFETY: between loads, as `set_kv_env_for` below; no model thread runs.
                    for (k, v) in &env0 { match v { Some(v) => unsafe { std::env::set_var(k, v) }, None => unsafe { std::env::remove_var(k) } } }
                    prep = engine.ds_env_with(r.map_or_else(|| DEVICE_GIVEN.load(Relaxed), |r| r.device_given));
                    rusting_strata::CTX.store(r.map_or(ctx0, |r| if r.ctx_given { r.engine.ctx } else { 0 }), Relaxed);
                }
                if prep.is_ok() && !o.is_null() {
                    prep = engine.with(&o).map(|next_e| {
                        engine = next_e;
                        if o["threads"] == 0 { engine.threads = threads0; }
                        // Its --router section's, else the server's.
                        if o["ple_rows"] == "" { engine.ple_rows = target.route(&s.routed).map_or(&s.base, |r| &r.engine).ple_rows.clone(); }
                        // The models outside the main engine read their limit here (`ctx_limit`).
                        if !o["ctx"].is_null() { rusting_strata::CTX.store(engine.ctx, Relaxed); }
                        if !o["device"].is_null() {
                            // SAFETY: between loads, before the next model opens its GPUs.
                            unsafe { std::env::set_var("STRATA_DS_DEVICES", engine.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",")) }
                        }
                    });
                }
                // The n-gram table the page chose for this model, else its --ple (a --router section's), else STRATA_PLE. Gguf::open and calibrate's runs read it.
                let aux = if prep.is_ok() { engine.set_aux(&o, p) } else { Ok(()) };
                if prep.is_ok() && aux.is_ok() {
                    // SAFETY: as `set_kv_env_for` above, between loads.
                    match engine.ple_for(p).map(Path::as_os_str).or(ple0.as_deref()) {
                        Some(v) => unsafe { std::env::set_var("STRATA_PLE", v) },
                        None => unsafe { std::env::remove_var("STRATA_PLE") },
                    }
                }
                // The page's calibrate button: measure with no model loaded, then load with the measured chunk and MTP
                // (they replace `--chunk`/`--mtp` and the page's earlier values).
                let cal = if let Err(e) = prep.and(aux) { Err(e) } else if o["calibrate"] == true && engine.gpu {
                    (engine.chunk, engine.mtp) = (None, None);
                    s.stats.lock().unwrap().unload(Some(s.name(&target)));
                    // A margin the page never set stays unset in the measurements too.
                    set_kv_env_for(&engine.kv, engine.k.as_deref(), engine.v.as_deref())
                        .and_then(|()| vram_margins(&engine.margin_spec(), &engine.device))
                        .map(|mb| if engine.margin_given() { mb } else { vec![] })
                        .and_then(|mb| {
                            let _ = split_arg(engine.split.as_deref(), engine.device.len())?;
                            if engine.split.is_some() {
                                say!("note: --split is ignored by calibrate; measurements use the free-VRAM split");
                            }
                            calibrate(p, &engine, &mb)
                        })
                } else { Ok(()) };
                // The page's CPU threads: the load runs in a pool of its own, as rayon's global pool is built once.
                let run = cal.and_then(|()| {
                    // Own-forward loaders bypass runner and need the per-load selection before calibration.
                    if load_kv && Gguf::arch(p).is_some_and(|a| rusting_strata::config::OWN_ARCHS.contains(&a.as_str())) {
                        engine.prepare_own_kv(true)?;
                    }
                    match engine.threads.filter(|_| engine.threads != threads0) {
                        Some(n) => rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("strata-cpu-{i}"))
                            .stack_size(8 << 20).build()?.install(|| serve_model(&target, engine.clone(), &s, &mut w)),
                        None => serve_model(&target, engine.clone(), &s, &mut w),
                    }
                });
                if run.is_err() { old_kv.restore(); }
                match run {
                    Ok((Next::Load(p, w), _)) => next = Some((p, Some(w))),
                    // A chat request named another model. This one comes back with the next chat if that load fails.
                    Ok((Next::Wake(q), ctx)) => { *s.asleep.lock().unwrap() = Some((target, ctx)); next = Some((q, None)); }
                    // `--auto-unload`: `serve_model` has freed the model. Its name stays in the model list, as a chat
                    // loads it again.
                    Ok((Next::Idle, ctx)) => {
                        say!("unloaded {} after {} s without a chat request", p.display(), s.idle.lock().unwrap().map_or(0, |d| d.as_secs()));
                        s.sleep(target, ctx);
                    }
                    Ok((Next::Unload(w), ctx)) => {
                        let name = s.name(&target);
                        s.sleep(target, ctx);
                        say!("unloaded {name} on request");
                        send_unload_reply(w, Some(&name));
                    }
                    Ok(_) => return Ok(()),
                    // The load for a chat request failed (after `--auto-unload` another program may hold the VRAM now):
                    // the chat that asked for it gets the error. The next chat loads the model that was there before
                    // (the one `--auto-unload` freed, or the one the request replaced); with none, no model is loaded.
                    Err(e) if w.is_none() && s.parked.lock().unwrap().is_some() => {
                        say!("loading {}: {e:#}", p.display());
                        let (mut c, ..) = s.parked.lock().unwrap().take().unwrap();
                        s.waiting.fetch_sub(1, Relaxed);
                        let b = json!({"error": {"message": format!("loading {}: {e:#}", stem(p)), "type": "server_error"}}).to_string();
                        let _ = write!(c, "HTTP/1.1 503 Service Unavailable\r\nRetry-After: 10\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&c));
                        let back = s.asleep.lock().unwrap().take();
                        match back { Some((a, ctx)) => s.sleep(a, ctx), None => s.stats.lock().unwrap().unload(None) }
                    }
                    Err(e) if w.is_none() => return Err(e),
                    Err(e) => {
                        engine = old;
                        rusting_strata::CTX.store(old_ctx, Relaxed);
                        // SAFETY: between loads, after the failed load attempt has dropped.
                        match old_ds_devices {
                            Some(v) => unsafe { std::env::set_var("STRATA_DS_DEVICES", v) },
                            None => unsafe { std::env::remove_var("STRATA_DS_DEVICES") },
                        }
                        let _ = engine.own_margin();
                        let _ = engine.vision_gpu();
                        {
                            let mut st = s.stats.lock().unwrap();
                            st.unload(None);
                            if vram_short(&e) { st.last_error = Some("out of memory"); }
                        }
                        say!("loading {}: {e:#}", p.display());
                        let b = json!({"error": {"message": format!("{e:#}"), "type": "server_error"}}).to_string();
                        let mut w = w.unwrap(); let _ = write!(w, "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&w));
                    }
                }
            }
        }
    }
    Ok(())
}

/// `n` tokens of varied prose, repeated: the prefill prompt for `bench` and `calibrate`.
/// `bench --prompt-file`: the text `prose` repeats instead of its paragraph.
static BENCH_TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();

fn prose(tok: &Tokenizer, n: usize) -> anyhow::Result<Vec<u32>> {
    if let Some(text) = BENCH_TEXT.get() {
        let mut ids = tok.encode(text)?;
        anyhow::ensure!(!ids.is_empty(), "--prompt-file gives no tokens");
        while ids.len() < n { ids.extend_from_within(..); }
        ids.truncate(n);
        return Ok(ids);
    }
    let text = "The river town woke before dawn. Fishermen checked their nets, bakers lit ovens, and a clockmaker \
        argued with his apprentice about gears, tides and the price of brass. In 1874 the bridge washed away; \
        the council voted 7 to 5 to rebuild it in stone. ";
    let ids: Vec<u32> = tok.encode(&text.repeat(n / 20 + 1))?.into_iter().take(n).collect();
    anyhow::ensure!(ids.len() == n, "prose prompt too short");
    Ok(ids)
}

/// Expert-cache counters for a DeepSeek/GLM bench run. `tensors_per_expert` is 3 (gate, up, down).
fn big_expert_stats(layers: usize, n_expert: usize) -> Option<ExpertStats> {
    let (_backend, resident, _bytes) = rusting_strata::deepseek::mat::dev_info()?;
    let l = &rusting_strata::deepseek::mat::EX_LOOKUPS;
    Some(ExpertStats {
        hits: l[0].swap(0, Relaxed) as usize,
        misses: l[1].swap(0, Relaxed) as usize,
        swaps: 0,
        resident,
        total: 3 * layers * n_expert,
        bytes_per_token: 0,
        cached: true,
        all_fast: false,
    })
}

fn write_bench_json(path: Option<PathBuf>, meta: &BenchMeta, results: &[BenchResult], expert: Option<&ExpertStats>) -> anyhow::Result<()> {
    let Some(path) = path else { return Ok(()) };
    let unix_time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let record = bench_record(meta, results, expert, unix_time);
    let mut line = serde_json::to_string(&record)?;
    line.push('\n');
    std::fs::write(&path, line).with_context(|| format!("writing the JSON record to {}", path.display()))?;
    Ok(())
}

fn decode_greedy_big(m: &mut dyn FnMut(u32) -> anyhow::Result<Vec<f32>>, logits: Vec<f32>, eos: &[u32], tg: usize) -> anyhow::Result<usize> {
    let mut logits = logits;
    let mut n = 0;
    for i in 0..tg {
        let next = ops::argmax(&logits) as u32;
        if eos.contains(&next) { break; }
        n += 1;
        if i + 1 < tg { logits = m(next)?; }
    }
    Ok(n)
}

/// `strata bench` for DeepSeek-V4.1 (token-at-a-time reference forward, GPU matvecs when enabled).
fn bench_deepseek(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    rusting_strata::deepseek::chat::ds_defaults();
    engine.ds_threads();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::deepseek::forward::DsModel::new(g)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = decode_greedy_big(&mut |t| Ok(m.step(t)), logits, &eos, tg)?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        chunk: 1,
        kv: if engine.kv == "auto" { "f16" } else { &engine.kv },
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// What a forward outside the main engine returned: most cannot fail, NemoChonk's can run out of room on the card.
trait Ran { type T; fn ran(self) -> anyhow::Result<Self::T>; }
impl Ran for Vec<f32> { type T = Self; fn ran(self) -> anyhow::Result<Self> { Ok(self) } }
impl Ran for usize { type T = Self; fn ran(self) -> anyhow::Result<Self> { Ok(self) } }
impl<T> Ran for anyhow::Result<T> { type T = T; fn ran(self) -> Self { self } }

/// `strata bench` for a token-by-token forward (GPU matvecs when enabled); `$decode` runs the greedy tokens and
/// returns their count (`step` after step by default).
macro_rules! bench_tokenwise {
    ($name:ident, $model:ty) => {
        bench_tokenwise!($name, $model, |m: &mut $model, logits: Vec<f32>, eos: &[u32], tg: usize| decode_greedy_big(&mut |t| m.step(t).ran(), logits, eos, tg), 0);
    };
    ($name:ident, $model:ty, $decode:expr, $mtp:expr) => {
fn $name(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    rusting_strata::deepseek::chat::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = <$model>::new(g)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?).ran()?; }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids).ran()?;
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = ($decode)(&mut m, logits, &eos, tg).ran()?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        chunk: 1,
        kv: if engine.kv == "auto" { "f16" } else { &engine.kv },
        mtp: $mtp,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}
    };
}
bench_tokenwise!(bench_hy4, rusting_strata::hy4::forward::Hy4Model);
bench_tokenwise!(bench_cascade, rusting_strata::cascade::Cascade);
bench_tokenwise!(bench_kolibri, rusting_strata::kolibri::forward::KolibriModel);
/// `strata bench` for NemoChonk: with `--mtp` or `--mtp-model` the decode drafts with the head, and the drafts accepted are printed
/// after each prompt length.
fn bench_nemochonk(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    use rusting_strata::nemochonk::{chat, forward::NemoModel};
    rusting_strata::deepseek::chat::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let aux = open_mtp_gguf(engine.nemo_head_path())?;
    let mut m = NemoModel::new(g)?;
    let head = engine.nemo_head(g, &aux);
    if let Some(h) = head { m.attach_mtp(h)?; }
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first (page cache cold is load time, not prefill speed).
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?)?; }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        let d0 = m.drafts();
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids)?;
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = chat::decode_greedy(&mut m, logits, &eos, tg)?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        let d1 = m.drafts();
        let acc = if d1.0 > d0.0 { format!(" | drafts accepted {}/{}", d1.1 - d0.1, d1.0 - d0.0) } else { String::new() };
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s{acc}", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend, backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model, ctx: engine.ctx, chunk: 1, kv: &engine.kv, mtp: usize::from(head.is_some()), tg, reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}
bench_tokenwise!(bench_gigachat4, rusting_strata::gigachat4::forward::GigaChat4Model, |m: &mut rusting_strata::gigachat4::forward::GigaChat4Model, logits: Vec<f32>, eos: &[u32], tg: usize| {
    let mut k = 0;
    m.drafts = (0, 0);
    rusting_strata::gigachat4::chat::greedy_run(m, &mut None, logits, eos, tg, |_| { k += 1; true });
    if m.drafts.0 > 0 { say!("MTP drafts accepted {}/{}", m.drafts.1, m.drafts.0); }
    k
}, rusting_strata::gigachat4::MTP.load(std::sync::atomic::Ordering::Relaxed) as usize);
bench_tokenwise!(bench_raon, rusting_strata::raon::forward::RaonModel);

/// `strata bench` for Muse Glimmer, reporting placement diagnostics and output fingerprints.
fn bench_muse(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    if let Some(n) = engine.threads.or_else(physical_cores) { global_pool(n); }
    rusting_strata::deepseek::chat::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::muse_glimmer::forward::MuseModel::new(g)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    let mut runs = Vec::new();
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let mut out_ids = Vec::with_capacity(tg);
            if tg > 0 {
                let first_id = ops::argmax(&logits) as u32;
                anyhow::ensure!(logits[first_id as usize].is_finite(), "non-finite Muse Glimmer logit during bench");
                out_ids.push(first_id);
                if !eos.contains(&first_id) {
                    let mut cur_id = first_id;
                    for _ in 1..tg {
                        let next_id = if m.head_on_gpu() {
                            m.try_step_greedy(cur_id)?
                        } else {
                            let cur = m.try_step(cur_id)?;
                            let id = ops::argmax(&cur) as u32;
                            anyhow::ensure!(cur[id as usize].is_finite(), "non-finite Muse Glimmer logit during bench");
                            id
                        };
                        out_ids.push(next_id);
                        if eos.contains(&next_id) { break; }
                        cur_id = next_id;
                    }
                }
            }
            d.push(out_ids.len() as f64 / t.elapsed().as_secs_f64());
            if json_out.is_some() {
                let hash = |ts: &[u32]| {
                    let bytes: Vec<_> = ts.iter().flat_map(|t| t.to_le_bytes()).collect();
                    format!("{:016x}", rusting_strata::gguf::fnv1a64(&bytes))
                };
                runs.push(json!({"pp": n, "prompt_fnv1a64": hash(&ids), "generated": out_ids.len(),
                    "output_fnv1a64": hash(&out_ids), "prefill_tok_s": p.last(), "decode_tok_s": d.last()}));
            }
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    if let Some(diag) = m.placement_diagnostics() {
        if engine.placement_diag || std::env::var("STRATA_PLACEMENT_DIAG").as_deref() == Ok("1") {
            say!("{}", diag.summary_line());
        } else {
            detail!("{}", diag.summary_line());
        }
    }
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    if let Some(path) = json_out {
        let meta = BenchMeta {
            backend,
            backend_arg: engine.backend.as_deref(),
            device: if backend == "cpu" { &[] } else { &engine.device },
            model,
            ctx: engine.ctx,
            chunk: engine.chunk(),
            kv: if engine.kv == "auto" { "f16" } else { &engine.kv },
            mtp: 0,
            tg,
            reps,
        };
        let unix_time = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_secs());
        let mut record = bench_record(&meta, &results, None, unix_time);
        record["runs"] = json!(runs);
        if let Some(diag) = m.placement_diagnostics() {
            record["layer_placement"] = diag.to_json();
        }
        let mut line = serde_json::to_string(&record)?;
        line.push('\n');
        std::fs::write(&path, line).with_context(|| format!("writing the JSON record to {}", path.display()))?;
    }
    Ok(())
}

fn gemma_bench_backend(resident: Option<&'static str>, shared: impl FnOnce() -> Option<&'static str>) -> &'static str {
    resident.or_else(shared).unwrap_or("cpu")
}

/// `strata bench` for Gemma 4, with the `gpu_defaults` of its generate and chat paths.
fn bench_gemma4(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    // Use the engine's own defaults so the bench measures the same configuration as chat and generate.
    rusting_strata::gemma4::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let aux_g = open_mtp_gguf(engine.g4_mtp_path())?;
    let mut m = rusting_strata::gemma4::forward::Gemma4Model::with_mtp(g, engine.g4_mtp(&aux_g))?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        let d0 = m.drafts();
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let mut k = 0;
            rusting_strata::gemma4::greedy_run(&mut m, &mut None, logits, &eos, tg, &mut |_| { k += 1; true });
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        let d1 = m.drafts();
        let acc = if d1.0 > d0.0 { format!(" | drafts accepted {}/{}", d1.1 - d0.1, d1.0 - d0.0) } else { String::new() };
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s{acc}", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert);
    let backend = gemma_bench_backend(m.resident_backend(), || rusting_strata::deepseek::mat::dev_info().map(|d| d.0));
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        // The chunk bench_sample applied through STRATA_G4_CHUNK, not the old token-at-a-time placeholder.
        chunk: gemma_bench_chunk(std::env::var("STRATA_G4_CHUNK").ok().as_deref()),
        kv: if engine.kv == "auto" { "f16" } else { &engine.kv },
        mtp: m.mtp(),
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// The Gemma 4 prefill chunk used by this process; 256 is the engine's default.
fn gemma_bench_chunk(v: Option<&str>) -> usize {
    v.and_then(|s| s.parse().ok()).unwrap_or(256)
}

/// `strata bench` for Inkling 2 (uses GPU argmax decode, plus `--draft-model` DSpark / `--spec-type` context lookup).
fn bench_inkling2(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    // The same defaults `chat`, `generate` and `serve` set: without them the plain weights spread over both cards,
    // `Device::new` refuses the second one and the whole benchmark runs the host path (about a fifth of the speed).
    rusting_strata::inkling2::chat::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let max_ctx = engine.ctx.max(pp.iter().copied().max().unwrap_or(0) + tg + 64);
    let opts = rusting_strata::inkling2::chat::Inkling2Opts {
        max_ctx,
        draft_model: engine.draft_model.clone(),
        ngram_cfg: engine.ngram_config()?,
        ..Default::default()
    };
    let mut m = opts.build_model(g, &tok)?;
    let eos = tok.eos_ids();
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let mut next = ops::argmax(&logits) as u32;
            let mut pending = std::collections::VecDeque::<u32>::new();
            let mut k = 0;
            for i in 0..tg {
                if eos.contains(&next) { break; }
                k += 1;
                if i + 1 < tg {
                    if let Some(t) = pending.pop_front() {
                        next = t;
                    } else if m.has_spec() {
                        let rem = tg - (i + 1);
                        pending.extend(m.spec_step_argmax(next, rem, &eos));
                        next = pending.pop_front().unwrap();
                    } else {
                        next = m.step_argmax(next);
                    }
                }
            }
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    if m.drafts.0 > 0 {
        say!("speculative drafts accepted {}/{} ({:.1}%)", m.drafts.1, m.drafts.0, 100.0 * m.drafts.1 as f64 / m.drafts.0 as f64);
    }
    // A layer whose experts are one slab on a card makes no expert-cache lookups, so its tensors count as resident here;
    // the hit rate is that of the cache alone (with every layer in slabs there is no lookup, and it says 100%).
    let expert = big_expert_stats(m.cfg.n_layer, m.cfg.n_expert).map(|mut e| {
        e.resident = (e.resident + 3 * m.slab_layers() * m.cfg.n_expert).min(e.total);
        e
    });
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        chunk: 1,
        kv: if engine.kv == "auto" { "f16" } else { &engine.kv },
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// `strata bench` for GLM-5.3-Flash (chunked reference forward, GPU matvecs when enabled).
fn bench_glm(g: &Gguf, model: &Path, pp: &[usize], tg: usize, reps: usize, json_out: Option<PathBuf>, engine: &mut Engine) -> anyhow::Result<()> {
    rusting_strata::glm::gpu_defaults();
    let tok = Tokenizer::from_gguf(g)?;
    let mut m = rusting_strata::glm::forward::GlmModel::new(g)?;
    let eos = tok.eos_ids();
    let chunk = std::env::var("STRATA_GLM_CHUNK").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
    let mut results = Vec::with_capacity(pp.len());
    // One untimed prefill first, as llama-bench does: the first run reads the experts off disk (page cache cold),
    // which is load time, not prefill speed.
    if let Some(&n) = pp.first() { m.reset(); m.prefill(&prose(&tok, n)?); }
    for &n in pp {
        let ids = prose(&tok, n)?;
        let (mut p, mut d) = (Vec::new(), Vec::new());
        for _ in 0..reps {
            m.reset();
            let t = Instant::now();
            let logits = m.prefill(&ids);
            p.push(n as f64 / t.elapsed().as_secs_f64());
            let t = Instant::now();
            let k = decode_greedy_big(&mut |t| Ok(m.step(t)), logits, &eos, tg)?;
            d.push(k as f64 / t.elapsed().as_secs_f64());
        }
        let (prefill, decode_stat) = (Stat::of(&p), Stat::of(&d));
        println!("pp {n:6}: prefill {} tok/s | tg {tg}: decode {} tok/s", prefill.text(), decode_stat.text());
        results.push(BenchResult { pp: n, prefill, decode: decode_stat, bytes_per_token: 0, decode_median: 0.0 });
    }
    let expert = big_expert_stats(m.cfg.n_layer.saturating_sub(m.cfg.n_dense), m.cfg.n_expert);
    let backend = rusting_strata::deepseek::mat::dev_info().map_or("cpu", |i| i.0);
    let meta = BenchMeta {
        backend,
        backend_arg: engine.backend.as_deref(),
        device: if backend == "cpu" { &[] } else { &engine.device },
        model,
        ctx: engine.ctx,
        chunk,
        kv: if engine.kv == "auto" { "f16" } else { &engine.kv },
        mtp: 0,
        tg,
        reps,
    };
    write_bench_json(json_out, &meta, &results, expert.as_ref())
}

/// Settings shared by the v2 calibration workflow and its `spec` subcommand.
#[derive(Clone, Debug)]
struct CalibSettings {
    model: PathBuf,
    backend: Option<String>,
    device: Vec<usize>,
    vram_margin: Vec<String>,
    kv: String,
    /// More flags for every measurement ([`CalibSetup::args`]).
    extra: Vec<String>,
    /// (flag, path): an MTP head or a draft model used for every measurement.
    aux: Option<(&'static str, PathBuf)>,
    ctx: usize,
    samples: usize,
    reps: usize,
    warmup: usize,
    pp: Vec<usize>,
    tg: usize,
    chunk_values: Vec<usize>,
    /// The default chunk failed its baseline (a small card cannot hold its prefill buffer, and a `--chunk` given on
    /// the command line is not halved the way the default is): the smaller chunks cannot tie it and are searched.
    small_chunks: bool,
    tasks: Vec<String>,
    seed: u64,
    dry_run: bool,
    timeout: u64,
    minutes: u64,
    out: Option<PathBuf>,
    /// Only used by the `spec` subcommand.
    spec_types: Vec<String>,
    draft_max: Vec<usize>,
    ngram_n: Vec<usize>,
    mtp_values: Vec<usize>,
    /// CPU-thread counts the pass after the main search measures (empty: no pass). See [`thread_candidates`].
    threads_values: Vec<usize>,
    /// Whether dense weight streaming calibration is active.
    dense_stream: bool,
    /// Fixed resident layer count (`--resident-layers N`), if pinned.
    resident_layers: Option<usize>,
    /// Resident layer counts to search (auto-derived from VRAM budget when empty and `resident_layers` is `None`).
    resident_layers_values: Vec<usize>,
    /// Pinned streaming mode (`--weight-stream sync|async`), if given.
    weight_stream: Option<WeightStreamMode>,
    /// Valid `WeightStreamConfig` candidates indexed by the `stream_cfg` knob.
    stream_configs: Vec<WeightStreamConfig>,
}

impl CalibSettings {
    fn new(model: PathBuf) -> Self {
        Self {
            model, backend: None, device: vec![0], vram_margin: vec![], kv: "f16".into(), extra: vec![],
            aux: None, ctx: 4096, samples: 24, reps: 2, warmup: 0, pp: vec![128, 512, 2048], tg: 64,
            chunk_values: vec![256, 512, 1024, 2048, 4096], small_chunks: false, tasks: vec!["prose".into()],
            seed: 1, dry_run: false, timeout: 0, minutes: 30, out: None,
            spec_types: vec![], draft_max: vec![], ngram_n: vec![], mtp_values: vec![], threads_values: vec![],
            dense_stream: false, resident_layers: None, resident_layers_values: vec![], weight_stream: None,
            stream_configs: vec![],
        }
    }
}

fn calib_work_dir() -> anyhow::Result<PathBuf> {
    let d = rusting_strata::expert_cache::cache_dir().join("calibrate");
    std::fs::create_dir_all(&d)?;
    Ok(d)
}

static CALIB_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Built-in calibrate texts: real files long enough that 2048 prompt tokens do not repeat. A short paragraph
/// repeated to length made n-gram and MTP drafts hit almost every time, so speculative decode looked faster than in
/// real chats. `coding` is real code: it repeats punctuation and identifiers, which changes both n-gram acceptance
/// and the prefill cost.
const CALIB_PROSE: &str = include_str!("../docs/USAGE.md");
const CALIB_CODE: &str = include_str!("calibrate.rs");

/// Resolve a task label to a prompt file.
fn calib_prompt(task: &str, dir: &Path) -> anyhow::Result<Option<PathBuf>> {
    match task {
        "prose" | "coding" => {
            let p = dir.join(format!("task-{task}.txt"));
            std::fs::write(&p, if task == "prose" { CALIB_PROSE } else { CALIB_CODE })?;
            Ok(Some(p))
        }
        t if t.starts_with("user:") => {
            let p = PathBuf::from(&t[5..]);
            anyhow::ensure!(p.is_file(), "task prompt file {} does not exist", p.display());
            Ok(Some(p))
        }
        other => anyhow::bail!("unknown task {other:?} (expected prose, coding or user:PATH)"),
    }
}

struct BenchSample {
    measurements: Vec<Measurement>,
    backend: String,
}

struct CappedOutput {
    status: std::process::ExitStatus,
    stdout: String,
    stderr: String,
}

/// Run a child with a time limit. Output goes to files rather than pipes: polling a piped child without draining
/// it can deadlock once the pipe fills, and a bench failure prints a stack trace and a usage block.
fn run_capped(mut c: Command, secs: u64, dir: &Path, id: usize) -> anyhow::Result<CappedOutput> {
    let out = dir.join(format!("calib-{id}-out.txt"));
    let err = dir.join(format!("calib-{id}-err.txt"));
    c.stdout(Stdio::from(std::fs::File::create(&out)?)).stderr(Stdio::from(std::fs::File::create(&err)?));
    let mut child = c.spawn()?;
    if secs > 0 {
        let deadline = Instant::now() + Duration::from_secs(secs);
        loop {
            if child.try_wait()?.is_some() { break; }
            if Instant::now() >= deadline {
                let _ = child.kill();
                let _ = child.wait(); // reap the child before returning the error
                let _ = std::fs::remove_file(&out);
                let _ = std::fs::remove_file(&err);
                anyhow::bail!("sample timed out after {secs}s");
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    }
    let status = child.wait()?;
    let stdout = std::fs::read_to_string(&out).unwrap_or_default();
    let stderr = std::fs::read_to_string(&err).unwrap_or_default();
    let _ = std::fs::remove_file(&out);
    let _ = std::fs::remove_file(&err);
    Ok(CappedOutput { status, stdout, stderr })
}

/// Draft counts are in the main engine's bench JSON; the arch-specific benchners print them. Accept both.
fn parse_drafts(v: &serde_json::Value, stdout: &str) -> (usize, usize) {
    let made = v["drafts"]["made"].as_u64();
    let accepted = v["drafts"]["accepted"].as_u64();
    if let (Some(a), Some(b)) = (made, accepted) { return (a as usize, b as usize); }
    if let Some(pos) = stdout.find("drafts accepted ") {
        let rest = &stdout[pos + "drafts accepted ".len()..];
        if let Some(tok) = rest.split_whitespace().next() {
            let mut it = tok.split('/');
            if let (Some(a), Some(b)) = (it.next(), it.next()) {
                if let (Ok(accepted), Ok(made)) = (a.parse::<usize>(), b.parse::<usize>()) {
                    return (made, accepted);
                }
            }
        }
    }
    (0, 0)
}

/// Build the `bench` child-process argument vector for one calibration measurement sample.
fn bench_sample_args(s: &CalibSettings, knobs: &Knobs, pps: &[usize], reps: usize, json: &Path, prompt: Option<&Path>) -> Vec<std::ffi::OsString> {
    let ds = s.dense_stream_active();
    let chunk = knobs.i("chunk").unwrap_or(if ds { 32 } else { 4096 });
    let short = knobs.i("short").unwrap_or(if ds { 2 } else { 32 });
    // In a spec sweep the mtp knob holds an index into --mtp; in the main search it is the value itself.
    let mtp = if s.mtp_values.is_empty() { knobs.i("mtp").unwrap_or(0) }
              else { s.mtp_values[knobs.i("mtp").unwrap_or(0).min(s.mtp_values.len() - 1)] };
    let mut args: Vec<std::ffi::OsString> = vec![
        "bench".into(),
        "--model".into(), s.model.as_os_str().to_os_string(),
        "--gpu".into(),
        "--pp".into(), pps.iter().map(|n| n.to_string()).collect::<Vec<_>>().join(",").into(),
        "--tg".into(), s.tg.to_string().into(),
        "--reps".into(), reps.to_string().into(),
        "--ctx".into(), s.ctx.to_string().into(),
        "--kv".into(), s.kv.clone().into(),
        "--chunk".into(), chunk.to_string().into(),
        "--mtp".into(), mtp.to_string().into(),
        "--short".into(), short.to_string().into(),
        "--device".into(), s.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",").into(),
        "--json-out".into(), json.as_os_str().to_os_string(),
    ];
    args.extend(s.extra.iter().map(std::ffi::OsString::from));
    if let Some(b) = &s.backend { args.extend(["--backend".into(), b.clone().into()]); }
    if let Some(t) = knobs.i("threads").filter(|&t| t > 0) { args.extend(["--threads".into(), t.to_string().into()]); }
    if let Some((flag, p)) = &s.aux { args.extend([(*flag).into(), p.as_os_str().to_os_string()]); }
    if let Some(p) = prompt { args.extend(["--prompt-file".into(), p.as_os_str().to_os_string()]); }
    if !s.vram_margin.is_empty() { args.extend(["--vram-margin".into(), s.vram_margin.join(",").into()]); }
    s.append_stream_bench_args(knobs, &mut args);
    if !s.spec_types.is_empty() {
        let ti = knobs.i("spec_type").unwrap_or(0).min(s.spec_types.len() - 1);
        let di = knobs.i("draft_max").unwrap_or(0).min(s.draft_max.len() - 1);
        let ni = knobs.i("ngram_n").unwrap_or(0).min(s.ngram_n.len() - 1);
        args.extend([
            "--spec-type".into(), s.spec_types[ti].clone().into(),
            "--spec-draft-n-max".into(), s.draft_max[di].to_string().into(),
            "--spec-ngram-size-n".into(), s.ngram_n[ni].to_string().into(),
        ]);
    }
    args
}

/// Why a bench child failed, first line first: the sample line prints only that line, and the child's first line is
/// the device banner. Its own `error:` message when it printed one; otherwise how it ended (a kill by the system
/// prints nothing) and the last thing it said.
fn bench_failure(output: &str, status: &str) -> String {
    if let Some(i) = output.rfind("error: ") { return output[i + 7..].trim().to_string(); }
    format!("{status}, last output: {}", output.lines().rev().find(|l| !l.trim().is_empty()).unwrap_or("none"))
}

/// One measurement sample: run `bench` as a child process with the candidate knobs applied, then read its JSON.
/// Using the public bench command as the measurement channel is what makes calibration work with every architecture:
/// there is one code path that times a prompt and a decode, and calibration never duplicates it.
fn bench_sample(s: &CalibSettings, knobs: &Knobs, task: &str, pps: &[usize]) -> anyhow::Result<BenchSample> {
    let dir = calib_work_dir()?;
    let id = CALIB_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let json = dir.join(format!("bench-{}-{id}.json", std::process::id()));
    let prompt = calib_prompt(task, &dir)?;
    let exe = std::env::current_exe().context("finding this executable")?;
    let chunk = knobs.i("chunk").unwrap_or(4096);

    let build = |reps: usize| {
        let mut c = Command::new(&exe);
        c.env("STRATA_CALIB_CHILD", "1");
        c.args(bench_sample_args(s, knobs, pps, reps, &json, prompt.as_deref()));
        // The architectures outside the main engine read their chunk from the environment at prefill time.
        c.env("STRATA_DS_CHUNK", chunk.to_string());
        c.env("STRATA_GLM_CHUNK", chunk.to_string());
        c.env("STRATA_G4_CHUNK", chunk.to_string());
        c.env("STRATA_NEMO_CHUNK", chunk.to_string());
        s.set_stream_bench_env(knobs, &mut c);
        match knobs.i("avx_vnni") {
            Some(0) => { c.env("STRATA_NO_AVXVNNI", "1"); }
            Some(_) => { c.env_remove("STRATA_NO_AVXVNNI"); }
            None => {}
        }
        c
    };
    let run = |reps, seq| -> anyhow::Result<CappedOutput> {
        let out = run_capped(build(reps), s.timeout, &dir, seq)?;
        if out.status.code() == Some(BENCH_GPU_LOST) {
            let _ = std::fs::remove_file(&json);
            let why = bench_failure(&format!("{}{}", out.stdout, out.stderr), &out.status.to_string());
            return Err(anyhow::Error::new(serve::GpuLost).context(format!("calibration stopped after device loss: {why}")));
        }
        Ok(out)
    };
    if s.warmup > 0 { run(1, id)?; }
    let out = run(s.reps, id + 1)?;
    if !out.status.success() {
        let _ = std::fs::remove_file(&json);
        anyhow::bail!("bench failed: {}", bench_failure(&format!("{}{}", out.stdout, out.stderr), &out.status.to_string()));
    }
    let text = std::fs::read_to_string(&json).with_context(|| format!("reading {}", json.display()))?;
    let v: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => { let _ = std::fs::remove_file(&json); return Err(e.into()); }
    };
    if v["schema"] != "strata.bench.v1" {
        let _ = std::fs::remove_file(&json);
        anyhow::bail!("bench wrote an unexpected schema");
    }
    let rows = v["results"].as_array().context("bench JSON has no results")?;
    let (made, accepted) = parse_drafts(&v, &out.stdout);
    let mut ms = Vec::with_capacity(pps.len());
    for &pp in pps {
        let r = rows.iter().find(|r| r["pp"].as_u64() == Some(pp as u64))
            .with_context(|| format!("bench JSON has no pp {pp}"))?;
        let rate = |key: &str| -> anyhow::Result<f64> {
            r[key]["mean"].as_f64().with_context(|| format!("bench JSON pp {pp} has no {key}.mean"))
        };
        ms.push(Measurement {
            prefill_tok_s: rate("prefill_tok_s")?,
            decode_tok_s: rate("decode_tok_s")?,
            drafts_offered: made,
            drafts_accepted: accepted,
        });
    }
    let _ = std::fs::remove_file(&json);
    Ok(BenchSample { measurements: ms, backend: v["backend"].as_str().unwrap_or("cuda").to_string() })
}

/// Group workloads by task, keeping their order, so one sample can benchmark several prompt depths of a corpus in a
/// single child process while different corpora use different `--prompt-file`s.
fn workload_groups(ws: &[Workload]) -> Vec<(String, Vec<(usize, Workload)>)> {
    let mut out: Vec<(String, Vec<(usize, Workload)>)> = Vec::new();
    for (i, w) in ws.iter().enumerate() {
        if let Some(g) = out.iter_mut().find(|g| g.0 == w.task) { g.1.push((i, w.clone())); }
        else { out.push((w.task.clone(), vec![(i, w.clone())])); }
    }
    out
}

fn measure_fn<'a>(s: &'a CalibSettings, backend: &'a RefCell<String>) -> impl FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> + 'a {
    move |knobs, ws| {
        let mut out: Vec<(usize, Measurement)> = Vec::with_capacity(ws.len());
        for (task, group) in workload_groups(ws) {
            let pps: Vec<usize> = group.iter().map(|(_, w)| w.pp).collect();
            let sample = bench_sample(s, knobs, &task, &pps)?;
            if backend.borrow().is_empty() {
                if sample.backend == "vulkan" && s.backend.as_deref().is_none_or(|b| b == "auto") {
                    say!("warning: calibrating Vulkan. For CUDA, run from the serve environment with --backend cuda.");
                }
                *backend.borrow_mut() = sample.backend.clone();
            } else {
                anyhow::ensure!(*backend.borrow() == sample.backend, "calibration backend changed from {} to {}", backend.borrow(), sample.backend);
            }
            for ((i, _), m) in group.into_iter().zip(sample.measurements) { out.push((i, m)); }
        }
        // Restore the caller's workload order: the JSON report indexes both arrays by the same position.
        out.sort_by_key(|(i, _)| *i);
        Ok(out.into_iter().map(|(_, m)| m).collect())
    }
}

/// A failed baseline (typically OOM at the default chunk) must not abort the run: the search can still find a
/// working point. Returning no baseline makes `search` use its neutral fallback for scoring.
fn baseline_samples(r: anyhow::Result<Vec<Measurement>>) -> anyhow::Result<(Vec<Measurement>, Option<String>)> {
    match r {
        Ok(v) => Ok((v, None)),
        Err(e) if serve::gpu_dead(&e) => Err(e),
        Err(e) => Ok((vec![], Some(format!("{e:#}").lines().next().unwrap_or("").to_string()))),
    }
}

/// Whether the model has a draft head: an MTP head in the file, a DFlash/EAGLE3 head, or an auxiliary draft.
fn model_has_mtp(g: &Gguf, aux: bool) -> bool {
    if aux { return true; }
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("");
    let nextn = g.get(&format!("{arch}.nextn_predict_layers")).ok().and_then(|v| v.as_u64()).unwrap_or(0);
    nextn > 0 || g.meta.keys().any(|k| k.starts_with("dflash.") || k.starts_with("eagle3."))
}

/// Whether the file itself holds the tensors of an MTP block; `nextn_predict_layers` alone does not say so.
fn has_nextn_block(g: &Gguf) -> bool { g.tensors.keys().any(|k| k.ends_with(".nextn.eh_proj.weight")) }

/// An MTP head GGUF (`Gguf::is_mtp_head`) next to `model` that fits its architecture and width: `mtp-<model file
/// name>` first, else the only head in the folder. Several heads and none named for the model: none is taken.
fn find_mtp_head(model: &Path, g: &Gguf) -> Option<PathBuf> {
    let arch = g.get("general.architecture").ok()?.as_str()?;
    let key = |h: &Gguf, k: &str| h.get(&format!("{arch}.{k}")).ok().and_then(|v| v.as_u64());
    let fits = |h: &Gguf| h.is_mtp_head() && h.get("general.architecture").ok().and_then(|v| v.as_str()).is_none_or(|a| a == arch)
        && match (key(h, "embedding_length"), key(g, "embedding_length")) { (Some(a), Some(b)) => a == b, _ => true };
    let dir = model.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let mut found: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path())
        .filter(|p| p.file_name() != model.file_name() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("gguf")))
        .filter(|p| Gguf::head(p).is_ok_and(|h| fits(&h)))
        .collect();
    found.sort();
    pick_mtp_head(model, found)
}

/// `find_mtp_head`'s choice among the heads `found` next to `model`.
fn pick_mtp_head(model: &Path, mut found: Vec<PathBuf>) -> Option<PathBuf> {
    let want = format!("mtp-{}", model.file_name()?.to_str()?).to_lowercase();
    match found.iter().position(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.to_lowercase() == want)) {
        Some(i) => Some(found.swap_remove(i)),
        None if found.len() == 1 => found.pop(),
        None => None,
    }
}

/// The prefill chunk an own-forward model runs with: its own `STRATA_*_CHUNK` variable (a calibration sets it), else
/// the default its forward falls back to. `Engine::own_reserve` sizes the room that chunk's prompt scratch needs.
fn own_chunk(arch: &str) -> usize {
    own_chunk_with(arch, |k| std::env::var(k).ok().and_then(|v| v.parse().ok()))
}

fn own_chunk_with(arch: &str, var: impl Fn(&str) -> Option<usize>) -> usize {
    if arch == rusting_strata::cascade::ARCH { return 1; }
    let key = if arch == "glm5-next" { "STRATA_GLM_CHUNK" }
        else if arch == rusting_strata::nemochonk::ARCH { "STRATA_NEMO_CHUNK" }
        else if arch == "gemma4" { "STRATA_G4_CHUNK" }
        else { "STRATA_DS_CHUNK" };
    if let Some(n) = var(key) { return n; }
    // The default each own forward reads when the variable is unset (`forward.rs` of the architecture). Inkling 2's
    // GPU chunk is `device::pf_tokens()` (2048 on one device, 512 on two); its reserve is 0 here either way.
    if arch == "gemma4" || arch == rusting_strata::raon::ARCH || arch == rusting_strata::nemochonk::ARCH || arch == rusting_strata::muse_glimmer::ARCH { 256 }
    else if arch == "glm5-next" || arch == "deepseek41" { 512 }
    else if rusting_strata::inkling2::is_arch(arch) { 2048 }
    else { 1024 }  // Hy4, Kolibri, GigaChat 4
}

/// The chunk a user gets without a calibration file. `None`: the engine prefills one token at a time and reads no
/// chunk at all, so there is no chunk to search and none to write.
fn arch_default_chunk(arch: &str) -> Option<usize> {
    if arch == "gemma4" || arch == rusting_strata::nemochonk::ARCH || arch == rusting_strata::muse_glimmer::ARCH { Some(256) }
    else if arch == "glm5-next" { Some(512) }
    else if arch == rusting_strata::hy4::ARCH || arch == rusting_strata::kolibri::ARCH || arch == rusting_strata::gigachat4::ARCH { Some(1024) }
    else if rusting_strata::inkling2::is_arch(arch) { Some(256) }  // its GPU prefill clamps to 256
    else if arch == "deepseek41" || arch == rusting_strata::cascade::ARCH { None }
    else { Some(4096) }
}

/// The chunk values to search for `arch`, and one line per value dropped or added with the reason; `None` when the
/// engine reads no chunk.
fn chunk_candidates(arch: &str, s: &CalibSettings) -> Option<(Vec<f64>, Vec<String>)> {
    let d = arch_default_chunk(arch)?;
    let p = s.pp.iter().max().copied().unwrap_or(0);
    if s.dense_stream_active() { return Some(calibrate::stream_chunk_candidates(&s.chunk_values, s.ctx, p)); }
    let mut dropped: Vec<(String, Vec<usize>)> = Vec::new();
    let mut added: Vec<String> = Vec::new();
    let mut drop = |c: usize, reason: String| match dropped.iter_mut().find(|(r, _)| *r == reason) {
        Some((_, values)) => if !values.contains(&c) { values.push(c) },
        None => dropped.push((reason, vec![c])),
    };
    let mut chunks: Vec<usize> = Vec::new();
    for &c in &s.chunk_values {
        if chunks.contains(&c) {
            // A repeated value would measure the same point twice.
            continue;
        }
        if c > s.ctx {
            // A chunk larger than the context cannot be used: drop it instead of spending samples on guaranteed failures.
            drop(c, format!("larger than --ctx {}", s.ctx));
        } else if rusting_strata::inkling2::is_arch(arch) && c > 256 {
            // Inkling 2 clamps its GPU chunk to 256: larger values measure the same point under another label.
            drop(c, "Inkling 2 clamps its GPU chunk to 256".to_string());
        } else {
            chunks.push(c);
        }
    }
    // The engine's own default must be in the space; otherwise the baseline would be a point nobody searches.
    if d <= s.ctx && !chunks.contains(&d) {
        chunks.push(d);
        added.push(format!("chunk {d} added: the engine default is the baseline"));
    }
    if d <= s.ctx {
        // A chunk splits only the prompts longer than it: below the default it is searched only when a workload is at
        // least the default long, above it only when one is longer. Otherwise it ties the default on every workload
        // and wins on decode noise, then slows the long prompts nobody measured (#143: 1024 won on pp512 alone).
        chunks.retain(|&c| {
            if c == d || c < d && s.small_chunks || p >= d && (c < d || p > d) { return true; }
            if c < d {
                drop(c, format!("no --pp is {d} or longer, so each ties the default {d} on every prompt"));
            } else {
                drop(c, format!("no --pp is longer than {d}, so each ties the default {d} on every prompt"));
            }
            false
        });
    }
    if chunks.is_empty() {
        let v = s.ctx.min(d);
        chunks.push(v);
        added.push(format!("chunk {v} added: no given value is left to search"));
    }
    chunks.sort_unstable();
    let mut notes: Vec<String> = dropped.into_iter()
        .map(|(reason, values)| format!("chunk {} dropped: {reason}", values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",")))
        .collect();
    notes.extend(added);
    Some((chunks.into_iter().map(|c| c as f64).collect(), notes))
}

/// The CPU-thread counts worth measuring for the expert pool on a machine with `cores` physical cores, ascending; the
/// largest is the engine's own default. The pool spins while it waits for a layer's request, so each core it takes is
/// one the CUDA driver and the serving thread cannot use: on a 6-core machine with experts on the CPU, 3 to 5 threads
/// beat all 6 on decode. Fewer than 3 cores leave nothing to compare.
fn thread_candidates(cores: Option<usize>) -> Vec<usize> {
    let Some(p) = cores.filter(|&p| p >= 3) else { return vec![] };
    let mut v = vec![p, p - 1, p - 2, (p * 3).div_ceil(4), p.div_ceil(2)];
    v.retain(|&n| (2..=p).contains(&n));
    v.sort_unstable();
    v.dedup();
    v
}

/// The thread counts `calibrate` searches: none when the user pinned `--threads` (however it was spelled), else
/// [`thread_candidates`]. A pinned value goes to every measurement through `CalibSetup::args`; there is nothing to search.
fn threads_to_search(pinned: Option<usize>, cores: Option<usize>) -> Vec<usize> {
    if pinned.is_some() { vec![] } else { thread_candidates(cores) }
}

/// The `threads` of a calibration file: this run's winner, or none. A value an earlier run wrote must not outlive a
/// run that did not search it (pinned `--threads`, fewer than 3 cores, another engine): later runs would read it as
/// measured.
fn set_calibrated_threads(v: &mut serde_json::Value, knobs: &Knobs) {
    match knobs.i("threads") {
        Some(t) => v["threads"] = json!(t),
        None => { if let Some(o) = v.as_object_mut() { o.remove("threads"); } }
    }
}

/// The thread count the pass after the search picks: the best candidate other than `all` (every physical core, the
/// engine's own default), when its score beats that of `all` by [`calibrate::MIN_GAIN`]. Else none: all cores stay.
fn pick_threads(scores: &[(usize, f64)], all: usize) -> Option<usize> {
    let base = scores.iter().find(|(t, _)| *t == all).map(|(_, v)| *v).filter(|v| *v > 0.0)?;
    let (t, v) = scores.iter().filter(|(t, _)| *t != all).copied().max_by(|a, b| a.1.total_cmp(&b.1))?;
    (v > base * calibrate::MIN_GAIN).then_some(t)
}

/// The pass after the search: the winner's chunk, MTP count and short threshold held, each thread candidate is
/// measured once on the same workloads (all cores too, in the same conditions as the others). Not part of the search:
/// there the winner is taken as a whole combination, so a thread count riding on a chunk or MTP win would be noise,
/// and the extra knob would take samples from the three that matter. `candidates` ascend, the last is all cores.
fn thread_pass<F>(candidates: &[usize], winner: &Knobs, workloads: &[Workload], baseline: &[Measurement], measure: &mut F) -> anyhow::Result<Option<usize>>
where F: FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> {
    let Some(&all) = candidates.last().filter(|_| candidates.len() > 1) else { return Ok(None) };
    let fallback = baseline.iter().find(|m| m.valid()).cloned().unwrap_or(Measurement { prefill_tok_s: 1.0, decode_tok_s: 1.0, ..Default::default() });
    let mut bases = baseline.to_vec();
    while bases.len() < workloads.len() { bases.push(fallback.clone()); }
    say!("threads: measuring {} with the winner's chunk, mtp and short", candidates.iter().rev().map(|t| t.to_string()).collect::<Vec<_>>().join(", "));
    let mut scores = Vec::new();
    for &t in candidates.iter().rev() {  // all cores first
        let mut k = winner.clone();
        k.set("threads", t as f64);
        let ms = match measure(&k, workloads) {
            Ok(ms) if ms.iter().any(|m| m.valid()) => ms,
            Err(e) if serve::gpu_dead(&e) => return Err(e),
            _ => { say!("threads {t}: no valid measurement"); continue }
        };
        let score = calibrate::aggregate_score(&ms, &bases, &Objective::balanced());
        say!("threads {t}: score {score:.3}");
        scores.push((t, score));
    }
    let picked = pick_threads(&scores, all);
    match picked {
        Some(t) => say!("threads: {t} beats all {all} cores by more than {:.0}%, writing it", (calibrate::MIN_GAIN - 1.0) * 100.0),
        None => say!("threads: no count beats all {all} cores by {:.0}%, leaving it unset", (calibrate::MIN_GAIN - 1.0) * 100.0),
    }
    Ok(picked)
}

/// After the search, measure AVX-VNNI on and off with the winner's other knobs held.
///
/// Skipped when the CPU cannot run the kernels, or when the user already set `STRATA_NO_AVXVNNI`.
/// Returns `Some(1)` for VNNI and `Some(0)` for AVX2. `None` means the pass did not run.
fn avx_vnni_pass<F>(winner: &Knobs, workloads: &[Workload], baseline: &[Measurement], measure: &mut F) -> anyhow::Result<Option<usize>>
where F: FnMut(&Knobs, &[Workload]) -> anyhow::Result<Vec<Measurement>> {
    if !rusting_strata::cpu_moe::avx_vnni_supported() {
        say!("avx_vnni: CPU has no AVX-VNNI K-quant path, skipping");
        return Ok(None);
    }
    if std::env::var_os("STRATA_NO_AVXVNNI").is_some() {
        say!("avx_vnni: STRATA_NO_AVXVNNI is set, leaving the override in place");
        return Ok(None);
    }
    let fallback = baseline.iter().find(|m| m.valid()).cloned().unwrap_or(Measurement { prefill_tok_s: 1.0, decode_tok_s: 1.0, ..Default::default() });
    let mut bases = baseline.to_vec();
    while bases.len() < workloads.len() { bases.push(fallback.clone()); }
    say!("avx_vnni: measuring on, off with the winner's chunk, mtp, short and threads");
    let mut scores = [0.0; 2];
    for on in [1usize, 0] {
        let mut k = winner.clone();
        k.set("avx_vnni", on as f64);
        let ms = match measure(&k, workloads) {
            Ok(ms) if ms.iter().any(|m| m.valid()) => ms,
            Err(e) if serve::gpu_dead(&e) => return Err(e),
            _ => { say!("avx_vnni {on}: no valid measurement"); continue }
        };
        let score = calibrate::aggregate_score(&ms, &bases, &Objective::balanced());
        say!("avx_vnni {on}: score {score:.3}");
        scores[on] = score;
    }
    let picked = pick_avx_vnni(scores[1], scores[0]);
    match picked {
        1 => say!("avx_vnni: keeping VNNI (AVX2 did not beat it by {:.0}%)", (calibrate::MIN_GAIN - 1.0) * 100.0),
        _ => say!("avx_vnni: AVX2 beats VNNI by more than {:.0}%, writing 0", (calibrate::MIN_GAIN - 1.0) * 100.0),
    }
    Ok(Some(picked))
}

/// The search space. Context and KV format are deliberately absent: they are memory choices the user makes, not
/// speed knobs to be silently changed by a calibration. An own-arch model only has its chunk (read from the
/// environment at prefill time); main-engine models also have MTP drafts and the short-prompt threshold.
fn build_space(arch: &str, s: &CalibSettings, has_mtp: bool) -> Vec<KnobSpec> {
    let own = rusting_strata::config::OWN_ARCHS.contains(&arch);
    let mut space = Vec::new();
    if let Some((chunks, _)) = chunk_candidates(arch, s) { space.push(KnobSpec::new("chunk", chunks, false)); }
    if s.dense_stream_active() { s.add_search_knobs(&mut space); return space; }
    if !own {
        let mtp: Vec<f64> = if has_mtp { vec![0.0, 1.0, 2.0, 4.0] } else { vec![0.0] };
        // `short` skips chunked prefill for prompts shorter than the threshold. The old 16/32/64/128 candidates
        // never crossed a workload depth (128/512/2048), so every candidate measured the same timings. One
        // threshold just above each --pp depth flips exactly that depth into the short path; 32 is the default.
        // Depths past 4096 are left out: a 16K prompt on the short path runs token by token for minutes, and its
        // samples used up the time budget without ever winning (issue #168).
        let mut short: Vec<f64> = vec![32.0];
        short.extend(s.pp.iter().filter(|&&pp| pp <= 4096).map(|&pp| pp.saturating_add(1) as f64));
        short.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        short.dedup();
        debug_assert!(short.contains(&32.0));
        space.push(KnobSpec::new("mtp", mtp, false));
        space.push(KnobSpec::new("short", short, false));
    }
    space
}

/// Whether trial `t`'s MTP depth is backed by its measurement. Drafts only speed decode, so a depth must beat the
/// decode of every measured lower depth (0 included: the baseline) by `calibrate::MIN_GAIN`. Otherwise prefill
/// noise or a near tie picks a depth whose drafts do not pay for themselves (mtp 2 almost won with decode 9.7 tok/s
/// against 12.2 without drafts, on a higher prefill reading).
fn mtp_supported(t: &calibrate::Trial, trials: &[calibrate::Trial]) -> bool {
    let depth = |t: &calibrate::Trial| t.knobs.i("mtp").unwrap_or(0);
    let decode = |t: &calibrate::Trial| {
        let v: Vec<f64> = t.measurements.iter().filter(|m| m.valid()).map(|m| m.decode_tok_s).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    };
    let d = depth(t);
    if d == 0 { return true; }
    let Some(own) = decode(t) else { return false };
    trials.iter().filter(|u| u.error.is_none() && u.workloads == t.workloads && depth(u) < d)
        .filter_map(decode).all(|lower| own >= calibrate::MIN_GAIN * lower)
}

/// The best full-matrix trial whose MTP depth its measurement backs; the search's own best when it is backed.
fn backed_best(result: &calibrate::SearchResult) -> Option<calibrate::Trial> {
    if mtp_supported(&result.best, &result.trials) { return None; }
    result.trials.iter().filter(|t| t.error.is_none() && t.workloads == result.best.workloads && mtp_supported(t, &result.trials))
        .max_by(|a, b| a.score.total_cmp(&b.score)).cloned()
}

/// A prompt plus its reply must fit the context the measurement will run at; the old calibrate checked this and the
/// diagnostic is much more useful than a run of failed samples ending in "no successful measurement".
fn check_workload_ctx(s: &CalibSettings) -> anyhow::Result<()> {
    for &pp in &s.pp {
        anyhow::ensure!(pp + s.tg <= s.ctx, "--pp {pp} + --tg {} exceeds --ctx {}; raise --ctx or shorten the workload", s.tg, s.ctx);
    }
    Ok(())
}

/// The baseline must be what a user runs today without a calibration file: the engine's own chunk (4096 for the
/// main engine, 256/512/1024 for Gemma 4/GLM/Hy4 and Kolibri, 256 for Inkling 2, none for DeepSeek), short 32, the physical
/// core count (left to the engine's own default), and no drafts. Not the first point of the search space.
fn baseline_knobs(space: &[KnobSpec], arch: &str) -> Knobs {
    let mut k = Knobs::default();
    let default_chunk = arch_default_chunk(arch).unwrap_or(4096) as f64;
    for s in space {
        let v = match s.name.as_str() {
            "chunk" => default_chunk,
            "short" => 32.0,
            "mtp" => 0.0,
            _ => s.values.first().copied().unwrap_or(0.0),
        };
        k.set(&s.name, if s.values.contains(&v) { v } else { s.values[0] });
    }
    k
}

/// The backend a run will look up: the one the bench child really opened, not the `--backend` request. Without a
/// request CUDA falls back to Vulkan on some machines; writing under "cuda" would make every run miss the file.
/// The request is only a fallback when nothing was measured.
fn calib_backend_name(s: &CalibSettings, measured: &RefCell<String>) -> String {
    let real = measured.borrow().clone();
    if real.is_empty() { s.backend.clone().unwrap_or_else(|| "cuda".into()) } else { real }
}

fn device_names(backend: &str, devices: &[usize]) -> Vec<String> {
    devices.iter().map(|&d| backend::open(Some(backend), d).map(|b| b.device()).unwrap_or_default()).collect()
}

// Older split profiles already carry the full order. A first GPU alone cannot identify a multi-card run.
fn calibration_devices_fit(v: &serde_json::Value, devices: &[usize], names: &[String]) -> bool {
    if names.len() != devices.len() { return false; }
    if devices.len() <= 1 {
        return v["devices"].as_array().is_none_or(|ds| ds.len() <= 1)
            && calibration_fits(v, names.first().map_or("", String::as_str));
    }
    let id = if v["gpus"].is_array() { v } else { &v["split"] };
    names.iter().all(|n| !n.is_empty()) && id["devices"] == json!(devices) && id["gpus"] == json!(names)
}

fn record_devices(v: &mut serde_json::Value, devices: &[usize], names: &[String]) {
    v["gpu"] = json!(names.first().map_or("", String::as_str));
    if devices.len() > 1 {
        v["devices"] = json!(devices);
        v["gpus"] = json!(names);
    }
}

fn write_report(s: &CalibSettings, result: &calibrate::SearchResult) -> anyhow::Result<()> {
    if let Some(out) = &s.out {
        std::fs::create_dir_all(out)?;
        let stem = s.model.file_stem().and_then(|x| x.to_str()).unwrap_or("model");
        let report = out.join(format!("strata-{stem}-calib-report.json"));
        std::fs::write(&report, serde_json::to_string_pretty(result)?)?;
        say!("full benchmark report: {}", report.display());
    }
    Ok(())
}

/// The v2 search does not measure a layer split, so a stale v1 `split` must not survive into the file it rewrites.
fn drop_split(v: &mut serde_json::Value) {
    if let Some(o) = v.as_object_mut() { o.remove("split"); }
}

/// An engine with no tunable knobs (DeepSeek reads no chunk) still gets a file: later runs stop warning and a later
/// `calibrate spec` has somewhere to put its result. Only identity and measured rates are recorded; a stale chunk
/// left by an older file of this name must not survive.
fn write_knobless_calibration(s: &CalibSettings, baseline: &[Measurement], workloads: &[Workload], arch: &str,
                              backend: &str, gpu: &[String]) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let mut v: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    if !calibration_devices_fit(&v, &s.device, gpu) { v = serde_json::Value::Null; }
    drop_split(&mut v);
    let first = baseline.iter().find(|m| m.valid()).cloned().unwrap_or_default();
    v["schema"] = json!(2);
    v["backend"] = json!(backend);
    v["arch"] = json!(arch);
    record_devices(&mut v, &s.device, gpu);
    v["bytes"] = json!(std::fs::metadata(&s.model)?.len());
    v["measured"] = json!({
        "prefill_tok_s": round1(first.prefill_tok_s),
        "decode_tok_s": round1(first.decode_tok_s),
    });
    v["workloads"] = serde_json::to_value(workloads)?;
    if let Some(o) = v.as_object_mut() { for k in ["chunk", "mtp", "short", "threads", "avx_vnni", "best", "search"] { o.remove(k); } }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    Ok(path)
}

fn write_calibration(s: &CalibSettings, result: &calibrate::SearchResult, workloads: &[Workload], arch: &str, backend: &str, gpu: &[String]) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let mut v: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    if !calibration_devices_fit(&v, &s.device, gpu) { v = serde_json::Value::Null; }
    drop_split(&mut v);
    let best = &result.best;
    let first = best.measurements.first().cloned().unwrap_or_default();
    v["schema"] = json!(2);
    v["backend"] = json!(backend);
    v["arch"] = json!(arch);
    v["chunk"] = json!(best.knobs.i("chunk").unwrap_or(4096));
    v["mtp"] = json!(best.knobs.i("mtp").unwrap_or(0));
    v["short"] = json!(best.knobs.i("short").unwrap_or(32));
    set_calibrated_threads(&mut v, &best.knobs);  // read back by `serve`/`bench` as the default for --threads
    set_calibrated_avx_vnni(&mut v, &best.knobs);
    v["ctx"] = json!(s.ctx); // the context the measurement ran at; never a recommendation to apply later
    record_devices(&mut v, &s.device, gpu);
    v["bytes"] = json!(std::fs::metadata(&s.model)?.len());
    v["measured"] = json!({
        "prefill_tok_s": round1(first.prefill_tok_s),
        "decode_tok_s": round1(first.decode_tok_s),
    });
    v["best"] = serde_json::to_value(&best.knobs)?;
    v["search"] = json!({
        "samples_used": result.samples_used,
        "score": round1(result.best.score * 1000.0) / 1000.0,
        "stop_reason": result.stop_reason,
        "elapsed_ms": result.elapsed_ms,
        "seed": result.seed,
    });
    v["workloads"] = serde_json::to_value(workloads)?;
    if let Some(a) = &s.aux { if let Some(name) = a.1.file_name() { v["aux"] = name.to_string_lossy().into(); } }
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

/// Pure merge used by a spec sweep: it must not replace the engine knobs measured by a previous run.
fn merge_spec_calibration(mut old: serde_json::Value, spec: &serde_json::Value, arch: &str, gpu: &str, bytes: u64) -> serde_json::Value {
    old["schema"] = json!(2);
    old["arch"] = json!(arch);
    old["gpu"] = json!(gpu);
    old["bytes"] = json!(bytes);
    old["spec"] = spec.clone();
    old
}

/// A spec sweep only adds its `spec` section: it must not replace the engine knobs measured by a previous run.
fn write_spec_calibration(s: &CalibSettings, result: &calibrate::SearchResult, arch: &str, backend: &str, gpu: &[String], spec: &serde_json::Value) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let old: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let old = if calibration_devices_fit(&old, &s.device, gpu) { old } else { serde_json::Value::Null };
    let mut v = merge_spec_calibration(old, spec, arch, gpu.first().map_or("", String::as_str), std::fs::metadata(&s.model)?.len());
    record_devices(&mut v, &s.device, gpu);
    v["backend"] = json!(backend);
    v["spec_search"] = json!({"samples_used": result.samples_used,
                              "score": round1(result.best.score * 1000.0) / 1000.0,
                              "stop_reason": result.stop_reason, "seed": result.seed});
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

/// The universal calibration workflow. Every supported architecture goes through here; the measurement is delegated
/// to `bench`, so there is no arch-specific timing code to keep in sync.
fn calibrate_v2(s: &CalibSettings) -> anyhow::Result<()> {
    backend::check_devices(s.backend.as_deref(), &s.device)?;  // before the GGUF is read: a bad --device fails here
    check_workload_ctx(s)?;
    let g = Gguf::open(&s.model)?;
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
    let prepared_ds;
    let s = if s.dense_stream_active() {
        prepared_ds = stream_cli::prepare_dense_stream_settings(s, &g, &arch)?;
        &prepared_ds
    } else {
        s
    };
    // The head file next to a model without one is measured too, as `--mtp-model`, the way later runs find it.
    let with_head;
    let s = match (!s.dense_stream_active() && s.aux.is_none() && !model_has_mtp(&g, false)).then(|| find_mtp_head(&s.model, &g)).flatten() {
        Some(p) => { say!("MTP head: {}", p.display()); with_head = CalibSettings { aux: Some(("--mtp-model", p)), ..s.clone() }; &with_head }
        None => s,
    };
    let has_mtp = !s.dense_stream_active() && model_has_mtp(&g, s.aux.is_some());
    let mut space = build_space(&arch, s, has_mtp);
    let tasks: Vec<String> = if s.tasks.is_empty() { vec!["prose".into()] } else { s.tasks.clone() };
    let workloads: Vec<Workload> = tasks.iter().flat_map(|task| {
        s.pp.iter().map(move |&pp| Workload::new(pp, s.tg, task))
    }).collect();
    let mode_tag = if s.dense_stream_active() { " (dense stream)" } else { "" };
    say!("calibrate {arch}{mode_tag}: {} workloads, {}-sample budget, scoring prefill and decode equally", workloads.len(), s.samples);
    // Each sample is a `bench` run of its own on every device given; this process records the device names in order.
    if s.device.len() > 1 { say!("  devices {}", s.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",")); }
    for w in &workloads { say!("  {}", w.label()); }
    let knob_desc = space.iter().map(|k| {
        let vals = s.knob_values_label(k);
        format!("{}=[{vals}]", k.name)
    }).collect::<Vec<_>>().join("  ");
    say!("knobs: {knob_desc}");
    s.log_fixed_stream_settings();
    if rusting_strata::cpu_moe::avx_vnni_supported() && std::env::var_os("STRATA_NO_AVXVNNI").is_none() {
        say!("avx_vnni=[0,1] after the search (0=AVX2, 1=VNNI); not part of the joint knob search");
    }
    if let Some((_, notes)) = chunk_candidates(&arch, s) { for n in notes { say!("  {n}"); } }
    let base_knobs = stream_cli::baseline_knobs_for(&space, &arch, s);
    say!("baseline (current defaults): {}", base_knobs.label());
    if s.dry_run { say!("dry run: no measurements taken"); return Ok(()); }

    let _calibration_live = term::calibration_start(s.samples + 1);
    term::calibration_sample_start("baseline");

    let backend = RefCell::new(String::new());
    let mut measure = measure_fn(s, &backend);
    say!("baseline (current defaults): {}", base_knobs.label());
    let t0 = std::time::Instant::now();
    let (baseline, failed) = baseline_samples(measure(&base_knobs, &workloads))?;
    let (prefill_rate, decode_rate, draft_rates) = calibrate::calibration_rates(&baseline);
    term::calibration_sample_done("baseline", prefill_rate, decode_rate, draft_rates);
    if let Some((p, d)) = prefill_rate.zip(decode_rate) {
        let draft = draft_rates.map_or_else(String::new, |(n, a)| format!(" · draft {:.1}%", a as f64 * 100.0 / n as f64));
        say!("baseline sample rates: prefill {p:.0} tok/s · decode {d:.1} tok/s{draft}");
    }
    let each = t0.elapsed().as_secs_f64();
    let limit = if s.minutes > 0 { format!(", stopping after {} min (--minutes)", s.minutes) } else { String::new() };
    say!("baseline took {each:.0} s; up to {} more samples of about that, {:.0} min{limit}", s.samples, each * s.samples as f64 / 60.0);
    if let Some(e) = &failed {
        say!("warning: baseline failed: {e}");
        let wider = build_space(&arch, &CalibSettings { small_chunks: true, ..s.clone() }, has_mtp);
        if wider.first().map(|k| &k.values) != space.first().map(|k| &k.values) {
            say!("the default chunk did not run, so the smaller chunks are searched too");
            space = wider;
        }
    }
    let backend_name = calib_backend_name(s, &backend);
    let gpu = device_names(&backend_name, &s.device);
    if space.is_empty() {
        let path = write_knobless_calibration(s, &baseline, &workloads, &arch, &backend_name, &gpu)?;
        say!("{arch}: this engine reads no chunk, MTP count or short threshold; nothing to tune");
        say!("written to {}", path.display());
        return Ok(());
    }
    let cfg = SearchConfig { samples: s.samples, coarse: (s.samples / 3).min(8), starts: 3, patience: 2, seed: s.seed,
                             deadline: (s.minutes > 0).then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.minutes * 60)) };
    let mut result = calibrate::search(&space, &workloads, &cfg, &Objective::balanced(), &base_knobs, baseline, &mut measure)?;
    anyhow::ensure!(result.best.error.is_none(), "no successful measurement; calibration not written");
    if let Some(b) = backed_best(&result) {
        say!("{}: its decode does not beat fewer drafts, taking {} instead", result.best.knobs.label(), b.knobs.label());
        result.best = b;
    }
    // The baseline competes at score calibrate::MIN_GAIN, so this only happens when the baseline measurement itself failed. Never
    // write a setting that cannot be shown to beat the defaults.
    if result.best.score < 1.0 {
        say!("best score {:.3} is below today's defaults; keeping the defaults and not writing a calibration", result.best.score);
        return Ok(());
    }
    say!("best {}: score {:.3} vs baseline ({:.1} samples, {}, {:.1}s)", result.best.knobs.label(), result.best.score,
        result.samples_used, result.stop_reason, result.elapsed_ms as f64 / 1000.0);
    if !s.dense_stream_active() && !rusting_strata::config::OWN_ARCHS.contains(&arch.as_str()) {
        if let Some(t) = thread_pass(&s.threads_values, &result.best.knobs, &workloads, &result.baseline, &mut measure)? {
            result.best.knobs.set("threads", t as f64);
        }
        if let Some(on) = avx_vnni_pass(&result.best.knobs, &workloads, &result.baseline, &mut measure)? {
            result.best.knobs.set("avx_vnni", on as f64);
        }
    }
    let path = if s.dense_stream_active() {
        stream_cli::save_calibration(s, &result, &workloads, &arch, &backend_name, gpu.first().context("streaming needs one GPU")?)?
    } else {
        write_calibration(s, &result, &workloads, &arch, &backend_name, &gpu)?
    };
    println!("{}\nwritten to {}", serde_json::to_string_pretty(&serde_json::from_str::<serde_json::Value>(&std::fs::read_to_string(&path)?)?)?, path.display());
    // `--preset`: the tuned values go into it, where later runs read them as flags.
    if let Some((preset, _)) = PRESET.get() {
        let k = &result.best.knobs;
        let set: Vec<(&str, String)> = if s.dense_stream_active() {
            s.stream_preset_keys(k)
        } else {
            ["chunk", "mtp", "short", "threads"].into_iter().filter_map(|n| Some((n, k.i(n)?.to_string()))).collect()
        };
        std::fs::write(preset, set_preset_keys(&std::fs::read_to_string(preset)?, &set))?;
        say!("written to {}: {}", preset.display(), set.iter().map(|(k, v)| format!("{k} = {v}")).collect::<Vec<_>>().join(", "));
    }
    Ok(())
}

/// Every spec knob is stored as an index into the flag's value list: the search only sees small contiguous ranges
/// and `bench_sample` can index the list directly.
fn spec_space(s: &CalibSettings) -> Vec<KnobSpec> {
    vec![
        KnobSpec::new("spec_type", (0..s.spec_types.len()).map(|i| i as f64), false),
        KnobSpec::new("draft_max", (0..s.draft_max.len()).map(|i| i as f64), false),
        KnobSpec::new("ngram_n", (0..s.ngram_n.len()).map(|i| i as f64), false),
        KnobSpec::new("mtp", (0..s.mtp_values.len()).map(|i| i as f64), false),
    ]
}

/// The baseline can only be the current defaults if those defaults are in the candidate lists.
fn ensure_spec_defaults(s: &mut CalibSettings) {
    if !s.spec_types.iter().any(|t| t == "none") { s.spec_types.push("none".into()); }
    if !s.draft_max.contains(&16) { s.draft_max.push(16); }
    if !s.ngram_n.contains(&12) { s.ngram_n.push(12); }
    if !s.mtp_values.contains(&0) { s.mtp_values.push(0); }
}

/// The spec settings a user gets without a calibration file, expressed as indices into the --lists.
fn spec_baseline(s: &CalibSettings) -> Knobs {
    let mut k = Knobs::default();
    k.set("spec_type", s.spec_types.iter().position(|t| t == "none").unwrap_or(0) as f64);
    k.set("draft_max", s.draft_max.iter().position(|&n| n == 16).unwrap_or(0) as f64);
    k.set("ngram_n", s.ngram_n.iter().position(|&n| n == 12).unwrap_or(0) as f64);
    k.set("mtp", s.mtp_values.iter().position(|&n| n == 0).unwrap_or(0) as f64);
    k
}

/// The `spec` subcommand: one task-specific sweep of speculative settings, written under `spec` in the calibration
/// file. It uses the same budgeted search, with each task as its own workload so acceptance can differ by corpus.
fn calibrate_spec(s: &CalibSettings) -> anyhow::Result<()> {
    backend::check_devices(s.backend.as_deref(), &s.device)?;
    check_workload_ctx(s)?;
    let g = Gguf::open(&s.model)?;
    let arch = g.get("general.architecture").ok().and_then(|v| v.as_str()).unwrap_or("unknown").to_string();
    let space = spec_space(s);
    let workloads: Vec<Workload> = s.tasks.iter().map(|t| Workload::new(s.pp[0], s.tg, t)).collect();
    say!("spec sweep {arch}: {} tasks x {} types x {} drafts x {} n-grams x {} mtp", workloads.len(), s.spec_types.len(), s.draft_max.len(), s.ngram_n.len(), s.mtp_values.len());
    if s.dry_run { say!("dry run: no measurements taken"); return Ok(()); }
    let _calibration_live = term::calibration_start(s.samples + 1);
    term::calibration_sample_start("baseline");
    let backend = RefCell::new(String::new());
    let mut measure = measure_fn(s, &backend);
    let base = spec_baseline(s);
    let (baseline, failed) = baseline_samples(measure(&base, &workloads))?;
    let (prefill_rate, decode_rate, draft_rates) = calibrate::calibration_rates(&baseline);
    term::calibration_sample_done("baseline", prefill_rate, decode_rate, draft_rates);
    if let Some((p, d)) = prefill_rate.zip(decode_rate) {
        let draft = draft_rates.map_or_else(String::new, |(n, a)| format!(" · draft {:.1}%", a as f64 * 100.0 / n as f64));
        say!("baseline sample rates: prefill {p:.0} tok/s · decode {d:.1} tok/s{draft}");
    }
    if let Some(e) = &failed { say!("warning: baseline failed: {e}"); }
    say!("baseline (current defaults): {}", base.label());
    let cfg = SearchConfig { samples: s.samples, coarse: (s.samples / 3).min(8), starts: 3, patience: 2, seed: s.seed,
                             deadline: (s.minutes > 0).then(|| std::time::Instant::now() + std::time::Duration::from_secs(s.minutes * 60)) };
    let result = calibrate::search(&space, &workloads, &cfg, &Objective::balanced(), &base, baseline, &mut measure)?;
    anyhow::ensure!(result.best.error.is_none(), "no successful spec measurement; calibration not written");
    if result.best.score < 1.0 {
        say!("best spec score {:.3} is below today's defaults; keeping the defaults and not writing a spec section", result.best.score);
        return Ok(());
    }
    let idx = |name: &str, len: usize| result.best.knobs.i(name).unwrap_or(0).min(len.saturating_sub(1));
    let mut spec = serde_json::Map::new();
    for (i, w) in workloads.iter().enumerate() {
        let m = result.best.measurements.get(i).cloned().unwrap_or_default();
        let share = if m.drafts_offered > 0 { round1(10000.0 * m.drafts_accepted as f64 / m.drafts_offered as f64) / 100.0 } else { 0.0 };
        spec.insert(w.task.clone(), json!({
            "spec_type": s.spec_types[idx("spec_type", s.spec_types.len())],
            "draft_max": s.draft_max[idx("draft_max", s.draft_max.len())],
            "ngram_n": s.ngram_n[idx("ngram_n", s.ngram_n.len())],
            "mtp": s.mtp_values[idx("mtp", s.mtp_values.len())],
            "decode_tok_s": round1(m.decode_tok_s),
            "acceptance_pct": share,
        }));
    }
    let backend_name = calib_backend_name(s, &backend);
    let path = write_spec_calibration(s, &result, &arch, &backend_name, &device_names(&backend_name, &s.device), &serde_json::Value::Object(spec))?;
    say!("spec sweep written to {}", path.display());
    Ok(())
}

/// Build the v2 calibration settings for the chat page's calibrate button from `serve`'s current `Engine`.
fn serve_calib_settings(model: &Path, engine: &Engine, margins_mb: &[usize]) -> CalibSettings {
    let mut s = CalibSettings::new(model.to_path_buf());
    s.aux = engine.calib_aux();
    s.ctx = engine.ctx;
    s.kv = if engine.kv == "auto" { "f16".into() } else { engine.kv.clone() };
    s.extra = engine.calib_setup().args();
    s.backend = engine.backend.clone();
    s.device = engine.device.clone();
    s.vram_margin = margins_mb.iter().map(usize::to_string).collect();
    s.samples = 12;
    s.pp = vec![512];
    s.apply_serve_stream_options(engine);
    s
}

/// Calibrate triggered by the chat page's calibrate button, forwarding the server's active KV and setup options.
fn calibrate(model: &Path, engine: &Engine, margins_mb: &[usize]) -> anyhow::Result<()> {
    calibrate_v2(&serve_calib_settings(model, engine, margins_mb))
}



/// Keep the EOS only when decode stopped on it. A later draft may also contain
/// EOS after a length limit or a stop string, past text the caller saw.
fn reply_keep_len(fed: &[u32], out_len: usize, fed_eos: bool, ends_ws: impl Fn(&[u32]) -> anyhow::Result<bool>) -> anyhow::Result<usize> {
    if fed_eos { return Ok(out_len + 1); }
    let mut k = out_len.min(fed.len());
    while k > 0 && ends_ws(&fed[..k])? { k -= 1; }
    Ok(k)
}

/// Forced close-think string for `--thinking-budget`: bare `</think>` for templates without surrounding newlines
/// (Qwen4), or `</think>\n\n` / `\n</think>\n\n` for newline-delimited templates (Qwen3.6 / Xml).
fn think_close_str(close_nl: bool, tail: &str) -> &'static str {
    if !close_nl { "</think>" } else if tail.ends_with('\n') { "</think>\n\n" } else { "\n</think>\n\n" }
}

/// Decoding of up to `n` tokens after `logits`; `emit` gets each new complete piece of text and returns true to stop.
/// When `think_cap` is `Some((start_open, budget, close_nl))` with `budget > 0`, forces `</think>\n\n` (when `close_nl`)
/// or bare `</think>` (Qwen4, where `render_qwen4` omits newlines around `</think>`) once `out.len() >= budget`
/// while still inside a `<think>` block. The close must match the next turn’s rendered history.
/// Returns the tokens and whether an end-of-turn token or `emit` stopped it.
fn decode(r: &mut Runner, tok: &Tokenizer, mtp: bool, smp: &mut Sampler, logits: Vec<f32>, n: usize,
          think_cap: Option<(bool, usize, bool)>,
          emit: &mut dyn FnMut(&str) -> anyhow::Result<bool>) -> anyhow::Result<(Vec<u32>, bool)> {
    decode_from(&mut Decode::Regular(r), tok, mtp, smp, logits, n, think_cap, emit)
}

// Packed history supports single-token steps only. The ordinary sampler, stop
// handling, streaming and thinking budget still run through the same loop.
enum Decode<'a, 'm> {
    Regular(&'a mut Runner<'m>),
    Packed(&'a mut dyn FnMut(u32) -> anyhow::Result<Vec<f32>>),
}
impl Decode<'_, '_> {
    fn step(&mut self, token: u32) -> anyhow::Result<Vec<f32>> {
        match self { Self::Regular(r) => r.step(token), Self::Packed(step) => step(token) }
    }
}

fn decode_from(r: &mut Decode, tok: &Tokenizer, mtp: bool, smp: &mut Sampler, mut logits: Vec<f32>, n: usize,
          think_cap: Option<(bool, usize, bool)>,
          emit: &mut dyn FnMut(&str) -> anyhow::Result<bool>) -> anyhow::Result<(Vec<u32>, bool)> {
    let eos = tok.eos_ids();
    // `ahead`: the next token when `spec_step` or `step_greedy` already picked it.
    // `start`: the first token whose text is not emitted yet (the text before it ends on a whole character).
    let (mut out, mut start, mut row, mut ahead, mut stopped) = (Vec::new(), 0, 0, None, false);
    let mut fed_eos = false;
    let mut fed = Vec::new();  // the tokens the GPU model took, for `keep_reply`
    let (mut in_think, budget, close_nl) = think_cap.unwrap_or((false, 0, true));
    let (mut saw_close, mut tail) = (false, String::new());
    // A dynamic temperature follows the think/answer phase even without a budget.
    let base_temp = smp.temp;
    // Restore the request/base temperature even if any error path returns from the body.
    let result = (|| -> anyhow::Result<(Vec<u32>, bool)> {
    let track_think = budget > 0 || smp.think_temp.is_some() || smp.answer_temp.is_some();
    smp.temp = smp.phase_temp(in_think, base_temp);
    // With a logit_bias or grammar every token is picked from the logits here: no speculation, no argmax on the GPU.
    let free = smp.limit.is_none();
    // A token's text out (once it ends on a whole character), tracking the think block for the budget; true: stop.
    macro_rules! out_text { () => {{
        let s = tok.decode(&out[start..])?;
        let mut stop = false;
        if !s.ends_with('\u{fffd}') {
            if track_think && !saw_close {
                tail.push_str(&s);
                while tail.len() > 64 {
                    let c = tail.char_indices().nth(1).map_or(tail.len(), |(i, _)| i);
                    tail.drain(..c);
                }
                let was = in_think;
                if !in_think && tail.contains("<think>") { in_think = true; }
                if in_think && tail.contains("</think>") { in_think = false; saw_close = true; }
                if was != in_think { smp.temp = smp.phase_temp(in_think, base_temp); }
            }
            stop = emit(&s)?;
            start = out.len();
        }
        stop
    }} }
    memory::mark_decode_started();
    'outer: while out.len() < n {
        let next = match ahead.take() { Some(t) => t, None => smp.pick(&logits)? as u32 };
        if eos.contains(&next) { stopped = true; break; }
        let mut feed = false;
        // The first token goes out before the forward that feeds it (time to first token); each step below returns
        // it first. A stop on it leaves it unfed, so no reply is kept. Not for `--parallel`, which has its own order.
        let first = out.is_empty() && !matches!(r, Decode::Regular(Runner::Slot(_)));
        if first {
            out.push(next);
            term::decoded(1);
            if out_text!() { stopped = true; break; }
        }
        // Near the token limit, whitespace after text may end the reply, and the next history trims it: save the
        // state before it, as the last `spec_step` may not reach back that far (`keep_reply`).
        // ponytail: a trailing run longer than 16 tokens still keeps the whole reply (the next turn misses).
        if let Decode::Regular(Runner::Gpu(g)) = r && n - out.len() <= 16 && !fed.is_empty()
            && tok.decode(&[next]).is_ok_and(|s| !s.is_empty() && s.trim().is_empty())
            && !tok.decode(&fed[fed.len().saturating_sub(4)..])?.ends_with(char::is_whitespace) {
            g.mark_reply(fed.len(), row)?;
        }
        let toks = match r {
            Decode::Regular(Runner::Gpu(g)) if free && mtp && g.ngram.is_some() && n - out.len() > g.hybrid_drafts() + 1 => {
                let (toks, nx, rw) = g.hybrid_spec_step(next, row, smp)?;
                (ahead, row) = (Some(nx), rw);
                toks
            }
            Decode::Regular(Runner::Gpu(g)) if free && mtp => {
                // The first token is already in out. Every later step still needs room for next.
                let cap = if g.has_dflash() || g.has_ext_draft() { g.k } else { g.k.min(n - out.len() - usize::from(!first)) };
                // The last token, whitespace: the next history trims it, so the state kept for it stays before it.
                if cap == 0 && !g.has_dflash() && !g.has_ext_draft() && tok.decode(&[next]).is_ok_and(|s| !s.is_empty() && s.trim().is_empty()) {
                    if !first {
                        out.push(next);
                        term::decoded(1);
                        if emit(&tok.decode(&out[start..])?)? { stopped = true; }
                    }
                    break 'outer;
                }
                let k = std::mem::replace(&mut g.k, cap);
                let r = g.spec_step(next, row, smp);
                g.k = k;
                let (toks, nx, rw) = r?;
                (ahead, row) = (Some(nx), rw);
                toks
            }
            Decode::Regular(Runner::Gpu(g)) if free && g.ngram.is_some() => {
                let (toks, nx) = g.ngram_spec_step(next, smp)?;
                ahead = Some(nx);
                toks
            }
            // Pure greedy without MTP or active penalties: GPU argmax avoids copying full logits.
            Decode::Regular(Runner::Gpu(g)) if free && smp.is_raw_greedy() => { ahead = Some(g.step_greedy(next)?); vec![next] }
            Decode::Regular(Runner::Mixed(g)) if free && smp.is_raw_greedy() && g.head_on_gpu() => { ahead = Some(g.step_greedy(next)?); vec![next] }
            // `--parallel`: a slot's step waits for the scheduler, which may prefill other prompts first, so the token
            // is emitted before it is fed (else every request's first token waits for all queued prefills).
            Decode::Regular(Runner::Slot(_)) => { feed = true; vec![next] }
            _ => { logits = r.step(next)?; vec![next] }
        };
        fed.extend_from_slice(&toks);
        macro_rules! feed { () => { if std::mem::take(&mut feed) { match r {
            Decode::Regular(Runner::Slot(c)) if free && smp.is_raw_greedy() => ahead = Some(c.step(next, false)?.0),
            _ => logits = r.step(next)?,
        } } } }
        for t in toks.into_iter().skip(first as usize) {
            if out.len() == n { break; }
            if eos.contains(&t) { fed_eos = true; stopped = true; break 'outer; }
            out.push(t);
            term::decoded(1);
            if out_text!() { stopped = true; if feed { r.step(next)?; } break 'outer; }
        }
        feed!();
        if budget > 0 && in_think && !saw_close && out.len() >= budget && out.len() < n {
            let close_str = think_close_str(close_nl, &tail);
            let mut close_ids = tok.encode(close_str)?;
            close_ids.truncate(n - out.len());
            if !close_ids.is_empty() {
                // Forced, not picked: a grammar waiting for `</think>` has to see it. The blank lines after it are
                // not part of the answer the grammar describes (JSON starts at its "{").
                if let Some(c) = smp.limit.as_mut() { for &ct in &close_ids { if !c.waiting() { break; } c.accept(ct); } }
                ahead = None;
                match r {
                    Decode::Regular(Runner::Gpu(g)) => { logits = g.force_tokens(&close_ids, &mut row)?; fed.extend_from_slice(&close_ids); }
                    _ => {
                        for &ct in &close_ids { logits = r.step(ct)?; }
                    }
                }
                for ct in close_ids {
                    out.push(ct);
                    let s = tok.decode(&out[start..])?;
                    if !s.ends_with('\u{fffd}') {
                        if emit(&s)? { stopped = true; break 'outer; }
                        start = out.len();
                    }
                }
            }
            in_think = false;
            saw_close = true;
            smp.temp = smp.phase_temp(false, base_temp);
        }
    }
    if let Decode::Regular(Runner::Gpu(g)) = r && let Some(ng) = g.ngram.as_mut() {
        let _ = ng.save_dynamic();
    }
    if let Decode::Regular(Runner::Gpu(g)) = r {
        let keep = reply_keep_len(&fed, out.len(), fed_eos, |s| Ok(tok.decode(s)?.ends_with(char::is_whitespace)))?;
        g.keep_reply(&fed, row, fed.len() - keep)?;
    }
    Ok((out, stopped))
    })();
    // Phase temperatures are scoped to this decode: a sampler reused for a continuation, tool-call round or retry
    // must start again from the request/server temperature, not the last phase temperature.
    smp.temp = base_temp;
    result
}

/// The answers `interface` asks for, as the arguments of the command to run: the model (a number from `models`, or
/// the last row and then a path to a file or to a folder to list), the mode, GPU or CPU, which GPUs (every one of the
/// `gpus` found by default), the context length and, for a server, the address. An empty answer takes the default in
/// brackets.
fn interface_args(input: &mut impl BufRead, mut models: Vec<(String, PathBuf, u64)>, gpus: usize) -> anyhow::Result<Vec<String>> {
    let on = term::out();
    let mut ask = |q: &str, default: &str| -> anyhow::Result<String> {
        if default.is_empty() { print!("{q}: "); } else { print!("{q} {}: ", term::paint(on, "2", &format!("[{default}]"))); }
        std::io::stdout().flush()?;
        let mut line = String::new();
        anyhow::ensure!(input.read_line(&mut line)? > 0, "no answer (end of input)");
        Ok(match line.trim() { "" => default.to_string(), a => a.to_string() })
    };
    let head = |s: &str| println!("\n{}", term::paint(on, "1", s));
    let row = |k: usize, name: &str, note: &str| println!("  {}  {name}{}", term::paint(on, "36", &format!("{k:2}")), if note.is_empty() { String::new() } else { format!("  {}", term::paint(on, "2", note)) });

    let model = loop {
        head("Model");
        let w = models.iter().map(|m| m.0.len()).max().unwrap_or(0);
        for (k, (name, _, bytes)) in models.iter().enumerate() { row(k + 1, &format!("{name:w$}"), &format!("{:5.1} GB", *bytes as f64 / 1e9)); }
        // The last row asks for a path; a path typed in place of a number is taken as well.
        let other = models.len() + 1;
        if !models.is_empty() { row(other, "another folder or .gguf file", ""); }
        let mut a = if models.is_empty() { String::new() } else { ask("number", "1")? };
        if let Ok(k) = a.parse::<usize>() {
            if k != other {
                match models.get(k.wrapping_sub(1)) { Some(m) => break m.1.clone(), None => println!("no model {k}") }
                continue;
            }
            a.clear();
        }
        if a.is_empty() { a = ask("path to a folder of .gguf files or to one file", "")?; }
        if a.is_empty() { continue; }
        // A path dragged into a Windows console arrives in quotes; a typed `~/` is not expanded by a shell here.
        let a = a.trim_matches(['"', '\'']);
        let p = match (a.strip_prefix("~/"), std::env::var_os("HOME")) { (Some(rest), Some(h)) => PathBuf::from(h).join(rest), _ => PathBuf::from(a) };
        if p.is_file() { break p; }
        if !p.is_dir() { println!("{a}: not a file or a folder"); continue; }
        models = serve::list_models(&p);
        if models.is_empty() { println!("{a}: no .gguf files"); }
    };

    head("Mode");
    for (k, m) in ["chat in this terminal", "chat page in the browser", "API server (OpenAI-compatible)", "speed test"].iter().enumerate() { row(k + 1, m, ""); }
    let mode = loop { match ask("number", "1")?.parse::<usize>() { Ok(k @ 1..=4) => break k, _ => println!("a number from 1 to 4") } };

    head("Settings");
    let gpu = !ask("run on the GPU (y/n)", "y")?.to_lowercase().starts_with('n');
    // Several GPUs split the layers (issue #153).
    let all = (0..gpus.max(1)).map(|d| d.to_string()).collect::<Vec<_>>().join(",");
    let devices = if !gpu { String::new() } else { loop {
        let a = ask("GPUs to use, by number (such as 0,1)", &all)?.replace(' ', "");
        if a.split(',').all(|d| d.parse::<usize>().is_ok()) { break a; }
        println!("GPU numbers separated by commas, such as 0,1");
    } };
    let ctx = loop {
        let a = ask("context length in tokens", "default")?;
        if a == "default" || a.parse::<usize>().is_ok_and(|n| n > 0) { break a; }
        println!("a number of tokens, such as 8192");
    };
    let addr = if matches!(mode, 2 | 3) { ask("address", "127.0.0.1:8080")? } else { String::new() };

    let mut args: Vec<String> = vec![["chat", "serve", "serve", "bench"][mode - 1].into(), "--model".into(), model.to_string_lossy().into()];
    if gpu { args.push("--gpu".into()); }
    if !devices.is_empty() && devices != "0" { args.extend(["--device".into(), devices]); }
    if ctx != "default" { args.extend(["--ctx".into(), ctx]); }
    if !addr.is_empty() { args.extend(["--addr".into(), addr]); }
    if mode == 2 { args.push("--open".into()); }
    Ok(args)
}

/// Tokens left for a reply: `n`, capped by the context after a `used`-token prompt.
fn room(e: &Engine, used: usize, n: usize) -> usize { n.min(e.ctx.saturating_sub(used)) }

/// The model's template family (tool calls, thinking), and the Jinja template that builds the prompt when
/// `--chat-template` or `--jinja` asks for one.
fn template(g: &Gguf, e: &Engine) -> anyhow::Result<(Template, Option<Jinja>)> {
    let own = g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str());
    let t = Template::detect(own);
    detail!("chat template: {t:?}");
    let (name, src) = match (&e.chat_template, e.jinja || spark::is(g)) {
        (Some(f), _) => (f.display().to_string(), std::fs::read_to_string(f).with_context(|| format!("cannot read {}", f.display()))?),
        (None, true) => ("of the model".into(), own.context("the model has no chat template")?.to_string()),
        (None, false) => return Ok((t, None)),
    };
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("");
    anyhow::ensure!(!rusting_strata::config::OWN_ARCHS.contains(&arch), "--chat-template and --jinja work only with Qwen-family models");
    let token = |k: &str| g.meta.get(k).and_then(|v| v.as_u64())
        .and_then(|id| g.meta.get("tokenizer.ggml.tokens")?.as_arr()?.get(id as usize)?.as_str().map(str::to_string)).unwrap_or_default();
    let add_bos = g.meta.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_u64()) == Some(1);
    let j = Jinja::new(&name, src, &token("tokenizer.ggml.bos_token_id"), &token("tokenizer.ggml.eos_token_id"), add_bos)?;
    detail!("chat template {name}: Jinja");
    Ok((t, Some(j)))
}

/// The `reasoning_effort` levels the loaded model honours, for `/v1/models`' meta and the page's think dropdown:
/// the first turns thinking off ("off" for Qwen4, whose template names its levels that way, "none" elsewhere,
/// which every model reads), the last its default or highest level. `names` is a Raon model's GGUF
/// `raon1.reasoning_effort.names` (its steering levels), `None` for every other model. Families outside the three
/// below reason at one level: "none" off, anything else their default.
fn effort_levels(arch: &str, tpl: Template, names: Option<&[String]>) -> Vec<String> {
    let lv = |v: &[&str]| v.iter().map(|&s| s.to_string()).collect::<Vec<_>>();
    match arch {
        spark::ARCH | spark::ARCH11 => lv(&["none"]),
        rusting_strata::raon::ARCH => match names {
            Some(n) => { let mut v = lv(&["none"]); for s in n { if !v.contains(s) { v.push(s.clone()); } } v }
            None => lv(&["none", "high"]),
        },
        rusting_strata::inkling2::ARCH | rusting_strata::inkling2::ARCH_RUNS => lv(&["none", "minimal", "low", "medium", "high", "xhigh"]),
        rusting_strata::kolibri::ARCH => lv(&["none", "low", "medium", "high"]),
        rusting_strata::nemochonk::ARCH => lv(&["low", "high", "max"]),
        rusting_strata::muse_glimmer::ARCH => lv(&["none", "low", "medium", "high", "xhigh"]),
        _ => match tpl { Template::Qwen4 { .. } => lv(&["off", "low", "high", "xhigh"]), _ => lv(&["none", "high"]) },
    }
}

/// Reply text without the thinking part (the template drops it from history too).
/// Streams one (reasoning, answer) pair as `reasoning_content` and `content` deltas.
fn send_split(w: &mut impl Write, chunk: &impl Fn(serde_json::Value, Option<&str>) -> serde_json::Value, (r, a): (String, String)) -> anyhow::Result<()> {
    if !r.is_empty() { write!(w, "data: {}\n\n", chunk(json!({"reasoning_content": r}), None))?; }
    if !a.is_empty() { write!(w, "data: {}\n\n", chunk(json!({"content": a}), None))?; }
    Ok(())
}

/// Finishes OpenAI text deltas. A parsed call keeps its markup held back, but the reasoning splitter
/// can still be holding text that appeared before it.
fn finish_openai_text(
    w: &mut impl Write,
    chunk: &impl Fn(serde_json::Value, Option<&str>) -> serde_json::Value,
    think: &mut Think,
    rest: Option<&str>,
) -> anyhow::Result<()> {
    if let Some(rest) = rest {
        send_split(w, chunk, think.feed(rest))?;
    }
    send_split(w, chunk, think.finish())
}

fn answer(s: &str) -> String { s.rsplit_once("</think>").map_or(s, |x| x.1).trim().to_string() }

/// A model `serve` has loaded.
struct Loaded<'a> { r: Runner<'a>, tok: &'a Tokenizer, tpl: Template, jinja: Option<&'a Jinja>, name: String, target: ModelTarget }

/// A model of `serve --router`, its file found (`resolve_model`).
struct Routed { alias: String, path: PathBuf, engine: Engine, ctx_given: bool, device_given: bool, forced: Vec<String> }

/// A router section selects both a file and its settings. The section index stays valid across
/// loads because the router is read once at startup. A bare path selects the first matching section.
#[derive(Clone, Debug)]
struct ModelTarget { path: PathBuf, section: Option<usize> }

impl ModelTarget {
    fn file(path: PathBuf) -> Self { Self { path, section: None } }
    fn routed(i: usize, r: &Routed) -> Self { Self { path: r.path.clone(), section: Some(i) } }
    fn by_alias(name: &str, routed: &[Routed]) -> Option<Self> {
        routed.iter().position(|r| r.alias == name).map(|i| Self::routed(i, &routed[i]))
    }
    fn by_path(path: PathBuf, routed: &[Routed]) -> Self {
        match routed.iter().enumerate().find(|(_, r)| same_file(&r.path, &path)) {
            Some((i, r)) => Self::routed(i, r),
            None => Self::file(path),
        }
    }
    fn route<'a>(&self, routed: &'a [Routed]) -> Option<&'a Routed> { self.section.map(|i| &routed[i]) }
    fn same(&self, other: &Self) -> bool {
        match (self.section, other.section) {
            (None, None) => same_file(&self.path, &other.path),
            (a, b) => a == b,
        }
    }
}

/// What `serve` keeps across model loads.
struct Serving {
    kv_codec: Option<rusting_strata::gpu_model::qwen4_codec::Codec>,
    /// Complete requests, with their key's place when `--max-per-key` counts it (freed once answered).
    rx: std::sync::Mutex<std::sync::mpsc::Receiver<(TcpStream, anyhow::Result<serve::Request>, usize, Option<serve::Hold>)>>,
    waiting: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    /// Set by SIGTERM.
    stop: &'static std::sync::atomic::AtomicBool,
    addr: String,
    allowed_hosts: Vec<String>,
    keys: std::sync::Arc<std::sync::RwLock<serve::Keys>>,
    usage: Option<std::sync::Mutex<std::fs::File>>,
    max_tokens: usize,
    dir: PathBuf,
    /// The --model, offered beside the models folder.
    /// `--alias`.
    alias: Option<String>,
    model: Option<PathBuf>,
    /// GGUF files outside the models folder that `/api/load` was given as `path`, offered until the server stops.
    extra: std::sync::Arc<std::sync::Mutex<Vec<PathBuf>>>,
    /// `--router`: its models in file order (empty without it).
    routed: std::sync::Arc<Vec<Routed>>,
    /// `--router`: the command line and shared flags, for models without a section.
    base: Engine,
    /// The Hugging Face download running on its own thread, or the last one.
    dl: std::sync::Arc<std::sync::Mutex<hf::Progress>>,
    stats: std::sync::Arc<std::sync::Mutex<serve::Stats>>,
    /// Load options of the last /api/load (`Engine::with`), applied before the next model loads.
    opts: std::sync::Mutex<serde_json::Value>,
    /// `--auto-unload` (or the page's load option): the model is freed after this long without a chat request.
    idle: std::sync::Mutex<Option<Duration>>,
    /// The model to reload, or to go back to if another load fails, and its effective context limit.
    asleep: std::sync::Mutex<Option<(ModelTarget, usize)>>,
    /// The chat request waiting for a model to load.
    parked: std::sync::Mutex<Option<Queued>>,
    /// `--slot-save-path`.
    slot_dir: Option<PathBuf>,
    /// Current default runtime state for loaded control vector (`POST /api/cvec` updates it).
    #[cfg(feature = "cvec")]
    cvec_on: std::sync::Arc<std::sync::atomic::AtomicBool>,
    /// Last loaded control vector metadata (for `GET /api/cvec` and `/api/models` under `--parallel > 1`).
    #[cfg(feature = "cvec")]
    cvec_meta: std::sync::Mutex<Option<serde_json::Value>>,
}

/// A complete request from the queue, with its key's place when `--max-per-key` counts it (freed once answered).
type Queued = (TcpStream, anyhow::Result<serve::Request>, usize, Option<serve::Hold>);

/// Why `Serving::serve` returned.
enum Next {
    /// POST /api/load asked for this model; its connection waits for the outcome.
    Load(ModelTarget, TcpStream),
    /// An authenticated POST /api/unload; the outer loop answers after `serve_model` drops the runner.
    Unload(TcpStream),
    /// `--auto-unload`: no chat request for that long. The caller frees the model.
    Idle,
    /// A chat request came for the model that `--auto-unload` freed, or named another model the server offers; it
    /// waits in `Serving::parked`.
    Wake(ModelTarget),
    /// The listener is gone, or SIGTERM came and the accepted requests are answered.
    Stop,
}

/// A flag that SIGTERM sets (instead of ending the process). Never set on Windows.
fn on_sigterm() -> &'static std::sync::atomic::AtomicBool {
    static STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    #[cfg(unix)]
    {
        extern "C" fn h(_: i32) { STOP.store(true, Relaxed); }
        unsafe extern "C" { fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize; }
        // SAFETY: the handler only stores to an atomic, which is async-signal-safe. 15 is SIGTERM on Linux and macOS.
        unsafe { signal(15, h); }
    }
    &STOP
}

impl Serving {
    /// Answers requests until one asks for a model to be loaded, or until the model is to be freed or loaded again
    /// for `--auto-unload`.
    fn serve(&self, mut l: Option<&mut Loaded>, e: &Engine) -> Next {
        if l.is_some() { *self.asleep.lock().unwrap() = None; }
        if let Some(l) = l.as_deref_mut() && matches!(&l.r, Runner::Gpu(g) if g.slots() > 1) { return self.serve_slots(l, e); }
        let rx = self.rx.lock().unwrap();
        let mut last = Instant::now();
        loop {
            // The chat that asked for the freed model comes first.
            let parked = self.parked.lock().unwrap().take();
            let (c, q, i, hold) = match parked.map_or_else(|| rx.recv_timeout(Duration::from_millis(200)), Ok) {
                Ok(x) => x,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if self.stopped() => { say!("stopped"); return Next::Stop }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) if l.is_some() && self.idle.lock().unwrap().is_some_and(|d| last.elapsed() >= d) => return Next::Idle,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return Next::Stop,
            };
            let chat = self.wants_model(&q);
            // The model the request names, else the one `--auto-unload` freed.
            if chat && let Some(p) = self.other(&q, l.as_deref().map(|l| &l.target)).or_else(|| {
                self.asleep.lock().unwrap().as_ref().filter(|_| l.is_none()).map(|(t, _)| t.clone())
            }) {
                *self.parked.lock().unwrap() = Some((c, q, i, hold));
                return Next::Wake(p);
            }
            let mut next = None;
            let res = handle(c, q, l.as_deref_mut(), e, self, i, &mut next);
            self.waiting.fetch_sub(1, Relaxed);
            if chat { last = Instant::now(); }
            if let Err(e) = res { say!("request {i}: {e:#}"); serve::exit_if_gpu_dead(&e); }
            if let Some(action) = next { return match action { Action::Load(p, w) => Next::Load(p, w), Action::Unload(w) => Next::Unload(w) }; }
        }
    }
    /// `--auto-unload` freed `model` (or its load failed after that). It stays in the stats and so in the model list,
    /// as a chat request loads it again.
    fn sleep(&self, model: ModelTarget, ctx: usize) {
        let mut st = self.stats.lock().unwrap();
        st.unload(None);
        (st.model, st.file, st.unloaded, st.ctx) = (Some(self.name(&model)), stem(&model.path), true, ctx);
        *self.asleep.lock().unwrap() = Some((model, ctx));
    }
    /// A request for the model that `handle` does not refuse for its Host, key or content type. Only these count as
    /// use for `--auto-unload` and load the freed model again: the page, the stats and the model list do not.
    fn wants_model(&self, q: &anyhow::Result<serve::Request>) -> bool {
        let Ok(r) = q else { return false };
        let keys = self.keys.read().unwrap();
        r.method == "POST" && r.json && matches!(r.path.split('?').next(), Some("/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens"))
            && (keys.any() || serve::host_ok(&r.host, &self.addr, &self.allowed_hosts)) && keys.who(&r.auth).is_some()
    }
    /// SIGTERM came and the requests accepted before it are answered: `serve` returns None, so the expert profile
    /// is saved and the server exits.
    fn stopped(&self) -> bool { self.stop.load(Relaxed) && self.waiting.load(Relaxed) == 0 }
    fn engine_for<'a>(&'a self, target: &ModelTarget, e: &'a Engine) -> &'a Engine {
        if self.routed.is_empty() { e } else { target.route(&self.routed).map_or(&self.base, |r| &r.engine) }
    }
    /// The model's name in the listing and replies.
    fn name(&self, target: &ModelTarget) -> String {
        target.route(&self.routed).map(|r| r.alias.clone()).or_else(|| self.alias.clone()).unwrap_or_else(|| stem(&target.path))
    }
    fn models(&self) -> Vec<(String, ModelTarget, u64)> { offered(&self.dir, self.model.as_ref(), &self.extra.lock().unwrap(), &self.routed, self.base.gpu && !self.base.cpu_fallback) }
    /// The model a chat request names when it is not `loaded` and the server offers it (by file name, as
    /// `/v1/models` lists it, or by its name in the page's list): the server loads it for the request, as the page's
    /// model switch does. Only an admin key may (customer keys may not load models), and a name that no offered
    /// model has is answered by the loaded model.
    fn other(&self, q: &anyhow::Result<serve::Request>, loaded: Option<&ModelTarget>) -> Option<ModelTarget> {
        #[derive(serde::Deserialize)]
        struct Named { model: Option<String> }
        let Ok(r) = q else { return None };
        if !self.wants_model(q) || !self.keys.read().unwrap().who(&r.auth).is_some_and(|w| w.admin) { return None; }
        let want = serde_json::from_slice::<Named>(&r.body).ok()?.model?;
        Self::other_model(&want, loaded.map(|p| (p, self.name(p))), &self.routed, || self.models())
    }
    /// The model named `want` that is not `loaded` (the loaded model's file and name), else None. A `--router`
    /// section's name comes first, even before the loaded model's file name; `models`, the offered models, are only
    /// read when no section has the name and the loaded model does not either.
    fn other_model(want: &str, loaded: Option<(&ModelTarget, String)>, routed: &[Routed],
                   models: impl FnOnce() -> Vec<(String, ModelTarget, u64)>) -> Option<ModelTarget> {
        let not_loaded = |t: &ModelTarget| loaded.as_ref().is_none_or(|(l, _)| !t.same(l));
        if let Some(target) = ModelTarget::by_alias(want, routed) {
            return not_loaded(&target).then_some(target);
        }
        // Before the folders are read: most requests name the loaded model.
        // The file name with a split model's shard number still names it, as `/v1/models` listed it up to v1.5.1.
        let named = |p: &Path| want == stem(p) || p.file_stem().and_then(|n| n.to_str()) == Some(want);
        if loaded.as_ref().is_some_and(|(p, name)| want == name || named(&p.path)) { return None; }
        // ponytail: two files with one name in different folders: the first of the list is meant.
        models().into_iter().find(|(id, t, _)| named(&t.path) || want == id).map(|m| m.1).filter(not_loaded)
    }

    /// Adds a GGUF file from anywhere on this computer to the list (`/api/load` with `path`). Only the file's
    /// first four bytes are read, so the route tells a caller no more than whether a path is a GGUF file.
    fn add(&self, p: &Path) -> anyhow::Result<()> {
        gguf_file(p)?;
        let mut x = self.extra.lock().unwrap();
        if !x.iter().any(|q| same_file(q, p)) { x.push(p.to_path_buf()); }
        Ok(())
    }
}

/// Check the full path from `/api/load` before registering it. Only read the four-byte GGUF magic.
fn gguf_file(p: &Path) -> anyhow::Result<()> {
    anyhow::ensure!(p.is_absolute(), "{}: give the full path of the file", p.display());
    anyhow::ensure!(!p.is_dir(), "{} is a folder. Select the .gguf file inside it.", p.display());
    let mut magic = [0; 4];
    std::fs::File::open(p).and_then(|mut f| f.read_exact(&mut magic)).with_context(|| p.display().to_string())?;
    anyhow::ensure!(&magic == b"GGUF", "{}: not a GGUF file", p.display());
    Ok(())
}

/// What a request thread asks of the model's thread under `--parallel` (`Serving::serve_slots`).
enum Job {
    /// `prefill_cached` in a free slot; answers the logits, the tokens reused, the slot and when the prefill began.
    /// `gone` is set when the client leaves while the chat waits for a slot; the chat is then dropped.
    Chat { ids: Vec<u32>, sys: usize, keep: usize, owner: u64, #[cfg(feature = "cvec")] cvec: bool, gone: std::sync::Arc<std::sync::atomic::AtomicBool>, back: std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>> },
    /// `prefill_image_with` in a free slot, answered as `Chat`.
    Image { p: vision::Prompt, embs: Vec<Vec<Vec<f32>>>, hashes: Vec<u64>, sys: usize, keep: usize, owner: u64, #[cfg(feature = "cvec")] cvec: bool, gone: std::sync::Arc<std::sync::atomic::AtomicBool>, back: std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>> },
    /// One decode step in a slot the request holds; answers the greedy next token and the logits if `logits`.
    Step { slot: usize, token: u32, logits: bool, back: std::sync::mpsc::Sender<anyhow::Result<(u32, Vec<f32>)>> },
    /// The request is done with its slot.
    Done(usize),
    /// A step of a session was answered (`Sched::pipe`). Sent before the answer, so before the slot's next job.
    Landed(rusting_strata::gpu_model::pipe::PipeSeat),
    /// `POST /slots/{id}` (`slot_action`), refused while a request holds the slot.
    Slot { slot: usize, action: String, file: Option<(String, PathBuf)>, owner: u64, back: std::sync::mpsc::Sender<anyhow::Result<serde_json::Value>> },
    /// `POST /v1/vram` (`GpuModel::vram_reserve`), between two decode steps.
    Vram { reserve: Option<usize>, back: std::sync::mpsc::Sender<anyhow::Result<serde_json::Value>> },
}

/// Save, restore or erase slot `id`'s cached prompt; answers as llama-server does.
fn slot_action(g: &mut GpuModel, id: usize, action: &str, file: Option<(String, PathBuf)>, owner: u64) -> anyhow::Result<serde_json::Value> {
    let t = Instant::now();
    let ms = || t.elapsed().as_secs_f64() * 1e3;
    Ok(match (action, file) {
        ("save", Some((f, p))) => {
            let (n, bytes) = g.save_slot(id, &p)?;
            say!("slot {id}: saved {n} tokens to {}", p.display());
            json!({"id_slot": id, "filename": f, "n_saved": n, "n_written": bytes, "timings": {"save_ms": ms()}})
        }
        ("restore", Some((f, p))) => {
            let n = g.restore_slot(id, &p, owner)?;
            say!("slot {id}: restored {n} tokens from {}", p.display());
            json!({"id_slot": id, "filename": f, "n_restored": n, "n_read": std::fs::metadata(&p).map_or(0, |m| m.len()), "timings": {"restore_ms": ms()}})
        }
        _ => json!({"id_slot": id, "n_erased": g.erase_slot(id)?}),
    })
}

/// A request's handle on the model under `--parallel`; dropping it frees the slot.
/// `conn` is the request's connection, watched while the chat waits for a slot; `started` is when the model took
/// the chat, after that wait. `lost`: the model refuses all work (`GpuModel::reload_flag`).
/// `failing`: a card failed and that is not cleared yet (`failing_flag`).
struct Client { tx: std::sync::mpsc::Sender<Job>, lost: std::sync::Arc<std::sync::atomic::AtomicBool>, failing: std::sync::Arc<std::sync::atomic::AtomicBool>, slot: Option<usize>, owner: u64, #[cfg(feature = "cvec")] cvec: bool, conn: Option<TcpStream>, started: Option<Instant> }

impl Client {
    /// An error once the model refuses all work.
    fn check(&self) -> anyhow::Result<()> { anyhow::ensure!(!self.lost.load(Relaxed), rusting_strata::gpu_model::pipe::RELOAD); Ok(()) }
    fn chat(&mut self, ids: &[u32], sys: usize, keep: usize) -> anyhow::Result<(Vec<f32>, usize)> {
        let ids = ids.to_vec();
        #[cfg(feature = "cvec")] let cvec = self.cvec;
        self.submit(|owner, gone, back| Job::Chat { ids, sys, keep, owner, #[cfg(feature = "cvec")] cvec, gone, back })
    }
    fn chat_image(&mut self, p: &vision::Prompt, embs: &[Vec<Vec<f32>>], hashes: &[u64], sys: usize, keep: usize) -> anyhow::Result<(Vec<f32>, usize)> {
        let (p, embs, hashes) = (p.clone(), embs.to_vec(), hashes.to_vec());
        #[cfg(feature = "cvec")] let cvec = self.cvec;
        self.submit(|owner, gone, back| Job::Image { p, embs, hashes, sys, keep, owner, #[cfg(feature = "cvec")] cvec, gone, back })
    }
    /// Send a prompt job and wait for its slot.
    fn submit(&mut self, job: impl FnOnce(u64, std::sync::Arc<std::sync::atomic::AtomicBool>, std::sync::mpsc::Sender<anyhow::Result<(Vec<f32>, usize, usize, Instant)>>) -> Job)
        -> anyhow::Result<(Vec<f32>, usize)> {
        self.check()?;
        if let Some(s) = self.slot.take() { let _ = self.tx.send(Job::Done(s)); }
        let (back, r) = std::sync::mpsc::channel();
        let gone = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.tx.send(job(self.owner, gone.clone(), back)).map_err(|_| anyhow::anyhow!("model gone"))?;
        let (logits, reused, s, started) = loop {
            match r.recv_timeout(Duration::from_millis(250)) {
                Ok(x) => break x?,
                // The worker drops queued jobs and checks active prompts between chunks.
                // Keep waiting so a slot handed off just as the client left is still freed.
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => if !gone.load(Relaxed) && self.conn.as_ref().is_some_and(serve::gone) {
                    gone.store(true, Relaxed);
                },
                Err(_) if gone.load(Relaxed) => anyhow::bail!("client closed the connection"),
                Err(_) => anyhow::bail!("model gone"),
            }
        };
        (self.slot, self.started) = (Some(s), Some(started));
        Ok((logits, reused))
    }
    fn step(&mut self, token: u32, logits: bool) -> anyhow::Result<(u32, Vec<f32>)> {
        self.check()?;
        let slot = self.slot.context("step before chat")?;
        let (back, r) = std::sync::mpsc::channel();
        self.tx.send(Job::Step { slot, token, logits, back }).map_err(|_| anyhow::anyhow!("model gone"))?;
        r.recv()?
    }
}

impl Drop for Client {
    fn drop(&mut self) { if let Some(s) = self.slot { let _ = self.tx.send(Job::Done(s)); } }
}

/// The model thread's view of the slots under `--parallel` (`Serving::serve_slots`).
#[derive(Default)]
struct Sched {
    /// Slots held by a request, and when each was last freed (the least recently used goes first).
    held: Vec<bool>,
    freed: Vec<u64>,
    tick: u64,
    /// The key that holds each slot (`Client::owner`).
    who: Vec<u64>,
    /// Chat jobs waiting for a free slot, and decode steps waiting for a forward (since the first came).
    chats: std::collections::VecDeque<Job>,
    steps: Vec<(usize, u32, bool, std::sync::mpsc::Sender<anyhow::Result<(u32, Vec<f32>)>>)>,
    since: Option<Instant>,
    /// `Job::Slot`s, run before the next prefill.
    slot_jobs: Vec<Job>,
    /// See `wants_pipe`.
    piped: bool,
}

impl Sched {
    /// How long a decode step waits for the other decoding slots' steps to share its forward.
    const GATHER: Duration = Duration::from_millis(2);

    fn decoding(&self) -> usize { self.held.iter().filter(|&&h| h).count() }

    /// The queued chat to start next: the one whose key holds the fewest slots, the oldest among those, so that one
    /// customer's burst of requests does not hold back the others'. With one key (or none) it is the oldest.
    fn next_chat(&self) -> Option<usize> {
        let holds = |o: u64| self.held.iter().zip(&self.who).filter(|&(&h, &w)| h && w == o).count();
        (0..self.chats.len()).min_by_key(|&j| (if let Job::Chat { owner, .. } | Job::Image { owner, .. } = &self.chats[j] { holds(*owner) } else { usize::MAX }, j))
    }

    /// How long to wait for jobs: until the steps of all decoding slots are in, at most `GATHER` after the first.
    fn wait(&self) -> Duration {
        match self.since {
            Some(t) if self.steps.len() < self.decoding() => Self::GATHER.saturating_sub(t.elapsed()),
            Some(_) => Duration::ZERO,
            None => Duration::from_millis(5),
        }
    }

    /// Take the jobs that come within `wait`.
    fn take(&mut self, jobs: &std::sync::mpsc::Receiver<Job>, wait: Duration, g: &GpuModel, stats: &std::sync::Mutex<serve::Stats>) {
        let mut got: Vec<Job> = jobs.recv_timeout(wait).into_iter().collect();
        got.extend(jobs.try_iter());
        if got.iter().any(|j| matches!(j, Job::Done(_))) { checkpoint_profiles(g); }
        self.sort(got, &|s| idle_slot(g, s), stats);
    }

    /// File the jobs that came. `idle`: what a slot shows once it is free.
    fn sort(&mut self, got: Vec<Job>, idle: &dyn Fn(usize) -> serve::SlotSnapshot, stats: &std::sync::Mutex<serve::Stats>) {
        for j in got {
            match j {
                Job::Done(s) => { stats.lock().unwrap().slot_list[s] = idle(s); self.held[s] = false; self.tick += 1; self.freed[s] = self.tick; }
                // Of a session that has ended.
                Job::Landed(_) => {}
                Job::Step { slot, token, logits, back } => { self.since.get_or_insert_with(Instant::now); self.steps.push((slot, token, logits, back)); }
                j @ (Job::Slot { .. } | Job::Vram { .. }) => self.slot_jobs.push(j),
                c => self.chats.push_back(c),
            }
        }
    }

    fn ready(&self) -> bool { self.since.is_some_and(|t| self.steps.len() >= self.decoding() || t.elapsed() >= Self::GATHER) }

    /// Whether steps go through `pipe`: `STRATA_PIPE_DECODE=1` and a model that can decode over its split at load.
    fn wants_pipe(g: &GpuModel) -> bool {
        if !std::env::var("STRATA_PIPE_DECODE").is_ok_and(|v| v == "1") { return false; }
        if !g.pipe_fits() { say!("STRATA_PIPE_DECODE: this model, its split or its placement does not allow it, decoding as without it"); }
        g.pipe_fits()
    }

    /// Run the steps that came: over the split at once if this server does that, else shared forwards (`run`).
    fn dispatch(&mut self, g: &mut GpuModel, jobs: &std::sync::mpsc::Receiver<Job>, tx: &std::sync::mpsc::Sender<Job>, stats: &std::sync::Mutex<serve::Stats>,
                end: Option<Instant>, poll: &mut dyn FnMut()) {
        if !self.pipe(g, jobs, tx, stats, end, poll) && self.ready() { self.run(g); }
    }

    /// The decoding slots' share between two forwards of a prompt, until `end`. An error once the model refuses all work:
    /// the prompt ends there.
    fn between(&mut self, g: &mut GpuModel, jobs: &std::sync::mpsc::Receiver<Job>, tx: &std::sync::mpsc::Sender<Job>, stats: &std::sync::Mutex<serve::Stats>, end: Instant) -> anyhow::Result<()> {
        while !g.must_reload() && self.decoding() > 0 && Instant::now() < end {
            self.take(jobs, self.wait().min(end.saturating_duration_since(Instant::now())), g, stats);
            self.dispatch(g, jobs, tx, stats, Some(end), &mut || {});
        }
        anyhow::ensure!(!g.must_reload(), rusting_strata::gpu_model::pipe::RELOAD);
        Ok(())
    }

    /// The model refuses all work: answer what waits, and what comes meanwhile, with that error, without the model.
    fn refuse(&mut self, g: &GpuModel, jobs: &std::sync::mpsc::Receiver<Job>, stats: &std::sync::Mutex<serve::Stats>) {
        self.take(jobs, Duration::from_millis(5), g, stats);
        let err = || anyhow::anyhow!(rusting_strata::gpu_model::pipe::RELOAD);
        for (.., back) in std::mem::take(&mut self.steps) { let _ = back.send(Err(err())); }
        self.since = None;
        for j in self.chats.drain(..).chain(std::mem::take(&mut self.slot_jobs)) {
            match j {
                Job::Chat { back, .. } | Job::Image { back, .. } => { let _ = back.send(Err(err())); }
                Job::Slot { back, .. } | Job::Vram { back, .. } => { let _ = back.send(Err(err())); }
                Job::Step { .. } | Job::Done(_) | Job::Landed(_) => unreachable!("sorted elsewhere"),
            }
        }
    }

    /// Slots of a `--device` split decode at once, each on another card (`GpuModel::pipe_session`). False: this server
    /// does not do that (`wants_pipe`), or no step waits.
    /// Then every step is the forward of one row that `--parallel 1` runs for it, never `step_rows`, so a reply does not
    /// depend on what else runs: in a session, or slot after slot while one slot decodes alone, an image slot is held,
    /// or the model cannot hold a session for now (experts that lost their VRAM, a control vector).
    /// A session goes on over the slots' next steps until work comes that needs the whole model, or `end`.
    /// `end`: called between two forwards of a prompt, which take everything but decode steps after it.
    /// `poll` takes in the requests that come meanwhile.
    fn pipe(&mut self, g: &mut GpuModel, jobs: &std::sync::mpsc::Receiver<Job>, tx: &std::sync::mpsc::Sender<Job>, stats: &std::sync::Mutex<serve::Stats>,
            end: Option<Instant>, poll: &mut dyn FnMut()) -> bool {
        if !self.piped || self.steps.is_empty() { return false; }
        // K/V grows here, on the whole model. A slot whose K/V cannot fails alone (as in `run`).
        self.steps.retain(|b| match g.kv_step(b.0) { Ok(()) => true, Err(err) => { let _ = b.3.send(Err(err)); false } });
        if self.decoding() < 2 || !g.pipe_fits() || (0..self.held.len()).any(|s| self.held[s] && g.slot_shifted(s)) || self.steps.iter().any(|b| g.slot_position(b.0) >= g.ctx()) {
            for (sl, token, want, back) in std::mem::take(&mut self.steps) {
                g.use_slot(sl);
                let _ = back.send(if want { g.step(token).map(|l| (rusting_strata::ops::argmax(&l) as u32, l)) } else { g.step_greedy(token).map(|t| (t, vec![])) });
            }
            self.since = None;
            return true;
        }
        // Saved states and owners do not change while slots only decode.
        let idle: Vec<_> = (0..g.slots()).map(|i| idle_slot(g, i)).collect();
        let mut ended = false;
        let done = |back: std::sync::mpsc::Sender<anyhow::Result<(u32, Vec<f32>)>>, seat, answer| { let _ = tx.send(Job::Landed(seat)); let _ = back.send(answer); };
        let mut first = true;
        let r = g.pipe_session(&done, |line| loop {
            // Before each round of steps but the first, so that every session gets on.
            let over = end.is_some_and(|e| Instant::now() >= e);
            // A prompt waits only for a free slot, and one with none does not end the session.
            let whole = end.is_none() && (!self.slot_jobs.is_empty() || !self.chats.is_empty() && self.held.iter().any(|h| !h));
            if line.failed() || !std::mem::take(&mut first) && (over || whole || self.decoding() < 2) { break; }
            for (slot, token, want, back) in std::mem::take(&mut self.steps) {
                // A push fails only when the first card's thread is gone: `back` goes, and the request ends.
                if line.takes(slot) { let _ = line.push(slot, token, want, back); } else { self.steps.push((slot, token, want, back)); }
            }
            // K/V that has to grow.
            if !self.steps.is_empty() { break; }
            let wait = end.map_or(Duration::from_millis(5), |e| e.saturating_duration_since(Instant::now()).min(Duration::from_millis(5)));
            let mut got: Vec<Job> = jobs.recv_timeout(wait).into_iter().collect();
            got.extend(jobs.try_iter());
            got.retain(|j| if let Job::Landed(seat) = j { line.landed(*seat); false } else { true });
            ended |= got.iter().any(|j| matches!(j, Job::Done(_)));
            self.sort(got, &|s| idle[s].clone(), stats);
            // A card can fail during the wait: no request starts before that is cleared, or refused for good.
            if line.failed() { break; }
            poll();
        });
        self.since = if self.steps.is_empty() { None } else { Some(Instant::now() - Self::GATHER) };
        if ended { checkpoint_profiles(g); }
        // The requests have their errors already. A slot that was reset has nothing saved any more.
        if let Err(e) = r {
            say!("decode over the split: {e:#}");
            let st = &mut stats.lock().unwrap().slot_list;
            for i in (0..self.held.len()).filter(|&i| !self.held[i]) { st[i] = idle_slot(g, i); }
        }
        true
    }

    /// One forward over the oldest steps (with more than `STEP_ROWS` slots decoding, each waits its turn), in slot order
    /// (fewer graphs to capture).
    fn run(&mut self, g: &mut GpuModel) {
        // ponytail: fixed row count from which the GEMM forward (`step_batch`) replaces the matvec one; `calibrate`
        // should measure it per model and machine. STRATA_BATCH_MIN overrides. With experts 16: below it the step of
        // `STEP_ROWS` rows, whose missed experts the CPU worker runs beside the GPU, was faster (Qwen3.6-35B-A3B, RTX 3060).
        // Dense 4: at 4 rows step_batch took 15.9 ms against step_rows' 17.0 (Qwen3-4B Q4_K_M) and 29.4 against 36.9
        // (BF16), and from 5 rows step_rows needs two forwards.
        let min = std::env::var("STRATA_BATCH_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if g.is_moe() { 16 } else { 4 });
        let big = g.batch_cap() > 0 && self.steps.len() >= min;
        let cap = if big { g.batch_cap() } else { rusting_strata::gpu_model::step_rows_max() };
        let batch: Vec<_> = self.steps.drain(..self.steps.len().min(cap)).collect();
        self.since = if self.steps.is_empty() { None } else { Some(Instant::now() - Self::GATHER) };
        // Shifted image slots and architectures without batched decode use the single-slot forward. The scheduler
        // may still serve multiple requests, interleaving their independent slot states.
        let (lone, mut batch): (Vec<_>, Vec<_>) = batch.into_iter().partition(|b| g.serial_decode_only() || g.slot_shifted(b.0));
        for (sl, token, want, back) in lone {
            g.use_slot(sl);
            let _ = back.send(g.step(token).map(|l| (rusting_strata::ops::argmax(&l) as u32, if want { l } else { vec![] })));
        }
        // A slot whose KV cannot grow for its token (no VRAM left) fails alone, not the whole forward.
        batch.retain(|b| match g.kv_step(b.0) { Ok(()) => true, Err(err) => { let _ = b.3.send(Err(err)); false } });
        if batch.is_empty() { return; }
        batch.sort_by_key(|s| s.0);
        // The batched forwards read the current slot's RoPE offset: make an unshifted slot current.
        g.use_slot(batch[0].0);
        let big = big && batch.len() >= min;
        if !big && batch.len() > rusting_strata::gpu_model::step_rows_max() {
            self.steps.extend(batch.drain(rusting_strata::gpu_model::step_rows_max()..));
            self.since = Some(Instant::now() - Self::GATHER);
        }
        let rows: Vec<_> = batch.iter().map(|b| (b.0, b.1, b.2)).collect();
        match if big { g.step_batch(&rows) } else { g.step_rows(&rows) } {
            Ok(rows) => for (b, l) in batch.into_iter().zip(rows) { let _ = b.3.send(Ok(l)); },
            Err(err) => for b in batch { let _ = b.3.send(Err(serve::copy_err(&err))); },
        }
    }
}

impl Serving {
    /// `serve` with several slots (`--parallel`): each request runs `handle` on its own thread and sends its model
    /// work here, where prefills run one at a time (the decoding slots run between its chunks) and the decode steps of
    /// up to `TMAX` slots share a forward.
    fn serve_slots(&self, l: &mut Loaded, e: &Engine) -> Next {
        use std::sync::mpsc::{TryRecvError, channel};
        let Loaded { r, tok, tpl, jinja, name, target } = l;
        let Runner::Gpu(g) = r else { unreachable!() };
        let (tx, jobs) = channel::<Job>();
        let (next, live) = (std::sync::Mutex::new(None), std::sync::atomic::AtomicUsize::new(0));
        // `--auto-unload`: when the last chat request ended, and whether the loop ended for it.
        let (last, mut idle, mut wake) = (std::sync::Mutex::new(Instant::now()), false, None);
        let rx = self.rx.lock().unwrap();
        let n = g.slots();
        std::thread::scope(|sc| {
            // Owned here, so that a panic drops the queued jobs' reply channels and the request threads end (the
            // scope then joins them and the panic goes on).
            let (jobs, mut s) = (jobs, Sched { held: vec![false; n], freed: vec![0; n], who: vec![0; n], piped: Sched::wants_pipe(g), ..Default::default() });
            let mut open = true;
            let (lost, failing) = (g.reload_flag(), g.failing_flag());
            // Start the requests that came, each on its own thread.
            let intake = |open: &mut bool, wake: &mut Option<_>| {
                while *open && wake.is_none() && next.lock().unwrap().is_none() {
                    let parked = self.parked.lock().unwrap().take();
                    match parked.map_or_else(|| rx.try_recv(), Ok) {
                        // A chat request names another model: it waits while the replies in progress end.
                        Ok(x) if let Some(p) = self.other(&x.1, Some(target)) => { *self.parked.lock().unwrap() = Some(x); *wake = Some(p); }
                        Ok((c, q, i, hold)) => {
                            live.fetch_add(1, Relaxed);
                            let (tx, lost, failing, tok, tpl, jinja, name, target, next, live, last) = (tx.clone(), lost.clone(), failing.clone(), &**tok, *tpl, *jinja, name.clone(), target.clone(), &next, &live, &last);
                            sc.spawn(move || {
                                let chat = self.wants_model(&q);
                                let mut l = Loaded { r: Runner::Slot(Client { tx, lost, failing, slot: None, owner: 0, #[cfg(feature = "cvec")] cvec: self.cvec_on.load(Relaxed), conn: None, started: None }), tok, tpl, jinja, name, target };
                                let mut nx = None;
                                // A panic still gives back the counts below, so the model thread can switch models.
                                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handle(c, q, Some(&mut l), e, self, i, &mut nx)))
                                    .unwrap_or_else(|_| Err(anyhow::anyhow!("panicked")));
                                drop((l, hold));
                                self.waiting.fetch_sub(1, Relaxed);
                                if let Err(e) = res { say!("request {i}: {e:#}"); serve::exit_if_gpu_dead(&e); }
                                if let Some(action) = nx { queue_action(next, action); }
                                if chat { *last.lock().unwrap() = Instant::now(); }
                                live.fetch_sub(1, Relaxed);
                            });
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => *open = false,
                    }
                }
            };
            let mut failed: Option<Instant> = None;
            loop {
                // Nothing runs any more (`GpuModel::must_reload`): the requests get their errors, then the process ends, as
                // for a lost device, and a service manager starts it again.
                // No request starts any more: `intake` is not reached, and what waits in the queue ends with the process.
                if g.must_reload() {
                    if gave_up(*failed.get_or_insert_with(Instant::now), live.load(Relaxed)) {
                        say!("a GPU failure left the model in an unknown state: exiting with status 1 (restart the server)");
                        std::process::exit(1);
                    }
                    s.refuse(g, &jobs, &self.stats);
                    continue;
                }
                intake(&mut open, &mut wake);
                if open && self.stopped() { say!("stopped"); open = false; }
                // Once a load or unload is requested, stop dispatching queued requests and drain every worker before
                // returning the action to the model loop. This keeps the runner alive through active generations.
                if (!open || wake.is_some() || next.lock().unwrap().is_some()) && live.load(Relaxed) == 0 { break; }
                // A request that comes now stays in the queue and loads the model again.
                if live.load(Relaxed) == 0 && self.idle.lock().unwrap().is_some_and(|d| last.lock().unwrap().elapsed() >= d) { idle = true; break; }
                s.take(&jobs, s.wait(), g, &self.stats);
                for j in std::mem::take(&mut s.slot_jobs) {
                    match j {
                        Job::Slot { slot, action, file, owner, back } => {
                            let busy = s.held.get(slot).copied().unwrap_or(false);
                            let result = if busy { Err(anyhow::anyhow!("slot {slot} is busy with a request")) } else { slot_action(g, slot, &action, file, owner) };
                            if !busy && slot < n { self.stats.lock().unwrap().slot_list[slot] = idle_slot(g, slot); }
                            let _ = back.send(result);
                        }
                        Job::Vram { reserve, back } => { let _ = back.send(g.vram_reserve(reserve)); }
                        _ => unreachable!("only slot and vram jobs are queued here"),
                    }
                }
                // Prefill between decode steps, in the free slot whose saved state the prompt extends the furthest, else
                // the least recently used one.
                s.chats.retain(|j| !matches!(j, Job::Chat { gone, .. } | Job::Image { gone, .. } if gone.load(Relaxed)));
                // Models with a batched forward prefill the queued prompts together, one free slot each.
                let lim = g.batch_cap().max(1);
                let fits = |c: &Job| matches!(c, Job::Chat { ids, .. } if ids.len() <= g.ctx());
                let mut adm: Vec<(usize, Job)> = vec![];
                // An image prompt runs alone, in the free slot whose saved state its cache keys extend the furthest
                // (the keys `prefill_image_with` matches), else the least recently used one. Taking the least
                // recently used slot outright sent every turn of a conversation that holds an image to another slot
                // than the one with its state: with several slots each turn prefilled from a stale or foreign state.
                if let Some(j) = s.next_chat().filter(|&j| matches!(s.chats[j], Job::Image { .. })) {
                    let Job::Image { p, hashes, keep, owner, #[cfg(feature = "cvec")] cvec, .. } = &s.chats[j] else { unreachable!() };
                    let keep = if hashes.len() == p.images.len() { (*keep).min(p.ids.len() - 1) } else { 0 };
                    let keys = p.cache_keys(hashes);
                    let pick = (0..n).filter(|&i| !s.held[i]).max_by_key(|&i| {
                        let (sv, o) = g.slot_saved(i);
                        #[cfg(feature = "cvec")]
                        let cv_ok = !g.has_cvec() || g.slot_saved_cvec(i) == *cvec;
                        #[cfg(not(feature = "cvec"))]
                        let cv_ok = true;
                        (if o == *owner && cv_ok && keys[..keep].starts_with(sv) { sv.len() } else { 0 }, std::cmp::Reverse(s.freed[i]))
                    });
                    if let Some(sl) = pick { adm.push((sl, s.chats.remove(j).unwrap())); }
                }
                while adm.len() < lim && !matches!(adm.first(), Some((_, Job::Image { .. }))) {
                    let Some(j) = s.next_chat() else { break };
                    if !adm.is_empty() && !(fits(&s.chats[j]) && fits(&adm[0].1)) { break; }
                    let Job::Chat { ids, keep, owner, #[cfg(feature = "cvec")] cvec, .. } = &s.chats[j] else { break };
                    let Some(sl) = (0..n).filter(|&i| !s.held[i]).max_by_key(|&i| {
                        // The saved state the prompt extends, or with `--ctx-checkpoints` a checkpoint it continues;
                        // only states taken under the request's control vector setting.
                        #[cfg(feature = "cvec")]
                        let cvr = *cvec;
                        #[cfg(not(feature = "cvec"))]
                        let cvr = false;
                        (g.slot_match(i, ids, *keep, *owner, cvr), std::cmp::Reverse(s.freed[i]))
                    }) else { break };
                    // Held while the rest are chosen, so that `next_chat` counts it against its key.
                    (s.held[sl], s.who[sl]) = (true, *owner);
                    adm.push((sl, s.chats.remove(j).unwrap()));
                }
                for (sl, _) in &adm { s.held[*sl] = false; }
                if !adm.is_empty() {
                    {
                        let mut st = self.stats.lock().unwrap();
                        for (sl, job) in &adm {
                            let (owner, total) = match job {
                                Job::Chat { ids, owner, .. } => (*owner, ids.len()),
                                Job::Image { p, owner, .. } => (*owner, p.ids.len()),
                                _ => unreachable!(),
                            };
                            st.slot_list[*sl].begin(owner, total);
                        }
                    }
                    // Between two prefill forwards the decoding slots run for as long as the forward before took, so
                    // long prompts share the GPU with them evenly instead of stalling them.
                    // ponytail: an even share; weigh it (or cap the prompt's chunk) if first-token time matters more.
                    let (started, mut t0) = (Instant::now(), Instant::now());
                    let res: Vec<anyhow::Result<(Vec<f32>, usize)>> = {
                        let mut between = |g: &mut GpuModel| {
                            {
                                let mut st = self.stats.lock().unwrap();
                                for (sl, _) in &adm { st.slot_list[*sl].advance(g.slot_position(*sl)); }
                            }
                            let end = Instant::now() + t0.elapsed();
                            s.between(g, &jobs, &tx, &self.stats, end)?;
                            t0 = Instant::now();
                            Ok(())
                        };
                        if adm.len() > 1 {
                            let prefill_res = (|| -> anyhow::Result<_> {
                                let mut list = Vec::with_capacity(adm.len());
                                for (sl, c) in &adm {
                                    let Job::Chat { ids, sys, keep, owner, #[cfg(feature = "cvec")] cvec, .. } = c else { unreachable!() };
                                    #[cfg(feature = "cvec")]
                                    g.set_slot_cvec(*sl, *cvec)?;
                                    list.push((*sl, *owner, &ids[..], *sys, *keep));
                                }
                                g.prefill_slots_cancellable(&list, &mut between, &|i| {
                                    matches!(&adm[i].1, Job::Chat { gone, .. } if gone.load(Relaxed))
                                })
                            })();
                            match prefill_res {
                                Ok(v) => v,
                                Err(e) => adm.iter().map(|_| Err(serve::copy_err(&e))).collect(),
                            }
                        } else {
                            match &adm[0] {
                                (sl, Job::Chat { ids, sys, keep, owner, gone, #[cfg(feature = "cvec")] cvec, .. }) => {
                                    g.use_slot(*sl);
                                    g.owner = *owner;
                                    vec![serve::PrefillWatch::Flag(gone.clone()).run(|| {
                                        #[cfg(feature = "cvec")]
                                        g.set_slot_cvec(*sl, *cvec)?;
                                        g.prefill_cached_with(ids, *sys, *keep, &mut between)
                                    })]
                                }
                                (sl, Job::Image { p, embs, hashes, sys, keep, owner, gone, #[cfg(feature = "cvec")] cvec, .. }) => {
                                    g.use_slot(*sl);
                                    g.owner = *owner;
                                    vec![serve::PrefillWatch::Flag(gone.clone()).run(|| {
                                        #[cfg(feature = "cvec")]
                                        g.set_slot_cvec(*sl, *cvec)?;
                                        g.prefill_image_cached_with(p, embs, hashes, *sys, *keep, &mut between)
                                    })]
                                }
                                _ => unreachable!(),
                            }
                        }
                    };
                    for ((sl, c), r) in adm.into_iter().zip(res) {
                        let (Job::Chat { owner, back, .. } | Job::Image { owner, back, .. }) = c else { unreachable!() };
                        (s.held[sl], s.who[sl]) = (r.is_ok(), owner);
                        // A client that left during the prefill takes no slot.
                        if back.send(r.map(|(l, u)| (l, u, sl, started))).is_err() && s.held[sl] {
                            s.held[sl] = false;
                            s.tick += 1;
                            s.freed[sl] = s.tick;
                        }
                        let snapshot = &mut self.stats.lock().unwrap().slot_list[sl];
                        if s.held[sl] { snapshot.advance(snapshot.n_prompt_tokens); }
                        else { *snapshot = idle_slot(g, sl); }
                    }
                    gpu_model_stats(g, &mut self.stats.lock().unwrap());
                }
                s.dispatch(g, &jobs, &tx, &self.stats, None, &mut || intake(&mut open, &mut wake));
            }
        });
        match (next.into_inner().unwrap(), wake) { (Some(Action::Load(p, w)), _) => Next::Load(p, w), (Some(Action::Unload(w)), _) => Next::Unload(w), (None, Some(p)) => Next::Wake(p), (None, None) if idle => Next::Idle, _ => Next::Stop }
    }
}

/// Resolve `--mtp-model` / `--draft-model` (`.gguf` file, HF `.safetensors` file, or directory containing either
/// `model.gguf`/`model-dflash-q8_0.gguf` or `model.safetensors` + `config.json`) and open it as a companion GGUF.
/// If `.gguf` is missing (or `STRATA_EAGLE3_RECONVERT` / `STRATA_DFLASH_RECONVERT` is set) and `.safetensors` +
/// `config.json` are present, converts natively in Rust.
fn open_mtp_gguf(path: Option<&Path>) -> anyhow::Result<Option<Gguf>> {
    let Some(p) = path else { return Ok(None) };
    let reconvert = std::env::var_os("STRATA_DFLASH_RECONVERT").is_some()
        || std::env::var_os("STRATA_EAGLE3_RECONVERT").is_some();
    let cfg_probe = if p.is_dir() {
        p.join("config.json")
    } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        p.with_file_name("config.json")
    } else {
        PathBuf::new()
    };
    let is_dflash = cfg_probe.exists() && rusting_strata::gguf::is_dflash_config(&cfg_probe);
    let use_q8 = std::env::var_os("STRATA_DFLASH_Q8").is_some_and(|v| v != "0");
    let gguf_name = if is_dflash {
        if use_q8 { "model-dflash-q8_0.gguf" } else { "model-dflash-q4_0.gguf" }
    } else {
        "model.gguf"
    };
    let (mut gguf, st_cfg) = if p.is_dir() {
        (p.join(gguf_name), Some((p.join("model.safetensors"), p.join("config.json"))))
    } else if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        let out = if is_dflash { p.with_file_name(gguf_name) } else { p.with_extension("gguf") };
        (out, Some((p.to_path_buf(), p.with_file_name("config.json"))))
    } else if p.extension().and_then(|e| e.to_str()) == Some("bin") {
        (p.with_file_name("model.gguf"), None)
    } else {
        (p.to_path_buf(), None)
    };
    if p.is_dir() && !gguf.exists() && !p.join("model.safetensors").exists() {
        // A directory with shards picks the first shard, not `…-00001-of-00004`'s neighbours: `found.sort()` puts
        // `…-00002-…` first once there are ten or more shards.
        if let Ok(rd) = std::fs::read_dir(p) {
            let mut found: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|f| f.extension().and_then(|e| e.to_str()) == Some("gguf"))
                .collect();
            found.sort();
            let sharded = |f: &PathBuf| f.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("-of-"));
            match found.iter().position(sharded) {
                Some(i) => gguf = found.swap_remove(i),
                None => { if let Some(first) = found.into_iter().next() { gguf = first; } }
            }
        }
    }
    if let Some((st, cfg)) = st_cfg
        && (!gguf.exists() || reconvert)
        && st.exists()
        && cfg.exists()
    {
        if is_dflash {
            say!("note: native Rust DFlash conversion {} -> {}", st.display(), gguf.display());
            rusting_strata::gguf::convert_safetensors_dflash_to_gguf(&st, &cfg, &gguf, 40)?;
        } else {
            say!("note: native Rust EAGLE3 conversion {} -> {}", st.display(), gguf.display());
            rusting_strata::gguf::convert_safetensors_eagle3_to_gguf(&st, &cfg, &gguf, 48)?;
        }
    }
    anyhow::ensure!(
        gguf.exists(),
        "{}: not found (for PyTorch .bin EAGLE3 checkpoints, convert first via tools/convert_eagle3_to_gguf.py)",
        gguf.display()
    );
    Ok(Some(Gguf::open(&gguf)?))
}

/// Loads `model`, answers `w` (the /api/load request that asked for it) and serves until another model is asked
/// for or `--auto-unload` ends it. The model and its GPU memory are freed on return.
/// A model file's name without `.gguf`: its name in `/v1/models` and in the replies unless `--alias` gives one.
fn stem(p: &Path) -> String { model_name(p.file_name().and_then(|n| n.to_str()).unwrap_or("strata.gguf")) }

/// A model file's name as the server shows it: without `.gguf` and without the `-00001-of-0000N` of a split model's
/// first shard (issue #210).
fn model_name(file: &str) -> String {
    serve::shard(file).map_or(file.strip_suffix(".gguf").unwrap_or(file), |(stem, _)| stem).to_string()
}

/// Whether a runner should use the GPU for `cfg`, rejecting explicit GPU requests on CPU-only architectures before
/// opening backends, preflighting pipelines, or contacting RPC workers.
fn check_runner_admission(cfg: &rusting_strata::config::ModelConfig, gpu: bool, cpu_fallback: bool) -> anyhow::Result<bool> {
    if !gpu { return Ok(false); }
    if !cfg.supports_gpu() {
        if cpu_fallback {
            say!("{}: GPU execution is not supported yet, running on the CPU", cfg.arch);
            return Ok(false);
        }
        cfg.ensure_gpu_supported()?;
    }
    Ok(true)
}

/// The models the server offers: the models folder, the Hugging Face and llama.cpp caches, then `--model` and the
/// files `/api/load` was given by path, if they are elsewhere. The `--router` models come first, in file order, under
/// their aliases. When `gpu_only` is true, CPU-only architectures are excluded from folder/cache discovery.
fn offered(dir: &Path, model: Option<&PathBuf>, extra: &[PathBuf], routed: &[Routed], gpu_only: bool) -> Vec<(String, ModelTarget, u64)> {
    let mut v = serve::list_models_for(dir, gpu_only);
    for m in serve::cached_models_for(gpu_only) { if !v.iter().any(|x| x.1 == m.1) { v.push(m); } }
    for p in model.into_iter().chain(extra) {
        if !v.iter().any(|x| same_file(&x.1, p)) { v.push((p.display().to_string(), p.clone(), std::fs::metadata(p).map_or(0, |m| m.len()))); }
    }
    // Hide folder/cache copies of routed files, but keep every section, including aliases of one file.
    v.retain(|(_, p, _)| !routed.iter().any(|r| same_file(p, &r.path)));
    routed.iter().enumerate().map(|(i, r)| {
        (r.alias.clone(), ModelTarget::routed(i, r), std::fs::metadata(&r.path).map_or(0, |m| m.len()))
    }).chain(v.into_iter().map(|(id, p, n)| (id, ModelTarget::file(p), n))).collect()
}

/// The file of a `--router` model: `model` as a path (relative to `base`, the router file's folder), else a Hugging
/// Face model, `owner/repo/file.gguf` or `owner/repo:TAG` (the one model file whose name holds TAG, in any case), from
/// the hub cache or the models folder `dir`, else downloaded into `dir` as the page's downloads are.
fn resolve_model(model: &str, base: &Path, dir: &Path) -> anyhow::Result<PathBuf> {
    let p = base.join(model);
    if p.is_file() { return Ok(p); }
    let (repo, file, tag) = match model.split_once(':') {
        Some((repo, tag)) => (repo, None, tag),
        None => match model.match_indices('/').nth(1) { Some((i, _)) => (&model[..i], Some(&model[i + 1..]), ""), None => (model, None, "") },
    };
    anyhow::ensure!(hf::valid_repo(repo) && (file.is_some_and(|f| f.ends_with(".gguf")) || !tag.is_empty()),
        "{model}: no such file ({}), and not a Hugging Face model (owner/repo/file.gguf or owner/repo:Q4_K_M)", p.display());
    let hub = serve::cached_models();
    let (prefix, owner) = (format!("hf/{repo}/"), repo.split('/').next().unwrap_or_default());
    let local = |f: &str| hub.iter().find(|m| m.0.strip_prefix(&prefix) == Some(f)).map(|m| m.1.clone())
        .or_else(|| { let n = hf::local_name(f)?; [dir.join(owner).join(n), dir.join(n)].into_iter().find(|p| p.is_file()) });
    let file = match file {
        Some(f) => f.to_string(),
        None => {
            let t = tag.to_ascii_lowercase();
            let has = |f: &str| f.rsplit('/').next().unwrap_or(f).to_ascii_lowercase().contains(&t);
            // Offline first: the repo's one file with the tag in the hub cache.
            let cached: Vec<&str> = hub.iter().filter_map(|m| m.0.strip_prefix(&prefix)).filter(|f| has(f)).collect();
            if let [f] = cached[..] { f.to_string() } else {
                let all = hf::list(repo)?;
                let hits: Vec<&str> = all.iter().map(|x| x.0.as_str()).filter(|f| has(f)).collect();
                match hits[..] {
                    [f] => f.to_string(),
                    [] => anyhow::bail!("{repo} has no model file with {tag:?} in its name: {}", all.iter().map(|x| x.0.as_str()).collect::<Vec<_>>().join(", ")),
                    _ => anyhow::bail!("{tag:?} is in several file names of {repo} ({}): give owner/repo/file.gguf", hits.join(", ")),
                }
            }
        }
    };
    if let Some(p) = local(&file) { return Ok(p); }
    say!("downloading {file} of {repo} into {}", dir.display());
    let progress = std::sync::Mutex::new(hf::Progress::default());
    std::thread::scope(|sc| {
        let h = sc.spawn(|| hf::download(repo, &file, dir, &progress));
        let mut last = Instant::now();
        while !h.is_finished() {
            std::thread::sleep(Duration::from_millis(200));
            if last.elapsed() >= Duration::from_secs(10) {
                last = Instant::now();
                let g = progress.lock().unwrap();
                say!("downloading {file}: {} of {} MiB", g.done >> 20, g.total >> 20);
            }
        }
        h.join().expect("download thread")
    })?;
    local(&file).with_context(|| format!("{repo} {file}: downloaded, but not in {}", dir.display()))
}

/// `default-model` of a `--router` file: the model of the section named `m`, else `m` as `resolve_model` finds it (a path
/// relative to `base`, the router file's folder, or a Hugging Face model, downloaded into `dir` if missing).
fn default_target(m: &str, routed: &[Routed], base: &Path, dir: &Path) -> anyhow::Result<ModelTarget> {
    match ModelTarget::by_alias(m, routed) {
        Some(target) => Ok(target),
        None => Ok(ModelTarget::by_path(resolve_model(m, base, dir)?, routed)),
    }
}

// Return the context the runner actually used. It can differ from the server's --ctx default.
fn serve_model(target: &ModelTarget, mut engine: Engine, s: &Serving, w: &mut Option<TcpStream>) -> anyhow::Result<(Next, usize)> {
    engine.notes.clear();
    let model = target.path.as_path();
    say!("loading {}", model.display());
    let name = s.name(target);
    {
        let mut st = s.stats.lock().unwrap();
        st.unload(Some(name.clone()));
        st.file = stem(model);
        st.ctx = engine.ctx;
        st.ram_cap = engine.ram_cap();
    }
    let g = engine.open_model_with_defer(model, rusting_strata::gguf::preload_defer_in_serve())?;
    if let Some(codec) = &s.kv_codec { codec.validate_model(&g)?; }
    engine.take_sampling(&g);
    engine.own_warn(&g);
    let arch = g.get("general.architecture")?.as_str().context("general.architecture")?;
    let own = rusting_strata::config::OWN_ARCHS.contains(&arch);
    if own { engine.prepare_own_kv(false)?; }
    engine.own_calib(model);
    s.stats.lock().unwrap().ctx_train = g.meta.get(&format!("{arch}.context_length")).and_then(|v| v.as_u64());
    let tok = Tokenizer::from_gguf(&g)?;
    let (tpl, jinja) = template(&g, &engine)?;
    // `/api/load` can change `--device` and `--vram-margin` for this model; `ds_env` set what the server started with.
    engine.own_margin()?;
    engine.vision_gpu()?;
    engine.own_reserve(&g);
    // Declared before the model, so it is dropped after it.
    let _own = own.then(|| OwnState::new(arch));
    #[cfg(feature = "cvec")]
    let _cvec_own = engine.install_own_cvec(arch)?;
    let (aux_g, m);
    let mut r = if _own.is_some() {
        aux_g = match arch {
            rusting_strata::nemochonk::ARCH => open_mtp_gguf(engine.nemo_head_path())?,
            "gemma4" => open_mtp_gguf(engine.g4_mtp_path())?,
            _ => None,
        };
        let mmproj = engine.mmproj_for(model);
        Runner::Own(match arch {
            "gemma4" => rusting_strata::gemma4::serve(&g, &tok, &name, mmproj.as_deref(), engine.g4_mtp(&aux_g), engine.sampler(), engine.seed)?,
            "glm5-next" => rusting_strata::glm::serve(&g, &tok, &name)?,
            "deepseek41" => { engine.ds_threads(); rusting_strata::deepseek::chat::serve_images(&g, &tok, &name, mmproj)? }
            rusting_strata::hy4::ARCH => rusting_strata::hy4::chat::serve(&g, &tok, &name)?,
            rusting_strata::cascade::ARCH => rusting_strata::cascade::chat::serve(&g, &tok, &name, engine.think_default)?,
            rusting_strata::kolibri::ARCH => rusting_strata::kolibri::chat::serve(&g, &tok, &name)?,
            rusting_strata::gigachat4::ARCH => rusting_strata::gigachat4::chat::serve(&g, &tok, &name)?,
            rusting_strata::raon::ARCH => rusting_strata::raon::chat::serve(&g, &tok, &name)?,
            rusting_strata::nemochonk::ARCH => rusting_strata::nemochonk::chat::serve(&g, &tok, &name, engine.sampler(), engine.seed, engine.thinking_budget, engine.think_default, engine.nemo_head(&g, &aux_g), mmproj.as_deref())?,
            rusting_strata::muse_glimmer::ARCH => rusting_strata::muse_glimmer::serve(&g, &tok, &name, mmproj, engine.draft_model.clone(), engine.think_default)?,
            _ => rusting_strata::inkling2::chat::serve(&g, &tok, &name, rusting_strata::inkling2::chat::Inkling2Opts {
                max_ctx: 0, sampler: engine.sampler(), seed: engine.seed, thinking_budget: engine.thinking_budget, think_default: engine.think_default,
                mmproj, draft_model: engine.draft_model.clone(), ngram_cfg: engine.ngram_config()? }, Some(s.stats.clone()))?,
        })
    } else {
        aux_g = open_mtp_gguf(engine.aux_model_path())?;
        m = engine.load_text_model(&g, aux_g.as_ref())?;
        engine.text_runner(&m, model)?
    };
    if let Some(codec) = &s.kv_codec {
        let Runner::Gpu(gpu) = &r else { anyhow::bail!("--kv-codec requires CUDA or Vulkan") };
        gpu.validate_codec(codec)?;
        if gpu.parts().count() > 1 {
            say!("KV codec: Q4SHR001, local layer split with replicated bands, fresh {} prefill per request", engine.kv);
        } else {
            say!("KV codec: Q4SHR001, 2048 bytes per historical token, fresh {} prefill per request", engine.kv);
        }
    }
    // Serving decodes one reply after a (usually cached) prompt: follow the reply's routing, not the prompt's.
    #[cfg(feature = "cvec")]
    {
        let meta = match &r {
            Runner::Gpu(g) => g.cvec_info(),
            Runner::Cpu(m, _) => m.cvec_info(),
            Runner::Own(_) => rusting_strata::cvec::active_info(),
            _ => None,
        };
        *s.cvec_meta.lock().unwrap() = meta;
    }
    if let Runner::Gpu(g) = &mut r {
        g.set_decode_only(true);
    }
    #[cfg(feature = "cvec")]
    s.cvec_on.store(match &r {
        Runner::Gpu(g) => g.cvec_enabled(),
        Runner::Cpu(m, _) => m.cvec_enabled(),
        Runner::Own(_) => rusting_strata::cvec::active_info().is_some() && rusting_strata::cvec::active_enabled(),
        _ => false,
    }, Relaxed);
    if r.expert_bytes_per_token() > 0 {
        // Prefill fills the expert cache; eight decode steps then initialize the decode kernels and GPU state so the
        // first real reply is not the one paying that one-time cost.
        rusting_strata::serve::try_warm_up(&tok, |ids| {
            let ids = &ids[..ids.len().min(engine.ctx)];
            let warm = |r: &mut Runner| -> anyhow::Result<()> {
                r.prefill(ids)?;
                let t = *ids.last().unwrap_or(&0);
                for _ in 0..8.min(engine.ctx.saturating_sub(ids.len())) { r.step(t)?; }
                r.reset()
            };
            if let Err(e) = warm(&mut r) {
                if vram_short(&e) && !serve::gpu_dead(&e) && let Runner::Gpu(g) = &mut r
                    && g.shrink_for_warmup().context("out of memory during warm-up, resizing expert cache failed")? {
                    say!("warm-up ran out of memory, retrying once with fewer expert slots");
                    r.reset()?;
                    return warm(&mut r).context("model warm-up retry failed");
                }
                return Err(e.context("model warm-up failed"));
            }
            Ok(())
        })?;
    }
    // Start deferred page-cache preload now that GPU upload (and warm-up, unless STRATA_WARMUP=0) finished.
    g.start_deferred_preload();
    {
        let mut st = s.stats.lock().unwrap();
        st.loading = false;
        st.notes = engine.notes.clone();
        st.last_error = None;
        st.finish_request();
        (st.backend, st.device, st.ctx, st.slots) = match &r {
            Runner::Gpu(g) => (g.gpu.name().into(), g.parts().map(|p| p.gpu.device()).collect::<Vec<_>>().join(" + "), engine.ctx, g.slots()),
            Runner::Own(_) => { let d = rusting_strata::deepseek::mat::dev_stats(); (d.as_ref().map_or("cpu", |d| d.0).into(), d.map(|d| d.1).unwrap_or_default(), rusting_strata::ctx_limit(st.ctx_train.unwrap_or(0) as usize), 1) }
            _ => (r.backend_name().into(), String::new(), engine.ctx, 1),
        };
        st.own = matches!(r, Runner::Own(_));
        gpu_stats(&r, &mut st);
    }
    let mut l = Loaded { r, tok: &tok, tpl: if _own.is_some() { Template::Xml } else { tpl }, jinja: jinja.as_ref(), name: name.clone(), target: target.clone() };
    // The Raon GGUF's steering levels, with the default RaonConfig uses when it names none (src/raon/mod.rs:115).
    let raon_names: Option<Vec<String>> = (arch == rusting_strata::raon::ARCH && g.meta.contains_key("raon1.reasoning_effort.alpha")).then(|| {
        g.meta.get("raon1.reasoning_effort.names")
            .and_then(|v| v.as_arr())
            .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect::<Vec<_>>())
            .filter(|n| !n.is_empty())
            .unwrap_or_else(|| ["low".to_string(), "medium".to_string(), "high".to_string()].to_vec())
    });
    s.stats.lock().unwrap().efforts = effort_levels(arch, l.tpl, raon_names.as_deref());
    say!("loaded {}", l.name);
    if let Some(mut w) = w.take() {
        let b = json!({"loaded": l.name}).to_string();
        let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&w));
    }
    let next = s.serve(Some(&mut l), &engine);
    let (own_drafts, ctx) = {
        let mut st = s.stats.lock().unwrap();
        let ctx = st.ctx;
        let d = matches!(l.r, Runner::Own(_)).then(|| st.draft_kind.zip(st.drafts)).flatten();
        st.unload(None);
        (d, ctx)
    };
    #[cfg(feature = "cvec")]
    {
        *s.cvec_meta.lock().unwrap() = None;
        s.cvec_on.store(false, Relaxed);
    }
    if let Some((kind, (proposed, accepted))) = own_drafts && proposed > 0 {
        say!("{kind} drafts accepted {accepted}/{proposed} ({:.1}%)", 100.0 * accepted as f64 / proposed as f64);
    }
    // A failed profile save must not stop the server between two models.
    if let Err(e) = l.r.finish() { say!("{e:#}"); }
    Ok((next, ctx))
}

/// The side panel's device memory, expert cache and MTP counts, and every slot's record for `GET /slots`.
fn checkpoint_profiles(g: &GpuModel) {
    for part in g.parts() {
        if let Some(cache) = &part.cache && let Err(e) = cache.save_profile() {
            say!("saving expert profile: {e:#}");
        }
    }
}

fn gpu_stats(r: &Runner, s: &mut serve::Stats) {
    match r {
        Runner::Gpu(g) => { gpu_model_stats(g, s); publish_slots(g, s); }
        Runner::Own(_) => {
            s.vram = rusting_strata::deepseek::mat::dev_stats().and_then(|d| d.2);
            s.experts = rusting_strata::nemochonk::forward::expert_hits_opt().map(|(h, t)| (h, t.saturating_sub(h)));
        }
        _ => {}
    }
}

/// What a model outside the main engine leaves in the process: the GPUs of `deepseek::mat` and the `STRATA_*`
/// defaults its architecture set. Dropping it frees the GPUs and puts the variables back, so the next model (of any
/// architecture) starts clean. The flag marks nemochonk, whose expert counters start clean with it.
struct OwnState(bool, Vec<(&'static str, Option<std::ffi::OsString>)>);

impl OwnState {
    /// Called before a model of its own forward opens the GPUs (`Engine::own_margin` has set its `--vram-margin`);
    /// remembers the environment to restore on drop.
    fn new(arch: &str) -> OwnState {
        OwnState(arch == rusting_strata::nemochonk::ARCH, ["STRATA_DS_GPU", "STRATA_DS_GPU_FRACTION", "STRATA_DS_GPU_EXPERTS", "STRATA_DS_NOEVICT", "STRATA_GLM_PREFETCH"].map(|k| (k, std::env::var_os(k))).into())
    }
}

impl Drop for OwnState {
    fn drop(&mut self) {
        if self.0 { rusting_strata::nemochonk::forward::reset(); }
        // `dev_free` clears the margin too.
        rusting_strata::deepseek::mat::dev_free();
        for (k, v) in &self.1 {
            unsafe { match v { Some(v) => std::env::set_var(k, v), None => std::env::remove_var(k) } }
        }
    }
}

fn gpu_model_stats(g: &GpuModel, s: &mut serve::Stats) {
    // Over every device of a layer split (issue #205). Unknown once the cards must not be asked any more.
    s.vram = if g.must_reload() { None } else { g.parts().try_fold((0, 0), |a, p| p.gpu.mem_info().ok().map(|(f, t)| (a.0 + (t - f) as u64, a.1 + t as u64))) };
    s.experts = g.parts().any(|p| p.cache.is_some()).then(|| g.parts().fold((0, 0), |a, p| (a.0 + p.hits as u64, a.1 + p.misses as u64)));
    s.drafts = (g.drafts.0 > 0).then_some((g.drafts.0 as u64, g.drafts.1 as u64));
    s.draft_kind = (g.drafts.0 > 0).then(|| gpu_draft_kind(g));
}

/// Whether to end the process after a failure at `since`: once no request is live, or after 10 s.
fn gave_up(since: Instant, live: usize) -> bool { live == 0 || since.elapsed() >= Duration::from_secs(10) }

fn idle_slot(g: &GpuModel, i: usize) -> serve::SlotSnapshot {
    let (saved, owner) = g.slot_saved(i);
    serve::SlotSnapshot { id: i, n_ctx: g.ctx(), is_processing: false, n_ctx_processed: saved.len(),
        n_prompt_tokens: 0, n_prompt_tokens_processed: 0,
        n_cache_tokens: saved.len(), owner, search_start: 0, n_evaluated_tokens: 0 }
}

fn publish_slots(g: &GpuModel, s: &mut serve::Stats) {
    s.slot_list = (0..g.slots()).map(|i| idle_slot(g, i)).collect();
}

/// Default models folder: `$XDG_DATA_HOME`, `%LOCALAPPDATA%` on Windows, else `~/.local/share`.
/// The totals behind `rustingstrata stats`, next to the default models folder.
fn usage_file() -> PathBuf { models_dir_default().with_file_name("usage.json") }

fn models_dir_default() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME").or_else(|| std::env::var_os("LOCALAPPDATA")).map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".local/share"))
        .join("rusting_strata").join("models")
}

fn open_browser(url: &str) {
    #[cfg(windows)]
    let r = std::process::Command::new("cmd").args(["/c", "start", "", url]).spawn();
    #[cfg(target_os = "macos")]
    let r = std::process::Command::new("open").arg(url).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let r = std::process::Command::new("xdg-open").arg(url).spawn();
    if let Err(e) = r { say!("could not open a browser ({e}); open {url}"); }
}

/// One Messages API stream event.
fn sse(w: &mut impl Write, v: serde_json::Value) -> anyhow::Result<()> { Ok(write!(w, "event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap_or_default())?) }

/// A whole reply split into (reasoning, answer) at `</think>`, as a streamed reply is split piece by piece.
fn split_think(open: bool, text: &str) -> (String, String) {
    let mut th = Think::new(open);
    let (mut r, mut a) = th.feed(text);
    let (r2, a2) = th.finish();
    r += &r2;
    a += &a2;
    (r, a)
}

/// The content of a whole Messages API reply: the reasoning as a `thinking` block (its signature empty: a local model
/// has none to give), then the answer as a `text` block, then the tool calls.
fn anthropic_content(reasoning: &str, text: &str, uses: Vec<serde_json::Value>) -> Vec<serde_json::Value> {
    let thinking = (!reasoning.is_empty()).then(|| json!({"type": "thinking", "thinking": reasoning, "signature": ""}));
    let text = (!text.is_empty()).then(|| json!({"type": "text", "text": text}));
    thinking.into_iter().chain(text).chain(uses).collect()
}

/// A streamed Messages API reply: the reasoning as a `thinking` block, then the answer as a `text` block. Each block
/// starts with its first piece and stops before the next one starts; `next` is the index the next block (a tool
/// call) takes. A thinking block gets an empty `signature_delta` before it stops, as the API requires.
struct AnthStream { think: Think, open: Option<bool>, next: usize }

impl AnthStream {
    fn new(think_open: bool) -> AnthStream { AnthStream { think: Think::new(think_open), open: None, next: 0 } }
    /// Sends what is safe to send of `t` (a `</think>` split over two pieces waits for the second).
    fn feed(&mut self, w: &mut impl Write, t: &str) -> anyhow::Result<()> {
        let p = self.think.feed(t);
        self.send(w, p)
    }
    /// Sends `rest` and what the splitter still holds, then stops the open block.
    fn finish(&mut self, w: &mut impl Write, rest: &str) -> anyhow::Result<()> {
        self.feed(w, rest)?;
        let p = self.think.finish();
        self.send(w, p)?;
        self.close(w)
    }
    fn send(&mut self, w: &mut impl Write, (r, a): (String, String)) -> anyhow::Result<()> {
        self.piece(w, true, &r)?;
        self.piece(w, false, &a)
    }
    fn piece(&mut self, w: &mut impl Write, thinking: bool, t: &str) -> anyhow::Result<()> {
        if t.is_empty() { return Ok(()); }
        if self.open != Some(thinking) {
            self.close(w)?;
            // The same shape as a whole reply's block; the (empty) signature also comes as a `signature_delta` at the end.
            let block = if thinking { json!({"type": "thinking", "thinking": "", "signature": ""}) } else { json!({"type": "text", "text": ""}) };
            sse(w, json!({"type": "content_block_start", "index": self.next, "content_block": block}))?;
            self.open = Some(thinking);
        }
        let delta = if thinking { json!({"type": "thinking_delta", "thinking": t}) } else { json!({"type": "text_delta", "text": t}) };
        sse(w, json!({"type": "content_block_delta", "index": self.next, "delta": delta}))
    }
    fn close(&mut self, w: &mut impl Write) -> anyhow::Result<()> {
        let Some(thinking) = self.open.take() else { return Ok(()) };
        if thinking {
            sse(w, json!({"type": "content_block_delta", "index": self.next, "delta": {"type": "signature_delta", "signature": ""}}))?;
        }
        sse(w, json!({"type": "content_block_stop", "index": self.next}))?;
        self.next += 1;
        Ok(())
    }
}

fn format_done_line(key_name: &str, last: &serve::Last, experts: &str, drafts: &str) -> String {
    let decode_s = last.decode_ms / 1e3;
    let prefill_s = last.prefill_ms / 1e3;
    // Cached prompt tokens were not prefilled again, so they do not count toward the prefill speed.
    let new_prompt = last.prompt_tokens.saturating_sub(last.cached_tokens);
    let decode_tps = if decode_s > 0.0 { last.completion_tokens as f64 / decode_s } else { 0.0 };
    let prefill_tps = if prefill_s > 0.0 { new_prompt as f64 / prefill_s } else { 0.0 };
    format!(
        "done: key={key_name} model={} prompt={} tok ({} cached) -> {} tok in {decode_s:.2} s, \
        decode {decode_tps:.1} tok/s, prefill {prefill_tps:.1} tok/s{experts}{drafts}, finish={}",
        last.model, last.prompt_tokens, last.cached_tokens, last.completion_tokens, last.finish
    )
}

/// The done line's expert suffix from two `expert_hits` snapshots: empty when nothing was routed in between.
fn hit_rate_suffix(before: (u64, u64), after: (u64, u64)) -> String {
    if after.1 > before.1 { format!(", expert hit rate {:.1}%", 100.0 * after.0.saturating_sub(before.0) as f64 / (after.1 - before.1) as f64) } else { String::new() }
}

fn llama_timings(l: &serve::Last, drafts: Option<(usize, usize)>) -> serde_json::Value {
    serve::timings(l.prompt_tokens, l.cached_tokens, l.completion_tokens, l.prefill_ms, l.decode_ms, drafts)
}

/// The chat page, served by the connection threads of `strata serve`.
use rusting_strata::serve::PAGE;

/// The Messages API needs the main engine: for another model the request gets a 400, and true is returned.
fn anthropic_refused(w: &mut TcpStream, r: &Runner) -> bool {
    let own = matches!(r, Runner::Own(_));
    if own { serve::send(w, "400 Bad Request", "application/json", r#"{"error":{"message":"the Messages API is not available for this model; use /v1/chat/completions","type":"invalid_request_error"}}"#); }
    own
}

enum Action { Load(ModelTarget, TcpStream), Unload(TcpStream) }

/// A parallel request arrived after a model transition was already claimed. Keep the first action and give this
/// caller an explicit response instead of silently dropping its connection.
fn reject_pending_action(action: Action) {
    let mut w = match action { Action::Load(_, w) | Action::Unload(w) => w };
    let b = json!({"error": {"message": "another model load or unload is already pending", "type": "conflict"}}).to_string();
    let _ = write!(w, "HTTP/1.1 409 Conflict\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&w));
}

fn reserve_action<T>(pending: &mut Option<T>, action: T) -> Result<(), T> {
    if pending.is_none() { *pending = Some(action); Ok(()) } else { Err(action) }
}

fn queue_action(next: &std::sync::Mutex<Option<Action>>, action: Action) {
    let mut pending = next.lock().unwrap();
    if let Err(action) = reserve_action(&mut pending, action) { drop(pending); reject_pending_action(action); }
}

#[cfg(test)]
mod perplexity_tests {
    use super::ppl_chunk;

    #[test]
    fn a_chunk_starts_with_bos_only_when_the_vocabulary_asks_for_one() {
        assert_eq!(ppl_chunk(&[7, 8, 9], Some(1)), [1, 8, 9]);
        assert_eq!(ppl_chunk(&[1, 8, 9], Some(1)), [1, 8, 9]);
        assert_eq!(ppl_chunk(&[7, 8, 9], None), [7, 8, 9]);
    }
}

#[cfg(test)]
mod pending_action_tests {
    use super::reserve_action;

    #[test]
    fn a_second_model_action_does_not_replace_the_first() {
        let mut pending = None;
        assert_eq!(reserve_action(&mut pending, "first"), Ok(()));
        assert_eq!(reserve_action(&mut pending, "second"), Err("second"));
        assert_eq!(pending, Some("first"));
    }
}

fn send_unload_reply(mut w: TcpStream, model: Option<&str>) {
    let b = json!({"status": "ok", "success": true, "unloaded": true, "model": model}).to_string();
    let _ = write!(w, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(&w));
}

fn handle(mut w: TcpStream, q: anyhow::Result<serve::Request>, l: Option<&mut Loaded>, e: &Engine, s: &Serving, i: usize,
    next: &mut Option<Action>) -> anyhow::Result<()> {
    // The response head of a streamed chat that waited in the queue may be out already: then a refusal is one
    // error line of the stream.
    let head_sent = q.as_ref().ok().and_then(|r| r.queued.as_ref()).is_some_and(|x| x.take());
    let send = |w: &mut TcpStream, status: &str, v: serde_json::Value| -> anyhow::Result<()> {
        let b = v.to_string();
        if head_sent { return Ok(write!(w, "data: {b}\n\n")?) }
        Ok(write!(w, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n{cors}\r\n{b}", b.len(), cors = serve::cors(w))?)
    };
    // A malformed request gets a 400 (best effort: the client may be gone) and is still logged.
    let serve::Request { method, path, host, auth, json, form, body, .. } = match q {
        Ok(q) => q,
        Err(err) => {
            let _ = send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
            return Err(err);
        }
    };
    let created = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH)?.as_secs();
    // Browsers can reach a loopback server: the Host check stops DNS rebinding, and requiring a JSON content type
    // makes a cross-site POST need a CORS preflight, which is answered only with `--cors-origin`.
    // With a key the check is not needed (a rebinding page has no key) and would refuse a reverse proxy's Host.
    // Claude Code adds `?beta=true`.
    let route = path.split('?').next().unwrap_or_default();
    let keys = s.keys.read().unwrap().clone();
    if !keys.any() && !serve::host_ok(&host, &s.addr, &s.allowed_hosts) { return send(&mut w, "403 Forbidden", json!({"error": {"message": "bad Host header: name this host with --allowed-hosts, or set --api-key", "type": "forbidden"}})); }
    // Unsupported requests never reach a handler. Keep the JSON check on every mutation.
    if method == "POST" && route.starts_with("/v1/") && !matches!(route,
        "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/vram" | "/v1/models/unload") {
        if keys.who(&auth).is_none() {
            return send(&mut w, "401 Unauthorized", json!({"error":{"message":"missing or wrong API key","type":"invalid_api_key"}}));
        }
        return send(&mut w, "404 Not Found", json!({"error":{"type":"not_supported","message":"Supported POST routes include /v1/chat/completions, /v1/messages and /v1/messages/count_tokens"}}));
    }
    // `/api/unload` also takes a form post or an empty body (a chat server's slash command), but only with a key:
    // without one, any web page could send that request from the browser of the person who runs the server.
    if method == "POST" && !json && !(matches!(route, "/api/unload" | "/v1/models/unload" | "/models/unload") && keys.any() && (form || body.is_empty())) {
        return send(&mut w, "415 Unsupported Media Type", json!({"error": {"message": "Content-Type must be application/json", "type": "invalid_request_error"}}));
    }
    let Some(who) = keys.who(&auth) else { return send(&mut w, "401 Unauthorized", json!({"error": {"message": "missing or wrong API key", "type": "invalid_api_key"}})) };
    // Customer keys may not load models, download files or read the server's stats. `/slots` is read-only slot
    // state (busy, cached tokens, owner), so it is allowed here too.
    if !who.admin && !matches!(route, "/v1/chat/completions" | "/v1/messages" | "/v1/messages/count_tokens" | "/v1/models" | "/tokenize" | "/detokenize" | "/slots") {
        return send(&mut w, "403 Forbidden", json!({"error": {"message": "this key may use only /v1/chat/completions, /v1/messages (and count_tokens), /v1/models, /slots, /tokenize and /detokenize", "type": "permission_error"}}));
    }
    match (method.as_str(), route) {
        ("GET", "/api/models") => {
            // Keep the remembered model selected, and tell the page whether it is actually asleep.
            let asleep = s.asleep.lock().unwrap().clone();
            let efforts = s.stats.lock().unwrap().efforts.clone();
            let models: Vec<_> = s.models().into_iter().map(|(id, target, n)| {
                let p = &target.path;
                let unloaded = asleep.as_ref().is_some_and(|(a, _)| a.same(&target));
                let image = match e.aux.iter().find(|(k, _)| same_file(k, p)).and_then(|(_, a)| a.0.as_ref()) {
                    Some(m) => m.as_os_str() != "none",
                    None => s.engine_for(&target, e).mmproj_for(p).is_some(),
                };
                let engine = s.engine_for(&target, e);
                let calibrations: Vec<_> = ["cuda", "hip", "vulkan"].into_iter()
                    .filter(|b| engine.backend.as_deref().is_none_or(|selected| selected == *b))
                    .filter(|b| calibration_path(p, b, &engine.device).is_file()).collect();
                json!({"id": id, "bytes": n, "image": image, "calibrations": calibrations,
                    "loaded": l.as_ref().is_some_and(|l| l.target.same(&target)) || unloaded, "unloaded": unloaded})
            }).collect();
            // The values in effect: with a model loaded, `chunk` and `mtp` include its calibration.
            let dynamic_on = match l.as_ref().map(|l| &l.r) {
                Some(Runner::Gpu(g)) => g.pf_chunk_bounds().is_some(),
                Some(_) => false,
                None => e.chunk == Some(ChunkArg::Dynamic),
            };
            let shown_chunk = match l.as_ref().map(|l| &l.r) {
                Some(Runner::Gpu(g)) => Some(g.pf_chunk()),
                _ => e.chunk.map(|c| match c { ChunkArg::Fixed(n) => n, ChunkArg::Dynamic => auto_min_chunk(e.ctx) }),
            };
            let cvec_opt: Option<serde_json::Value> = {
                #[cfg(feature = "cvec")]
                {
                    l.as_ref().and_then(|l| match &l.r {
                        Runner::Gpu(g) => g.cvec_info(),
                        Runner::Cpu(m, _) => m.cvec_info(),
                        Runner::Slot(_) | Runner::Own(_) => s.cvec_meta.lock().unwrap().clone(),
                        Runner::Spark(_) | Runner::Mixed(_) => None,
                    }).map(|mut v| {
                        v["enabled"] = json!(s.cvec_on.load(Relaxed));
                        v
                    })
                }
                #[cfg(not(feature = "cvec"))]
                { None }
            };
            let options = json!({"ctx": e.ctx, "kv": e.kv, "cache_ram": e.cache_ram, "vram_margin": if e.margin_given() { json!(e.vram_margin.join(",")) } else { json!(null) }, "mtp": e.mtp, "chunk": shown_chunk, "chunk_dynamic": dynamic_on,
                "parallel": e.parallel, "device": e.device.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(","),
                "auto_unload": s.idle.lock().unwrap().map_or(0, |d| d.as_secs()),
                "gpu": e.gpu, "ctx_train": s.stats.lock().unwrap().ctx_train,
                // The loaded model's projector and n-gram table as the page chose them ("" for the default), and the
                // projector it uses.
                "mmproj": l.as_ref().and_then(|l| e.aux.get(&l.target.path)?.0.as_ref()).map_or(String::new(), |p| p.display().to_string()),
                "ple": l.as_ref().and_then(|l| e.aux.get(&l.target.path)?.1.as_ref()).map_or(String::new(), |p| p.display().to_string()),
                "ple_rows": e.ple_rows.as_deref().unwrap_or(""),
                "threads": e.threads.unwrap_or(0),
                "mmproj_used":l.as_ref().and_then(|l| e.mmproj_for(&l.target.path)).map(|p| p.display().to_string()),
                "cvec": cvec_opt,
                // false: a GPU model with no calibration file (the page offers to calibrate it).
                "calibrated": l.as_ref().filter(|l| e.gpu && !matches!(l.r, Runner::Own(_))).map(|l| calibration_path(&l.target.path, &s.stats.lock().unwrap().backend, &e.device).exists())});
            send(&mut w, "200 OK", json!({"dir": s.dir, "models": models, "options": options, "reasoning_effort": efforts}))
        }
        #[cfg(feature = "cvec")]
        ("GET", "/api/cvec") => {
            let info = l.as_ref().and_then(|l| match &l.r {
                Runner::Gpu(g) => g.cvec_info(),
                Runner::Cpu(m, _) => m.cvec_info(),
                Runner::Slot(_) | Runner::Own(_) => s.cvec_meta.lock().unwrap().clone(),
                Runner::Spark(_) | Runner::Mixed(_) => None,
            })
            .map(|mut v| {
                v["enabled"] = json!(s.cvec_on.load(Relaxed));
                v
            })
            .unwrap_or_else(|| json!({"loaded": false, "enabled": false}));
            send(&mut w, "200 OK", info)
        }
        #[cfg(feature = "cvec")]
        ("POST", "/api/cvec") => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let Some(mut meta) = (match &l.r {
                Runner::Gpu(g) => g.cvec_info(),
                Runner::Cpu(m, _) => m.cvec_info(),
                Runner::Slot(_) | Runner::Own(_) => s.cvec_meta.lock().unwrap().clone(),
                Runner::Spark(_) | Runner::Mixed(_) => None,
            }) else {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "no control vector loaded", "type": "invalid_request_error"}}));
            };
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let req_on = if let Some(b) = v["enabled"].as_bool() {
                Some(b)
            } else if v["toggle"].as_bool() == Some(true) {
                None
            } else {
                return send(&mut w, "400 Bad Request", json!({"error": {"message": "expected {\"enabled\": bool} or {\"toggle\": true}", "type": "invalid_request_error"}}));
            };
            let on = match &mut l.r {
                Runner::Gpu(g) => {
                    let on = req_on.unwrap_or_else(|| !s.cvec_on.load(Relaxed));
                    if let Err(err) = g.set_cvec_enabled(on) {
                        return send(&mut w, "500 Internal Server Error", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}));
                    }
                    s.cvec_on.store(on, Relaxed);
                    on
                }
                Runner::Cpu(m, _) => {
                    let on = req_on.unwrap_or_else(|| !s.cvec_on.load(Relaxed));
                    m.set_cvec_enabled(on);
                    s.cvec_on.store(on, Relaxed);
                    on
                }
                Runner::Own(_) => {
                    let on = req_on.unwrap_or_else(|| !s.cvec_on.load(Relaxed));
                    s.cvec_on.store(on, Relaxed);
                    rusting_strata::cvec::set_active_enabled(on);
                    on
                }
                Runner::Slot(_) => match req_on {
                    Some(b) => { s.cvec_on.store(b, Relaxed); b }
                    None => !s.cvec_on.fetch_xor(true, std::sync::atomic::Ordering::AcqRel),
                },
                Runner::Spark(_) | Runner::Mixed(_) => return send(&mut w, "400 Bad Request", json!({"error": {"message": "no control vector loaded", "type": "invalid_request_error"}})),
            };
            meta["enabled"] = json!(on);
            if matches!(l.r, Runner::Slot(_)) {
                say!("control vector (default for new requests): {}", if on { "on" } else { "off" });
            } else {
                say!("control vector: {}", if on { "on" } else { "off" });
            }
            send(&mut w, "200 OK", meta)
        }
        // Answered once the model has loaded (or failed to).
        ("POST", "/api/load") => {
            let v = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();
            let id = v["model"].as_str().unwrap_or_default();
            // `--auto-unload` belongs to the server, not to a model: seconds, 0 for never.
            let idle = &v["options"]["auto_unload"];
            if !idle.is_null() && idle.as_u64().is_none() { return send(&mut w, "400 Bad Request", json!({"error": {"message": "auto_unload must be a whole number of seconds (0: never)", "type": "invalid_request_error"}})); }
            // `path` names a file outside the models folder; check it before adding so bad options do not register it.
            let path = v["path"].as_str().map(PathBuf::from);
            if let Some(p) = &path && let Err(err) = gguf_file(p) { return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})); }
            let target = match &path {
                Some(p) => Some(ModelTarget::by_path(p.clone(), &s.routed)),
                None => s.models().into_iter().find(|m| m.0 == id).map(|m| m.1),
            };
            let base_e = target.as_ref().map_or(e, |t| s.engine_for(t, e));
            if let Err(err) = base_e.with(&v["options"]).and_then(|mut e| e.set_aux(&v["options"], Path::new(""))) { return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})); }
            match target {
                Some(p) => {
                    if let Some(raw) = &path && p.section.is_none() && let Err(err) = s.add(raw) {
                        return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                    }
                    // `calibrate: true` measures the model first; it travels with the options to the load loop.
                    let mut o = v["options"].clone();
                    if v["calibrate"] == true { if !o.is_object() { o = json!({}); } o["calibrate"] = true.into(); }
                    if let Some(n) = idle.as_u64() { *s.idle.lock().unwrap() = (n > 0).then(|| Duration::from_secs(n)); }
                    *s.opts.lock().unwrap() = o; *next = Some(Action::Load(p, w)); Ok(())
                }
                None => send(&mut w, "404 Not Found", json!({"error": {"message": format!("no model {id:?} in {}", s.dir.display()), "type": "not_found"}})),
            }
        }
        // The normal model thread owns the transition. Its caller answers only after the runner is dropped.
        // `/models/unload` and `/v1/models/unload` are llama-server's names; its `{"model": id}` body is taken and
        // the id ignored, since one model is loaded at a time.
        ("POST", "/api/unload" | "/v1/models/unload" | "/models/unload") => {
            let bad = || json!({"error": {"message": "model unload expects an empty JSON object or {\"model\": name}", "type": "invalid_request_error"}});
            if !form && !body.is_empty() {
                let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) else { return send(&mut w, "400 Bad Request", bad()) };
                if !v.as_object().is_some_and(|o| o.iter().all(|(k, v)| k == "model" && v.is_string())) {
                    return send(&mut w, "400 Bad Request", bad());
                }
            }
            *next = Some(Action::Unload(w));
            Ok(())
        }
        ("POST", "/api/hf/files") => {
            let repo = serde_json::from_slice::<serde_json::Value>(&body).ok().and_then(|v| v["repo"].as_str().map(String::from)).unwrap_or_default();
            match hf::list_for_web(&repo) {
                Ok(reply) => send(&mut w, "200 OK", reply),
                Err(err) => send(&mut w, "502 Bad Gateway", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}})),
            }
        }
        // llama-server's slot files (`--slot-save-path`).
        ("POST", r) if r.starts_with("/slots/") => {
            let bad = |w: &mut TcpStream, m: String| send(w, "400 Bad Request", json!({"error": {"message": m, "type": "invalid_request_error"}}));
            let Some(dir) = &s.slot_dir else { return send(&mut w, "501 Not Implemented", json!({"error": {"message": "slot save and restore need --slot-save-path", "type": "not_supported_error"}})) };
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let Ok(id) = r["/slots/".len()..].parse::<usize>() else { return bad(&mut w, format!("bad slot id in {r}")) };
            let action = path.split_once('?').and_then(|(_, q)| q.split('&').find_map(|kv| kv.strip_prefix("action="))).unwrap_or_default().to_string();
            let file = match action.as_str() {
                "erase" => None,
                "save" | "restore" => {
                    let v = serde_json::from_slice::<serde_json::Value>(&body).unwrap_or_default();
                    let f = v["filename"].as_str().unwrap_or_default();
                    if !serve::plain_file_name(f) { return bad(&mut w, format!("bad filename {f:?}: a plain file name, no folders")); }
                    Some((f.to_string(), dir.join(f)))
                }
                a => return bad(&mut w, format!("action must be save, restore or erase, not {a:?}")),
            };
            let res = match &mut l.r {
                Runner::Gpu(g) => {
                    let r = slot_action(g, id, &action, file, who.id);
                    publish_slots(g, &mut s.stats.lock().unwrap());
                    r
                }
                Runner::Slot(c) => {
                    let (back, rx) = std::sync::mpsc::channel();
                    c.tx.send(Job::Slot { slot: id, action, file, owner: who.id, back }).map_err(|_| anyhow::anyhow!("model gone"))
                        .and_then(|_| rx.recv().map_err(|_| anyhow::anyhow!("model gone"))?)
                }
                _ => return send(&mut w, "501 Not Implemented", json!({"error": {"message": "slot save and restore are not available for this model", "type": "not_supported_error"}})),
            };
            match res { Ok(v) => send(&mut w, "200 OK", v), Err(err) => bad(&mut w, format!("{err:#}")) }
        }
        // Give expert-cache VRAM to another program, or take it back (`GpuModel::vram_reserve`).
        ("POST", "/v1/vram") => {
            let bad = |w: &mut TcpStream, m: String| send(w, "400 Bad Request", json!({"error": {"message": m, "type": "invalid_request_error"}}));
            let reserve = match serve::vram_reserve_request(&body) { Ok(r) => r, Err(e) => return bad(&mut w, format!("{e:#}")) };
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            let res = match &mut l.r {
                Runner::Gpu(g) => g.vram_reserve(reserve),
                Runner::Slot(c) => {
                    let (back, rx) = std::sync::mpsc::channel();
                    c.tx.send(Job::Vram { reserve, back }).map_err(|_| anyhow::anyhow!("model gone"))
                        .and_then(|_| rx.recv().map_err(|_| anyhow::anyhow!("model gone"))?)
                }
                _ => return send(&mut w, "501 Not Implemented", json!({"error": {"message": "only the main engine's expert cache can be resized", "type": "not_supported_error"}})),
            };
            match res { Ok(v) => send(&mut w, "200 OK", v), Err(err) => bad(&mut w, format!("{err:#}")) }
        }
        ("GET", "/slots") => {
            let (status, body) = serve::inline_slots_reply(&s.stats.lock().unwrap(), Some(&who));
            send(&mut w, status, body)
        }
        ("GET", "/api/download") => send(&mut w, "200 OK", json!(*s.dl.lock().unwrap())),
        ("POST", "/api/download/cancel") => { s.dl.lock().unwrap().cancel = true; send(&mut w, "200 OK", json!(*s.dl.lock().unwrap())) }
        // Runs on its own thread so chats go on meanwhile; the page polls GET /api/download.
        ("POST", "/api/download") => {
            let v: serde_json::Value = serde_json::from_slice(&body).unwrap_or_default();
            let (repo, file) = (v["repo"].as_str().unwrap_or_default().to_string(), v["file"].as_str().unwrap_or_default().to_string());
            let mut g = s.dl.lock().unwrap();
            if g.running { drop(g); return send(&mut w, "409 Conflict", json!({"error": {"message": "a download is already running", "type": "conflict"}})); }
            *g = hf::Progress { repo: repo.clone(), file: file.clone(), running: true, ..Default::default() };
            drop(g);
            let (dl, dir) = (s.dl.clone(), s.dir.clone());
            std::thread::spawn(move || {
                let r = hf::download(&repo, &file, &dir, &dl);
                if let Err(e) = &r { say!("download {repo} {file}: {e:#}"); } else { say!("downloaded {repo} {file}"); }
                let mut g = dl.lock().unwrap();
                (g.running, g.error) = (false, r.err().map(|e| format!("{e:#}")));
            });
            send(&mut w, "202 Accepted", json!(*s.dl.lock().unwrap()))
        }
        // llama.cpp's tokenizer endpoints.
        ("POST", p @ ("/tokenize" | "/detokenize")) => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            match if p == "/tokenize" { serve::tokenize(l.tok, &body) } else { serve::detokenize(l.tok, &body) } {
                Ok(v) => send(&mut w, "200 OK", v),
                Err(err) => send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            }
        }
        // The prompt's tokens as the model would see them, template and tools included.
        ("POST", "/v1/messages/count_tokens") => {
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            // An image the server cannot use (no projector, a URL that is not an image) gets a 400 like a malformed body.
            let muse = matches!(l.r, Runner::Own(_)) && rusting_strata::gguf::Gguf::arch(&l.target.path).as_deref() == Some(rusting_strata::muse_glimmer::ARCH);
            if !muse && anthropic_refused(&mut w, &l.r) { return Ok(()); }
            let n = serve::messages_body(&body).and_then(|b| serve::chat_request(&b)).and_then(|mut req| {
                req.default_effort(e.reasoning_effort.as_deref());
                if muse {
                    let effort = rusting_strata::muse_glimmer::effort_for(Some(req.think.unwrap_or(e.think_default)), req.reasoning_effort.as_deref());
                    let prompt = rusting_strata::muse_glimmer::render(&req.messages, &req.tools, effort);
                    let images: Vec<String> = req.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
                    if images.is_empty() { return rusting_strata::muse_glimmer::count_prompt_tokens(l.tok, &prompt, &[]); }
                    let path = e.media_path(&l.target.path, l.tok, &images)?;
                    let mmproj = path.as_path();
                    let grids = media_grids(mmproj, &images, false)?.grids;
                    return rusting_strata::muse_glimmer::count_prompt_tokens(l.tok, &prompt, &grids);
                }
                let (tpl, think) = l.tpl.with_effort(req.reasoning_effort.as_deref(), req.think);
                let think = e.prepare_thinking(&mut req.messages, think);
                let (_, prompt) = tpl.generation_prompt(l.jinja, &req.messages, &req.tools, think, req.preserve_thinking.unwrap_or(e.preserve_thinking))?;
                let images: Vec<String> = req.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
                Ok(if images.is_empty() { l.tok.encode(&prompt)?.len() } else {
                    let path = e.media_path(&l.target.path, l.tok, &images)?;
                    let mmproj = path.as_path();
                    let media = media_grids(mmproj, &images, false)?;
                    let input = ImageInput { grids: media.grids, embeddings: vec![], hashes: media.hashes };
                    build_media_prompt(l.tok, &input, &media.stamps, &images, &prompt)?.ids.len()
                })
            });
            match n {
                Ok(n) => send(&mut w, "200 OK", json!({"input_tokens": n})),
                Err(err) => {
                    let sent = send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                    // Encoding an image can run on the GPU: a lost device still ends the server, as in the serve loop.
                    serve::exit_if_gpu_dead(&err);
                    sent
                }
            }
        }
        // The Anthropic Messages API (Claude Code) is translated to a chat request, and the reply back.
        ("POST", p @ ("/v1/chat/completions" | "/v1/messages")) => {
            let anth = p == "/v1/messages";
            let Some(l) = l else { return send(&mut w, "503 Service Unavailable", json!({"error": {"message": "no model loaded", "type": "server_error"}})) };
            if anth && anthropic_refused(&mut w, &l.r) { return Ok(()); }
            let mut _live = term::Live::start();
            let (r, tok, tpl, jinja, name) = (&mut l.r, &l.tok, l.tpl, l.jinja, l.name.as_str());
            match r { Runner::Gpu(g) => g.owner = who.id, Runner::Slot(c) => (c.owner, c.conn) = (who.id, w.try_clone().ok()), _ => {} }
            let mut req = match if anth { serve::messages_body(&body) } else { Ok(body.clone()) }.and_then(|b| serve::chat_request(&b)) {
                Ok(q) => q,
                Err(err) => return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            };
            req.default_effort(e.reasoning_effort.as_deref());
            // Qwen4 reads the effort level itself; "off" turns its thinking off.
            let (tpl, think) = tpl.with_effort(req.reasoning_effort.as_deref(), req.think);
            req.think = think;
            if e.force_sampling { req.drop_sampling(); }
            else if let Some(r) = l.target.route(&s.routed) { req.drop_sampling_of(&r.forced); }
            #[cfg(feature = "cvec")]
            match r {
                Runner::Gpu(g) if g.cvec_info().is_some() => {
                    let want = req.cvec.unwrap_or_else(|| s.cvec_on.load(Relaxed));
                    if let Err(err) = g.set_cvec_enabled(want) {
                        return send(&mut w, "500 Internal Server Error", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}));
                    }
                }
                Runner::Cpu(m, _) if m.cvec_info().is_some() => {
                    let want = req.cvec.unwrap_or_else(|| s.cvec_on.load(Relaxed));
                    m.set_cvec_enabled(want);
                }
                Runner::Slot(c) => {
                    c.cvec = req.cvec.unwrap_or_else(|| s.cvec_on.load(Relaxed));
                }
                _ => {}
            }
            let key_name = if who.name.is_empty() { "open" } else { who.name.as_str() };
            // The `done:` line of a chat request, and its line in the usage log.
            let log = |last: &serve::Last, experts: &str, drafts: &str| {
                // Cached prompt tokens were not prefilled again, so they do not count toward the prefill speed.
                term::server_sample(last.prompt_tokens.saturating_sub(last.cached_tokens), last.cached_tokens, last.prefill_ms / 1e3, last.completion_tokens, last.decode_ms / 1e3);
                say!("request {i}: {}", format_done_line(key_name, last, experts, drafts));
                if let Some(f) = &s.usage {
                    let mut v = json!(last);
                    v["key"] = who.name.clone().into();
                    // A failed write must not fail the reply; it is reported.
                    if let Err(err) = writeln!(f.lock().unwrap(), "{v}") { say!("usage log: {err}"); }
                }
                if let Err(err) = serve::Usage::add(&usage_file(), key_name, last) { say!("stats: {err:#}"); }
            };
            // A model outside the main engine answers the request itself (it fails before it writes).
            if let Runner::Own(chat) = r {
                req.head_sent = head_sent;
                req.owner = who.id;
                if s.max_tokens < usize::MAX { req.max_tokens = Some(req.max_tokens.unwrap_or(s.max_tokens).min(s.max_tokens)); }
                say!("request {i}: {method} {p} key={key_name} model={name} messages={} stream={} tools={}", req.messages.len(), req.stream, req.tools.len());
                s.stats.lock().unwrap().busy += 1;
                let t = Instant::now();
                let hits0 = rusting_strata::nemochonk::forward::expert_hits();
                let res = chat(&mut w, &req);
                let total_ms = t.elapsed().as_secs_f64() * 1e3;
                let mut st = s.stats.lock().unwrap();
                st.busy -= 1;
                if res.as_ref().is_err_and(vram_short) { st.last_error = Some("out of memory"); }
                gpu_stats(r, &mut st);
                return match res {
                    Ok(d) => {
                        if let Some((kind, proposed, accepted)) = d.drafts {
                            st.add_drafts(kind, proposed as u64, accepted as u64);
                        }
                        let drafts = serve::format_drafts_suffix(d.drafts);
                        let experts = hit_rate_suffix(hits0, rusting_strata::nemochonk::forward::expert_hits());
                        let last = serve::Last { at: created, model: name.into(), system_tokens: 0, cached_tokens: d.cached, prompt_tokens: d.prompt,
                            completion_tokens: d.completion, prefill_ms: d.prefill_s * 1e3, decode_ms: (total_ms - d.prefill_s * 1e3).max(0.0), finish: d.finish.into() };
                        log(&last, &experts, &drafts);
                        st.record(last);
                        Ok(())
                    }
                    Err(err) if err.is::<serve::ClientGone>() => {
                        st.finish_request();
                        detail!("request {i}: client disconnected during prefill");
                        Ok(())
                    }
                    Err(err) => {
                        say!("request: {err:#}");
                        let b = serve::error_reply(&w, head_sent || req.head_out.get(), &err);
                        Ok(w.write_all(b.as_bytes())?)
                    }
                };
            }
            if head_sent { return send(&mut w, "", json!({"error": {"message": "the model changed while this request waited; send it again", "type": "server_error"}})); }
            // Room is checked on the full prompt before any state changes.
            let preserve = req.preserve_thinking.unwrap_or(e.preserve_thinking);
            // An assistant message at the end is continued, not answered: the prompt stops inside it.
            let think = e.prepare_thinking(&mut req.messages, req.think);
            // A Jinja template can refuse a conversation (`raise_exception`): that is a bad request.
            let (open, prompt) = match tpl.generation_prompt(jinja, &req.messages, &req.tools, think, preserve) {
                Ok(x) => x,
                Err(err) => return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            };
            let n_hist = req.messages.len() - open as usize;
            // The system and tools block, which compacted or rewritten conversations keep. These two only find cached
            // tokens to reuse: a template that refuses the shorter conversation gives nothing to reuse.
            let n_sys = req.messages.iter().take_while(|m| m.role == "system").count();
            let system = tpl.prompt(jinja, &req.messages[..n_sys], &req.tools, think, preserve, false).unwrap_or_default();
            let images: Vec<String> = req.messages.iter().flat_map(|m| m.images.iter().cloned()).collect();
            // An image the server cannot use (no projector, a URL that is not an image) gets a 400, not a dropped connection.
            let mut hist_ids = Vec::new();
            let (image_input, vision_prompt, ids) = match (|| -> anyhow::Result<_> {
                if images.is_empty() {
                    // The history (for the tokens `chat` reuses) beside the prompt: each is ~30 ms at 64K tokens.
                    let history = tpl.prompt(jinja, &req.messages[..n_hist], &req.tools, think, preserve, false).unwrap_or_default();
                    let (ids, h) = rayon::join(|| tok.encode(&prompt), || tok.encode(&history));
                    hist_ids = h?;
                    return Ok((None, None, ids?));
                }
                let path = e.media_path(&l.target.path, l.tok, &images)?;
                let mmproj = path.as_path();
                let media = media_grids(mmproj, &images, true)?;
                let grid_only = ImageInput { grids: media.grids.clone(), embeddings: vec![], hashes: media.hashes.clone() };
                let p = build_media_prompt(tok, &grid_only, &media.stamps, &images, &prompt)?;
                // The history's rows are kept for the next turn, as `chat` keeps its tokens (#143).
                let history = tpl.prompt(jinja, &req.messages[..n_hist], &req.tools, think, preserve, false).unwrap_or_default();
                let n_img: usize = req.messages[..n_hist].iter().map(|m| m.images.len()).sum();
                let (first, first_stamps) = media.prefix(n_img);
                let keep = build_media_prompt(tok, &first, first_stamps, &images[..n_img], &history).ok()
                    .filter(|h| p.ids.starts_with(&h.ids)).map_or(0, |h| h.ids.len());
                // Skip encoding images whose token spans are already in the KV prefix cache.
                let cached_prefix = r.cached_image_prefix(&p.cache_keys(&media.hashes), keep);
                let needed: Vec<bool> = p.images.iter().map(|s| s.start + s.n_tokens() > cached_prefix).collect();
                let embeddings = encode_images_for(mmproj, &images, &media, &needed, |need, f| r.with_vram_room(need, f))?;
                let ids = p.ids.clone();
                Ok((Some(ImageInput { grids: media.grids, embeddings, hashes: media.hashes }), Some((p, keep)), ids))
            })() {
                Ok(x) => x,
                Err(err) => {
                    let sent = send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}}));
                    // Encoding an image can run on the GPU: a lost device still ends the server, as in the serve loop.
                    serve::exit_if_gpu_dead(&err);
                    return sent;
                }
            };
            // One line per chat request, and one when it finishes (see `log` above). The index matches the `request {i}:`
            // error lines, so a connection that fails can be paired with its request.
            say!("request {i}: {method} {p} key={key_name} model={name} prompt={} tok stream={} tools={}",
                ids.len(), req.stream, req.tools.len());
            // The request's own expert hit rate, from the cache counters before and after it.
            let hits = |r: &Runner| r.expert_summary().map(|s| (s.hits, s.misses));
            let h0 = hits(r);
            // The request's own draft acceptance, from the counters before and after it.
            let drafts_of = |r: &Runner| match r { Runner::Gpu(g) => Some((gpu_draft_kind(g), g.drafts)), _ => None };
            let d0 = drafts_of(r);
            let mut smp = e.sampler();
            smp.temp = req.temperature.unwrap_or(smp.temp);
            smp.think_temp = req.think_temperature.or(smp.think_temp);
            smp.answer_temp = req.answer_temperature.or(smp.answer_temp);
            smp.top_k = req.top_k.unwrap_or(smp.top_k);
            smp.top_p = req.top_p.unwrap_or(smp.top_p);
            smp.min_p = req.min_p.unwrap_or(smp.min_p);
            smp.presence = req.presence_penalty.unwrap_or(smp.presence);
            smp.frequency = req.frequency_penalty.unwrap_or(smp.frequency);
            smp.repeat = req.repeat_penalty.unwrap_or(smp.repeat);
            smp.last_n = req.penalty_last_n.unwrap_or(smp.last_n);
            smp.dry_mult = req.dry_multiplier.unwrap_or(smp.dry_mult);
            smp.dry_base = req.dry_base.unwrap_or(smp.dry_base);
            smp.dry_allowed = req.dry_allowed_length.unwrap_or(smp.dry_allowed);
            if smp.dry_mult > 0.0 { smp.dry_breakers = dry_breakers(tok, name); }
            smp.tool_tags = tok.token_id("<tool_call>").zip(tok.token_id("</tool_call>")).map(|(a, b)| (a as usize, b as usize));
            say!("sampling: temp={} think_temp={:?} answer_temp={:?} top_k={} top_p={} min_p={} presence={} frequency={} repeat={}/{} dry={}/{}/{}", smp.temp, smp.think_temp, smp.answer_temp, smp.top_k, smp.top_p, smp.min_p,
                smp.presence, smp.frequency, smp.repeat, smp.last_n, smp.dry_mult, smp.dry_base, smp.dry_allowed);
            if req.seed.is_some() { smp.rng = seed(req.seed); }
            smp.limit = match rusting_strata::grammar::Constraint::new(&req, tok) {
                Ok(c) => c,
                Err(err) => return send(&mut w, "400 Bad Request", json!({"error": {"message": format!("{err:#}"), "type": "invalid_request_error"}})),
            };
            if s.kv_codec.is_some() && vision_prompt.is_some() {
                return send(&mut w, "400 Bad Request", json!({"error":{"message":"--kv-codec supports text only","type":"invalid_request_error"}}));
            }
            let n = room(e, ids.len(), req.max_tokens.unwrap_or(usize::MAX).min(s.max_tokens));
            if n == 0 { return send(&mut w, "400 Bad Request", json!({"error": {"message": serve::too_long(ids.len(), e.ctx), "type": "invalid_request_error"}})); }
            let id = format!("chatcmpl-{i}");
            let chunk = |delta: serde_json::Value, finish: Option<&str>| json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": name,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
            // With tools, a stream holds back the text from a `<tool_call>` tag on until the reply is parsed.
            let tools = req.tool_calls && !req.tools.is_empty();
            let mut cached = 0;
            let mut k = 0;  // tokens decoded
            let mut hold = Hold::new(tools, req.stop);
            if tpl == Template::MiniCpm5 { hold = hold.tagged(tpl.call_tag()); }
            let mut streamed = Vec::new();  // the tool-call arguments a stream has sent
            // A prompt that ends in an open think block makes the reply start with reasoning, up to `</think>`.
            let think_open = prompt.trim_end().ends_with("<think>");
            let call_start = |text: &str| {
                if tpl == Template::MiniCpm5 && (think_open || text.trim_start().starts_with("<think>")) {
                    text.find("</think>").map(|end| end + "</think>".len())
                } else {
                    Some(0)
                }
            };
            if think_open && let (Some(c), Some(close)) = (smp.limit.as_mut(), tok.token_id("</think>")) { c.after_think(close); }
            let mut think = Think::new(think_open);
            let mut blocks = AnthStream::new(think_open);  // a Messages API stream's content blocks
            let sys_ids = tok.encode(&system)?;
            let n_system = sys_ids.len();
            let (mut t0, mut t1) = (Instant::now(), Instant::now());
            // Under `--parallel` a request is busy (and its prefill timed) from when the model takes it, not while it
            // waits for a slot.
            let mut busy = false;
            let start = |busy: &mut bool| {
                let mut st = s.stats.lock().unwrap();
                if st.busy == 0 { st.live_tokens = 0; }
                st.busy += 1;
                *busy = true;
            };
            if !matches!(r, Runner::Slot(_)) { start(&mut busy); }
            // Whether the prompt reached the model: a client that left while it waited in the queue is not logged.
            let mut prefilled = false;
            let res = (|| -> anyhow::Result<(Vec<u32>, bool)> {
                let logits;
                if serve::gone(&w) { anyhow::bail!("client closed the connection"); }
                // The head goes out before the prompt runs, and comments follow it while the prompt runs (`serve::alive`).
                if req.stream { write!(w, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n{cors}\r\n", cors = serve::cors(&w))?; }
                let live_prompt_len = match &vision_prompt { Some((p, _)) => p.ids.len(), None => ids.len() };
                {
                    let mut st = s.stats.lock().unwrap();
                    st.start_prefill(live_prompt_len);
                    if matches!(r, Runner::Gpu(_)) { st.slot_list[0].begin(who.id, live_prompt_len); }
                }
                // Not for the Messages API (no such chunk there), nor `--parallel` (the counters are server-wide).
                let progress = req.stream && req.return_progress && !anth && !matches!(r, Runner::Slot(_));
                let run = || anyhow::Ok(match &vision_prompt {
                    Some((p, keep)) => {
                        let input = image_input.as_ref().unwrap();
                        // The system prompt's length, when the prompt starts with it, for `prefill_image_body` to stash.
                        let n_sys = if !system.is_empty() && p.ids.starts_with(&sys_ids) { sys_ids.len() } else { 0 };
                        let (logits, reused) = r.chat_image(p, &input.embeddings, &input.hashes, n_sys, *keep, &mut _live)?;
                        (p.ids.clone(), logits, reused)
                    }
                    None if s.kv_codec.is_some() => {
                        r.reset()?;
                        (ids.clone(), r.prefill(&ids)?, 0)
                    }
                    None => r.chat(ids.clone(), &hist_ids,
                                   if system.is_empty() { &[] } else { &sys_ids }, &mut _live)?,
                });
                let run = || serve::PrefillWatch::socket(&w)?.run(run);
                let (chat_ids, chat_logits, chat_cached) = if progress {
                    let first = chunk(json!({"role": "assistant", "content": null}), None);
                    serve::alive_progress(&w, live_prompt_len, first, run)
                } else {
                    serve::alive(&w, req.stream, run)
                }?;
                (_, logits, cached) = (chat_ids, chat_logits, chat_cached);
                _live.prefill_cached(cached);
                if let Runner::Slot(c) = &*r && let Some(t) = c.started { t0 = t; start(&mut busy); }
                prefilled = true;
                t1 = Instant::now();
                {
                    let mut st = s.stats.lock().unwrap();
                    st.finish_prefill(live_prompt_len.saturating_sub(cached), (t1 - t0).as_secs_f64());
                    if matches!(r, Runner::Gpu(_)) { st.slot_list[0].advance(live_prompt_len); }
                }
                if serve::gone(&w) { anyhow::bail!("client closed the connection"); }
                if req.stream {
                    if anth {
                        sse(&mut w, json!({"type": "message_start", "message": {"id": format!("msg_{i}"), "type": "message", "role": "assistant", "model": name,
                            "content": [], "stop_reason": null, "stop_sequence": null,
                            "usage": {"input_tokens": ids.len() - cached, "cache_read_input_tokens": cached, "output_tokens": 0}}}))?;
                    } else {
                        write!(w, "data: {}\n\n", chunk(json!({"role": "assistant", "content": ""}), None))?;
                    }
                }
                let mut last_stream_activity = Instant::now();
                let think_cap = Some((think_open, req.thinking_budget.unwrap_or(e.thinking_budget), tpl.think_close_newlines()));
                let mut emit = |t: &str| -> anyhow::Result<bool> {
                    s.stats.lock().unwrap().live_tokens += 1;
                    // A client that left stops the reply (a stream notices on the next write; held text writes nothing).
                    k += 1;
                    if k % 16 == 0 && serve::gone(&w) { anyhow::bail!("client closed the connection"); }
                    let t = hold.push(t);
                    if req.stream {
                        if !t.is_empty() {
                            if !anth { send_split(&mut w, &chunk, think.feed(&t))?; } else { blocks.feed(&mut w, &t)?; }
                            last_stream_activity = Instant::now();
                        } else if last_stream_activity.elapsed() >= Duration::from_secs(15) {
                            w.write_all(b": keep-alive\n\n")?;
                            last_stream_activity = Instant::now();
                        }
                        if tools && !anth && let Some(at) = call_start(&hold.text)
                            && at <= hold.text.len() - hold.rest().len() {
                            for d in call_deltas(&tpl.partial_calls(&hold.text[at..], &req.tools), &mut streamed) {
                                write!(w, "data: {}\n\n", chunk(json!({"tool_calls": [d]}), None))?;
                                last_stream_activity = Instant::now();
                            }
                        }
                    }
                    Ok(hold.stopped)
                };
                if let Some(codec) = &s.kv_codec && ids.len() > 132 {
                    let Runner::Gpu(gpu) = r else { anyhow::bail!("--kv-codec requires CUDA or Vulkan") };
                    gpu.with_codec(codec, |step, bytes| {
                        say!("KV codec: {} historical tokens, {:.1} MiB at decode start", ids.len() - 132, bytes as f64 / 1048576.0);
                        decode_from(&mut Decode::Packed(step), tok, false, &mut smp, logits, n, think_cap, &mut emit)
                    })
                } else {
                    decode(r, tok, e.mtp() > 0, &mut smp, logits, n, think_cap, &mut emit)
                }
            })();
            let draft_counts = match r { Runner::Gpu(g) => { checkpoint_profiles(g); Some(g.drafts) }, _ => None };
            term::server_quality(hits(r), draft_counts);
            {
                let mut st = s.stats.lock().unwrap();
                if busy { st.busy -= 1; }
                st.finish_request();
                if res.as_ref().is_err_and(vram_short) { st.last_error = Some("out of memory"); }
                gpu_stats(r, &mut st);
            }
            let experts = match (h0, hits(r)) {
                (Some((h0, m0)), Some((h1, m1))) if h1 + m1 > h0 + m0 => format!(", expert hit rate {:.1}%", 100.0 * (h1 - h0) as f64 / (h1 + m1 - h0 - m0) as f64),
                _ => String::new(),
            };
            let draft_counts = match (d0, drafts_of(r)) {
                (Some((_, before)), Some((kind, after))) => serve::draft_delta(kind, before, after),
                _ => None,
            };
            let drafts = serve::format_drafts_suffix(draft_counts);
            let decoded = t1.elapsed();
            let ms = |d: Duration| d.as_secs_f64() * 1e3;
            let mut last = serve::Last { at: created, model: name.into(), system_tokens: n_system, cached_tokens: cached,
                prompt_tokens: ids.len(), completion_tokens: k, prefill_ms: ms(t1 - t0), decode_ms: ms(decoded), finish: String::new() };
            // The next request starts from the saved history state or from scratch. A stream that already started is just cut off.
            let (out, stop) = match res {
                Ok(x) => x,
                Err(err) => {
                    // Logged with the tokens decoded so far, which a client that left may have received.
                    let gone = serve::gone(&w) || err.to_string() == "client closed the connection" || err.downcast_ref::<std::io::Error>().is_some_and(|e|
                        matches!(e.kind(), std::io::ErrorKind::ConnectionAborted | std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::BrokenPipe | std::io::ErrorKind::NotConnected));
                    last.finish = if gone { "client_gone" } else { "error" }.into();
                    // A request that failed before its prefill ended measured no prefill speed (t1 is still t0).
                    if !prefilled { last.prefill_ms = 0.0; }
                    log(&last, &experts, &drafts);
                    if gone { serve::exit_if_gpu_dead(&err); return Ok(()); }
                    if !req.stream {
                        say!("request {i}: {err:#}");
                        let sent = send(&mut w, "500 Internal Server Error", json!({"error": {"message": format!("{err:#}"), "type": "server_error"}}));
                        serve::exit_if_gpu_dead(&err);
                        return sent;
                    }
                    // A stream that already started ends with an error event, so the client shows the message
                    // instead of a stream that just stops (as llama-server does).
                    if req.stream {
                        let msg = format!("{err:#}");
                        let _ = if anth { sse(&mut w, json!({"type": "error", "error": {"type": "api_error", "message": msg}})) }
                            else { write!(w, "data: {}\n\n", json!({"error": {"message": msg, "type": "server_error"}})).map_err(Into::into) };
                    }
                    return Err(err);
                }
            };
            // Fall back to completed tool calls when the reply was cut off in a later call. A malformed first call
            // goes out as plain text. An incomplete reply can still finish with "length".
            let (whole, calls) = if tools && let Some(at) = call_start(&hold.text) {
                let answer = &hold.text[at..];
                let full = tpl.parse_calls(answer, &req.tools);
                let whole = full.is_some();
                let calls = full.or_else(|| tpl.finished_calls(answer, &req.tools)).map(|(mut content, calls)| {
                    content.insert_str(0, &hold.text[..at]);
                    (content, calls)
                });
                (whole, calls)
            } else {
                (false, None)
            };
            let unsent_text = match &calls {
                Some((content, _)) if tpl == Template::MiniCpm5 => hold.rest_of(content),
                Some(_) => "",
                None => hold.rest(),
            };
            let called = calls.is_some() && (whole || stop);
            last.completion_tokens = out.len();
            last.finish = if called { "tool_calls" } else if stop { "stop" } else { "length" }.into();
            let timings = llama_timings(&last, draft_counts.map(|(_, proposed, accepted)| (proposed, accepted)));
            log(&last, &experts, &drafts);
            s.stats.lock().unwrap().record(last);
            let calls_json = |(content, calls): &(String, Vec<(String, String)>), stream: bool| {
                let c: Vec<_> = calls.iter().enumerate().map(|(k, (f, a))| {
                    let mut c = json!({"id": serve::call_id(), "type": "function", "function": {"name": f, "arguments": a}});
                    if stream { c["index"] = k.into(); }
                    c
                }).collect();
                if stream {
                    // A stream sent the reasoning already, as `reasoning_content` deltas before the calls.
                    json!({"tool_calls": c})
                } else {
                    // The text before the calls opens with the reasoning when the prompt ended in an open think block.
                    let (r, a) = split_think(think_open, content);
                    let mut m = json!({"role": "assistant", "content": if a.is_empty() { None } else { Some(a) }, "tool_calls": c});
                    if !r.is_empty() { m["reasoning_content"] = r.into(); }
                    m
                }
            };
            if anth {
                let sequence = if called { None } else { hold.stop_sequence() };
                let reason = if called { "tool_use" } else if sequence.is_some() { "stop_sequence" }
                    else if stop { "end_turn" } else { "max_tokens" };
                let usage = json!({"input_tokens": ids.len() - cached, "cache_read_input_tokens": cached, "cache_creation_input_tokens": 0, "output_tokens": out.len()});
                let uses: Vec<_> = calls.iter().flat_map(|c| &c.1).enumerate().map(|(k, (f, a))| json!({"type": "tool_use", "id": format!("toolu_{i}_{k}"),
                    "name": f, "input": serde_json::from_str::<serde_json::Value>(a).unwrap_or(json!({}))})).collect();
                if !req.stream {
                    let (reasoning, text) = split_think(think_open, calls.as_ref().map_or(&hold.text, |c| &c.0));
                    let content = anthropic_content(&reasoning, &text, uses);
                    return send(&mut w, "200 OK", json!({"id": format!("msg_{i}"), "type": "message", "role": "assistant", "model": name, "content": content,
                        "stop_reason": reason, "stop_sequence": sequence, "usage": usage, "timings": timings}));
                }
                blocks.finish(&mut w, unsent_text)?;
                for (k, u) in uses.iter().enumerate() {
                    let (index, input) = (blocks.next + k, u["input"].to_string());
                    let mut start = u.clone();
                    start["input"] = json!({});
                    sse(&mut w, json!({"type": "content_block_start", "index": index, "content_block": start}))?;
                    sse(&mut w, json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": input}}))?;
                    sse(&mut w, json!({"type": "content_block_stop", "index": index}))?;
                }
                sse(&mut w, json!({"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": sequence}, "usage": {"output_tokens": out.len()}, "timings": timings}))?;
                return sse(&mut w, json!({"type": "message_stop"}));
            }
            let finish = if called { "tool_calls" } else if stop { "stop" } else { "length" };
            if req.stream && tpl == Template::MiniCpm5 && calls.is_some() {
                send_split(&mut w, &chunk, think.feed(unsent_text))?;
                send_split(&mut w, &chunk, think.finish())?;
            }
            let usage = json!({"prompt_tokens": ids.len(), "completion_tokens": out.len(), "total_tokens": ids.len() + out.len(),
                "prompt_tokens_details": {"cached_tokens": cached}});
            if req.stream {
                // If no call could be parsed, the held text still belongs in the reply.
                finish_openai_text(&mut w, &chunk, &mut think, calls.is_none().then(|| hold.rest()))?;
                if let Some(c) = &calls {
                    for d in call_deltas(&c.1, &mut streamed) {
                        write!(w, "data: {}\n\n", chunk(json!({"tool_calls": [d]}), None))?;
                    }
                }
                let mut last = chunk(json!({}), Some(finish));
                last["usage"] = usage;
                last["timings"] = timings;
                Ok(write!(w, "data: {last}\n\ndata: [DONE]\n\n")?)
            } else {
                let message = match &calls { Some(c) => calls_json(c, false), None => {
                    let (r, a) = split_think(think_open, &hold.text);
                    if r.is_empty() { json!({"role": "assistant", "content": a}) } else { json!({"role": "assistant", "content": a, "reasoning_content": r}) }
                } };
                send(&mut w, "200 OK", json!({"id": id, "object": "chat.completion", "created": created, "model": name,
                    "choices": [{"index": 0, "message": message, "finish_reason": finish}], "usage": usage, "timings": timings}))
            }
        }
        _ => send(&mut w, "404 Not Found", json!({"error": {"message": format!("no route {method} {path}"), "type": "not_found"}})),
    }
}

#[test]
fn qwen4_tool_stream_flushes_pending_text() {
    let tpl = Template::Qwen4 { effort: None };
    let call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
    let chunk = |delta, _: Option<&str>| delta;
    for (prefix, open, field) in [("<thin", false, "content"), ("</thin", true, "reasoning_content")] {
        let mut hold = Hold::new(true, vec![]).tagged(tpl.call_tag());
        let mut think = Think::new(open);
        let mut out = Vec::new();

        for piece in [prefix, &call[..4], &call[4..]] {
            let text = hold.push(piece);
            if !text.is_empty() {
                send_split(&mut out, &chunk, think.feed(text)).unwrap();
            }
        }
        let (content, calls) = tpl.parse_calls(&hold.text, &[]).unwrap();
        assert_eq!(content, prefix);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        let arguments: serde_json::Value = serde_json::from_str(&calls[0].1).unwrap();
        assert_eq!(arguments, json!({"city": "Paris"}));
        assert_eq!(hold.rest(), call);
        assert!(out.is_empty());

        finish_openai_text(&mut out, &chunk, &mut think, None).unwrap();
        let data = String::from_utf8(out).unwrap();
        let delta: serde_json::Value = serde_json::from_str(data.strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(delta[field], prefix);
    }
}

#[cfg(test)]
mod messages_api_tests {
    use super::*;

    /// The events a Messages API stream wrote, one line each.
    fn events(out: &[u8]) -> Vec<String> {
        String::from_utf8_lossy(out).split("\n\n").filter_map(|e| e.lines().find_map(|l| l.strip_prefix("data: "))).map(|d| {
            let e: serde_json::Value = serde_json::from_str(d).unwrap();
            let (i, d) = (&e["index"], &e["delta"]);
            match e["type"].as_str().unwrap() {
                "content_block_start" => format!("start {i} {}", e["content_block"]["type"].as_str().unwrap()),
                "content_block_stop" => format!("stop {i}"),
                _ => match d["type"].as_str().unwrap() {
                    "thinking_delta" => format!("{i} thinking {:?}", d["thinking"].as_str().unwrap()),
                    "text_delta" => format!("{i} text {:?}", d["text"].as_str().unwrap()),
                    t => format!("{i} {t} {:?}", d["signature"].as_str().unwrap_or("")),
                },
            }
        }).collect()
    }

    #[test]
    fn streamed_reasoning_is_a_thinking_block_before_the_text() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(true));
        for p in ["Let me", " think.\n</th", "ink>\n\nThe answer", " is 4."] { b.feed(&mut out, p).unwrap(); }
        b.finish(&mut out, "").unwrap();
        assert_eq!(events(&out), ["start 0 thinking", r#"0 thinking "Let me""#, r#"0 thinking " think.\n""#, r#"0 signature_delta """#,
            "stop 0", "start 1 text", r#"1 text "The answer""#, r#"1 text " is 4.""#, "stop 1"]);
        assert_eq!(b.next, 2);  // a tool call would be block 2
        // The thinking block starts with the same fields as a whole reply's: an empty signature included.
        let start: serde_json::Value = serde_json::from_str(String::from_utf8_lossy(&out).lines()
            .find_map(|l| l.strip_prefix("data: ")).unwrap()).unwrap();
        assert_eq!(start["content_block"], json!({"type": "thinking", "thinking": "", "signature": ""}));
    }

    #[test]
    fn streamed_reply_without_think_block_is_one_text_block() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(false));
        b.feed(&mut out, "Hi").unwrap();
        b.finish(&mut out, " there").unwrap();
        assert_eq!(events(&out), ["start 0 text", r#"0 text "Hi""#, r#"0 text " there""#, "stop 0"]);
        assert_eq!(b.next, 1);
    }

    #[test]
    fn reasoning_cut_off_by_max_tokens_still_stops_its_block() {
        let (mut out, mut b) = (Vec::new(), AnthStream::new(true));
        b.feed(&mut out, "still thinking").unwrap();
        b.finish(&mut out, "").unwrap();
        assert_eq!(events(&out), ["start 0 thinking", r#"0 thinking "still thinking""#, r#"0 signature_delta """#, "stop 0"]);
    }

    #[test]
    fn whole_reply_puts_reasoning_in_a_thinking_block() {
        let (r, a) = split_think(true, "Reasoning.\n</think>\n\n391");
        assert_eq!((r.as_str(), a.as_str()), ("Reasoning.", "391"));
        assert_eq!(split_think(false, "no think block"), (String::new(), "no think block".to_string()));
        let types = |c: Vec<serde_json::Value>| c.iter().map(|b| b["type"].as_str().unwrap().to_string()).collect::<Vec<_>>();
        assert_eq!(types(anthropic_content(&r, &a, vec![json!({"type": "tool_use"})])), ["thinking", "text", "tool_use"]);
        assert_eq!(types(anthropic_content("", "391", vec![])), ["text"]);
        assert_eq!(anthropic_content(&r, &a, vec![])[0], json!({"type": "thinking", "thinking": "Reasoning.", "signature": ""}));
    }
}

#[cfg(test)]
mod interface_tests {
    #[test]
    fn answers_become_the_arguments_of_the_command() {
        let models = vec![("a.gguf".to_string(), "/m/a.gguf".into(), 1), ("b.gguf".to_string(), "/m/b.gguf".into(), 2)];
        // Model 9 does not exist, row 3 asks for a path and /no/such is not one, and mode 7 does not exist: each is
        // asked again. Then model 2, API server, GPU, 8192, default address.
        // GPUs "x" are asked again; the default takes the one GPU.
        let args = super::interface_args(&mut &b"9\n3\n/no/such\n2\n7\n3\n\nx\n\nmany\n8192\n\n"[..], models.clone(), 1).unwrap();
        assert_eq!(args, ["serve", "--model", "/m/b.gguf", "--gpu", "--ctx", "8192", "--addr", "127.0.0.1:8080"]);
        // Two GPUs: both by default, or the one asked for.
        let args = super::interface_args(&mut &b"1\n4\n\n\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["bench", "--model", "/m/a.gguf", "--gpu", "--device", "0,1"]);
        let args = super::interface_args(&mut &b"1\n4\n\n1\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["bench", "--model", "/m/a.gguf", "--gpu", "--device", "1"]);
        // Every default, on the CPU: chat with the first model.
        let args = super::interface_args(&mut &b"\n\nn\n\n"[..], models.clone(), 2).unwrap();
        assert_eq!(args, ["chat", "--model", "/m/a.gguf"]);
        assert!(super::interface_args(&mut &b"1\n"[..], models, 1).is_err(), "the input ended before the last answer");
    }
}

#[cfg(test)]
mod name_tests {
    #[test]
    fn a_split_model_is_named_without_its_shard() {
        let n = |f| super::stem(std::path::Path::new(f));
        assert_eq!(n("/m/Big-Q4_K_M-00001-of-00002.gguf"), "Big-Q4_K_M");
        assert_eq!(n("/m/small.Q4.gguf"), "small.Q4");
    }
}

#[cfg(test)]
mod preset_tests {
    #[test]
    fn router_file_has_sections() {
        let (top, v) = super::parse_router("# x\nctx = 4096\n\n[\"fast one\"] # note\nmodel = \"a.gguf\"\n[big]\nmodel = 'b.gguf'\ndevice = [0, 1]\n").unwrap();
        let top: Vec<_> = top.into_iter().map(|(_, k, v)| (k, v.join(","))).collect();
        let v: Vec<_> = v.into_iter().map(|(_, name, l)| (name, l.into_iter().map(|(_, k, v)| (k, v.join(","))).collect::<Vec<_>>())).collect();
        let s = |x: &str| x.to_string();
        assert_eq!(top, [(s("ctx"), s("4096"))]);
        assert_eq!(v, [(s("fast one"), vec![(s("model"), s("a.gguf"))]),
            (s("big"), vec![(s("model"), s("b.gguf")), (s("device"), s("0,1"))])]);
        for bad in ["[a]\nctx\n", "[a]\n[a]\n", "[]\n", "[a\n", "[a] x\n"] { assert!(super::parse_router(bad).is_err(), "{bad}"); }
        // `=` in a header's name or comment does not make it a key line.
        let (_, v) = super::parse_router("[fast] # use temp=0.8\nmodel = \"a.gguf\"\n[\"a=b\"]\nmodel = \"b.gguf\"\n").unwrap();
        assert_eq!(v.iter().map(|x| (x.1.as_str(), x.2.len())).collect::<Vec<_>>(), [("fast", 1), ("a=b", 1)]);
    }
    #[test]
    fn router_sections_override_shared_flags_and_the_command_line_overrides_both() {
        let p = std::env::temp_dir().join(format!("strata-router-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\naddr = \"127.0.0.1:9000\"\ngpu = true\nvram-margin = 1024\n\n[small]\nmodel = \"s.gguf\"\nctx = 16384\nkv = \"q4\"\ntemp = 0.3\nthink-temp = 0.9\nanswer-temp = 0.6\nple = \"t.gguf\"\n\n[big]\nmodel = \"b.gguf\"\ndevice = [0, 1]\n").unwrap();
        let f = p.to_str().unwrap();
        let args = |extra: &[&str]| ["rustingstrata", "serve", "--router", f].iter().chain(extra).map(std::ffi::OsString::from).collect::<Vec<_>>();
        let (out, r) = super::expand_router(args(&["--kv", "f16"])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--ctx=4096", "--addr=127.0.0.1:9000", "--gpu", "--vram-margin=1024", "--router", f, "--kv", "f16"]);
        let rf = r.unwrap();
        assert_eq!(rf.path, p);
        let e = &rf.entries;
        let got: Vec<_> = e.iter().map(|e| (e.alias.as_str(), e.model.as_str(), e.engine.ctx, e.engine.kv.as_str(), e.engine.device.clone(), e.ctx_given)).collect();
        assert_eq!(got, [("small", "s.gguf", 16384, "f16", vec![0], true), ("big", "b.gguf", 4096, "f16", vec![0, 1], true)]);
        assert_eq!((e[0].engine.temp, e[1].engine.temp), (Some(0.3), None), "a section's sampling flag reaches its model only");
        assert_eq!((e[0].engine.ple.as_deref(), e[1].engine.ple.as_deref()), (Some(std::path::Path::new("t.gguf")), None), "a section's ple reaches its model only");
        assert_eq!((e[0].engine.think_temp, e[0].engine.answer_temp, e[1].engine.think_temp), (Some(0.9), Some(0.6), None), "a section's think-temp and answer-temp reach its model only");
        assert_eq!((e[0].forced.as_slice(), e[1].forced.as_slice()), (&["temp".to_string(), "think_temp".to_string(), "answer_temp".to_string()][..], &[][..]), "only the sampling flags the file sets are forced over a request's");
        let mut req = super::serve::chat_request(br#"{"messages":[{"role":"user","content":"hi"}],"temperature":1.0,"top_p":0.5,"think_temperature":1.0,"answer_temperature":1.0}"#).unwrap();
        req.drop_sampling_of(&e[0].forced);
        assert_eq!((req.temperature, req.top_p, req.think_temperature, req.answer_temperature), (None, Some(0.5), None, None), "a forced flag drops the request's value and no other");
        assert!(e.iter().all(|e| e.engine.gpu && e.engine.vram_margin == ["1024"]), "the server's flags above the sections reach every model");
        std::fs::write(&p, "default_model = \"small\"\nctx = 4096\n[small]\nmodel = \"s.gguf\"\n").unwrap();
        let (out, _) = super::expand_router(args(&[])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--default-model=small", "--ctx=4096", "--router", f], "`default-model` is a flag of serve, forwarded as one");
        let (out, _) = super::expand_router(args(&["--default-model", "other"])).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "serve", "--ctx=4096", "--router", f, "--default-model", "other"], "the command line's `--default-model` wins");
        assert!(<super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve", "--default-model", "small"]).is_err(), "`--default-model` needs `--router`");
        for (text, msg) in [
            ("[a]\nmodel = \"a.gguf\"\naddr = \"x:1\"\n", "`addr` is a flag of the server"),
            ("[a]\nctx = 1\n", "needs `model"),
            ("model = \"a.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "cannot go above the first [name]"),
            ("ple = \"t.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`ple` cannot go above the first [name]"),
            ("draft-model = \"d.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`draft-model` cannot go above the first [name]"),
            ("mtp-model = \"d.gguf\"\n[a]\nmodel = \"a.gguf\"\n", "`mtp-model` cannot go above the first [name]"),
            ("mmproj = \"none\"\n[a]\nmodel = \"a.gguf\"\n", "`mmproj` cannot go above the first [name]"),
            ("lora = \"l.gguf:1\"\n[a]\nmodel = \"a.gguf\"\n", "`lora` cannot go above the first [name]"),
            ("ctx = 1\n", "no [name] section"),
            ("preset = \"p.toml\"\n[a]\nmodel = \"a.gguf\"\n", "`preset` cannot go in a --router file"),
            ("[a]\nmodel = \"a.gguf\"\npreset = \"p.toml\"\n", "`preset` cannot go in a --router file"),
            ("[a]\nmodel = \"a.gguf\"\ndefault-model = \"a\"\n", "`default-model` is a flag of the server: put it above the first [name]"),
            ("default-model = \"a\"\ndefault-model = \"a\"\n[a]\nmodel = \"a.gguf\"\n", "--default-model"),
            ("default-model = [\"a\", \"b\"]\n[a]\nmodel = \"a.gguf\"\n", "--default-model"),
            ("[a]\nmodel = \"a.gguf\"\nctxx = 1\n", "`ctxx` is not a flag of serve"),
        ] {
            std::fs::write(&p, text).unwrap();
            let err = super::expand_router(args(&[])).err().expect(text);
            assert!(format!("{err:#}").contains(msg), "{text}: {err:#}");
        }
        for line in ["gpu = true", "backend = \"vulkan\"", "pin = true", "vram-margin = 512", "addr = \"x:1\""] {
            std::fs::write(&p, format!("[a]\nmodel = \"a.gguf\"\n{line}\n")).unwrap();
            let err = super::expand_router(args(&[])).err().expect(line);
            assert!(format!("{err:#}").contains("is a flag of the server: put it above the first [name]"), "{line}: {err:#}");
        }
        assert!(super::expand_router(args(&["--preset", "x.toml"])).is_err());
        assert!(<super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve", "--router", f, "--model", "m.gguf"]).is_err());
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn router_models_resolve_and_are_listed_by_alias() {
        let d = std::env::temp_dir().join(format!("strata-router-models-{}", std::process::id()));
        std::fs::create_dir_all(d.join("owner")).unwrap();
        for f in ["a.gguf", "b.gguf", "owner/x-Q4_K_M.gguf"] { std::fs::write(d.join(f), b"GGUF").unwrap(); }
        assert_eq!(super::resolve_model("a.gguf", &d, std::path::Path::new("/nonexistent")).unwrap(), d.join("a.gguf"));
        assert_eq!(super::resolve_model("owner/repo/x-Q4_K_M.gguf", std::path::Path::new(""), &d).unwrap(), d.join("owner/x-Q4_K_M.gguf"));
        let err = super::resolve_model("missing.gguf", &d, &d).unwrap_err();
        assert!(format!("{err:#}").contains("not a Hugging Face model"), "{err:#}");
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed = [super::Routed { alias: "fast".into(), path: d.join("a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        assert_eq!(super::default_target("fast", &routed, &d, &d).unwrap().path, d.join("a.gguf"));
        assert_eq!(super::default_target("b.gguf", &routed, &d, &d).unwrap().path, d.join("b.gguf"));
        let err = super::default_target("missing.gguf", &routed, &d, &d).unwrap_err();
        assert!(format!("{err:#}").contains("not a Hugging Face model"), "{err:#}");
        let ids: Vec<_> = super::offered(&d, None, &[], &routed, false).into_iter().filter(|m| m.1.path.starts_with(&d)).map(|m| m.0).collect();
        assert_eq!(ids, ["fast", "b.gguf", "owner/x-Q4_K_M.gguf"]);
        // A relative or dot-segment router path to the same file must still deduplicate against `--models-dir`.
        let sub = d.join("cfg");
        std::fs::create_dir_all(&sub).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed_dot = [super::Routed { alias: "fast".into(), path: sub.join("../a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        let ids_dot: Vec<_> = super::offered(&d, None, &[], &routed_dot, false).into_iter().filter(|m| m.1.path.starts_with(&d)).map(|m| m.0).collect();
        assert_eq!(ids_dot, ["fast", "b.gguf", "owner/x-Q4_K_M.gguf"]);
        assert!(super::same_file(&d.join("a.gguf"), &sub.join("../a.gguf")));
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn cpu_kv_precision_entrypoint_contract() {
        use rusting_strata::model::CpuKvPrecision;
        let p = std::env::temp_dir().join(format!("strata-cpu-kv-cli-{}.gguf", std::process::id()));
        write_tiny_qwen3_gguf(&p);
        let g = rusting_strata::gguf::Gguf::open(&p).unwrap();
        let m = rusting_strata::model::Model::load(&g).unwrap();

        // Default `--kv` across CPU entry points resolves to real F32 storage.
        for argv in [
            vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi"],
            vec!["rustingstrata", "chat", "--model", "m.gguf"],
            vec!["rustingstrata", "bench", "--model", "m.gguf"],
            vec!["rustingstrata", "serve", "--model", "m.gguf"],
        ] {
            let cli = <super::Cli as clap::Parser>::try_parse_from(argv).unwrap();
            let mut engine = match cli.cmd.unwrap() {
                super::Cmd::Generate { engine, .. } | super::Cmd::Chat { engine, .. }
                | super::Cmd::Bench { engine, .. } | super::Cmd::Serve { engine, .. } => engine,
                _ => unreachable!(),
            };
            assert!(!engine.gpu);
            let mut runner = engine.runner(&m, &p).unwrap();
            let super::Runner::Cpu(_, ref st) = runner else { panic!("expected CPU runner") };
            assert_eq!(st.kv_precision, CpuKvPrecision::F32);
            runner.reset().unwrap();
            let super::Runner::Cpu(_, ref st) = runner else { panic!("expected CPU runner") };
            assert_eq!(st.kv_precision, CpuKvPrecision::F32);
        }

        // Explicit `--kv f16` selects real F16 storage.
        let Some(super::Cmd::Generate { mut engine, .. }) = <super::Cli as clap::Parser>::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--kv", "f16",
        ]).unwrap().cmd else { panic!() };
        let super::Runner::Cpu(_, st) = engine.runner(&m, &p).unwrap() else { panic!("expected CPU runner") };
        assert_eq!(st.kv_precision, CpuKvPrecision::F16);

        let Some(super::Cmd::Generate { mut engine, .. }) = <super::Cli as clap::Parser>::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--kv", "f32",
        ]).unwrap().cmd else { panic!() };
        let super::Runner::Cpu(_, st) = engine.runner(&m, &p).unwrap() else { panic!("expected CPU runner") };
        assert_eq!(st.kv_precision, CpuKvPrecision::F32);

        let Some(super::Cmd::Generate { mut engine, .. }) = <super::Cli as clap::Parser>::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--backend", "nonexistent-gpu",
        ]).unwrap().cmd else { panic!() };
        engine.cpu_fallback = true;
        let super::Runner::Cpu(_, st) = engine.runner(&m, &p).unwrap() else { panic!("expected CPU fallback") };
        assert_eq!(st.kv_precision, CpuKvPrecision::F32);

        // Unsupported GPU-only quantized or mixed modes fail explicitly on CPU rather than silently using F32.
        for bad in ["--kv=q8", "--kv=q4", "--kv=f16-q8", "--kv=f16-f32"] {
            let Some(super::Cmd::Generate { mut engine, .. }) = <super::Cli as clap::Parser>::try_parse_from([
                "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", bad,
            ]).unwrap().cmd else { panic!() };
            let err = engine.runner(&m, &p).err().expect("unsupported CPU KV mode must fail");
            assert!(format!("{err:#}").contains("CPU KV cache supports f16 and f32 only"), "{bad}: {err:#}");
        }

        // Unsupported GPU-only modes are also rejected on CPU fallback.
        let Some(super::Cmd::Generate { mut engine, .. }) = <super::Cli as clap::Parser>::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--backend", "nonexistent-gpu", "--kv", "q8",
        ]).unwrap().cmd else { panic!() };
        engine.cpu_fallback = true;
        let err = engine.runner(&m, &p).err().expect("unsupported CPU KV mode on fallback must fail");
        assert!(format!("{err:#}").contains("CPU KV cache supports f16 and f32 only"), "{err:#}");

        let _ = std::fs::remove_file(&p);
    }

    /// Opening a NemoChonk model, as every command does first, sizes the pool: `--threads`, else one thread a physical core.
    #[test]
    fn nemochonk_runs_on_the_threads_of_the_flag() {
        use super::{Cli, Cmd};
        // Rayon's pool is built once a process.
        const CHILD: &str = "STRATA_TEST_NEMO_THREADS";
        let Ok(path) = std::env::var(CHILD) else {
            // A header that names the architecture is enough: the pool is sized before the tensors are read.
            let mut g = b"GGUF".to_vec();
            g.extend(3u32.to_le_bytes());
            g.extend([0u64, 1].iter().flat_map(|n| n.to_le_bytes()));
            for (tag, v) in [(None, "general.architecture"), (Some(8u32), rusting_strata::nemochonk::ARCH)] {
                g.extend(tag.iter().flat_map(|t| t.to_le_bytes()));
                g.extend((v.len() as u64).to_le_bytes());
                g.extend(v.as_bytes());
            }
            let path = std::env::temp_dir().join(format!("strata-nemo-threads-{}.gguf", std::process::id()));
            std::fs::write(&path, g).unwrap();
            let ok = ["3", ""].map(|n| std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "preset_tests::nemochonk_runs_on_the_threads_of_the_flag", "--test-threads=1"])
                .env(CHILD, &path).env("STRATA_TEST_N", n).env_remove("RAYON_NUM_THREADS").status().unwrap().success());
            let _ = std::fs::remove_file(&path);
            assert_eq!(ok, [true, true], "with --threads 3, without");
            return;
        };
        let n = std::env::var("STRATA_TEST_N").unwrap();
        let mut argv = vec!["rustingstrata", "generate", "--model", &path, "--prompt", "hi"];
        if !n.is_empty() { argv.extend(["--threads", &n]); }
        let Some(Cmd::Generate { mut engine, .. }) = <Cli as clap::Parser>::try_parse_from(argv).unwrap().cmd else { unreachable!() };
        let _ = engine.open_model(std::path::Path::new(&path));
        if let Some(want) = n.parse().ok().or_else(super::physical_cores) { assert_eq!(rayon::current_num_threads(), want); }
    }

    #[test]
    fn failed_gpu_f32_load_then_f16_reload() {
        use clap::Parser;
        use rusting_strata::model::CpuKvPrecision;
        use super::{Cli, Cmd, KvEnv, Runner};

        // Environment writes are process-wide. Run this scenario without the other CLI tests.
        const CHILD: &str = "STRATA_TEST_KV_RELOAD_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "preset_tests::failed_gpu_f32_load_then_f16_reload", "--test-threads=1"])
                .env(CHILD, "1")
                .env_remove("STRATA_KV_K").env_remove("STRATA_KV_V")
                .env_remove("STRATA_KV").env_remove("STRATA_KV_Q8")
                .status().unwrap();
            assert!(status.success());
            return;
        }

        let parse = |args: &[&str]| {
            let Some(Cmd::Serve { engine, .. }) = Cli::parse_from(
                ["rustingstrata", "serve", "--gpu"].into_iter().chain(args.iter().copied())
            ).cmd else { unreachable!() };
            engine
        };
        let env = || KvEnv::KEYS.map(|name| std::env::var(name).ok());
        let expected = |values: [Option<&str>; 4]| values.map(|value| value.map(str::to_owned));
        let f16 = expected([Some("f16"), Some("f16"), Some("f16"), None]);
        let mixed = expected([Some("f16"), Some("q8"), None, Some("1")]);
        parse(&["--kv", "f32"]).ds_env_with(false).unwrap();
        assert_eq!(env(), [None, None, None, None]);
        for mode in ["q8", "q5", "q4", "q2", "turbo4", "turbo3", "turbo2"] {
            assert!(parse(&["--kv", mode]).open_gpu_with_kv(true, || Ok(())).unwrap().is_some());
            assert_eq!(env(), expected([Some(mode), Some(mode), Some(mode), (mode == "q8").then_some("1")]));
        }
        let path = std::env::temp_dir().join(format!("strata-kv-reload-{}.gguf", std::process::id()));
        write_tiny_qwen3_gguf(&path);
        let g = rusting_strata::gguf::Gguf::open(&path).unwrap();
        let model = rusting_strata::model::Model::load(&g).unwrap();

        for (bad, reload) in [
            (&["--kv", "f32"][..], &[][..]),
            (&["--k", "f32", "--v", "q8"][..], &["--kv", "f16"][..]),
            (&["--k", "q8", "--v", "f32"][..], &["--k", "f16", "--v", "f16"][..]),
        ] {
            assert!(parse(&["--v", "q8"]).open_gpu_with_kv(true, || Ok(())).unwrap().is_some());
            assert_eq!(env(), mixed);

            let mut failed = parse(bad);
            let err = failed.open_gpu_with_kv::<()>(true, || panic!("F32 must be rejected before opening a GPU")).unwrap_err();
            assert!(err.to_string().contains("GPU KV cache does not support f32"));
            assert_eq!(env(), mixed);
            assert!(failed.prepare_own_kv(true).is_err());
            assert_eq!(env(), mixed);

            failed.cpu_fallback = true;
            let err = failed.open_gpu_with_kv(true, || { assert_eq!(env(), f16); Ok(()) }).unwrap_err();
            assert!(err.to_string().contains("GPU KV cache does not support f32"));
            assert_eq!(env(), mixed);

            // A failed device open restores all variables, including the Q8 flag.
            let valid = parse(reload);
            assert!(valid.open_gpu_with_kv::<()>(true, || {
                assert_eq!(env(), f16);
                anyhow::bail!("mock device failed");
            }).is_err());
            assert_eq!(env(), mixed);
            assert!(valid.open_gpu_with_kv(true, || { assert_eq!(env(), f16); Ok(()) }).unwrap().is_some());
            assert_eq!(env(), f16);

            // Own-forward reloads publish the same layout before their loader runs.
            parse(&["--v", "q8"]).prepare_own_kv(true).unwrap();
            let before_load = KvEnv::capture();
            valid.prepare_own_kv(true).unwrap();
            assert_eq!(env(), f16);
            before_load.restore();
            assert_eq!(env(), mixed);
            valid.prepare_own_kv(true).unwrap();
            assert_eq!(env(), f16);
        }

        for (args, precision) in [
            (&[][..], CpuKvPrecision::F32),
            (&["--kv", "f32"][..], CpuKvPrecision::F32),
            (&["--k", "f16", "--v", "f16"][..], CpuKvPrecision::F16),
        ] {
            let mut fallback = parse(args);
            fallback.backend = Some("nonexistent-gpu".into());
            fallback.cpu_fallback = true;
            let Runner::Cpu(_, state) = fallback.runner(&model, &path).unwrap() else { panic!("expected CPU fallback") };
            assert_eq!(state.kv_precision, precision);
            assert_eq!(env(), f16);
        }
        let _ = std::fs::remove_file(path);
    }

    fn write_tiny_qwen3_gguf(path: &std::path::Path) {
        let s = |b: &mut Vec<u8>, v: &str| { b.extend((v.len() as u64).to_le_bytes()); b.extend(v.as_bytes()); };
        let (mut kv, mut n_kv) = (Vec::new(), 0u64);
        let mut put = |k: &str, t: u32, p: &[u8]| { s(&mut kv, k); kv.extend(t.to_le_bytes()); kv.extend(p); n_kv += 1; };
        let mut arch = Vec::new(); s(&mut arch, "qwen3");
        put("general.architecture", 8, &arch);
        for (k, v) in [("block_count", 1u32), ("embedding_length", 8), ("attention.head_count", 2), ("attention.head_count_kv", 1),
            ("attention.key_length", 4), ("feed_forward_length", 8), ("context_length", 32)] {
            put(&format!("qwen3.{k}"), 4, &v.to_le_bytes());
        }
        put("qwen3.attention.layer_norm_rms_epsilon", 6, &1e-6f32.to_le_bytes());
        put("qwen3.rope.freq_base", 6, &10000.0f32.to_le_bytes());
        let tensors: Vec<(&str, Vec<u64>)> = vec![
            ("token_embd.weight", vec![8, 8]), ("output_norm.weight", vec![8]), ("output.weight", vec![8, 8]),
            ("blk.0.attn_norm.weight", vec![8]), ("blk.0.ffn_norm.weight", vec![8]),
            ("blk.0.attn_q_norm.weight", vec![4]), ("blk.0.attn_k_norm.weight", vec![4]),
            ("blk.0.attn_q.weight", vec![8, 8]), ("blk.0.attn_k.weight", vec![8, 4]),
            ("blk.0.attn_v.weight", vec![8, 4]), ("blk.0.attn_output.weight", vec![8, 8]),
            ("blk.0.ffn_gate.weight", vec![8, 8]), ("blk.0.ffn_up.weight", vec![8, 8]), ("blk.0.ffn_down.weight", vec![8, 8]),
        ];
        let mut g = b"GGUF".to_vec();
        g.extend(3u32.to_le_bytes());
        g.extend((tensors.len() as u64).to_le_bytes());
        g.extend(n_kv.to_le_bytes());
        g.extend(kv);
        let mut off = 0u64;
        let mut blobs = Vec::new();
        for (name, dims) in &tensors {
            s(&mut g, name);
            g.extend((dims.len() as u32).to_le_bytes());
            for &d in dims { g.extend(d.to_le_bytes()); }
            g.extend(0u32.to_le_bytes());
            g.extend(off.to_le_bytes());
            let n = dims.iter().product::<u64>() as usize;
            let val = if name.ends_with("_norm.weight") { 1.0f32 } else { 0.05f32 };
            let mut blob: Vec<u8> = (0..n).flat_map(|_| val.to_le_bytes()).collect();
            while blob.len() % 32 != 0 { blob.push(0); }
            off += blob.len() as u64;
            blobs.push(blob);
        }
        while g.len() % 32 != 0 { g.push(0); }
        for b in blobs { g.extend(b); }
        std::fs::write(path, g).unwrap();
    }
    #[test]
    fn mellum_runner_admission_rejects_explicit_gpu_before_backend_open() {
        use rusting_strata::config::{MellumRope, ModelConfig};
        let p = std::env::temp_dir().join(format!("strata-mellum-admit-{}.gguf", std::process::id()));
        write_tiny_qwen3_gguf(&p);
        let g = rusting_strata::gguf::Gguf::open(&p).unwrap();
        let qwen_cfg = ModelConfig::from_gguf(&g).unwrap();
        assert_eq!(super::check_runner_admission(&qwen_cfg, true, false).unwrap(), true);
        assert_eq!(super::check_runner_admission(&qwen_cfg, false, false).unwrap(), false);

        let mut mellum_model = rusting_strata::model::Model::load(&g).unwrap();
        mellum_model.cfg.arch = "mellum".into();
        mellum_model.cfg.mellum_rope = Some(MellumRope {
            local_base: 500000.0, factor: 16.0, original_context: 256, context: 4096,
            beta_fast: 32.0, beta_slow: 1.0, attention_factor: 1.2772589,
        });
        assert_eq!(super::check_runner_admission(&mellum_model.cfg, false, false).unwrap(), false);
        assert_eq!(super::check_runner_admission(&mellum_model.cfg, true, true).unwrap(), false);
        let err = super::check_runner_admission(&mellum_model.cfg, true, false).unwrap_err();
        assert!(format!("{err:#}").contains("CPU execution"), "{err:#}");

        // Explicit GPU request with an invalid backend and RPC worker must fail at admission,
        // before attempting to open GPU backends, run preflight, or connect to RPC workers.
        let Some(super::Cmd::Generate { mut engine, .. }) = <super::Cli as clap::Parser>::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi",
            "--gpu", "--backend", "nonexistent-gpu", "--rpc", "127.0.0.1:1",
        ]).unwrap().cmd else { panic!() };
        assert!(engine.gpu && !engine.cpu_fallback);
        let err = engine.runner(&mellum_model, &p).err().expect("explicit Mellum GPU request must fail");
        assert!(format!("{err:#}").contains("CPU execution"), "expected Mellum CPU-only error before backend open, got: {err:#}");

        // Explicit CPU request (without `--gpu`) is admitted and constructs a CPU runner.
        engine.gpu = false;
        assert!(matches!(engine.runner(&mellum_model, &p).unwrap(), super::Runner::Cpu(..)));
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn router_switches_presets_on_the_same_file() {
        let p = std::env::temp_dir().join(format!("strata-router-presets-{}.toml", std::process::id()));
        std::fs::write(&p, "[precise]\nmodel = 'a.gguf'\ntemp = 0\n[creative]\nmodel = 'a.gguf'\ntemp = 0.9\ntop-p = 0.8\n").unwrap();
        let (_, router) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        std::fs::remove_file(&p).unwrap();
        let routed: Vec<_> = router.unwrap().entries.into_iter().map(|r| super::Routed {
            alias: r.alias, path: r.model.into(), engine: r.engine, ctx_given: r.ctx_given, device_given: r.device_given, forced: r.forced,
        }).collect();
        let dir = p.parent().unwrap();
        let first = super::ModelTarget::by_path("a.gguf".into(), &routed);
        let second = super::default_target("creative", &routed, dir, dir).unwrap();
        assert_eq!(first.path, second.path);
        assert!(!first.same(&second));
        let switch = |want, loaded: &super::ModelTarget| {
            let name = loaded.route(&routed).unwrap().alias.clone();
            super::Serving::other_model(want, Some((loaded, name)), &routed, || panic!("section lookup scanned the folders"))
        };
        let creative = switch("creative", &first).unwrap();
        assert!(creative.same(&second));
        let r = creative.route(&routed).unwrap();
        assert_eq!(r.engine.temp, Some(0.9));
        assert_eq!(r.forced, ["temp", "top_p"]);
        assert!(switch("creative", &creative).is_none(), "a parked chat must not switch again after the load");
        let precise = switch("precise", &creative).unwrap();
        assert!(precise.same(&first));
        let r = precise.route(&routed).unwrap();
        assert_eq!(r.engine.temp, Some(0.0));
        assert_eq!(r.forced, ["temp"]);
    }
    #[test]
    fn router_section_name_beats_even_the_loaded_filename() {
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let route = |alias: &str, file: &str| super::Routed {
            alias: alias.into(), path: file.into(), engine: engine.clone(), ctx_given: false, device_given: false, forced: vec![],
        };
        for (alias, file) in [("fast", "fast.gguf"), ("big-00001-of-00002", "big-00001-of-00002.gguf")] {
            let mut routed = [route("legacy", file), route(alias, "new.gguf")];
            for _ in 0..2 {
                let pick = |want, loaded: Option<&str>| {
                    let current = loaded.map(|name| super::ModelTarget::by_alias(name, &routed).unwrap());
                    super::Serving::other_model(want, current.as_ref().zip(loaded.map(String::from)), &routed,
                        || routed.iter().enumerate().map(|(i, r)| (r.alias.clone(), super::ModelTarget::routed(i, r), 0)).collect())
                        .map(|t| t.path)
                };
                assert_eq!(pick(alias, None), Some("new.gguf".into()));
                assert_eq!(pick(alias, Some("legacy")), Some("new.gguf".into()));
                assert_eq!(pick("legacy", Some(alias)), Some(file.into()));
                assert_eq!(pick(alias, Some(alias)), None);
                assert_eq!(pick("legacy", Some("legacy")), None);
                assert_eq!(pick("new", None), Some("new.gguf".into()));
                assert_eq!(pick("unknown", None), None);
                routed.reverse();
            }
        }
    }
    #[test]
    fn router_section_name_finds_the_loaded_file_by_another_path() {
        let d = std::env::temp_dir().join(format!("strata-router-other-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("cfg")).unwrap();
        std::fs::write(d.join("a.gguf"), b"GGUF").unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::Parser>::try_parse_from(["rustingstrata", "serve"]).unwrap().cmd else { panic!() };
        let routed = [super::Routed { alias: "fast".into(), path: d.join("cfg/../a.gguf"), engine, ctx_given: false, device_given: false, forced: vec![] }];
        let other = super::ModelTarget::by_path(d.join("a.gguf"), &routed);
        assert!(super::Serving::other_model("fast", Some((&other, "fast".into())), &routed, Vec::new).is_none());
        let _ = std::fs::remove_dir_all(&d);
    }
    #[test]
    fn router_device_zero_marks_device_given_and_updates_ds_devices() {
        let p = std::env::temp_dir().join(format!("strata-router-dev0-{}.toml", std::process::id()));
        std::fs::write(&p, "device = [0, 1]\n[small]\nmodel = \"a.gguf\"\ndevice = 0\n[big]\nmodel = \"b.gguf\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!((&e[0].engine.device[..], e[0].device_given), (&[0][..], true));
        assert_eq!((&e[1].engine.device[..], e[1].device_given), (&[0, 1][..], true));
        // Without top-level `device`, only the section setting `device = 0` marks `device_given`.
        std::fs::write(&p, "[small]\nmodel = \"a.gguf\"\ndevice = 0\n[plain]\nmodel = \"b.gguf\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!((&e[0].engine.device[..], e[0].device_given), (&[0][..], true));
        assert_eq!((&e[1].engine.device[..], e[1].device_given), (&[0][..], false));
        // `ds_env_with(true)` must overwrite an inherited multi-GPU `STRATA_DS_DEVICES` with "0".
        let prev = std::env::var_os("STRATA_DS_DEVICES");
        unsafe { std::env::set_var("STRATA_DS_DEVICES", "0,1") };
        e[0].engine.ds_env_with(e[0].device_given).unwrap();
        let got = std::env::var("STRATA_DS_DEVICES").ok();
        match prev {
            Some(v) => unsafe { std::env::set_var("STRATA_DS_DEVICES", v) },
            None => unsafe { std::env::remove_var("STRATA_DS_DEVICES") },
        }
        assert_eq!(got.as_deref(), Some("0"));
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn kv_overrides_lower_layer_k_and_v_in_router_and_preset() {
        let p = std::env::temp_dir().join(format!("strata-kv-override-{}.toml", std::process::id()));
        std::fs::write(&p, "k = \"q8\"\nv = \"q4\"\n[sym]\nmodel = \"a.gguf\"\nkv = \"f16\"\n[mix]\nmodel = \"b.gguf\"\nkv = \"f16\"\nv = \"q2\"\n[inherit]\nmodel = \"c.gguf\"\n").unwrap();
        let f = p.to_str().unwrap();
        let eff = |e: &super::Engine| super::effective_kv(&e.kv, e.k.as_deref(), e.v.as_deref()).unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", f].map(std::ffi::OsString::from).to_vec()).unwrap();
        let e = &r.unwrap().entries;
        assert_eq!(eff(&e[0].engine), ("f16".into(), "f16".into()), "section kv must override top-level k/v");
        assert_eq!(eff(&e[1].engine), ("f16".into(), "q2".into()), "section kv+v must override top-level k/v");
        assert_eq!(eff(&e[2].engine), ("q8".into(), "q4".into()), "section without kv keeps top-level k/v");
        // CLI `--kv` wins over both top-level and section `k`/`v`.
        let (out, r) = super::expand_router(["rustingstrata", "serve", "--router", f, "--kv", "f16"].map(std::ffi::OsString::from).to_vec()).unwrap();
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!(eff(&engine), ("f16".into(), "f16".into()), "CLI --kv must override router top-level k/v");
        assert_eq!(eff(&r.unwrap().entries[2].engine), ("f16".into(), "f16".into()), "CLI --kv must override router section k/v");
        // Top-level `kv` still combines with a section overriding only one half (`k`).
        std::fs::write(&p, "kv = \"q8\"\n[half]\nmodel = \"a.gguf\"\nk = \"f16\"\n").unwrap();
        let (_, r) = super::expand_router(["rustingstrata", "serve", "--router", f].map(std::ffi::OsString::from).to_vec()).unwrap();
        assert_eq!(eff(&r.unwrap().entries[0].engine), ("f16".into(), "q8".into()));
        // Same for `--preset`: CLI `--kv` replaces preset `k`/`v`.
        std::fs::write(&p, "k = \"q8\"\nv = \"q4\"\n").unwrap();
        let out = super::expand_preset(["rustingstrata", "serve", "--preset", f, "--kv", "f16"].map(std::ffi::OsString::from).to_vec()).unwrap();
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Serve { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!(eff(&engine), ("f16".into(), "f16".into()), "CLI --kv must override preset k/v");
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn parses_values() {
        let v = super::parse_preset("# x\nctx = 4096\nkv = \"q8\" # note\nmodel = 'C:\\m.gguf'\ndevice = [0, 1]\nx_y = true\n").unwrap();
        let v: Vec<_> = v.into_iter().map(|(_, k, v)| (k, v)).collect();
        assert_eq!(v, [("ctx", vec!["4096"]), ("kv", vec!["q8"]), ("model", vec!["C:\\m.gguf"]), ("device", vec!["0", "1"]), ("x_y", vec!["true"])]
            .map(|(k, v)| (k.to_string(), v.into_iter().map(String::from).collect::<Vec<_>>())));
        assert_eq!(super::preset_values(r#""a\"b""#).unwrap(), ["a\"b"]);
        for bad in ["ctx", "= 1", "ctx = ", "ctx = 1 2", "ctx = \"x", "d = [1, 2", "a b = 1"] { assert!(super::parse_preset(bad).is_err(), "{bad}"); }
    }
    #[test]
    fn command_line_wins_and_other_commands_keys_are_skipped() {
        let p = std::env::temp_dir().join(format!("strata-preset-{}.toml", std::process::id()));
        std::fs::write(&p, "ctx = 4096\nkv = \"q8\"\nfixed_experts = true\nllama_numerics = false\napi_key = \"x\"\n").unwrap();
        let args = ["rustingstrata", "chat", "--model", "m.gguf", "--preset", p.to_str().unwrap(), "--ctx", "8192"].map(std::ffi::OsString::from).to_vec();
        let out = super::expand_preset(args).unwrap();
        let out: Vec<_> = out.iter().map(|a| a.to_str().unwrap()).collect();
        assert_eq!(out, ["rustingstrata", "chat", "--kv=q8", "--fixed-experts", "--model", "m.gguf", "--preset", p.to_str().unwrap(), "--ctx", "8192"]);
        let m = super::cli_command().try_get_matches_from(&out).unwrap();
        let Some(super::Cmd::Chat { engine, .. }) = <super::Cli as clap::FromArgMatches>::from_arg_matches(&m).unwrap().cmd else { panic!() };
        assert_eq!((engine.ctx, engine.kv.as_str(), engine.fixed_experts), (8192, "q8", true));
        std::fs::write(&p, "ctxx = 1\n").unwrap();
        let err = super::expand_preset(["rustingstrata", "chat", "--preset", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap_err();
        assert!(format!("{err:#}").contains("`ctxx` is not a flag"), "{err:#}");
        // A preset does not name a router, for `serve` or for the commands that would skip the key.
        std::fs::write(&p, "router = \"r.toml\"\n").unwrap();
        for cmd in ["serve", "chat"] {
            let err = super::expand_preset(["rustingstrata", cmd, "--preset", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec()).unwrap_err();
            assert!(format!("{err:#}").contains("`router` cannot go in a preset"), "{cmd}: {err:#}");
        }
        let _ = std::fs::remove_file(&p);
    }
    #[test]
    fn calibration_replaces_keys_in_place() {
        let t = "# mine\nmodel = \"m.gguf\"\nchunk = 512 # old\n#mtp = 9\n";
        assert_eq!(super::set_preset_keys(t, &[("chunk", "2048".into()), ("mtp", "2".into())]),
            "# mine\nmodel = \"m.gguf\"\nchunk = 2048\n#mtp = 9\nmtp = 2\n");
    }
}

#[cfg(test)]
mod flag_tests {
    use super::{calibrated_split, pick_mtp_head, read_calibration, resolve_flags, vram_margins};
    use std::path::{Path, PathBuf};
    use clap::Parser;

    #[test]
    fn reasoning_effort_flag_takes_levels_and_inkling_numbers() {
        for ok in ["none", "off", "low", "high", "xhigh", "max", "0", "0.5", "0.99"] { assert_eq!(super::parse_effort(ok).as_deref(), Ok(ok)); }
        for bad in ["hgih", "", "1", "-0.1", "medium-ish"] { assert!(super::parse_effort(bad).is_err(), "{bad}"); }
        assert!(super::Cli::try_parse_from(["rustingstrata", "serve", "--reasoning-effort", "hgih"]).is_err());
        assert!(super::Cli::try_parse_from(["rustingstrata", "serve", "--reasoning-effort", "xhigh"]).is_ok());
    }

    #[test]
    fn calibration_checks_every_card_before_applying_knobs() {
        let mut v = serde_json::json!({"chunk": 4096, "gpu": "A", "devices": [0,1,2]});
        let cards = ["A".to_string(), "B".to_string(), "C".to_string()];
        assert!(!super::calibration_devices_fit(&v, &[0,1,2], &cards));
        super::record_devices(&mut v, &[0,1,2], &cards);
        assert!(super::calibration_devices_fit(&v, &[0,1,2], &cards));
        assert!(!super::calibration_devices_fit(&v, &[0,1], &cards[..2]));
        assert!(!super::calibration_devices_fit(&v, &[0,2,1], &cards));
        let mut changed = cards.clone();
        changed.swap(1,2);
        assert!(!super::calibration_devices_fit(&v, &[0,1,2], &changed));
        assert!(!super::calibration_devices_fit(&v, &[0,1,2], &cards[..2]));
    }

    #[test]
    fn calibrated_split_needs_the_same_devices_in_the_same_order() {
        let v = serde_json::json!({"split": {"devices": [0, 1], "gpus": ["A", "B"], "layers": [12, 28]}});
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "B"])), Some(vec![12.0, 28.0]));
        assert_eq!(calibrated_split(&v, &[1, 0], &names(&["A", "B"])), None);
        assert_eq!(calibrated_split(&v, &[0, 1], &names(&["A", "C"])), None);
        assert_eq!(calibrated_split(&v, &[0], &names(&["A"])), None);
        assert_eq!(calibrated_split(&serde_json::json!({"chunk": 4096}), &[0, 1], &names(&["A", "B"])), None);
    }

    #[test]
    fn calibration_backend_mismatch_and_legacy() {
        let path = std::env::temp_dir().join(format!("strata-backend-{}.json", std::process::id()));
        std::fs::write(&path, r#"{"backend":"cuda","chunk":123}"#).unwrap();
        assert!(read_calibration(&path, &path, "vulkan", false).is_null());
        assert_eq!(read_calibration(&path, &path, "cuda", false)["chunk"], 123);
        std::fs::write(&path, r#"{"chunk":321}"#).unwrap();
        assert_eq!(read_calibration(&path, &path, "cuda", false)["chunk"], 321);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn calibration_from_another_gpu_is_refused() {
        let v = serde_json::json!({"chunk": 4096, "gpu": "NVIDIA GeForce RTX 5080"});
        assert!(super::calibration_fits(&v, "NVIDIA GeForce RTX 5080"));
        assert!(!super::calibration_fits(&v, "NVIDIA GeForce RTX 3060"));
        assert!(super::calibration_fits(&serde_json::json!({"chunk": 4096}), "NVIDIA GeForce RTX 3060"));  // older file
        assert!(super::calibration_fits(&v, ""));  // the driver gave no name
    }

    #[test]
    fn calibration_file_per_backend_and_device_set() {
        let name = |b, d: &[usize]| super::calibration_path(std::path::Path::new("/m/Q-8B.gguf"), b, d).file_name().unwrap().to_string_lossy().into_owned();
        assert_eq!(name("cuda", &[0]), "strata-Q-8B.json");
        assert_eq!(name("cuda", &[1]), "strata-Q-8B.json");
        assert_eq!(name("vulkan", &[0]), "strata-Q-8B-vulkan.json");
        assert_eq!(name("vulkan", &[0, 1]), "strata-Q-8B-vulkan-dev0-1.json");
        assert_eq!(name("cuda", &[1, 0]), "strata-Q-8B-dev1-0.json");
    }
    #[cfg(target_os = "linux")]
    use super::cpu_topology_groups;

    #[test]
    fn serve_kv_codec_requires_a_model() {
        use clap::Parser;
        let cli = super::Cli::try_parse_from(["rs", "serve", "--model", "m.gguf", "--kv-codec", "m.kvb"]).unwrap();
        let Some(super::Cmd::Serve { host, .. }) = cli.cmd else { panic!() };
        assert_eq!(host.kv_codec.as_deref(), Some(std::path::Path::new("m.kvb")));
        assert!(super::Cli::try_parse_from(["rs", "serve", "--kv-codec", "m.kvb"]).is_err());
    }

    #[test]
    fn serve_takes_an_mcp_file() {
        use clap::Parser;
        let Some(super::Cmd::Serve { mcp, .. }) = super::Cli::try_parse_from(["rustingstrata", "serve", "--mcp", "/tmp/m.json"]).unwrap().cmd else { panic!() };
        assert_eq!(mcp, Some(std::path::PathBuf::from("/tmp/m.json")));
    }

    /// The floor and the reserves follow the flag: unset, the engine reads the 512 MB default and nothing else changes;
    /// `/api/load` and an explicit `0` both count as given.
    #[test]
    fn an_unset_vram_margin_stays_unset() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        assert!(!e.margin_given());
        assert_eq!(e.margin_spec(), ["512"]);
        // A load that does not mention the margin leaves it unset; one that does, sets it.
        assert!(!e.with(&serde_json::json!({"ctx": 8192})).unwrap().margin_given());
        assert!(e.with(&serde_json::json!({"vram_margin": 0})).unwrap().margin_given());
        let given = <T as clap::Parser>::parse_from(["t", "--vram-margin", "0"]).e;
        assert!(given.margin_given());
        assert_eq!(given.margin_spec(), ["0"]);
    }

    /// NemoChonk ignores `--draft-model`: the file must not be opened as its MTP head, nor hide `--mtp-model`.
    #[test]
    fn nemochonk_takes_its_head_from_mtp_model_only() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let head = |args: &[&str]| <T as clap::Parser>::parse_from([&["t"], args].concat()).e.nemo_head_path().map(|p| p.to_path_buf());
        assert_eq!(head(&["--draft-model", "d.gguf"]), None);
        assert_eq!(head(&["--draft-model", "d.gguf", "--mtp-model", "h.gguf"]), Some("h.gguf".into()));
    }

    #[test]
    fn load_options_apply_and_validate() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;
        let n = e.with(&serde_json::json!({"ctx": 8192, "kv": "q8", "mtp": 2, "vram_margin": 256})).unwrap();
        assert_eq!((n.ctx, n.kv.as_str(), n.mtp, n.vram_margin, n.cache_ram), (8192, "q8", Some(2), vec!["256".to_string()], e.cache_ram));
        // The flag's per-device forms, as a string or a number (the default server has one device).
        for (v, want) in [(serde_json::json!("1024"), vec!["1024"]), (serde_json::json!("0: 768"), vec!["0: 768"]),
                          (serde_json::json!(0), vec!["0"])] {
            assert_eq!(e.with(&serde_json::json!({"vram_margin": v})).unwrap().vram_margin, want, "{v}");
        }
        assert_eq!(e.with(&serde_json::json!({"vram_margin": null})).unwrap().vram_margin, e.vram_margin);
        // A per-device margin is read against the `device` of the same body.
        let two = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "0:512,1:256"})).unwrap();
        assert_eq!((&two.device[..], two.vram_margin), (&[0, 1][..], vec!["0:512".to_string(), "1:256".to_string()]));
        assert!(e.with(&serde_json::json!({"device": "0", "vram_margin": "512,256"})).is_err());
        assert_eq!(e.with(&serde_json::json!({"kv": "q4"})).unwrap().kv, "q4");
        assert_eq!(e.with(&serde_json::json!({"kv": "q2"})).unwrap().kv, "q2");
        assert_eq!(e.with(&serde_json::Value::Null).unwrap().ctx, e.ctx);
        let n = e.with(&serde_json::json!({"parallel": 3, "device": "1, 0"})).unwrap();
        assert_eq!((n.parallel, &n.device[..]), (3, &[1, 0][..]));
        let mut slots = n.clone();
        slots.mtp = Some(0);
        assert_eq!(slots.with(&serde_json::json!({"parallel": 1})).unwrap().mtp, None);
        assert_eq!(slots.with(&serde_json::json!({"parallel": 1, "mtp": 2})).unwrap().mtp, Some(2));
        assert_eq!(e.with(&serde_json::json!({"threads": 4})).unwrap().threads, Some(4));
        assert_eq!(e.with(&serde_json::json!({"threads": 4})).unwrap().with(&serde_json::json!({"threads": 0})).unwrap().threads, None);
        for bad in [serde_json::json!({"ctx": 8}), serde_json::json!({"ctx": "big"}), serde_json::json!({"kv": "q1"}), serde_json::json!({"mtp": -1}),
            serde_json::json!({"vram_margin": -1}), serde_json::json!({"vram_margin": 1 << 21}), serde_json::json!({"vram_margin": "big"}),
            serde_json::json!({"vram_margin": "x:512"}), serde_json::json!({"vram_margin": ""}), serde_json::json!({"vram_margin": true}),
            serde_json::json!({"parallel": 0}), serde_json::json!({"device": ""}), serde_json::json!({"device": "0,x"}), serde_json::json!({"device": 1}),
            serde_json::json!({"threads": 2000}), serde_json::json!({"threads": -2})] {
            assert!(e.with(&bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn device_change_validates_carried_vram_margin_and_split() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t"]).e;

        // Per-device positional margin (`512,256`) must be rejected when `/api/load` narrows `device` without updating `vram_margin`.
        let two = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "512,256"})).unwrap();
        let err = two.with(&serde_json::json!({"device": "0"})).err().expect("mismatched carried margin must fail").to_string();
        assert!(err.contains("--vram-margin"), "expected --vram-margin mismatch error, got: {err}");

        // Indexed margin (`0:512,1:256`) must fail if a referenced GPU is dropped, and succeed if reordered (`1,0`).
        let indexed = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "0:512,1:256"})).unwrap();
        assert!(indexed.with(&serde_json::json!({"device": "0"})).is_err());
        assert_eq!(indexed.with(&serde_json::json!({"device": "1,0"})).unwrap().device, vec![1, 0]);

        // A single uniform margin stays valid across any device count.
        let uniform = e.with(&serde_json::json!({"device": "0,1", "vram_margin": "512"})).unwrap();
        assert_eq!(uniform.with(&serde_json::json!({"device": "0"})).unwrap().device, vec![0]);

        // A carried `--split` with 2 shares must fail when `/api/load` widens `device` to 3 GPUs, and pass on 1 GPU.
        let split = <T as clap::Parser>::parse_from(["t", "--device", "0,1", "--split", "30,70"]).e;
        assert!(split.with(&serde_json::json!({"device": "0,1,2"})).is_err());
        assert_eq!(split.with(&serde_json::json!({"device": "0"})).unwrap().device, vec![0]);
    }

    #[test]
    fn projector_and_table_stay_with_their_model() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let mut e = <T as clap::Parser>::parse_from(["t"]).e;
        let dir = std::env::temp_dir().join(format!("strata-aux-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (gguf, other) = (dir.join("mmproj.gguf"), dir.join("notes.txt"));
        std::fs::write(&gguf, b"GGUF\x03\0\0\0").unwrap();
        std::fs::write(&other, b"hello").unwrap();
        let (a, b) = (dir.join("a.gguf"), dir.join("b.gguf"));
        let s = |p: &std::path::Path| p.display().to_string();
        let flag = dir.join("flag.gguf");
        e.ple = Some(flag.clone());
        assert_eq!(e.ple_for(&b), Some(flag.as_path()), "no page choice gives the flag");
        e.set_aux(&serde_json::json!({"mmproj": s(&gguf), "ple": s(&gguf)}), &a).unwrap();
        e.set_aux(&serde_json::json!({"mmproj": "none"}), &b).unwrap();
        assert_eq!((e.mmproj_for(&a), e.mmproj_for(&b)), (Some(gguf.clone()), None));
        assert_eq!(e.aux[&a].1.as_ref(), Some(&gguf));
        assert_eq!(e.ple_for(&a), Some(gguf.as_path()), "the page's choice wins");
        // Absent keeps, "" takes the default back, and an entry with nothing left goes.
        e.set_aux(&serde_json::json!({"ple": ""}), &a).unwrap();
        assert_eq!(e.ple_for(&a), Some(flag.as_path()), "back to the flag");
        assert_eq!(e.aux[&a], (Some(gguf.clone()), None));
        e.set_aux(&serde_json::json!({"mmproj": ""}), &a).unwrap();
        assert!(!e.aux.contains_key(&a));
        // Only a GGUF file by its full path; a bad value changes nothing.
        for bad in [serde_json::json!({"mmproj": s(&other)}), serde_json::json!({"mmproj": "mmproj.gguf"}), serde_json::json!({"ple": "none"}),
            serde_json::json!({"ple": s(&dir.join("missing.gguf"))}), serde_json::json!({"mmproj": s(&dir)}), serde_json::json!({"mmproj": 1})] {
            assert!(e.clone().set_aux(&bad, &b).is_err(), "{bad}");
        }
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn ple_rows_takes_its_three_modes() {
        use super::PleRows;
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        assert_eq!(<T as clap::Parser>::parse_from(["t"]).e.ple_rows(), None, "no flag: the environment decides");
        for (m, rows) in [("auto", PleRows::Auto), ("ram", PleRows::Ram), ("disk", PleRows::Disk)] {
            assert_eq!(<T as clap::Parser>::try_parse_from(["t", "--ple-rows", m]).unwrap().e.ple_rows(), Some(rows));
        }
        assert!(<T as clap::Parser>::try_parse_from(["t", "--ple-rows", "ssd"]).is_err());
    }

    #[test]
    fn load_options_set_and_clear_ple_rows() {
        #[derive(clap::Parser)]
        struct T { #[command(flatten)] e: super::Engine }
        let e = <T as clap::Parser>::parse_from(["t", "--ple-rows", "ram"]).e;
        assert_eq!(e.with(&serde_json::json!({})).unwrap().ple_rows.as_deref(), Some("ram"), "absent keeps the flag's");
        assert_eq!(e.with(&serde_json::json!({"ple_rows": "disk"})).unwrap().ple_rows.as_deref(), Some("disk"));
        assert_eq!(e.with(&serde_json::json!({"ple_rows": ""})).unwrap().ple_rows, None, "`serve` puts the server's own back");
        for bad in [serde_json::json!({"ple_rows": "ssd"}), serde_json::json!({"ple_rows": true})] { assert!(e.with(&bad).is_err(), "{bad}"); }
    }

    #[test]
    fn a_router_section_sets_ple_rows_for_its_model_only() {
        let p = std::env::temp_dir().join(format!("strata-router-ple-rows-{}.toml", std::process::id()));
        std::fs::write(&p, "ple-rows = \"ram\"\n\n[a]\nmodel = \"a.gguf\"\nple-rows = \"disk\"\n\n[b]\nmodel = \"b.gguf\"\n").unwrap();
        let args = ["rustingstrata", "serve", "--router", p.to_str().unwrap()].map(std::ffi::OsString::from).to_vec();
        let e = super::expand_router(args).unwrap().1.unwrap().entries;
        assert_eq!((e[0].engine.ple_rows.as_deref(), e[1].engine.ple_rows.as_deref()), (Some("disk"), Some("ram")),
            "a section's own, else the shared one");
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn load_margin_parses_the_flag_forms() {
        let spec = |v: serde_json::Value| super::load_margin(&v, &[0, 1]);
        let strs = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(spec(serde_json::json!(512)).unwrap(), Some(strs(&["512"])));
        assert_eq!(spec(serde_json::json!("512,256")).unwrap(), Some(strs(&["512", "256"])));
        assert_eq!(spec(serde_json::json!("0:512,1:256")).unwrap(), Some(strs(&["0:512", "1:256"])));
        assert_eq!(spec(serde_json::Value::Null).unwrap(), None);
        assert!(spec(serde_json::json!("512.5")).is_err());
        assert!(spec(serde_json::json!("512,big")).is_err());
        assert!(spec(serde_json::json!("512,256,128")).is_err(), "one value per device of the two");
        assert!(spec(serde_json::json!("0:512,0:256")).is_err());
        assert!(spec(serde_json::json!(",")).is_err());
        assert!(spec(serde_json::json!("512,,256")).is_err());
        assert!(spec(serde_json::json!("512,")).is_err());
        assert!(spec(serde_json::json!("")).is_err());
        assert_eq!(spec(serde_json::json!(" 512 , 256 ")).unwrap(), Some(strs(&["512", "256"])));
        assert!(spec(serde_json::json!([512, 256])).is_err());
        // Per-GPU indices are checked against the server's devices too.
        assert!(super::load_margin(&serde_json::json!("2:512"), &[0, 1]).is_err());
    }

    #[test]
    fn vram_margins_are_per_device() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(vram_margins(&spec(&["512"]), &[0, 1]).unwrap(), [512, 512]);
        assert_eq!(vram_margins(&spec(&["512", "256"]), &[1, 0]).unwrap(), [512, 256]);
        assert_eq!(vram_margins(&spec(&["0:512", "1:256"]), &[1, 0]).unwrap(), [256, 512]);
        assert_eq!(vram_margins(&spec(&["0:512", "1:256"]), &[0, 1]).unwrap(), [512, 256]);
    }

    #[test]
    fn vram_margins_reject_bad_specs() {
        let spec = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        for bad in [&["512", "256"][..], &["0:512", "0:256"][..], &["0:512", "256"][..]] {
            let e = vram_margins(&spec(bad), &[0]).unwrap_err().to_string();
            assert!(e.starts_with("--vram-margin"), "{bad:?}: {e}");
        }
        assert!(vram_margins(&spec(&["2:512"]), &[0, 1]).unwrap_err().to_string().contains("not in --device"));
        assert!(vram_margins(&spec(&["x:512"]), &[0]).unwrap_err().to_string().contains("not a GPU index"));
    }

    /// SMT siblings share one `thread_siblings_list`: 4 logical CPUs, 2 physical cores.
    #[cfg(target_os = "linux")]
    #[test]
    fn physical_cores_count_distinct_sibling_groups() {
        let d = std::env::temp_dir().join(format!("strata_cpu_topology_{}", std::process::id()));
        for (cpu, siblings) in [(0, "0,2"), (2, "0,2"), (1, "1,3"), (3, "1,3")] {
            let p = d.join(format!("cpu{cpu}/topology"));
            std::fs::create_dir_all(&p).unwrap();
            std::fs::write(p.join("thread_siblings_list"), siblings).unwrap();
        }
        std::fs::create_dir_all(d.join("cpufreq")).unwrap();
        assert_eq!(cpu_topology_groups(&d), 2);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// One `GetLogicalProcessorInformationEx` record per core, each as long as its size field says.
    #[test]
    fn info_records_follow_their_sizes() {
        let rec = |size: u32| { let mut r = vec![0u8; size as usize]; r[4..8].copy_from_slice(&size.to_ne_bytes()); r };
        let buf: Vec<u8> = [48, 48, 80, 48].into_iter().flat_map(rec).collect();
        assert_eq!(super::count_info_records(&buf), 4);
        assert_eq!(super::count_info_records(&buf[..100]), 2);  // the third header is cut off
        assert_eq!(super::count_info_records(&[]), 0);
        assert_eq!(super::count_info_records(&[0; 16]), 0);  // a zero size ends the walk
    }

    /// An MTP depth wins only when its decode beats every lower depth measured; a prefill swing cannot carry it.
    #[test]
    fn calibrate_keeps_mtp_depths_the_decode_backs() {
        use rusting_strata::calibrate::{Knobs, Measurement, SearchResult, Trial};
        let t = |mtp: f64, prefill: f64, decode: f64, score: f64| {
            let mut k = Knobs::default();
            k.set("chunk", 4096.0); k.set("mtp", mtp); k.set("short", 32.0);
            Trial { knobs: k, measurements: vec![Measurement { prefill_tok_s: prefill, decode_tok_s: decode, ..Default::default() }],
                    score, error: None, elapsed_ms: 0, workloads: 1 }
        };
        // The 1.5.1 run of the issue: baseline 181/12.2, mtp 2 at 236/9.7 scored above it on prefill alone.
        let base = t(0.0, 181.0, 12.2, 1.02);
        let trials = vec![base.clone(), t(1.0, 239.0, 8.5, 0.959), t(4.0, 236.0, 8.7, 0.963), t(2.0, 236.0, 9.7, 1.03)];
        let result = |best: &Trial| SearchResult { best: best.clone(), baseline: vec![], trials: trials.clone(), samples_used: 3,
                                                    stop_reason: "converged".into(), elapsed_ms: 0, seed: 1 };
        assert!(!super::mtp_supported(&trials[3], &trials));
        assert_eq!(super::backed_best(&result(&trials[3])).unwrap().knobs, base.knobs);
        // Depth 4 must also beat depth 1, not only the baseline.
        let mut more = trials.clone();
        more.push(t(1.0, 180.0, 20.0, 1.2));
        assert!(super::mtp_supported(&more[4], &more));
        assert!(!super::mtp_supported(&t(4.0, 180.0, 19.0, 1.3), &more));
        assert!(super::mtp_supported(&t(4.0, 180.0, 21.0, 1.3), &more));
        // A backed winner stays.
        assert!(super::backed_best(&result(&base)).is_none());
    }

    #[test]
    fn parallel_mtp_are_explained() {
        // `--parallel` with MTP: MTP off, one message naming both flags.
        let (n, p, k) = resolve_flags(true, 4, 1, 1).unwrap();
        assert_eq!((p, k), (4, 0));
        assert_eq!(n, ["--parallel 4 and --mtp 1: not supported together, decoding without MTP drafts"]);
    }

    #[test]
    fn mtp_without_a_head_runs_without_drafts() {
        let (n, _, k) = resolve_flags(true, 1, 3, 0).unwrap();
        assert_eq!(k, 0);
        assert_eq!(n, ["--mtp 3: this model has no MTP head: decoding without drafts"]);
        // A model with a head keeps its drafts.
        let (n, _, k) = resolve_flags(true, 1, 3, 1).unwrap();
        assert!(n.is_empty() && k == 3);
    }

    /// The head named for the model wins; else the only head is taken, and of several unnamed heads none.
    #[test]
    fn mtp_head_named_for_the_model_wins() {
        let m = Path::new("/m/Qwen-Q4_K_M.gguf");
        let p = |s: &[&str]| s.iter().map(PathBuf::from).collect::<Vec<_>>();
        assert_eq!(pick_mtp_head(m, p(&["/m/a-mtp.gguf", "/m/MTP-qwen-q4_k_m.gguf"])), Some("/m/MTP-qwen-q4_k_m.gguf".into()));
        assert_eq!(pick_mtp_head(m, p(&["/m/mtp-Q8_0.gguf"])), Some("/m/mtp-Q8_0.gguf".into()));
        assert_eq!(pick_mtp_head(m, p(&["/m/mtp-Q8_0.gguf", "/m/mtp-BF16.gguf"])), None);
        assert_eq!(pick_mtp_head(m, vec![]), None);
    }

    #[test]
    fn cpu_requires_the_gpu_for_both() {
        let (n, _, k) = resolve_flags(false, 2, 1, 1).unwrap();
        assert_eq!(k, 0);
        assert_eq!(n, ["--parallel 2: requires --gpu (the CPU answers one request at a time)",
                       "--mtp 1: requires --gpu: decoding without drafts"]);
        // No flags set (0 means unset) prints nothing.
        assert_eq!(resolve_flags(false, 0, 0, 0).unwrap(), (vec![], 1, 0));
    }

    #[test]
    fn parallel_range_is_rejected() {
        for n in [256, 1000] {
            let e = resolve_flags(true, n, 0, 0).unwrap_err().to_string();
            assert_eq!(e, format!("--parallel {n}: 1 to 255 slots"));
        }
        assert!(resolve_flags(true, 255, 0, 0).is_ok());
        assert_eq!(resolve_flags(true, 1, 0, 0).unwrap(), (vec![], 1, 0));
    }
}

#[cfg(test)]
mod timing_tests {
    use super::{llama_timings, serve::Last};

    #[test]
    fn timings_match_llama_server() {
        let last = Last { prompt_tokens: 100, cached_tokens: 40, completion_tokens: 20,
            prefill_ms: 60.0, decode_ms: 400.0, ..Default::default() };
        let t = llama_timings(&last, None);
        // llama-server counts the uncached prompt in prompt_n and the reused part in cache_n.
        assert_eq!(t["prompt_n"], 60);
        assert_eq!(t["cache_n"], 40);
        assert_eq!(t["prompt_ms"], 60.0);
        assert_eq!(t["prompt_per_second"], 1000.0);
        assert_eq!(t["prompt_per_token_ms"], 1.0);
        assert_eq!(t["predicted_n"], 20);
        assert_eq!(t["predicted_ms"], 400.0);
        assert_eq!(t["predicted_per_second"], 50.0);
        assert_eq!(t["predicted_per_token_ms"], 20.0);
        // No drafts proposed: the counters are absent, not zero.
        assert!(t.get("draft_n").is_none());
        assert!(t.get("draft_n_accepted").is_none());
    }

    #[test]
    fn timings_carry_draft_counts() {
        let last = Last { prompt_tokens: 100, cached_tokens: 0, completion_tokens: 20,
            prefill_ms: 60.0, decode_ms: 400.0, ..Default::default() };
        // The names and meanings are llama-server's: drafted tokens and accepted ones.
        let t = llama_timings(&last, Some((37, 27)));
        assert_eq!(t["draft_n"], 37);
        assert_eq!(t["draft_n_accepted"], 27);
    }
}

#[cfg(test)]
mod bench_tests {
    use super::{bench_record, round1, BenchMeta, BenchResult, Cli, ExpertStats, Stat};
    use clap::Parser;
    use serde_json::Value;
    use std::path::Path;

    #[test]
    fn cpu_inference_loader_selects_requested_numerics() {
        use super::{Cmd, Gguf, Model, State, ops};
        let Some(path) = std::env::var_os("STRATA_CPU_PARITY_MODEL") else { return };
        let g = Gguf::open(Path::new(&path)).unwrap();
        let reference = Model::load(&g).unwrap();
        let Some(Cmd::Bench { mut engine, .. }) = Cli::parse_from(["rustingstrata", "bench", "--model", "fixture"]).cmd else { unreachable!() };
        let model = engine.load_inference_model(&g, None).unwrap();
        let mut a = State::new(&reference.cfg);
        let mut b = State::new(&model.cfg);
        let mut token = 42;
        for _ in 0..4 {
            let want = reference.step(&mut a, token);
            let got = model.step(&mut b, token);
            assert_eq!(got, want, "CPU generation logits changed at step {}", b.pos);
            token = ops::argmax(&want) as u32;
        }
        engine.fast_cpu = true;
        let fast = engine.load_inference_model(&g, None).unwrap();
        let expected = Model::load_with_matvec(&g, None, &[], true).unwrap();
        assert_eq!(fast.step(&mut State::new(&fast.cfg), token), expected.step(&mut State::new(&expected.cfg), token));
    }

    fn meta() -> BenchMeta<'static> {
        BenchMeta {
            backend: "cpu",
            backend_arg: None,
            device: &[],
            model: Path::new("/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"),
            ctx: 32896,
            chunk: 4096,
            kv: "f16",
            mtp: 0,
            tg: 128,
            reps: 3,
        }
    }

    fn result(pp: usize, prefill: Stat, decode: Stat) -> BenchResult {
        BenchResult { pp, prefill, decode, bytes_per_token: 0, decode_median: decode.mean }
    }

    fn parsed(record: &Value) -> Value {
        // One compact object plus a newline is what reaches the file: it must parse back unchanged.
        let mut line = serde_json::to_string(record).unwrap();
        line.push('\n');
        assert!(line.ends_with("}\n") && line.matches('\n').count() == 1);
        serde_json::from_slice::<Value>(line.as_bytes()).unwrap()
    }

    #[test]
    fn bench_record_schema_and_one_result_per_pp_in_order() {
        let st = |x: f64| Stat { mean: round1(x), min: round1(x), max: round1(x) };
        let results = [result(512, st(2135.7), st(129.5)), result(4096, st(1900.0), st(120.0)), result(32768, st(1500.0), st(80.0))];
        let v = parsed(&bench_record(&meta(), &results, None, 1_762_617_600));
        assert_eq!(v["schema"], "strata.bench.v1");
        assert_eq!(v["unix_time"], 1_762_617_600u64);
        assert_eq!(v["backend"], "cpu");
        assert!(v.get("backend_arg").is_none());
        assert_eq!(v["device"], serde_json::json!([]));
        assert_eq!(v["model"]["name"], "Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!(v["model"]["path"], "/mnt/models/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf");
        assert_eq!((v["ctx"].as_u64(), v["chunk"].as_u64(), v["mtp"].as_u64()), (Some(32896), Some(4096), Some(0)));
        assert_eq!((v["tg"].as_u64(), v["reps"].as_u64()), (Some(128), Some(3)));
        let rs = v["results"].as_array().unwrap();
        assert_eq!(rs.iter().map(|r| r["pp"].as_u64().unwrap()).collect::<Vec<_>>(), [512, 4096, 32768]);
        assert_eq!(rs[0]["prefill_tok_s"]["mean"], 2135.7);
    }

    #[test]
    fn bench_record_rates_match_the_text_rendering() {
        let raw_p = [2144.9, 2129.6, 2132.6];
        let raw_d = [128.9, 129.8, 129.8];
        let (p, d) = (Stat::of(&raw_p), Stat::of(&raw_d));
        let text = format!("pp {:6}: prefill {} tok/s | tg {}: decode {} tok/s", 512, p.text(), 32, d.text());
        let v = parsed(&bench_record(&meta(), &[result(512, p, d)], None, 0));
        for (key, stat) in [("prefill_tok_s", p), ("decode_tok_s", d)] {
            let o = &v["results"][0][key];
            assert_eq!(o["mean"], stat.mean);
            assert_eq!(o["min"], stat.min);
            assert_eq!(o["max"], stat.max);
            // The same decimal strings the text line carries.
            assert!(text.contains(&format!("{:.1}", o["mean"].as_f64().unwrap())));
        }
        assert_eq!(format!("{:.1}", p.mean), "2135.7");
        assert_eq!(format!("{:.1}", p.min), "2129.6");
        assert_eq!(format!("{:.1}", p.max), "2144.9");
        assert!(text.starts_with("pp    512: prefill 2135.7 (2129.6-2144.9) tok/s | tg 32: decode 129.5 (128.9-129.8) tok/s"));
    }

    #[test]
    fn bench_record_omits_expert_without_a_cache() {
        let v = parsed(&bench_record(&meta(), &[result(512, Stat { mean: 1.0, min: 1.0, max: 1.0 }, Stat { mean: 2.0, min: 2.0, max: 2.0 })], None, 0));
        assert!(v.get("expert").is_none());
        assert!(v["results"][0].get("expert").is_none());
    }

    #[test]
    fn bench_record_expert_object_uses_the_printed_numbers() {
        let stats = ExpertStats {
            hits: 1024, misses: 0, swaps: 3, resident: 10240, total: 10240,
            bytes_per_token: 329_006_694, cached: true, all_fast: true,
        };
        let mut r = result(512, Stat { mean: 2135.7, min: 2129.6, max: 2144.9 }, Stat { mean: 129.5, min: 128.9, max: 129.8 });
        r.bytes_per_token = 329_006_694;
        r.decode_median = 129.7;
        let mut m = meta();
        m.backend = "vulkan";
        m.backend_arg = Some("vulkan");
        m.device = &[0];
        let v = parsed(&bench_record(&m, &[r], Some(&stats), 0));
        assert_eq!(v["backend"], "vulkan");
        assert_eq!(v["backend_arg"], "vulkan");
        assert_eq!(v["device"], serde_json::json!([0]));
        let e = &v["expert"];
        assert_eq!(e["hit_rate_pct"], 100.0);
        assert_eq!((e["misses"].as_u64(), e["swaps"].as_u64()), (Some(0), Some(3)));
        assert_eq!((e["resident"].as_u64(), e["total"].as_u64()), (Some(10240), Some(10240)));
        assert_eq!(e["bytes_per_token"], 329_006_694u64);
        assert_eq!(e["mb_per_token"], 313.8);
        let pe = &v["results"][0]["expert"];
        assert_eq!(pe["bytes_per_token"], 329_006_694u64);
        assert_eq!(pe["mb_per_token"], 313.8);
        assert_eq!(pe["gb_per_s"], round1(329_006_694.0 * 129.7 / 1e9));
        assert_eq!(pe["at_decode_tok_s"], 129.7);
    }

    /// A model outside the main engine leaves no `STRATA_*` default behind for the next model.
    #[test]
    fn own_state_restores_the_environment() {
        // Safety: no other test reads this variable.
        unsafe { std::env::remove_var("STRATA_GLM_PREFETCH") };
        let st = super::OwnState::new("glm5-next");
        unsafe { std::env::set_var("STRATA_GLM_PREFETCH", "2") };
        drop(st);
        assert!(std::env::var_os("STRATA_GLM_PREFETCH").is_none());
    }

    #[test]
    fn bench_record_rejects_json_out_dash() {
        let e = Cli::try_parse_from(["rustingstrata", "bench", "--model", "m.gguf", "--json-out", "-"]).err().unwrap();
        assert!(e.to_string().contains("stdout carries the text block"), "{e}");
        assert!(Cli::try_parse_from(["rustingstrata", "bench", "--model", "m.gguf", "--json-out", "/tmp/x.json"]).is_ok());
    }
}

#[cfg(test)]
mod calibrate_cli_tests {
    use super::*;

    #[test]
    fn a_failing_baseline_does_not_abort_the_search_setup() {
        let (ms, ok) = baseline_samples(Ok(vec![Measurement { prefill_tok_s: 10.0, decode_tok_s: 5.0, ..Default::default() }])).unwrap();
        assert!(ok.is_none());
        assert_eq!(ms.len(), 1);
        let (ms, failed) = baseline_samples(Err::<Vec<Measurement>, _>(anyhow::anyhow!("out of memory\nmore"))).unwrap();
        assert_eq!(failed.as_deref(), Some("out of memory"));
        assert!(ms.is_empty());
    }

    #[test]
    fn lost_device_stops_baseline_and_thread_search() {
        let lost = || anyhow::Error::new(serve::GpuLost).context("bench failed");
        assert!(baseline_samples(Err(lost())).is_err());
        let mut calls = 0;
        let result = thread_pass(&[2, 4], &Knobs::default(), &[], &[], &mut |_, _| {
            calls += 1;
            Err(lost())
        });
        assert!(result.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn a_failed_bench_reports_its_error_not_its_banner() {
        let out = "[23:37:48] cuda device 0: RTX, sm_86\n[23:37:49] error: out of memory\n";
        assert_eq!(bench_failure(out, "exit status: 1"), "out of memory");
        assert_eq!(bench_failure("[23:37:48] cuda device 0: RTX, sm_86\n\n", "signal: 9 (SIGKILL)"),
                   "signal: 9 (SIGKILL), last output: [23:37:48] cuda device 0: RTX, sm_86");
    }

    #[test]
    fn spec_defaults_are_added_when_the_lists_omit_them() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into()];
        s.draft_max = vec![4, 8];
        s.ngram_n = vec![3, 6];
        s.mtp_values = vec![2, 0];
        ensure_spec_defaults(&mut s);
        assert!(s.spec_types.contains(&"none".to_string()));
        assert!(s.draft_max.contains(&16));
        assert!(s.ngram_n.contains(&12));
        let b = spec_baseline(&s);
        // The mtp knob is an index: index 1 is the value 0, not the value 1.
        assert_eq!(b.i("mtp"), Some(1));
        assert_eq!(s.mtp_values[b.i("mtp").unwrap()], 0);
    }

    #[test]
    fn the_calibration_file_is_named_like_the_reader_looks_for_it() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        let measured = RefCell::new(String::new());
        assert_eq!(calib_backend_name(&s, &measured), "cuda");
        // CUDA requested but Vulkan really opened: runs look for the Vulkan file, so that is where we write.
        *measured.borrow_mut() = "vulkan".into();
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
        s.backend = Some("cuda".into());
        assert_eq!(calib_backend_name(&s, &measured), "vulkan");
    }

    #[test]
    fn gemma_bench_uses_the_open_backend_for_calibration() {
        use super::gemma_bench_backend as backend;
        assert_eq!(backend(Some("hip"), || panic!("resident mode must not open the shared GPU")), "hip");
        assert_eq!(backend(None, || Some("vulkan")), "vulkan");
        assert_eq!(backend(None, || None), "cpu");
    }

    #[test]
    fn gemma_bench_reports_the_chunk_it_actually_used() {
        assert_eq!(gemma_bench_chunk(Some("512")), 512);
        assert_eq!(gemma_bench_chunk(Some("nonsense")), 256);
        assert_eq!(gemma_bench_chunk(None), 256);
    }

    #[test]
    fn a_new_calibration_clears_the_stale_v1_split() {
        let mut v = serde_json::json!({"chunk": 4096, "split": {"devices": [0, 1], "layers": [12, 28]}, "gpu": "RTX"});
        drop_split(&mut v);
        assert!(v.get("split").is_none());
        assert_eq!(v["chunk"], 4096);
        assert_eq!(v["gpu"], "RTX");
    }

    #[test]
    fn explicit_chunk_environment_variables_are_not_overwritten() {
        let all = chunk_env_updates(512, |_| false);
        assert_eq!(all.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
                   vec!["STRATA_DS_CHUNK", "STRATA_GLM_CHUNK", "STRATA_G4_CHUNK", "STRATA_NEMO_CHUNK"]);
        assert!(all.iter().all(|(_, v)| v == "512"));
        let kept = chunk_env_updates(512, |k| k == "STRATA_DS_CHUNK");
        assert_eq!(kept.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
                   vec!["STRATA_GLM_CHUNK", "STRATA_G4_CHUNK", "STRATA_NEMO_CHUNK"]);
        assert!(chunk_env_updates(512, |_| true).is_empty());
    }

    #[test]
    fn calibration_chunk_environment_is_restored_for_the_next_model() {
        const KEY: &str = "STRATA_TEST_CALIB_RESTORE";
        let original = std::env::var_os(KEY);
        unsafe { std::env::remove_var(KEY) }
        CALIB_ENV.lock().unwrap().push((KEY, original.clone()));
        unsafe { std::env::set_var(KEY, "256") }
        assert_eq!(std::env::var_os(KEY).as_deref(), Some(std::ffi::OsStr::new("256")));
        restore_calib_env();
        assert_eq!(std::env::var_os(KEY), original, "the next model must not inherit this chunk");
    }

    #[test]
    fn workloads_must_fit_the_context_being_measured() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048; s.pp = vec![128, 4096]; s.tg = 16;
        let e = check_workload_ctx(&s).unwrap_err();
        assert!(e.to_string().contains("exceeds --ctx 2048"), "{e}");
        s.pp = vec![128, 512];
        assert!(check_workload_ctx(&s).is_ok());
    }

    #[test]
    fn cli_parses_the_v2_calibration_flags() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--samples", "7", "--reps", "2",
            "--pp", "128,512", "--tg", "16", "--chunk-values", "1024,2048", "--task", "user:prompts.txt",
            "--seed", "9", "--dry-run",
        ]).unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate { samples, reps, pp, tg, chunk_values, task, seed, dry_run, sub, .. } => {
                assert_eq!((samples, reps, tg, seed), (7, 2, 16, 9));
                assert_eq!(pp, vec![128, 512]);
                assert_eq!(chunk_values, Some(vec![1024, 2048]));
                assert_eq!(task, vec!["user:prompts.txt"]);
                assert!(dry_run);
                assert!(sub.is_none());
            }
            _other => panic!("wrong command"),
        }
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--chunk-values", "1024,0"]).is_err(), "chunk 0 is the server's own chunk, not a size");
    }

    #[test]
    fn calibrate_takes_the_setup_flags_of_the_runs_and_hands_them_to_bench() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--kv", "turbo4-3", "--k", "q8", "--v", "f16", "--ple", "t.gguf",
            "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0", "--arena", "--host-share", "4",
        ]).unwrap();
        let Some(Cmd::Calibrate { kv, setup, .. }) = cli.cmd else { panic!("wrong command") };
        assert_eq!(kv, "turbo4-3");
        assert_eq!(setup.ple, Some(PathBuf::from("t.gguf")));
        let args = setup.args();
        assert_eq!(args, ["--k", "q8", "--v", "f16", "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0", "--host-share", "4", "--arena"]);
        // `bench` must take every one of them, with the flags calibrate always passes.
        let bench = ["rustingstrata", "bench", "--model", "m.gguf", "--kv", "turbo4-3"].into_iter().chain(args.iter().map(String::as_str));
        assert!(matches!(Cli::try_parse_from(bench).unwrap().cmd, Some(Cmd::Bench { .. })));
        let spec = Cli::try_parse_from(["rustingstrata", "calibrate", "spec", "--model", "m.gguf", "--v", "q4", "--ple", "t.gguf"]).unwrap();
        let Some(Cmd::Calibrate { sub: Some(CalibrateSub::Spec { setup, .. }), .. }) = spec.cmd else { panic!("wrong command") };
        assert_eq!(setup.args(), ["--v", "q4"]);
    }

    #[test]
    fn serve_calibrate_forwards_kv_setup_and_aux_flag() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "serve", "--model", "m.gguf", "--gpu",
            "--ctx", "32768", "--kv", "turbo4-3", "--k", "q8", "--v", "f16", "--kv-host", "3", "--ple-rows", "disk",
            "--threads", "6", "--cache-ram", "0", "--ram-margin", "1024", "--max-ram", "8192",
            "--cpu-frac", "0.5", "--host-share", "4", "--arena", "--pin", "--prefill-cpu",
            "--backend", "vulkan", "--device", "1,0", "--split", "30,70", "--vram-margin", "0:512,1:256",
            "--mtp-model", "head.gguf",
        ]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("wrong command") };
        let mb = vram_margins(&engine.vram_margin, &engine.device).unwrap();
        let s = serve_calib_settings(Path::new("m.gguf"), &engine, &mb);
        assert_eq!(s.ctx, 32768);
        assert_eq!(s.kv, "turbo4-3");
        assert_eq!(s.backend.as_deref(), Some("vulkan"));
        assert_eq!(s.device, vec![1, 0]);
        assert_eq!(s.vram_margin, vec!["256", "512"]);
        assert_eq!(s.aux, Some(("--mtp-model", PathBuf::from("head.gguf"))));
        assert_eq!(s.extra, [
            "--k", "q8", "--v", "f16", "--kv-host", "3", "--ple-rows", "disk", "--threads", "6", "--cache-ram", "0",
            "--ram-margin", "1024", "--max-ram", "8192", "--cpu-frac", "0.5", "--host-share", "4",
            "--arena", "--pin", "--prefill-cpu",
        ]);

        // Every forwarded flag must round-trip cleanly through `bench_sample_args` into `Cmd::Bench`.
        let mut bench_args = vec![std::ffi::OsString::from("rustingstrata")];
        bench_args.extend(bench_sample_args(&s, &Knobs::default(), &s.pp, s.reps, Path::new("out.json"), None));
        let Some(Cmd::Bench { engine: bench, .. }) = Cli::try_parse_from(&bench_args).unwrap().cmd else { panic!("wrong command") };
        assert_eq!(bench.ctx, 32768);
        assert_eq!(bench.kv, "turbo4-3");
        assert_eq!(bench.k.as_deref(), Some("q8"));
        assert_eq!(bench.v.as_deref(), Some("f16"));
        assert_eq!(bench.kv_host.as_deref(), Some("3"));
        assert_eq!(bench.ple_rows.as_deref(), Some("disk"));
        assert_eq!(bench.threads, Some(6));
        assert_eq!(bench.cache_ram, 0);
        assert_eq!(bench.ram_margin, 1024);
        assert_eq!(bench.max_ram, 8192);
        assert_eq!(bench.cpu_frac, Some(0.5));
        assert_eq!(bench.host_share, 4);
        assert!(bench.arena && bench.pin && bench.prefill_cpu);
        assert_eq!(bench.backend.as_deref(), Some("vulkan"));
        assert_eq!(bench.device, vec![1, 0]);
        // `calibrate` intentionally uses the free-VRAM split across `--device` and ignores `--split` (docs/CALIBRATION.md).
        assert_eq!(bench.split, None);
        assert_eq!(bench.vram_margin, vec!["256", "512"]);
        assert_eq!(bench.mtp_model, Some(PathBuf::from("head.gguf")));
        assert_eq!(bench.draft_model, None);

        // Web load options clear stale --k/--v when `kv` is changed and update `threads`/`cache_ram`.
        let updated = engine.with(&json!({"kv": "q4", "threads": 8, "cache_ram": 4096})).unwrap();
        let s2 = serve_calib_settings(Path::new("m.gguf"), &updated, &[256, 512]);
        assert_eq!(s2.kv, "q4");
        assert!(!s2.extra.iter().any(|a| a == "--k" || a == "--v" || a == "--cache-ram"));
        assert!(s2.extra.windows(2).any(|w| w == ["--threads", "8"]));

        // `--draft-model` maps to `--draft-model` (and takes precedence over `--mtp-model`), while defaults emit no extra flags.
        let cli_draft = Cli::try_parse_from([
            "rustingstrata", "serve", "--model", "m.gguf", "--gpu",
            "--mtp-model", "head.gguf", "--draft-model", "draft.gguf",
        ]).unwrap();
        let Some(Cmd::Serve { engine: e_draft, .. }) = cli_draft.cmd else { panic!("wrong command") };
        let s_draft = serve_calib_settings(Path::new("m.gguf"), &e_draft, &[512]);
        assert_eq!(s_draft.kv, "f16");
        assert_eq!(s_draft.aux, Some(("--draft-model", PathBuf::from("draft.gguf"))));
        assert!(s_draft.extra.is_empty());
    }

    #[test]
    fn bench_sample_args_maps_direct_and_indexed_knobs() {
        let parse = |args: Vec<std::ffi::OsString>| {
            let mut argv = vec![std::ffi::OsString::from("rustingstrata")];
            argv.extend(args);
            let Some(Cmd::Bench { engine, .. }) = Cli::try_parse_from(&argv).unwrap().cmd else { panic!("wrong command") };
            engine
        };

        // Main calibration: chunk, short, and mtp knobs are literal values (no --spec-* flags).
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let mut main_knobs = Knobs::default();
        main_knobs.set("chunk", 1024.0);
        main_knobs.set("short", 513.0);
        main_knobs.set("mtp", 3.0);
        let main_args = bench_sample_args(&s, &main_knobs, &[512], 2, Path::new("out.json"), None);
        assert!(!main_args.iter().any(|a| a == "--spec-type"));
        let bench = parse(main_args);
        assert_eq!((bench.chunk, bench.short, bench.mtp), (Some(ChunkArg::Fixed(1024)), Some(513), Some(3)));
        assert_eq!("dynamic".parse::<ChunkArg>(), Ok(ChunkArg::Dynamic));
        assert_eq!("Dynamic".parse::<ChunkArg>(), Ok(ChunkArg::Dynamic));
        assert_eq!("2048".parse::<ChunkArg>(), Ok(ChunkArg::Fixed(2048)));
        assert!("fast".parse::<ChunkArg>().is_err());
        assert_eq!(bench.threads, None, "no threads knob, no --threads: the engine keeps its own default");
        main_knobs.set("threads", 4.0);
        let bench = parse(bench_sample_args(&s, &main_knobs, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.threads, Some(4));

        // Spec sweep: mtp, spec_type, draft_max, and ngram_n are indices (distinct from values) and clamp at len - 1.
        let mut spec = CalibSettings::new(PathBuf::from("m.gguf"));
        spec.spec_types = vec!["none".into(), "ngram-simple".into(), "ngram-mod".into()];
        spec.draft_max = vec![4, 10, 16];
        spec.ngram_n = vec![3, 7, 12];
        spec.mtp_values = vec![0, 4, 2];
        let mut spec_knobs = Knobs::default();
        spec_knobs.set("mtp", 1.0);       // index 1 -> value 4 (not literal 1)
        spec_knobs.set("spec_type", 2.0); // index 2 -> "ngram-mod"
        spec_knobs.set("draft_max", 1.0); // index 1 -> value 10 (not literal 1)
        spec_knobs.set("ngram_n", 99.0);  // out-of-range -> clamps to last element 12
        let bench = parse(bench_sample_args(&spec, &spec_knobs, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.mtp, Some(4));
        assert_eq!(bench.spec_type, "ngram-mod");
        assert_eq!(bench.spec_draft_n_max, 10);
        assert_eq!(bench.spec_ngram_size_n, 12);

        // Out-of-range mtp / spec_type / draft_max indices also clamp safely to the last entry.
        let mut clamped = Knobs::default();
        clamped.set("mtp", 99.0);
        clamped.set("spec_type", 99.0);
        clamped.set("draft_max", 99.0);
        clamped.set("ngram_n", 1.0);      // index 1 -> value 7
        let bench = parse(bench_sample_args(&spec, &clamped, &[512], 2, Path::new("out.json"), None));
        assert_eq!(bench.mtp, Some(2));
        assert_eq!(bench.spec_type, "ngram-mod");
        assert_eq!(bench.spec_draft_n_max, 16);
        assert_eq!(bench.spec_ngram_size_n, 7);
    }

    #[test]
    fn cli_parses_the_spec_subcommand() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "spec", "--model", "m.gguf", "--tasks", "prose,coding",
            "--spec-types", "none,ngram-simple,ngram-mod", "--draft-max", "4,8", "--ngram-n", "3,6",
            "--samples", "5", "--dry-run",
        ]).unwrap();
        match cli.cmd.unwrap() {
            Cmd::Calibrate { sub: Some(CalibrateSub::Spec { model, tasks, spec_types, draft_max, ngram_n, samples, dry_run, .. }), .. } => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(tasks, vec!["prose", "coding"]);
                assert_eq!(spec_types, vec!["none", "ngram-simple", "ngram-mod"]);
                assert_eq!((draft_max, ngram_n, samples), (vec![4, 8], vec![3, 6], 5));
                assert!(dry_run);
            }
            _other => panic!("wrong command"),
        }
    }

    #[test]
    fn draft_counts_are_read_from_both_json_and_stdout() {
        let v = serde_json::json!({"drafts": {"made": 300, "accepted": 285}});
        assert_eq!(parse_drafts(&v, ""), (300, 285));
        // The arch-specific benchners print "accepted <accepted>/<made>".
        assert_eq!(parse_drafts(&serde_json::Value::Null, "speculative drafts accepted 285/300 (95.0%)"), (300, 285));
        assert_eq!(parse_drafts(&serde_json::Value::Null, "no drafts here"), (0, 0));
    }

    #[test]
    fn workload_groups_keep_task_and_depth_order() {
        let ws = vec![
            Workload::new(128, 16, "prose"), Workload::new(512, 16, "coding"),
            Workload::new(2048, 16, "prose"), Workload::new(96, 16, "coding"),
        ];
        let g = workload_groups(&ws);
        assert_eq!(g.iter().map(|x| x.0.as_str()).collect::<Vec<_>>(), vec!["prose", "coding"]);
        assert_eq!(g[0].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(), vec![128, 2048]);
        assert_eq!(g[1].1.iter().map(|(_, w)| w.pp).collect::<Vec<_>>(), vec![512, 96]);
        assert_eq!(g[0].1[0].0, 0);
        assert_eq!(g[0].1[1].0, 2);
    }

    #[test]
    fn spec_space_stores_indices_not_actual_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["none".into(), "ngram-simple".into(), "ngram-mod".into(), "ngram-cache".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        s.mtp_values = vec![0, 2];
        let space = spec_space(&s);
        assert_eq!(space[0].values, vec![0.0, 1.0, 2.0, 3.0]);
        assert_eq!(space[1].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[2].values, vec![0.0, 1.0, 2.0]);
        assert_eq!(space[3].values, vec![0.0, 1.0]);
    }

    #[test]
    fn a_spec_sweep_preserves_the_engine_calibration() {
        let old = serde_json::json!({"chunk": 2048, "mtp": 2, "ctx": 8192, "short": 32, "threads": 6,
                                     "measured": {"prefill_tok_s": 100}, "best": {"chunk": 2048}});
        let spec = serde_json::json!({"prose": {"spec_type": "ngram-mod"}});
        let v = merge_spec_calibration(old, &spec, "inkling2_loop", "RTX", 1234);
        assert_eq!(v["chunk"], 2048);
        assert_eq!(v["mtp"], 2);
        assert_eq!(v["ctx"], 8192);
        assert_eq!(v["measured"]["prefill_tok_s"], 100);
        assert_eq!(v["spec"]["prose"]["spec_type"], "ngram-mod");
        assert_eq!(v["gpu"], "RTX");
        assert_eq!(v["bytes"], 1234);
    }

    #[test]
    fn thread_candidates_run_from_half_the_cores_to_all_of_them() {
        assert_eq!(thread_candidates(None), Vec::<usize>::new());
        assert_eq!(thread_candidates(Some(2)), Vec::<usize>::new());
        assert_eq!(thread_candidates(Some(3)), vec![2, 3]);
        assert_eq!(thread_candidates(Some(4)), vec![2, 3, 4]);
        assert_eq!(thread_candidates(Some(6)), vec![3, 4, 5, 6]);
        assert_eq!(thread_candidates(Some(8)), vec![4, 6, 7, 8]);
        assert_eq!(thread_candidates(Some(16)), vec![8, 12, 14, 15, 16]);
    }

    #[test]
    fn a_pinned_threads_flag_is_not_searched_in_either_spelling() {
        for flags in [vec!["--threads", "4"], vec!["--threads=4"]] {
            let argv = ["rustingstrata", "calibrate", "--model", "m.gguf"].into_iter().chain(flags);
            let Some(Cmd::Calibrate { setup, .. }) = Cli::try_parse_from(argv).unwrap().cmd else { panic!("wrong command") };
            assert_eq!(setup.args(), ["--threads", "4"]);
            assert!(threads_to_search(setup.threads, Some(6)).is_empty());
        }
        let Some(Cmd::Calibrate { setup, .. }) = Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf"]).unwrap().cmd
            else { panic!("wrong command") };
        assert_eq!(threads_to_search(setup.threads, Some(6)), vec![3, 4, 5, 6]);
    }

    #[test]
    fn a_calibration_file_keeps_threads_only_when_this_run_searched_it() {
        let mut v = json!({"chunk": 2048, "threads": 4});
        let mut k = Knobs::default();
        set_calibrated_threads(&mut v, &k);
        assert!(v.get("threads").is_none(), "an earlier run's threads must not survive a run that did not search it");
        assert_eq!(v["chunk"], 2048);
        k.set("threads", 5.0);
        set_calibrated_threads(&mut v, &k);
        assert_eq!(v["threads"], 5);
    }

    #[test]
    fn threads_are_not_a_knob_of_the_search() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.threads_values = vec![3, 4, 5, 6];
        let space = build_space("qwen35moe", &s, true);
        assert_eq!(space.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), ["chunk", "mtp", "short"]);
        assert_eq!(baseline_knobs(&space, "qwen35moe").i("threads"), None);
    }

    #[test]
    fn a_thread_count_is_picked_only_when_it_beats_all_cores_by_min_gain() {
        let all = 6;
        assert_eq!(pick_threads(&[(6, 1.00), (5, 1.01), (4, 1.015), (3, 0.9)], all), None, "inside the noise");
        assert_eq!(pick_threads(&[(6, 1.00), (5, 1.03), (4, 1.08), (3, 1.05)], all), Some(4));
        assert_eq!(pick_threads(&[(6, 1.00), (4, 1.0201)], all), Some(4));
        assert_eq!(pick_threads(&[(4, 1.5), (3, 1.4)], all), None, "all cores did not measure: nothing to compare with");
        assert_eq!(pick_threads(&[(6, 0.0), (4, 1.0)], all), None);
        assert_eq!(pick_threads(&[(6, 1.0)], all), None);
    }

    #[test]
    fn the_thread_pass_holds_the_winners_knobs_and_measures_all_cores_too() {
        let mut winner = Knobs::default();
        for (k, v) in [("chunk", 2048.0), ("mtp", 1.0), ("short", 32.0)] { winner.set(k, v); }
        let wl = vec![Workload::new(128, 16, "prose"), Workload::new(512, 16, "prose")];
        let base = vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }; 2];
        let seen = std::cell::RefCell::new(Vec::new());
        // Decode is 20 % faster with 4 threads than with the other counts; prefill does not depend on them.
        let mut measure = |k: &Knobs, w: &[Workload]| {
            seen.borrow_mut().push((k.i("threads"), k.i("chunk"), k.i("mtp"), k.i("short")));
            let d = if k.i("threads") == Some(4) { 24.0 } else { 20.0 };
            Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: d, ..Default::default() }; w.len()])
        };
        assert_eq!(thread_pass(&[3, 4, 5, 6], &winner, &wl, &base, &mut measure).unwrap(), Some(4));
        assert_eq!(seen.borrow().iter().map(|s| s.0).collect::<Vec<_>>(), [Some(6), Some(5), Some(4), Some(3)], "all cores first");
        assert!(seen.borrow().iter().all(|s| (s.1, s.2, s.3) == (Some(2048), Some(1), Some(32))));
        // Nothing to compare below 2 candidates, and no gain: no value.
        assert_eq!(thread_pass(&[6], &winner, &wl, &base, &mut measure).unwrap(), None);
        let mut flat = |_: &Knobs, w: &[Workload]| Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }; w.len()]);
        assert_eq!(thread_pass(&[3, 4, 5, 6], &winner, &wl, &base, &mut flat).unwrap(), None);
    }

    #[test]
    fn avx_vnni_is_kept_unless_avx2_beats_it_by_min_gain() {
        assert_eq!(pick_avx_vnni(1.00, 1.00), 1);
        assert_eq!(pick_avx_vnni(1.00, 1.01), 1, "inside the noise");
        assert_eq!(pick_avx_vnni(1.03, 1.00), 1);
        assert_eq!(pick_avx_vnni(1.00, 1.0201), 0);
        assert_eq!(pick_avx_vnni(0.0, 1.0), 1, "a missing VNNI score keeps the default");
    }

    #[test]
    fn a_calibration_file_keeps_avx_vnni_only_when_this_run_searched_it() {
        let mut v = json!({"chunk": 2048, "avx_vnni": 0});
        let mut k = Knobs::default();
        set_calibrated_avx_vnni(&mut v, &k);
        assert!(v.get("avx_vnni").is_none(), "an earlier run's avx_vnni must not survive a run that did not search it");
        k.set("avx_vnni", 1.0);
        set_calibrated_avx_vnni(&mut v, &k);
        assert_eq!(v["avx_vnni"], 1);
    }

    #[test]
    fn avx_vnni_is_not_a_knob_of_the_joint_search() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("qwen35moe", &s, true);
        assert!(!space.iter().any(|k| k.name == "avx_vnni"));
        assert_eq!(baseline_knobs(&space, "qwen35moe").i("avx_vnni"), None);
    }

    #[test]
    fn the_avx_vnni_pass_holds_the_winners_knobs_and_measures_on_then_off() {
        if !rusting_strata::cpu_moe::avx_vnni_supported() { return; }
        let mut winner = Knobs::default();
        for (k, v) in [("chunk", 2048.0), ("mtp", 0.0), ("short", 32.0), ("threads", 8.0)] { winner.set(k, v); }
        let wl = vec![Workload::new(128, 16, "prose")];
        let base = vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: 20.0, ..Default::default() }];
        let seen = std::cell::RefCell::new(Vec::new());
        let mut measure = |k: &Knobs, w: &[Workload]| {
            seen.borrow_mut().push((k.i("avx_vnni"), k.i("chunk"), k.i("threads")));
            let d = if k.i("avx_vnni") == Some(0) { 24.0 } else { 20.0 };
            Ok(vec![Measurement { prefill_tok_s: 100.0, decode_tok_s: d, ..Default::default() }; w.len()])
        };
        assert_eq!(avx_vnni_pass(&winner, &wl, &base, &mut measure).unwrap(), Some(0));
        assert_eq!(seen.borrow().iter().map(|s| s.0).collect::<Vec<_>>(), [Some(1), Some(0)]);
        assert!(seen.borrow().iter().all(|s| (s.1, s.2) == (Some(2048), Some(8))));
    }

    #[test]
    fn knob_space_is_only_chunk_mtp_and_short() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let main = build_space("qwen35moe", &s, true);
        let names: Vec<_> = main.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(names, vec!["chunk", "mtp", "short"]);
        let base = baseline_knobs(&main, "qwen35moe");
        assert_eq!((base.i("chunk"), base.i("mtp"), base.i("short")), (Some(4096), Some(0), Some(32)));

        // No MTP head: don't spend samples on drafts that the engine cannot use.
        let no_head = build_space("qwen35moe", &s, false);
        assert_eq!(no_head[1].values, vec![0.0]);

        // Own-arch models have only the chunk knob.
        let own = build_space("inkling2_loop", &s, false);
        assert_eq!(own.iter().map(|k| k.name.as_str()).collect::<Vec<_>>(), vec!["chunk"]);
    }

    #[test]
    fn chunks_larger_than_the_context_are_dropped() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.ctx = 2048;
        let space = build_space("qwen35moe", &s, true);
        let chunks = &space[0].values;
        assert!(chunks.iter().all(|&c| c <= 2048.0), "{chunks:?}");
        assert!(!chunks.contains(&4096.0));
        assert!(!chunks.is_empty());
        s.ctx = 4096;
        assert!(build_space("qwen35moe", &s, true)[0].values.contains(&4096.0));
    }

    #[test]
    fn chunks_that_tie_the_default_on_every_workload_are_not_searched() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        (s.pp, s.ctx) = (vec![512], 8192);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [4096.0], "pp512 cannot tell a chunk from the default 4096");
        (s.pp, s.chunk_values) = (vec![128, 4096], vec![1024, 2048, 4096, 8192]);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0], "8192 splits no workload differently");
        s.pp = vec![6000];
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0, 8192.0]);
        (s.pp, s.small_chunks) = (vec![512], true);
        assert_eq!(build_space("qwen35moe", &s, true)[0].values, [1024.0, 2048.0, 4096.0], "a default that fails ties nothing");
    }

    #[test]
    fn dropped_and_added_chunks_say_why() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        (s.ctx, s.chunk_values) = (8192, vec![1024, 2048, 8192, 16384]);
        let (chunks, notes) = chunk_candidates("qwen35moe", &s).unwrap();
        assert_eq!(chunks, [4096.0]);
        assert_eq!(notes, [
            "chunk 16384 dropped: larger than --ctx 8192",
            "chunk 1024,2048 dropped: no --pp is 4096 or longer, so each ties the default 4096 on every prompt",
            "chunk 8192 dropped: no --pp is longer than 4096, so each ties the default 4096 on every prompt",
            "chunk 4096 added: the engine default is the baseline",
        ]);
        (s.pp, s.chunk_values) = (vec![4096], vec![1024, 1024, 16384, 16384]);
        let (chunks, notes) = chunk_candidates("qwen35moe", &s).unwrap();
        assert_eq!(chunks, [1024.0, 4096.0], "a repeated value is searched once");
        assert_eq!(notes, ["chunk 16384 dropped: larger than --ctx 8192", "chunk 4096 added: the engine default is the baseline"]);
        s.chunk_values = vec![256, 4096];
        s.pp = vec![4096];
        assert!(chunk_candidates("qwen35moe", &s).unwrap().1.is_empty());
        assert!(chunk_candidates("deepseek41", &s).is_none());
    }

    #[test]
    fn the_baseline_chunk_is_each_engines_own_default() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        for (arch, want) in [("gemma4", 256), ("glm5-next", 512), ("hy_v4_flash", 1024), ("kolibri1", 1024), ("gigachat4", 1024),
                             ("inkling2_loop", 256), ("inkling2", 256), ("nemochonk", 256), ("qwen35moe", 4096)] {
            let space = build_space(arch, &s, true);
            let base = baseline_knobs(&space, arch);
            assert_eq!(base.i("chunk"), Some(want), "{arch}");
            assert!(space[0].values.contains(&(want as f64)), "{arch} baseline must be searchable");
        }
        // DeepSeek prefills one token at a time: there is no chunk to search or write.
        assert!(build_space("deepseek41", &s, true).is_empty());
        assert_eq!(arch_default_chunk("deepseek41"), None);
    }

    #[test]
    fn inkling_chunks_larger_than_its_gpu_cap_are_not_searched() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("inkling2_loop", &s, false);
        assert!(space[0].values.iter().all(|&c| c <= 256.0), "{:?}", space[0].values);
    }

    #[test]
    fn nemochonk_takes_the_chunk_option_of_every_command() {
        use rusting_strata::nemochonk::forward::Chunk;
        for cmd in [&["generate", "--prompt", "x"][..], &["serve"], &["bench"], &["score", "--input", "x"], &["chat"], &["perplexity", "--file", "x"]] {
            let chunk = |flags: &[&str]| {
                let argv = ["rustingstrata"].iter().chain(cmd).chain(&["--model", "m.gguf"]).chain(flags);
                let engine = match Cli::try_parse_from(argv).unwrap().cmd {
                    Some(Cmd::Generate { engine, .. } | Cmd::Serve { engine, .. } | Cmd::Bench { engine, .. } | Cmd::Score { engine, .. }
                        | Cmd::Chat { engine, .. } | Cmd::Perplexity { engine, .. }) => engine,
                    _ => panic!("wrong command"),
                };
                nemo_chunk(engine.chunk)
            };
            assert_eq!(chunk(&[]), Chunk::Unset, "{cmd:?}");
            assert_eq!(chunk(&["--chunk", "2048"]), Chunk::Fixed(2048), "{cmd:?}");
            assert_eq!(chunk(&["--chunk", "dynamic"]), Chunk::Dynamic(auto_max_chunk()), "{cmd:?}");
        }
    }

    #[test]
    fn a_calibrated_chunk_does_not_replace_nemochonks_option_or_fast_mode() {
        for (chunk, backend, fast, takes) in [(None, "vulkan", false, true), (None, "cuda", true, true), (None, "hip", false, true),
            (None, "vulkan", true, false), (None, "hip", true, false), (Some(ChunkArg::Fixed(2048)), "vulkan", false, false), (Some(ChunkArg::Dynamic), "cuda", false, false)] {
            assert_eq!(nemo_takes_calibration(chunk, backend, fast), takes, "{chunk:?} {backend} fast {fast}");
        }
    }

    /// The prefill chunk each own forward really uses without a calibration file, and its own variable when one is
    /// set. Process-wide env, so the test drives `own_chunk_with` instead of setting the variables.
    #[test]
    fn own_chunk_follows_each_forward_default_and_its_variable() {
        let unset = |_: &str| None;
        assert_eq!(["gemma4", "glm5-next", "deepseek41", "hy_v4_flash", "kolibri1", "gigachat4", "raon1", "inkling2_loop", "nemochonk"]
            .map(|a| own_chunk_with(a, unset)), [256, 512, 512, 1024, 1024, 1024, 256, 2048, 256]);
        // The variable each architecture reads, and only that one.
        let (gemma, glm, ds) = (|k: &str| (k == "STRATA_G4_CHUNK").then_some(128),
                                |k: &str| (k == "STRATA_GLM_CHUNK").then_some(768),
                                |k: &str| (k == "STRATA_DS_CHUNK").then_some(2048));
        assert_eq!([own_chunk_with("gemma4", gemma), own_chunk_with("glm5-next", gemma), own_chunk_with("hy_v4_flash", gemma)], [128, 512, 1024]);
        assert_eq!([own_chunk_with("glm5-next", glm), own_chunk_with("gemma4", glm), own_chunk_with("kolibri1", glm)], [768, 256, 1024]);
        assert_eq!([own_chunk_with("hy_v4_flash", ds), own_chunk_with("gemma4", ds), own_chunk_with("glm5-next", ds)], [2048, 256, 512]);
    }

    /// Sampling flags take the ranges `serve` checks per request: out of them every reply would end in NaN logits.
    #[test]
    fn sampling_flags_are_range_checked() {
        use clap::Parser;
        let ok = |a: &str| Cli::try_parse_from(["rs", "generate", "--model", "m.gguf", "--prompt", "hi", a]).is_ok();
        assert!(ok("--repeat-penalty=1.1") && ok("--min-p=0.05") && ok("--presence-penalty=-1.5") && ok("--temp=0"));
        assert!(!ok("--repeat-penalty=0") && !ok("--min-p=5") && !ok("--top-p=0") && !ok("--temp=-1") && !ok("--temp=inf"));
    }

    /// The six sampling flags tell "not given" from a given value, so the GGUF's defaults can fill the gap; an
    /// explicit `--temp 0` is still greedy over a GGUF that sets a temperature.
    #[test]
    fn sampling_flags_keep_not_given_apart_from_zero() {
        use clap::Parser;
        let engine = |a: &[&str]| -> super::Engine {
            let mut args = vec!["rs", "chat", "--model", "m.gguf"];
            args.extend_from_slice(a);
            let Some(Cmd::Chat { engine, .. }) = Cli::try_parse_from(args).unwrap().cmd else { panic!("expected chat") };
            engine
        };
        let e = engine(&[]);
        assert_eq!((e.temp, e.top_k, e.top_p, e.min_p, e.repeat_penalty, e.penalty_last_n), (None, None, None, None, None, None));
        let e = engine(&["--temp", "0", "--top-k", "0", "--top-p", "1", "--min-p", "0", "--repeat-penalty", "1", "--penalty-last-n", "0"]);
        assert_eq!((e.temp, e.top_k, e.top_p, e.min_p, e.repeat_penalty, e.penalty_last_n), (Some(0.0), Some(0), Some(1.0), Some(0.0), Some(1.0), Some(0)));
    }

    #[test]
    fn short_candidates_cross_the_workload_depths() {
        let s = CalibSettings::new(PathBuf::from("m.gguf"));
        let space = build_space("qwen35moe", &s, true);
        let short = &space.last().unwrap().values;
        assert_eq!(short, &vec![32.0, 129.0, 513.0, 2049.0]);
        // Every threshold above its depth makes that workload take the short path; none is inert.
        for &pp in &s.pp { assert!(short.iter().any(|&t| t > pp as f64 && t <= (pp + 1) as f64)); }
        let mut deep = CalibSettings::new(PathBuf::from("m.gguf"));
        deep.pp = vec![512, 4096, 16384];
        assert_eq!(build_space("qwen35moe", &deep, true).last().unwrap().values, vec![32.0, 513.0, 4097.0]);
    }

    #[test]
    fn spec_baseline_uses_current_defaults_not_first_list_values() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.spec_types = vec!["ngram-simple".into(), "none".into()];
        s.draft_max = vec![4, 8, 16];
        s.ngram_n = vec![3, 6, 12];
        let b = spec_baseline(&s);
        assert_eq!((b.i("spec_type"), b.i("draft_max"), b.i("ngram_n"), b.i("mtp")),
                   (Some(1), Some(2), Some(2), Some(0)));
    }

    #[test]
    fn done_line_includes_per_request_draft_acceptance() {
        let last = serve::Last {
            at: 0,
            model: "Inkling-2-Mini".into(),
            system_tokens: 0,
            cached_tokens: 0,
            prompt_tokens: 185,
            completion_tokens: 318,
            prefill_ms: 204.06,
            decode_ms: 3750.0,
            finish: "stop".into(),
        };
        let plain = format_done_line("open", &last, "", "");
        assert!(!plain.contains("drafts accepted"), "{plain}");
        assert!(plain.ends_with(", finish=stop"), "{plain}");

        let suffix = serve::format_drafts_suffix(serve::draft_delta("speculative ngram", (10, 4), (130, 88)));
        let with_drafts = format_done_line("open", &last, "", &suffix);
        assert!(with_drafts.contains(", speculative ngram drafts accepted 84/120 (70.0%), finish=stop"), "{with_drafts}");
        assert_eq!(parse_drafts(&serde_json::Value::Null, &with_drafts), (120, 84));

        let mtp_suffix = serve::format_drafts_suffix(serve::draft_delta("MTP", (0, 0), (300, 210)));
        let with_both = format_done_line("open", &last, ", expert hit rate 92.5%", &mtp_suffix);
        assert!(with_both.contains(", expert hit rate 92.5%, MTP drafts accepted 210/300 (70.0%), finish=stop"), "{with_both}");
        assert_eq!(parse_drafts(&serde_json::Value::Null, &with_both), (300, 210));
    }

    #[test]
    fn hit_rate_suffix_reports_the_delta_and_stays_empty_without_routing() {
        assert_eq!(hit_rate_suffix((0, 0), (25, 100)), ", expert hit rate 25.0%");
        assert_eq!(hit_rate_suffix((10, 40), (30, 80)), ", expert hit rate 50.0%");
        assert_eq!(hit_rate_suffix((7, 9), (7, 9)), "");
        assert_eq!(hit_rate_suffix((9, 9), (0, 0)), "");
    }
}

#[cfg(test)]
mod kv_type_tests {
    use super::effective_kv;

    fn pair(kv: &str, k: Option<&str>, v: Option<&str>) -> (String, String) {
        effective_kv(kv, k, v).unwrap()
    }

    #[test]
    fn symmetric_flag_and_overrides() {
        assert_eq!(pair("f16", None, None), ("f16".into(), "f16".into()));
        assert_eq!(pair("turbo4", None, None), ("turbo4".into(), "turbo4".into()));
        assert_eq!(pair("4", None, None), ("turbo4".into(), "turbo4".into()));
        assert_eq!(pair("3", None, None), ("turbo3".into(), "turbo3".into()));
        assert_eq!(pair("2", None, None), ("turbo2".into(), "turbo2".into()));
        assert_eq!(pair("4-3", None, None), ("turbo4".into(), "turbo3".into()));
        assert_eq!(pair("f16", Some("turbo4"), None), ("turbo4".into(), "f16".into()));
        assert_eq!(pair("f16", None, Some("q8")), ("f16".into(), "q8".into()));
    }

    #[test]
    fn turbo_aliases_expand_to_independent_types() {
        assert_eq!(pair("turbo4-3", None, None), ("turbo4".into(), "turbo3".into()));
        assert_eq!(pair("turbo4-2", None, None), ("turbo4".into(), "turbo2".into()));
        assert_eq!(pair("turbo3-2", None, None), ("turbo3".into(), "turbo2".into()));
    }

    #[test]
    fn arbitrary_kv_pairs_are_allowed() {
        assert_eq!(pair("f16", Some("f16"), Some("q4")), ("f16".into(), "q4".into()));
        assert_eq!(pair("f16", Some("q8"), Some("turbo4")), ("q8".into(), "turbo4".into()));
        assert_eq!(pair("f16", Some("turbo3"), Some("turbo2")), ("turbo3".into(), "turbo2".into()));
        assert_eq!(pair("f16", Some("turbo4"), Some("turbo3")), ("turbo4".into(), "turbo3".into()));
    }

    #[test]
    fn invalid_types_are_rejected() {
        assert!(effective_kv("f16", Some("bogus"), None).is_err());
        assert!(effective_kv("f16", None, Some("turbo9")).is_err());
    }
}

#[cfg(test)]
mod pretty_cli_tests {
    use super::{Cli, Cmd};
    use clap::Parser;

    #[test]
    fn serve_defaults_to_timestamped_logs_and_pretty_is_opt_in() {
        let cli = Cli::try_parse_from(["rustingstrata", "serve"]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("expected serve") };
        assert!(!engine.pretty);
        assert!(!engine.graph);

        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--status-graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "serve", "--ugly"]).is_err());

        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--pretty", "--graph"]).unwrap();
        let Some(Cmd::Serve { engine, host, .. }) = cli.cmd else { panic!("expected serve") };
        assert!(engine.pretty);
        assert!(engine.graph);
        assert_eq!(host.max_body, 8);

        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--max-body", "64"]).unwrap();
        let Some(Cmd::Serve { host, .. }) = cli.cmd else { panic!("expected serve") };
        assert_eq!(host.max_body, 64);
    }

    #[test]
    fn calibrate_defaults_to_timestamped_logs_and_pretty_is_opt_in() {
        let cli = Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf"]).unwrap();
        let Some(Cmd::Calibrate { pretty, graph, .. }) = cli.cmd else { panic!("expected calibrate") };
        assert!(!pretty);
        assert!(!graph);

        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--status-graph"]).is_err());
        assert!(Cli::try_parse_from(["rustingstrata", "calibrate", "--model", "m.gguf", "--ugly"]).is_err());

        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--pretty", "--graph",
        ]).unwrap();
        let Some(Cmd::Calibrate { pretty, graph, .. }) = cli.cmd else { panic!("expected calibrate") };
        assert!(pretty);
        assert!(graph);
    }
}

#[cfg(test)]
mod effort_levels_tests {
    use super::*;

    #[test]
    fn levels_by_family() {
        let e = |arch: &str, tpl: Template, names: Option<Vec<String>>| effort_levels(arch, tpl, names.as_deref());
        let names = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(e("qwen4", Template::Qwen4 { effort: None }, None), ["off", "low", "high", "xhigh"]);
        assert_eq!(e("qwen3", Template::Json { reasoning: false, hybrid: true }, None), ["none", "high"]);
        for arch in ["gemma4", "glm5-next", "deepseek41", "hy_v4_flash", "gigachat4"] {
            assert_eq!(e(arch, Template::Xml, None), ["none", "high"], "{}", arch);
        }
        for arch in ["inkling2_loop", "inkling2"] {
            assert_eq!(e(arch, Template::Xml, None), ["none", "minimal", "low", "medium", "high", "xhigh"], "{}", arch);
        }
        assert_eq!(e("kolibri1", Template::Xml, None), ["none", "low", "medium", "high"]);
        assert_eq!(e("nemochonk", Template::Xml, None), ["low", "high", "max"]);
        assert_eq!(e("raon1", Template::Xml, Some(names(&["low", "medium", "high"]))), ["none", "low", "medium", "high"]);
        assert_eq!(e("raon1", Template::Xml, Some(names(&["none", "brief", "none"]))), ["none", "brief"]);
        assert_eq!(e("raon1", Template::Xml, None), ["none", "high"]);
    }

    #[test]
    fn minicpm_cli_keeps_media_inside_turn() {
        let mark = rusting_strata::chat::IMAGE_MARK;
        assert_eq!(super::minicpm_user("listen", 1, false), format!("{mark}listen"));
        assert_eq!(super::minicpm_user("a<image>b", 1, false), format!("a{mark}b"));
        assert_eq!(super::minicpm_user("watch", 0, true), "<video>watch");
    }

    /// A video among the request's sources gets the ids `video_prompt` gives it, which follow mtmd: the text around the
    /// stamps is tokenized apart from them. Needs a tokenizer (`STRATA_QWEN4`).
    #[test]
    fn media_prompt_lays_a_video_out_like_video_prompt() {
        let Ok(path) = std::env::var("STRATA_QWEN4") else { eprintln!("skip: STRATA_QWEN4 unset"); return; };
        let g = rusting_strata::gguf::Gguf::open(Path::new(&path)).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let stamps: Vec<String> = ["<0.3 seconds>", "<1.4 seconds>", "<2.6 seconds>"].map(String::from).into();
        let mark = rusting_strata::chat::IMAGE_MARK;
        for (before, after) in [("<|im_start|>user\n", "\nWhat happens?<|im_end|>\n<|im_start|>assistant\n"), ("Describe it. ", " Thanks."), ("", "")] {
            let want = vision::video::video_prompt(&tok, before, &stamps, after, &[(10, 8); 3]).unwrap();
            let input = ImageInput { grids: vec![(10, 8); 3], embeddings: vec![], hashes: vec![] };
            let got = build_media_prompt(&tok, &input, &[stamps.clone()], &[], &format!("{before}{mark}{after}")).unwrap();
            assert_eq!(got.ids, want.ids, "{before:?} {after:?}");
        }
        // An image beside it keeps its single span, and the order of the marks is the order of the sources.
        let input = ImageInput { grids: vec![(4, 4), (10, 8), (10, 8), (10, 8)], embeddings: vec![], hashes: vec![] };
        let p = build_media_prompt(&tok, &input, &[vec![], stamps.clone()], &[], &format!("a{mark}b{mark}c")).unwrap();
        assert_eq!(p.images.len(), 4);
        assert_eq!(p.images.iter().map(|s| s.n_tokens()).collect::<Vec<_>>(), [16, 80, 80, 80]);
    }

    #[test]
    fn image_cache_lru_keeps_multiple_contexts_and_evicts_oldest() {
        // Budget of 32 bytes = two 16-byte (4-f32) entries.
        let mut c = ImageCache::with_max_bytes(32);
        let make = |n: usize, v: f32| std::sync::Arc::new(vec![vec![v; n]]);
        c.insert(1, (2, 2), make(4, 1.0));
        c.insert(2, (3, 3), make(4, 2.0));
        // Accessing key 1 promotes it to MRU (and does not consume it).
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(1).unwrap().1[0][0], 1.0);
        // Inserting key 3 evicts the LRU entry (key 2), keeping key 1 and key 3.
        c.insert(3, (4, 4), make(4, 3.0));
        assert!(c.get(2).is_none());
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(3).unwrap().0, (4, 4));
        // An entry larger than the cache budget is skipped and does not evict existing entries.
        c.insert(4, (8, 8), make(16, 4.0));
        assert!(c.get(4).is_none());
        assert_eq!(c.get(1).unwrap().0, (2, 2));
        assert_eq!(c.get(3).unwrap().0, (4, 4));
    }

    #[test]
    fn default_mtp_caps_partially_offloaded_moe_only_when_unset() {
        assert_eq!(cap_default_mtp(7, false, false, true), 3);
        assert_eq!(cap_default_mtp(4, false, false, true), 3);
        assert_eq!(cap_default_mtp(2, false, false, true), 2);
        assert_eq!(cap_default_mtp(7, true, false, true), 7);
        assert_eq!(cap_default_mtp(7, false, true, true), 7);
        assert_eq!(cap_default_mtp(7, false, false, false), 7);
    }
}

#[cfg(test)]
mod prompt_cache_path_tests {
    use super::{Cli, Cmd, prompt_cache_path};
    use clap::Parser;
    use std::path::{Path, PathBuf};

    fn assert_hashed_stratapc(path: &Path, dir: &Path, prefix: &str) {
        assert_eq!(path.parent(), Some(dir));
        let name = path.file_name().unwrap().to_str().unwrap();
        let rest = name
            .strip_prefix(&format!("{prefix}-"))
            .and_then(|s| s.strip_suffix(".stratapc"))
            .unwrap_or_else(|| panic!("unexpected cache filename: {name}"));
        assert_eq!(rest.len(), 16, "expected 16-hex hash in {name}");
        assert!(rest.bytes().all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase()), "bad hash in {name}");
    }

    #[test]
    fn existing_directory_resolves_per_model_stratapc_files() {
        let dir = std::env::temp_dir().join(format!("strata_pc_cli_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let p1 = prompt_cache_path(&dir, Path::new("/models/Qwen3-8B-Q4_K_M.gguf"));
        assert_hashed_stratapc(&p1, &dir, "Qwen3-8B-Q4_K_M");
        assert_eq!(p1, prompt_cache_path(&dir, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")));
        // Split-shard model strips -00001-of-00002 to match the server's model name.
        let p2 = prompt_cache_path(&dir, Path::new("/models/Qwen4-35B-A3B-Q6_K-00001-of-00002.gguf"));
        assert_hashed_stratapc(&p2, &dir, "Qwen4-35B-A3B-Q6_K");
        // Empty / dot stems fall back safely instead of writing dotfiles or parent traversals.
        let p3 = prompt_cache_path(&dir, Path::new("/models/.gguf"));
        assert_hashed_stratapc(&p3, &dir, "model");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trailing_separator_selects_directory_mode_before_dir_exists() {
        let non_existent = PathBuf::from(format!("/tmp/strata-nonexistent-pc-{}/", std::process::id()));
        let resolved = prompt_cache_path(&non_existent, Path::new("/models/Gemma4-26B-Q6_K.gguf"));
        assert_hashed_stratapc(&resolved, &non_existent, "Gemma4-26B-Q6_K");
    }

    #[test]
    fn file_path_without_trailing_separator_stays_single_file() {
        let file = PathBuf::from(format!("/tmp/strata-single-pc-{}.stratapc", std::process::id()));
        assert_eq!(
            prompt_cache_path(&file, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            file
        );
        let no_ext = PathBuf::from(format!("/tmp/strata-single-pc-{}", std::process::id()));
        assert_eq!(
            prompt_cache_path(&no_ext, Path::new("/models/Qwen3-8B-Q4_K_M.gguf")),
            no_ext
        );
    }

    #[test]
    fn serve_cli_accepts_prompt_cache_directory() {
        let cli = Cli::try_parse_from(["rustingstrata", "serve", "--prompt-cache", "/var/cache/strata/"]).unwrap();
        let Some(Cmd::Serve { engine, .. }) = cli.cmd else { panic!("expected serve") };
        assert_eq!(engine.prompt_cache.as_deref(), Some(Path::new("/var/cache/strata/")));
    }

    #[test]
    fn directory_mode_disambiguates_same_stem_across_directories_and_sanitizes_names() {
        let dir = std::env::temp_dir().join(format!("strata_pc_disambig_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let dir_a = dir.join("q4");
        let dir_b = dir.join("q6");
        std::fs::create_dir_all(&dir_a).unwrap();
        std::fs::create_dir_all(&dir_b).unwrap();

        // Same stem in different directories must not collide (plain and split-shard).
        let a = prompt_cache_path(&dir, Path::new("/models/a/Qwen.gguf"));
        let b = prompt_cache_path(&dir, Path::new("/models/b/Qwen.gguf"));
        assert_ne!(a, b);
        assert!(a.file_name().unwrap().to_str().unwrap().starts_with("Qwen-"));
        assert!(a.file_name().unwrap().to_str().unwrap().ends_with(".stratapc"));

        let s1 = prompt_cache_path(&dir, Path::new("/models/q4/Qwen4-00001-of-00002.gguf"));
        let s2 = prompt_cache_path(&dir, Path::new("/models/q6/Qwen4-00001-of-00002.gguf"));
        assert_ne!(s1, s2);
        assert!(s1.file_name().unwrap().to_str().unwrap().starts_with("Qwen4-"));

        // Equivalent paths to the same existing file resolve to the same cache file.
        let real_model = dir_a.join("Qwen.gguf");
        std::fs::write(&real_model, b"").unwrap();
        let via_dotdot = dir_b.join("..").join("q4").join("Qwen.gguf");
        assert_eq!(prompt_cache_path(&dir, &real_model), prompt_cache_path(&dir, &via_dotdot));

        // Windows-invalid characters and long / multi-byte stems produce safe, bounded file names.
        let weird = prompt_cache_path(&dir, Path::new("/models/bad:name*with?chars<1>2|3\"4.gguf"));
        let weird_name = weird.file_name().unwrap().to_str().unwrap();
        assert!(!weird_name.chars().any(|c| c.is_control() || matches!(c, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')));
        assert!(weird_name.ends_with(".stratapc"));

        let long_model = PathBuf::from(format!("/models/{}.gguf", "模型a".repeat(80)));
        let long_path = prompt_cache_path(&dir, &long_model);
        let long_name = long_path.file_name().unwrap().to_str().unwrap();
        assert!(long_name.len() + ".tmp".len() <= 200, "filename too long: {} bytes", long_name.len());
        assert!(long_name.ends_with(".stratapc"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod dockerignore_tests {
    use std::path::{Component, Path, PathBuf};

    struct IgnoreRule {
        negated: bool,
        pattern: String,
    }

    fn parse_dockerignore(text: &str) -> Vec<IgnoreRule> {
        let mut rules = Vec::new();
        for raw in text.lines() {
            if raw.starts_with('#') {
                continue;
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let (negated, rest) = match trimmed.strip_prefix('!') {
                Some(r) => (true, r.trim()),
                None => (false, trimmed),
            };
            let normalized = rest
                .replace('\\', "/")
                .trim_start_matches("./")
                .trim_matches('/')
                .to_string();
            if !normalized.is_empty() {
                rules.push(IgnoreRule { negated, pattern: normalized });
            }
        }
        rules
    }

    fn glob_match_segment(pat: &[char], text: &[char]) -> bool {
        match (pat.first(), text.first()) {
            (None, None) => true,
            (Some('*'), _) => {
                glob_match_segment(&pat[1..], text)
                    || (!text.is_empty() && glob_match_segment(pat, &text[1..]))
            }
            (Some('?'), Some(_)) => glob_match_segment(&pat[1..], &text[1..]),
            (Some(p), Some(t)) if p == t => glob_match_segment(&pat[1..], &text[1..]),
            _ => false,
        }
    }

    fn glob_match_segments(pat: &[&str], path: &[&str]) -> bool {
        match (pat.first(), path.first()) {
            (None, None) => true,
            (Some(&"**"), _) => {
                glob_match_segments(&pat[1..], path)
                    || (!path.is_empty() && glob_match_segments(pat, &path[1..]))
            }
            (Some(&p), Some(&s)) => {
                let pc: Vec<char> = p.chars().collect();
                let sc: Vec<char> = s.chars().collect();
                glob_match_segment(&pc, &sc) && glob_match_segments(&pat[1..], &path[1..])
            }
            _ => false,
        }
    }

    fn rule_matches(pattern: &str, rel_path: &str) -> bool {
        let pat_segs: Vec<&str> = pattern.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        let path_segs: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty() && *s != ".").collect();
        glob_match_segments(&pat_segs, &path_segs)
    }

    /// Docker/Podman (`moby/patternmatcher`) rule evaluation: top-to-bottom, last matching rule wins,
    /// matching either the path itself or an ancestor directory prefix.
    fn is_dockerignored(rules: &[IgnoreRule], rel_path: &str) -> bool {
        let segs: Vec<&str> = rel_path.split('/').filter(|s| !s.is_empty()).collect();
        let mut ignored = false;
        for rule in rules {
            let mut matched = false;
            let mut prefix = String::new();
            for (i, seg) in segs.iter().enumerate() {
                if i > 0 {
                    prefix.push('/');
                }
                prefix.push_str(seg);
                if rule_matches(&rule.pattern, &prefix) {
                    matched = true;
                    break;
                }
            }
            if matched {
                ignored = !rule.negated;
            }
        }
        ignored
    }

    fn normalize_components(path: &Path) -> Option<Vec<String>> {
        let mut stack: Vec<String> = Vec::new();
        for comp in path.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    stack.pop()?;
                }
                Component::Normal(s) => stack.push(s.to_str()?.to_string()),
                Component::RootDir | Component::Prefix(_) => {
                    stack.clear();
                }
            }
        }
        Some(stack)
    }

    fn normalize_rel(root: &Path, path: &Path) -> Option<String> {
        let root_segs = normalize_components(root)?;
        let stack = normalize_components(path)?;
        if stack.len() <= root_segs.len() || stack[..root_segs.len()] != root_segs[..] {
            return None;
        }
        Some(stack[root_segs.len()..].join("/"))
    }

    fn collect_rs_files(dir: &Path, out: &mut Vec<PathBuf>) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                collect_rs_files(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path);
            }
        }
    }

    fn extract_embedded_files(root: &Path) -> Vec<String> {
        const MACROS: [&str; 2] = ["include_str!", "include_bytes!"];
        let mut rs_files = Vec::new();
        collect_rs_files(&root.join("src"), &mut rs_files);
        let mut found = Vec::new();
        for file in rs_files {
            let text = std::fs::read_to_string(&file).unwrap();
            let dir = file.parent().unwrap();
            for line in text.lines() {
                if line.trim_start().starts_with("//") {
                    continue;
                }
                for mac in MACROS {
                    let mut rest = line;
                    while let Some(idx) = rest.find(mac) {
                        rest = &rest[idx + mac.len()..];
                        let after_ws = rest.trim_start();
                        let Some(after_lparen) = after_ws.strip_prefix('(') else { continue };
                        let Some(after_quote) = after_lparen.trim_start().strip_prefix('"') else {
                            continue;
                        };
                        let Some(end_quote) = after_quote.find('"') else { continue };
                        let rel = &after_quote[..end_quote];
                        if let Some(norm) = normalize_rel(root, &dir.join(rel)) {
                            found.push(norm);
                        }
                        rest = &after_quote[end_quote + 1..];
                    }
                }
            }
        }
        found.sort();
        found.dedup();
        found
    }

    #[test]
    fn dockerignore_matcher_respects_order_and_parent_directory_pruning() {
        let bare_dir = parse_dockerignore("docs\n!docs/USAGE.md\n");
        assert!(is_dockerignored(&bare_dir, "docs"), "bare 'docs' excludes the parent directory itself");

        let wrong_order = parse_dockerignore("!docs/USAGE.md\ndocs/*\n");
        assert!(is_dockerignored(&wrong_order, "docs/USAGE.md"), "later rule must win");

        let scoped = parse_dockerignore("# comment\n.git\ndocs/*\n!docs/USAGE.md\n");
        assert!(!is_dockerignored(&scoped, "docs"));
        assert!(!is_dockerignored(&scoped, "docs/USAGE.md"));
        assert!(is_dockerignored(&scoped, "docs/HOSTING.md"));
        assert!(is_dockerignored(&scoped, "docs/results/parity/cross-backend.json"));
        assert!(is_dockerignored(&scoped, ".git/HEAD"));
    }

    #[test]
    fn dockerignore_keeps_all_embedded_build_files_and_excludes_other_docs() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let ignore_path = root.join(".dockerignore");
        // Cargo.toml excludes .dockerignore from packaged crates, so skip only when absent.
        let Ok(ignore_text) = std::fs::read_to_string(&ignore_path) else {
            return;
        };
        let rules = parse_dockerignore(&ignore_text);
        let embedded = extract_embedded_files(root);
        assert!(embedded.iter().any(|p| p == "docs/USAGE.md"), "expected docs/USAGE.md in embedded files");
        assert!(embedded.iter().any(|p| p == "src/calibrate.rs"), "expected src/calibrate.rs in embedded files");
        assert!(embedded.iter().any(|p| p == "src/web/index.html"), "expected src/web/index.html in embedded files");

        for rel in &embedded {
            assert!(root.join(rel).is_file(), "embedded file {rel} missing on disk");
            // Ensure neither the file nor any ancestor directory is excluded (guards directory pruning too).
            let mut ancestor = String::new();
            for seg in rel.split('/') {
                if !ancestor.is_empty() {
                    ancestor.push('/');
                }
                ancestor.push_str(seg);
                assert!(
                    !is_dockerignored(&rules, &ancestor),
                    "embedded build input {rel:?} is excluded by .dockerignore at {ancestor:?}"
                );
            }
        }

        // Unrelated docs and build/VCS directories remain excluded from the Docker build context.
        assert!(is_dockerignored(&rules, "docs/HOSTING.md"));
        assert!(is_dockerignored(&rules, "docs/BENCHMARKS.md"));
        assert!(is_dockerignored(&rules, "docs/results/parity/cross-backend.json"));
        assert!(is_dockerignored(&rules, "target/release/rustingstrata"));
        assert!(is_dockerignored(&rules, ".git/HEAD"));
        assert!(is_dockerignored(&rules, ".github/workflows/ci.yml"));
        assert!(is_dockerignored(&rules, "examples/ds_run.rs"));
    }
}

#[cfg(test)]
mod reply_cache_tests {
    use super::{reply_keep_len, think_close_str};
    use rusting_strata::chat::Template;

    #[test]
    fn only_keep_eos_when_it_ended_the_reply() {
        let keep = |ids: &[u32], n, ended| reply_keep_len(ids, n, ended, |s| Ok(s.last() == Some(&88))).unwrap();
        assert_eq!(keep(&[1, 2, 99], 2, true), 3);
        assert_eq!(keep(&[1, 2, 3, 99, 4, 5], 3, true), 4);
        assert_eq!(keep(&[1, 2, 3, 4, 5], 3, false), 3);
        assert_eq!(keep(&[1, 2, 88, 88, 4], 4, false), 2);
        // EOS after a length limit, or just after a stop string, was never consumed.
        assert_eq!(keep(&[1, 2, 3, 4, 99], 3, false), 3);
        assert_eq!(keep(&[1, 2, 3, 99], 3, false), 3);
    }

    #[test]
    fn forced_close_matches_template() {
        // Template-aware thinking_budget close string.
        assert_eq!(think_close_str(false, "hello"), "</think>");
        assert_eq!(think_close_str(false, "hello\n"), "</think>");
        assert_eq!(think_close_str(true, "hello"), "\n</think>\n\n");
        assert_eq!(think_close_str(true, "hello\n"), "</think>\n\n");
        assert!(!Template::Qwen4 { effort: None }.think_close_newlines());
        assert!(Template::Xml.think_close_newlines());
    }
}

#[cfg(test)]
mod tokenize_score_tests {
    use super::{Cli, Cmd};
    use clap::Parser;
    use std::path::PathBuf;

    #[test]
    fn tokenize_cli_parses_with_and_without_parse_special() {
        let cli = Cli::try_parse_from(["rs", "tokenize", "--model", "m.gguf", "--input", "hello"]).unwrap();
        match cli.cmd {
            Some(Cmd::Tokenize { model, input, parse_special }) => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(input, "hello");
                assert!(!parse_special);
            }
            _ => panic!("expected Tokenize"),
        }
        let cli = Cli::try_parse_from(["rs", "tokenize", "--model", "m.gguf", "--input", "-", "--parse-special"]).unwrap();
        match cli.cmd {
            Some(Cmd::Tokenize { model, input, parse_special }) => {
                assert_eq!(model, PathBuf::from("m.gguf"));
                assert_eq!(input, "-");
                assert!(parse_special);
            }
            _ => panic!("expected Tokenize"),
        }
    }

    #[test]
    fn score_cli_parses_optional_full_logits() {
        let cli = Cli::try_parse_from(["rs", "score", "--model", "m.gguf", "--input", "in.json"]).unwrap();
        match cli.cmd {
            Some(Cmd::Score { full_logits, .. }) => assert!(full_logits.is_none()),
            _ => panic!("expected Score"),
        }
        let cli = Cli::try_parse_from([
            "rs", "score", "--model", "m.gguf", "--input", "-", "--full-logits", "logits.bin",
        ]).unwrap();
        match cli.cmd {
            Some(Cmd::Score { full_logits, .. }) => assert_eq!(full_logits, Some(PathBuf::from("logits.bin"))),
            _ => panic!("expected Score"),
        }
    }
}
