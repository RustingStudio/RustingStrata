//! Streaming options, telemetry, and calibration integration for the binary.

use super::{
    CalibSettings, CalibSetup, ChunkArg, Engine, Runner, TextModel, baseline_knobs, calibration_path,
    effective_kv, physical_cores, round1, threads_to_search, vram_margins, write_report,
};
use anyhow::Context;
use rusting_strata::{backend, memory, say};
use rusting_strata::backend::AsyncCopyCapability;
use rusting_strata::calibrate::{self, KnobSpec, Knobs, Workload};
use rusting_strata::gguf::Gguf;
use rusting_strata::gpu_model::{DenseStreamStats, GpuModel, WeightStreamConfig, WeightStreamMode};
use rusting_strata::model::Model;
use serde_json::json;
use std::{path::PathBuf, process::Command};

pub(super) fn parse_weight_stream_arg(s: &str) -> Result<WeightStreamMode, String> {
    WeightStreamMode::parse(s).map_err(|e| e.to_string())
}

fn dense_stream_bench_json(
    stats: Option<DenseStreamStats>,
    resident_layers: usize,
    total_layers: usize,
    cfg: WeightStreamConfig,
    capability: backend::AsyncCopyCapability,
) -> serde_json::Value {
    if let Some(st) = stats {
        json!({
            "active": true,
            "resident_layers": st.resident_layers,
            "total_layers": st.total_layers,
            "mode": st.mode.as_str(),
            "buffers": st.buffers,
            "prefetch": st.prefetch,
            "async_capability": st.capability.as_str(),
            "copy_queue_overlap": st.copy_queue_overlap,
            "staging_slot_bytes": st.staging_slot_bytes,
            "staging_slot_capacities": &st.staging_slot_capacities[..st.buffers.min(st.staging_slot_capacities.len())],
            "staging_bytes": st.staging_total_bytes,
            "packed_host_bytes": st.packed_host_bytes,
            "host_slab_bytes": st.host_slab_bytes,
            "host_pinned": st.host_pinned,
            "pinned_host_bytes": st.pinned_host_bytes,
            "htod_bytes": st.htod_bytes,
            "htod_transfers": st.htod_transfers,
            "per_layer_host_syncs": st.per_layer_host_syncs,
            "consumed_waits": st.consumed_waits,
            "ready_waits": st.ready_waits,
            "slot_transfers": st.slot_transfers,
            "overlap_opportunities": st.overlap_opportunities,
            "ping_pong_switches": st.ping_pong_switches,
            "transfer_submit_ms": st.transfer_submit_ns as f64 / 1e6,
            "sync_wait_ms": st.sync_wait_ns as f64 / 1e6,
            "layer_compute_dispatch_ms": st.layer_compute_dispatch_ns as f64 / 1e6,
            "op_wall_ms": st.op_wall_ns as f64 / 1e6,
            "device_op_ms": (st.device_op_samples > 0).then_some(st.device_op_ns as f64 / 1e6),
            "measured_rss_bytes": st.measured_rss_bytes,
            "measured_hwm_bytes": st.measured_hwm_bytes,
        })
    } else {
        json!({
            "active": false,
            "resident_layers": resident_layers,
            "total_layers": total_layers,
            "mode": cfg.mode.as_str(),
            "buffers": cfg.buffers,
            "prefetch": cfg.prefetch,
            "async_capability": capability.as_str(),
            "copy_queue_overlap": cfg.mode == WeightStreamMode::Async && capability.has_copy_queue_overlap(),
            "staging_slot_bytes": 0,
            "staging_slot_capacities": [],
            "staging_bytes": 0,
            "packed_host_bytes": 0,
            "host_slab_bytes": 0,
            "host_pinned": false,
            "pinned_host_bytes": 0,
            "htod_bytes": 0,
            "htod_transfers": 0,
            "per_layer_host_syncs": 0,
            "consumed_waits": 0,
            "ready_waits": 0,
            "slot_transfers": [0, 0],
            "overlap_opportunities": 0,
            "ping_pong_switches": 0,
            "transfer_submit_ms": 0.0,
            "sync_wait_ms": 0.0,
            "layer_compute_dispatch_ms": 0.0,
            "op_wall_ms": 0.0,
            "device_op_ms": serde_json::Value::Null,
        })
    }
}

/// Resolve `WeightStreamConfig` for `--resident-layers`, honoring explicit CLI/env overrides first and falling back
/// to calibrated `dense_stream` values when compatible with the active mode.
fn calibrated_dense_stream_config(
    cal: &serde_json::Value,
    mode_flag: Option<WeightStreamMode>,
    capability: AsyncCopyCapability,
    buffers_env: Option<&str>,
    prefetch_env: Option<&str>,
) -> anyhow::Result<WeightStreamConfig> {
    let ds = cal["dense_stream"].as_object();
    let requested = mode_flag.or_else(|| {
        ds.and_then(|d| d.get("weight_stream"))
            .and_then(|v| v.as_str())
            .and_then(|s| WeightStreamMode::parse(s).ok())
    });
    let mode = requested.unwrap_or(if capability.is_supported() { WeightStreamMode::Async } else { WeightStreamMode::Sync });
    // Keep the implicit staging budget at one slot. Explicit and calibrated async retain their defaults.
    let default_buffers = (requested.is_none() && mode == WeightStreamMode::Async).then_some("1");
    let cal_buf = ds
        .and_then(|d| d.get("buffers"))
        .and_then(|v| v.as_u64())
        .map(|n| n as usize)
        .filter(|&b| match mode {
            WeightStreamMode::Sync => b == 1,
            WeightStreamMode::Async => b == 1 || b == 2,
        })
        .map(|b| b.to_string());
    WeightStreamConfig::resolve(mode, buffers_env.or(cal_buf.as_deref()).or(default_buffers), prefetch_env)
}

/// Whole MiB of optional cache that fit after the model and streaming host reserve.
fn stream_cache_ram_with_cap(requested_mib: usize, cap: u64, minimum_owned: u64) -> anyhow::Result<usize> {
    anyhow::ensure!(minimum_owned <= cap, "dense streaming needs at least {minimum_owned} B of owned host RAM (model and streaming reserve), over the {cap} B RAM cap");
    let available_mib = usize::try_from((cap - minimum_owned) >> 20).unwrap_or(usize::MAX);
    Ok(requested_mib.min(available_mib))
}

pub(super) fn log_transfer_stats(g: &GpuModel<'_>) {
    if let Some(st) = g.stream_stats() {
        let slot_caps_kib: Vec<usize> = st.staging_slot_capacities
            [..st.buffers.min(st.staging_slot_capacities.len())]
            .iter()
            .map(|&b| b >> 10)
            .collect();
        say!(
            "dense layer H2D ({}, buffers={}, prefetch={}): {} B ({:.2} MiB) in {} transfers ({}/{} resident, {} KiB total staging [slots {:?} KiB, max {} KiB], slots={:?}, host_syncs={}, gpu_waits=ready:{}/consumed:{}, overlap_opportunities={}, ping_pong={}, submit={:.2} ms, sync_wait={:.2} ms, compute_dispatch={:.2} ms, op_wall={:.2} ms{})",
            st.mode.as_str(),
            st.buffers,
            st.prefetch,
            st.htod_bytes,
            st.htod_bytes as f64 / 1048576.0,
            st.htod_transfers,
            st.resident_layers,
            st.total_layers,
            st.staging_total_bytes >> 10,
            slot_caps_kib,
            st.staging_slot_bytes >> 10,
            st.slot_transfers,
            st.per_layer_host_syncs,
            st.ready_waits,
            st.consumed_waits,
            st.overlap_opportunities,
            st.ping_pong_switches,
            st.transfer_submit_ns as f64 / 1e6,
            st.sync_wait_ns as f64 / 1e6,
            st.layer_compute_dispatch_ns as f64 / 1e6,
            st.op_wall_ns as f64 / 1e6,
            if st.device_op_samples > 0 {
                format!(", device_op={:.2} ms", st.device_op_ns as f64 / 1e6)
            } else {
                String::new()
            },
        );
    }
}

pub(super) fn add_bench_json(
    record: &mut serde_json::Value, engine: &Engine, runner: &Runner<'_>, model: &TextModel<'_>,
) {
    if let Runner::Gpu(g) = runner
        && let TextModel::Standard(m) = model
        && let Some(res) = engine.resident_layers
    {
        let cfg = engine.loaded_stream_config.unwrap_or_default();
        record["dense_stream"] = dense_stream_bench_json(
            g.stream_stats(),
            res,
            m.cfg.n_layer,
            cfg,
            g.gpu.async_copy_capability(),
        );
    }
}

/// Human-readable label for a `WeightStreamConfig` candidate.
fn stream_config_label(cfg: WeightStreamConfig) -> String {
    match cfg.mode {
        WeightStreamMode::Sync => "sync".to_string(),
        WeightStreamMode::Async => format!("async-{}", cfg.buffers),
    }
}

/// Read the value following `flag` in `CalibSettings::extra`, if present.
fn extra_flag<'a>(extra: &'a [String], flag: &str) -> Option<&'a str> {
    extra.windows(2).find(|w| w[0] == flag).map(|w| w[1].as_str())
}

/// Validate dense streaming prerequisites and resolve `stream_configs` and `resident_layers_values`
/// (auto-deriving feasible `resident_layers` via `GpuModel::stream_budget` when not explicitly given).
pub(super) fn prepare_dense_stream_settings(s: &CalibSettings, g: &Gguf, arch: &str) -> anyhow::Result<CalibSettings> {
    anyhow::ensure!(
        !rusting_strata::config::OWN_ARCHS.contains(&arch),
        "dense weight streaming calibration is not supported for '{arch}' models"
    );
    anyhow::ensure!(s.device.len() == 1, "dense weight streaming calibration requires a single GPU (--device)");
    anyhow::ensure!(s.aux.is_none(), "dense weight streaming calibration does not support --mtp-model or --draft-model");
    anyhow::ensure!(!s.extra.iter().any(|a| a == "--arena"), "dense weight streaming calibration does not support --arena");
    let (k, v) = effective_kv(&s.kv, extra_flag(&s.extra, "--k"), extra_flag(&s.extra, "--v"))?;
    anyhow::ensure!(k == "f16" && v == "f16", "dense weight streaming calibration requires f16 K and V caches (--kv f16; got K={k}, V={v})");

    let pinned_buffers = match std::env::var("STRATA_WEIGHT_BUFFERS").ok() {
        Some(raw) => Some(raw.trim().parse::<usize>().with_context(|| format!("invalid STRATA_WEIGHT_BUFFERS={raw:?} (expected 1 or 2)"))?),
        None => None,
    };
    if let Ok(raw) = std::env::var("STRATA_WEIGHT_PREFETCH") {
        let p = raw.trim().parse::<usize>().with_context(|| format!("invalid STRATA_WEIGHT_PREFETCH={raw:?} (expected 0 or 1)"))?;
        anyhow::ensure!(p <= 1, "unsupported STRATA_WEIGHT_PREFETCH={p} (expected 0 or 1)");
    }

    let m = Model::load(g)?;
    anyhow::ensure!(!m.cfg.is_moe(), "dense weight streaming calibration applies only to dense models (got MoE model)");
    let n_layer = m.cfg.n_layer;

    // Open GPU 0 only long enough to inspect async capability and VRAM budget, then drop it before any bench child runs.
    let (stream_configs, resident_values) = {
        let gpu = backend::open(s.backend.as_deref(), s.device[0])?;
        let async_cap = gpu.async_copy_capability();
        let stream_configs = calibrate::stream_config_candidates(s.weight_stream, async_cap.is_supported(), pinned_buffers)?;
        let resident_values = if let Some(res) = s.resident_layers {
            anyhow::ensure!(res <= n_layer, "--resident-layers {res} exceeds model layer count {n_layer}");
            vec![res]
        } else if !s.resident_layers_values.is_empty() {
            let mut v = s.resident_layers_values.clone();
            for &r in &v {
                anyhow::ensure!(r <= n_layer, "--resident-layers-values {r} exceeds model layer count {n_layer}");
            }
            v.sort_unstable();
            v.dedup();
            v
        } else {
            let (free0, _) = gpu.mem_info()?;
            let margin_mb = s.stream_margin_mb()?;
            let margin = margin_mb << 20;
            let ram_margin_mb = extra_flag(&s.extra, "--ram-margin").and_then(|x| x.parse::<usize>().ok()).unwrap_or(512);
            let max_ram_mb = extra_flag(&s.extra, "--max-ram").and_then(|x| x.parse::<usize>().ok()).unwrap_or(0);
            let ram_cap = memory::ram_cap((ram_margin_mb as u64) << 20, (max_ram_mb as u64) << 20);
            let min_chunk = s.chunk_values.iter().copied().min().unwrap_or(32).min(s.ctx).max(1);
            let fits = |res: usize, cfg: WeightStreamConfig| -> bool {
                let Ok(b) = GpuModel::stream_budget(&m, &*gpu, s.ctx, min_chunk, res, margin, cfg) else { return false };
                let Ok(req) = b.required_vram() else { return false };
                if req > free0 { return false; }
                if let Some(cap) = ram_cap {
                    let Ok(host) = b.total_host_bytes(m.ram_estimate(), gpu.name()) else { return false };
                    if u64::try_from(host).map_or(true, |h| h > cap) { return false; }
                }
                true
            };
            let base_cfg = stream_configs.first().copied().unwrap_or_else(WeightStreamConfig::sync);
            let max_sync = (0..=n_layer).rev().find(|&r| fits(r, base_cfg));
            let Some(max_sync_fit) = max_sync else {
                anyhow::bail!(
                    "dense streaming does not fit in free VRAM ({} MiB) even at 0 resident layers with --ctx {} and --chunk {min_chunk}; lower --ctx or --vram-margin",
                    free0 >> 20, s.ctx
                );
            };
            let max_async2_fit = stream_configs
                .iter()
                .find(|c| c.mode == WeightStreamMode::Async && c.buffers == 2)
                .and_then(|&cfg| (0..=max_sync_fit).rev().find(|&r| fits(r, cfg)));
            let mut grid = calibrate::resident_layer_grid(n_layer, max_sync_fit, max_async2_fit);
            // Stage C1: in auto-derived calibration (no explicit `--resident-layers`), prune avoidable
            // near-full streaming candidates using the unified `gpu_arena::DeviceBudget` coordinator when full
            // residency fits within the same complete VRAM while protecting any expert cache overhead.
            if grid.contains(&n_layer) {
                let mapped = rusting_strata::expert_cache::map_wanted(&m);
                let indirect = rusting_strata::expert_cache::ExpertAddressing::from_env()
                    == rusting_strata::expert_cache::ExpertAddressing::Indirect
                    && gpu.moe_indirect_supported();
                let experts = rusting_strata::expert_cache::ExpertCache::planned_budget_reservation(&m, 0, mapped, indirect)?;
                grid.retain(|&r| {
                    r == n_layer || !stream_configs.iter().all(|&cfg| {
                        GpuModel::coordinate_stream_budget(&m, &*gpu, s.ctx, min_chunk, r, margin, cfg, experts, free0)
                            .is_ok_and(|c| c.optimized.promoted_full_residency)
                    })
                });
            }
            grid
        };
        (stream_configs, resident_values)
    };

    let mut out = s.clone();
    out.dense_stream = true;
    out.stream_configs = stream_configs;
    out.resident_layers_values = resident_values;
    out.threads_values.clear();
    Ok(out)
}

/// Pure merge used by dense streaming calibration: writes `dense_stream` without overwriting non-streaming
/// top-level knobs (`chunk`, `mtp`, `short`, `threads`) or `spec`.
fn merge_dense_stream_calibration(
    mut old: serde_json::Value,
    dense_stream: &serde_json::Value,
    search: &serde_json::Value,
    workloads: &serde_json::Value,
    arch: &str,
    gpu: &str,
    bytes: u64,
) -> serde_json::Value {
    old["schema"] = json!(2);
    old["arch"] = json!(arch);
    old["gpu"] = json!(gpu);
    old["bytes"] = json!(bytes);
    old["dense_stream"] = dense_stream.clone();
    old["dense_stream_search"] = search.clone();
    if old.get("workloads").is_none() {
        old["workloads"] = workloads.clone();
    }
    old
}

fn write_dense_stream_calibration(
    s: &CalibSettings,
    result: &calibrate::SearchResult,
    workloads: &[Workload],
    arch: &str,
    backend: &str,
    gpu: &str,
) -> anyhow::Result<PathBuf> {
    let path = calibration_path(&s.model, backend, &s.device);
    std::fs::create_dir_all(path.parent().unwrap())?;
    let old: serde_json::Value = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    let best = &result.best;
    let first = best.measurements.first().cloned().unwrap_or_default();
    let res = s.resolve_resident_layers(&best.knobs).unwrap_or(0);
    let cfg = s.resolve_stream_config(&best.knobs).unwrap_or_default();
    let chunk = best.knobs.i("chunk").unwrap_or(32);
    let ds = json!({
        "resident_layers": res,
        "weight_stream": cfg.mode.as_str(),
        "buffers": cfg.buffers,
        "chunk": chunk,
        "short": 2,
        "ctx": s.ctx,
        "measured": {
            "prefill_tok_s": round1(first.prefill_tok_s),
            "decode_tok_s": round1(first.decode_tok_s),
        },
    });
    let search = json!({
        "samples_used": result.samples_used,
        "score": round1(result.best.score * 1000.0) / 1000.0,
        "stop_reason": result.stop_reason,
        "elapsed_ms": result.elapsed_ms,
        "seed": result.seed,
    });
    let wl = serde_json::to_value(workloads)?;
    let v = merge_dense_stream_calibration(old, &ds, &search, &wl, arch, gpu, std::fs::metadata(&s.model)?.len());
    std::fs::write(&path, serde_json::to_string_pretty(&v)?)?;
    write_report(s, result)?;
    Ok(path)
}

pub(super) fn baseline_knobs_for(space: &[KnobSpec], arch: &str, settings: &CalibSettings) -> Knobs {
    if settings.dense_stream_active() {
        calibrate::stream_baseline_knobs(space, &settings.stream_configs)
    } else {
        baseline_knobs(space, arch)
    }
}

pub(super) fn save_calibration(
    s: &CalibSettings, result: &calibrate::SearchResult, workloads: &[Workload],
    arch: &str, backend_name: &str, gpu: &str,
) -> anyhow::Result<PathBuf> {
    let res = s.resolve_resident_layers(&result.best.knobs).unwrap_or(0);
    let cfg = s.resolve_stream_config(&result.best.knobs).unwrap_or_default();
    let chunk = result.best.knobs.i("chunk").unwrap_or(32);
    say!("dense stream best: --resident-layers {res} --weight-stream {} --chunk {chunk} --short 2 (buffers={})", cfg.mode.as_str(), cfg.buffers);
    write_dense_stream_calibration(s, result, workloads, arch, backend_name, gpu)
}

impl Engine {
    fn stream_config_with(
        &self,
        cal: &serde_json::Value,
        capability: AsyncCopyCapability,
        buffers_env: Option<&str>,
        prefetch_env: Option<&str>,
    ) -> anyhow::Result<Option<WeightStreamConfig>> {
        if self.resident_layers.is_none() {
            anyhow::ensure!(self.weight_stream.is_none(), "--weight-stream requires --resident-layers N");
            return Ok(None);
        }
        Ok(Some(calibrated_dense_stream_config(cal, self.weight_stream, capability, buffers_env, prefetch_env)?))
    }

    /// Open the runner's devices and apply the ordinary-inference CPU fallback policy.
    pub(super) fn open_runner_backends(&mut self) -> anyhow::Result<Option<Vec<Box<dyn backend::Backend>>>> {
        self.loaded_stream_config = None;
        let open = || -> anyhow::Result<_> {
            let devices = backend::open_all(self.backend.as_deref(), &self.device)?;
            anyhow::ensure!(!devices.is_empty(), "no GPU devices were opened");
            Ok(devices)
        };
        let devices = match self.gpu.then(open).transpose() {
            Err(e) if self.cpu_fallback && self.resident_layers.is_none() => {
                say!("no GPU backend ({e:#}), running on the CPU");
                None
            }
            r => r?,
        };
        if self.resident_layers.is_some() {
            anyhow::ensure!(devices.is_some(), "--resident-layers requires a GPU backend (no CPU fallback)");
        }
        Ok(devices)
    }

    /// Resolve the mode against the actual backend before budgeting or loading any weights.
    pub(super) fn resolve_stream_load_config(&mut self, cal: &serde_json::Value, devices: &[Box<dyn backend::Backend>]) -> anyhow::Result<Option<WeightStreamConfig>> {
        let gpu = devices.first().context("--resident-layers requires a GPU backend (no CPU fallback)")?;
        self.loaded_stream_config = self.stream_config_with(
            cal, gpu.async_copy_capability(),
            std::env::var("STRATA_WEIGHT_BUFFERS").ok().as_deref(),
            std::env::var("STRATA_WEIGHT_PREFETCH").ok().as_deref(),
        )?;
        Ok(self.loaded_stream_config)
    }

    pub(super) fn validate_streaming_cli(&self) -> anyhow::Result<()> {
        if self.weight_stream.is_some() {
            self.stream_config_with(
                &serde_json::Value::Null, AsyncCopyCapability::Unsupported,
                std::env::var("STRATA_WEIGHT_BUFFERS").ok().as_deref(),
                std::env::var("STRATA_WEIGHT_PREFETCH").ok().as_deref(),
            )?;
        }
        let Some(res) = self.resident_layers else { return Ok(()); };
        anyhow::ensure!(self.gpu, "--resident-layers {res} requires --gpu (no CPU execution of streamed dense layers)");
        anyhow::ensure!(self.rpc.is_empty(), "--resident-layers does not support --rpc");
        anyhow::ensure!(self.split.is_none(), "--resident-layers does not support --split");
        anyhow::ensure!(self.device.len() == 1, "--resident-layers requires a single GPU (--device)");
        anyhow::ensure!(self.parallel <= 1, "--resident-layers does not support --parallel > 1");
        anyhow::ensure!(!self.arena, "--resident-layers does not support --arena");
        anyhow::ensure!(self.chunk != Some(ChunkArg::Dynamic), "--resident-layers requires a fixed --chunk, not dynamic");
        anyhow::ensure!(self.lora.is_empty(), "--resident-layers does not support --lora");
        anyhow::ensure!(self.draft_model.is_none(), "--resident-layers does not support --draft-model");
        anyhow::ensure!(self.mtp_model.is_none(), "--resident-layers does not support --mtp-model");
        anyhow::ensure!(self.mtp.is_none_or(|n| n == 0), "--resident-layers requires --mtp 0 (speculative drafting is unsupported)");
        anyhow::ensure!(self.spec_type.eq_ignore_ascii_case("none"), "--resident-layers requires --spec-type none");
        anyhow::ensure!(self.prompt_cache.is_none(), "--resident-layers does not support --prompt-cache");
        let (k, v) = effective_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
        anyhow::ensure!(k == v && matches!(k.as_str(), "f16" | "q8" | "q4" | "q2"), "--resident-layers requires matching f16 K and V caches, or matching q8, q4, or q2 K and V for MoE (got K={k}, V={v})");
        Ok(())
    }

    pub(super) fn validate_streaming_model(&self, g: &Gguf) -> anyhow::Result<()> {
        if self.resident_layers.is_some() {
            let (k, _) = effective_kv(&self.kv, self.k.as_deref(), self.v.as_deref())?;
            if matches!(k.as_str(), "q8" | "q4" | "q2") {
                anyhow::ensure!(rusting_strata::config::ModelConfig::from_gguf(g)?.is_moe(),
                    "--resident-layers with --kv {k} currently supports MoE models in the main engine only");
            }
        }
        if let Some(res) = self.resident_layers
            && let Some(arch) = g.get("general.architecture").ok().and_then(|v| v.as_str())
            && rusting_strata::config::OWN_ARCHS.contains(&arch)
        {
            anyhow::bail!("--resident-layers {res} is not supported for '{arch}' models");
        }
        Ok(())
    }

    pub(super) fn load_streaming<'a>(
        &mut self, m: &'a Model<'a>, devices: Vec<Box<dyn backend::Backend>>, margin: usize, k: usize,
        res: usize, cfg: WeightStreamConfig,
    ) -> anyhow::Result<GpuModel<'a>> {
        if let Some(cap) = self.ram_cap() {
            let budget = GpuModel::stream_budget(m, &*devices[0], self.ctx, self.chunk(), res, margin, cfg)?;
            let used = u64::try_from(budget.total_host_bytes(m.ram_estimate(), devices[0].name())?)?;
            let fitted = stream_cache_ram_with_cap(self.cache_ram, cap, used)?;
            if self.cache_ram > fitted {
                say!("RAM cap: clamping --cache-ram from {} MB to {} MB", self.cache_ram, fitted);
                self.cache_ram = fitted;
            }
        }
        GpuModel::load_with_stream_config(
            m,
            devices.into_iter().next().unwrap(),
            self.ctx,
            self.chunk(),
            margin,
            k,
            res,
            cfg,
            self.ram_cap(),
        )
    }

    pub(super) fn log_streaming_model(&self, g: &GpuModel<'_>, n_layer: usize, stream_cfg: Option<WeightStreamConfig>) {
        if let Some(st) = g.stream_stats() {
            let slot_caps_mib: Vec<String> = st.staging_slot_capacities
                [..st.buffers.min(st.staging_slot_capacities.len())]
                .iter()
                .map(|&b| format!("{:.2}", b as f64 / 1048576.0))
                .collect();
            say!(
                "dense streaming: {}/{} layers resident (--resident-layers {}, --weight-stream {}, buffers={}, prefetch={}, capability={}, copy_queue_overlap={}, staging={:.2} MiB [slots {} MiB, max {:.2} MiB], host_slab={:.2} MiB, host_pinned={} [{:.2} MiB])",
                st.resident_layers,
                st.total_layers,
                st.resident_layers,
                st.mode.as_str(),
                st.buffers,
                st.prefetch,
                st.capability.as_str(),
                st.copy_queue_overlap,
                st.staging_total_bytes as f64 / 1048576.0,
                slot_caps_mib.join(" + "),
                st.staging_slot_bytes as f64 / 1048576.0,
                st.host_slab_bytes as f64 / 1048576.0,
                st.host_pinned,
                st.pinned_host_bytes as f64 / 1048576.0,
            );
        } else if let Some(res) = self.resident_layers {
            let cfg = stream_cfg.unwrap_or_default();
            say!(
                "dense streaming: {res}/{} layers resident (--resident-layers {res}, --weight-stream {}, buffers={}, prefetch={}, capability={}, 0 streamed layers)",
                n_layer,
                cfg.mode.as_str(),
                cfg.buffers,
                cfg.prefetch,
                g.gpu.async_copy_capability().as_str(),
            );
        }
    }

    pub(super) fn apply_stream_calibration(&mut self, v: &serde_json::Value, n_layer: usize) -> Option<(bool, bool, usize)> {
        let resident = self.resident_layers?;
        let ds = v["dense_stream"].as_object();
        let ds_chunk = ds.and_then(|d| d.get("chunk")).and_then(|x| x.as_u64()).map(|x| x as usize);
        let ds_short = ds.and_then(|d| d.get("short")).and_then(|x| x.as_u64()).map(|x| x as usize);
        self.chunk.get_or_insert_with(|| ChunkArg::Fixed(ds_chunk.unwrap_or(4096)));
        let short = self.short.unwrap_or_else(|| ds_short.unwrap_or(if resident < n_layer { 2 } else { 32 }));
        Some((ds_chunk.is_some(), ds_short.is_some(), short))
    }
}

impl CalibSettings {
    pub(super) fn apply_cli_search_options(
        &mut self,
        setup: &CalibSetup,
        dense_stream: bool,
        resident_layers_values: Option<Vec<usize>>,
        chunk_values: Option<Vec<usize>>,
    ) -> anyhow::Result<()> {
        anyhow::ensure!(
            setup.resident_layers.is_none() || resident_layers_values.is_none(),
            "use either --resident-layers N or --resident-layers-values A,B,C, not both"
        );
        self.dense_stream = dense_stream || setup.resident_layers.is_some() || resident_layers_values.is_some() || setup.weight_stream.is_some();
        self.resident_layers = setup.resident_layers;
        self.resident_layers_values = resident_layers_values.unwrap_or_default();
        self.weight_stream = setup.weight_stream;
        if let Some(v) = chunk_values {
            self.chunk_values = v;
        } else if self.dense_stream {
            self.chunk_values = vec![32, 64, 128, 256, 512];
        }
        self.threads_values = if self.dense_stream { vec![] } else { threads_to_search(setup.threads, physical_cores()) };
        Ok(())
    }

    // Match Engine::margin_spec without turning an omitted margin into an explicit allocation floor.
    fn stream_margin_mb(&self) -> anyhow::Result<usize> {
        if self.vram_margin.is_empty() { return Ok(512); }
        Ok(vram_margins(&self.vram_margin, &self.device)?[0])
    }

    pub(super) fn dense_stream_active(&self) -> bool {
        self.dense_stream
            || self.resident_layers.is_some()
            || !self.resident_layers_values.is_empty()
            || self.weight_stream.is_some()
            || !self.stream_configs.is_empty()
    }

    fn resolve_resident_layers(&self, knobs: &Knobs) -> Option<usize> {
        if !self.dense_stream_active() { return None; }
        knobs.i("resident_layers")
            .or(self.resident_layers)
            .or_else(|| self.resident_layers_values.first().copied())
    }

    fn resolve_stream_config(&self, knobs: &Knobs) -> Option<WeightStreamConfig> {
        if !self.dense_stream_active() { return None; }
        if !self.stream_configs.is_empty() {
            let idx = knobs.i("stream_cfg").unwrap_or(0).min(self.stream_configs.len() - 1);
            return Some(self.stream_configs[idx]);
        }
        Some(match self.weight_stream {
            Some(WeightStreamMode::Async) => WeightStreamConfig::async_double(),
            _ => WeightStreamConfig::sync(),
        })
    }

    pub(super) fn add_search_knobs(&self, space: &mut Vec<KnobSpec>) {
        if self.resident_layers_values.len() > 1 {
            space.push(KnobSpec::new("resident_layers", self.resident_layers_values.iter().map(|&r| r as f64), true));
        }
        if self.stream_configs.len() > 1 {
            space.push(KnobSpec::new("stream_cfg", (0..self.stream_configs.len()).map(|i| i as f64), true));
        }
    }

    pub(super) fn apply_serve_stream_options(&mut self, engine: &Engine) {
        if engine.resident_layers.is_some() {
            self.dense_stream = true;
            self.resident_layers = engine.resident_layers;
            self.weight_stream = engine.weight_stream;
            self.chunk_values = vec![32, 64, 128, 256, 512];
            self.pp = vec![512.min(engine.ctx.saturating_sub(self.tg)).max(1)];
        }
    }

    pub(super) fn knob_values_label(&self, k: &KnobSpec) -> String {
        if k.name == "stream_cfg" {
            k.values.iter().filter_map(|&v| self.stream_configs.get(v.round() as usize).map(|&c| stream_config_label(c))).collect::<Vec<_>>().join(",")
        } else {
            k.values.iter().map(|v| format!("{v:.0}")).collect::<Vec<_>>().join(",")
        }
    }

    pub(super) fn log_fixed_stream_settings(&self) {
        if self.dense_stream_active() {
            if let Some(res) = self.resident_layers { say!("  resident_layers fixed: {res}"); }
            if self.stream_configs.len() == 1 { say!("  stream_cfg fixed: {}", stream_config_label(self.stream_configs[0])); }
        }
    }

    pub(super) fn stream_preset_keys(&self, k: &Knobs) -> Vec<(&'static str, String)> {
        let res = self.resolve_resident_layers(k).unwrap_or(0);
        let cfg = self.resolve_stream_config(k).unwrap_or_default();
        let chunk = k.i("chunk").unwrap_or(32);
        vec![
            ("resident-layers", res.to_string()),
            ("weight-stream", cfg.mode.as_str().to_string()),
            ("chunk", chunk.to_string()),
            ("short", "2".to_string()),
        ]
    }

    pub(super) fn append_stream_bench_args(&self, knobs: &Knobs, args: &mut Vec<std::ffi::OsString>) {
        if let Some(res) = self.resolve_resident_layers(knobs) {
            args.extend(["--resident-layers".into(), res.to_string().into()]);
        }
        if let Some(cfg) = self.resolve_stream_config(knobs) {
            args.extend(["--weight-stream".into(), cfg.mode.as_str().into()]);
        }
    }

    pub(super) fn set_stream_bench_env(&self, knobs: &Knobs, c: &mut Command) {
        if let Some(cfg) = self.resolve_stream_config(knobs) {
            c.env("STRATA_WEIGHT_BUFFERS", cfg.buffers.to_string());
            c.env("STRATA_WEIGHT_PREFETCH", cfg.prefetch.to_string());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Cli, Cmd, bench_sample_args, build_space, serve_calib_settings};
    use clap::Parser;
    use std::path::Path;

    #[test]
    fn runner_backend_selection_handles_empty_and_unavailable_devices() {
        let Cmd::Generate { mut engine, .. } = Cli::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu",
        ]).unwrap().cmd.unwrap() else { unreachable!() };

        for (devices, backend, expected) in [
            (vec![], None, "no GPU devices were opened"),
            (vec![0], Some("missing"), "unknown backend"),
        ] {
            engine.device = devices;
            engine.backend = backend.map(str::to_owned);
            engine.resident_layers = None;
            engine.cpu_fallback = true;
            engine.loaded_stream_config = Some(WeightStreamConfig::async_single());
            assert!(engine.open_runner_backends().unwrap().is_none());
            assert!(engine.loaded_stream_config.is_none());

            engine.cpu_fallback = false;
            assert!(engine.open_runner_backends().err().unwrap().to_string().contains(expected));
            engine.cpu_fallback = true;
            engine.resident_layers = Some(1);
            assert!(engine.open_runner_backends().err().unwrap().to_string().contains(expected));
        }

        engine.gpu = false;
        assert!(engine.open_runner_backends().err().unwrap().to_string().contains("requires a GPU backend"));
        engine.resident_layers = None;
        engine.loaded_stream_config = Some(WeightStreamConfig::sync());
        assert!(engine.open_runner_backends().unwrap().is_none());
        assert!(engine.loaded_stream_config.is_none());
    }

    #[test]
    fn resident_layers_flag_parses_and_rejects_incompatible_options() {
        for args in [
            vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--mtp", "0", "--resident-layers", "12"],
            vec!["rustingstrata", "chat", "--model", "m.gguf", "--gpu", "--mtp", "0", "--resident-layers", "12"],
            vec!["rustingstrata", "bench", "--model", "m.gguf", "--gpu", "--mtp", "0", "--resident-layers", "12"],
            vec!["rustingstrata", "score", "--model", "m.gguf", "--input", "in.json", "--gpu", "--mtp", "0", "--resident-layers", "12"],
            vec!["rustingstrata", "perplexity", "--model", "m.gguf", "--file", "in.txt", "--gpu", "--mtp", "0", "--resident-layers", "12"],
            vec!["rustingstrata", "serve", "--gpu", "--mtp", "0", "--resident-layers", "12"],
            vec!["rustingstrata", "bench", "--model", "m.gguf", "--gpu", "--resident-layers", "12", "--kv", "q2"],
            vec!["rustingstrata", "bench", "--model", "m.gguf", "--gpu", "--resident-layers", "12", "--kv", "q4"],
            vec!["rustingstrata", "bench", "--model", "m.gguf", "--gpu", "--resident-layers", "12", "--kv", "q8"],
        ] {
            let cmd = Cli::try_parse_from(args).unwrap().cmd.unwrap();
            let engine = match &cmd {
                Cmd::Generate { engine, .. }
                | Cmd::Chat { engine, .. }
                | Cmd::Bench { engine, .. }
                | Cmd::Score { engine, .. }
                | Cmd::Perplexity { engine, .. }
                | Cmd::Serve { engine, .. } => engine,
                _ => unreachable!(),
            };
            assert_eq!(engine.resident_layers, Some(12));
            engine.validate_streaming_cli().unwrap();
        }

        for (bad_args, needle) in [
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--resident-layers", "12"], "--gpu"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--arena"], "--arena"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--rpc", "127.0.0.1:50052"], "--rpc"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--device", "0,1"], "single GPU"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--split", "100"], "--split"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--chunk", "dynamic"], "fixed --chunk"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--mtp", "1"], "--mtp 0"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--spec-type", "ngram"], "--spec-type none"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--lora", "a.gguf:1.0"], "--lora"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--draft-model", "d.gguf"], "--draft-model"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--mtp-model", "m.gguf"], "--mtp-model"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--prompt-cache", "c.stratapc"], "--prompt-cache"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--kv", "q5"], "f16 K and V"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--kv", "f16-q8"], "V=q8"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--k", "q8"], "K=q8"),
            (vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--v", "q4"], "V=q4"),
        ] {
            let Cmd::Generate { engine, .. } = Cli::try_parse_from(bad_args).unwrap().cmd.unwrap() else { unreachable!() };
            let msg = engine.validate_streaming_cli().unwrap_err().to_string();
            assert!(msg.contains(needle), "expected {needle} in {msg}");
        }

        // Serve --parallel > 1 rejected via run validation check
        let Cmd::Serve { host, mut engine, .. } = Cli::try_parse_from([
            "rustingstrata", "serve", "--gpu", "--parallel", "2", "--resident-layers", "12",
        ]).unwrap().cmd.unwrap() else { unreachable!() };
        engine.parallel = host.parallel;
        assert!(engine.validate_streaming_cli().unwrap_err().to_string().contains("--parallel > 1"));

        let Cmd::Serve { engine, .. } = Cli::try_parse_from([
            "rustingstrata", "serve", "--gpu", "--resident-layers", "12",
        ]).unwrap().cmd.unwrap() else { unreachable!() };
        engine.with(&serde_json::json!({"kv": "q8"})).unwrap().validate_streaming_cli().unwrap();
        assert!(engine.with(&serde_json::json!({"kv": "q5"})).unwrap().validate_streaming_cli().unwrap_err().to_string().contains("f16 K and V"));

        // Architecture-level OWN_ARCHS rejection via open_model_with_defer
        let Cmd::Generate { mut engine, .. } = Cli::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--mtp", "0", "--resident-layers", "4",
        ]).unwrap().cmd.unwrap() else { unreachable!() };
        let own_path = std::env::temp_dir().join(format!("strata_stream_own_arch_{}.gguf", std::process::id()));
        let mut gguf = Vec::new();
        gguf.extend_from_slice(b"GGUF");
        gguf.extend_from_slice(&3u32.to_le_bytes());
        gguf.extend_from_slice(&0u64.to_le_bytes());
        gguf.extend_from_slice(&1u64.to_le_bytes());
        let k = b"general.architecture";
        gguf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        gguf.extend_from_slice(k);
        gguf.extend_from_slice(&8u32.to_le_bytes());
        let v = b"gemma4";
        gguf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        gguf.extend_from_slice(v);
        gguf.resize(gguf.len().next_multiple_of(32), 0);
        std::fs::write(&own_path, &gguf).unwrap();
        let err = engine.open_model_with_defer(&own_path, true).err().unwrap().to_string();
        let _ = std::fs::remove_file(&own_path);
        assert!(err.contains("is not supported for 'gemma4' models"), "{err}");
    }

    #[test]
    fn streamed_cache_respects_combined_host_cap() {
        let mib = 1u64 << 20;
        assert_eq!(stream_cache_ram_with_cap(512, 900 * mib, 700 * mib).unwrap(), 200);
        assert_eq!(stream_cache_ram_with_cap(512, 900 * mib + 700_000, 700 * mib).unwrap(), 200);
        assert_eq!(stream_cache_ram_with_cap(128, 900 * mib, 700 * mib).unwrap(), 128);
        assert_eq!(stream_cache_ram_with_cap(512, 700 * mib, 700 * mib).unwrap(), 0);
        assert!(stream_cache_ram_with_cap(0, 700 * mib - 1, 700 * mib).unwrap_err().to_string().contains("RAM cap"));
    }

    #[test]
    fn weight_stream_flag_env_and_bench_json() {
        use rusting_strata::backend::AsyncCopyCapability;
        use rusting_strata::gpu_model::{DenseStreamStats, WeightStreamConfig, WeightStreamMode};

        // 1. --weight-stream parses across subcommands with --resident-layers.
        for mode_str in ["sync", "async"] {
            let expected = WeightStreamMode::parse(mode_str).unwrap();
            for args in [
                vec!["rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--mtp", "0", "--resident-layers", "12", "--weight-stream", mode_str],
                vec!["rustingstrata", "bench", "--model", "m.gguf", "--gpu", "--mtp", "0", "--resident-layers", "12", "--weight-stream", mode_str],
                vec!["rustingstrata", "score", "--model", "m.gguf", "--input", "in.json", "--gpu", "--mtp", "0", "--resident-layers", "12", "--weight-stream", mode_str],
                vec!["rustingstrata", "perplexity", "--model", "m.gguf", "--file", "in.txt", "--gpu", "--mtp", "0", "--resident-layers", "12", "--weight-stream", mode_str],
                vec!["rustingstrata", "serve", "--gpu", "--mtp", "0", "--resident-layers", "12", "--weight-stream", mode_str],
            ] {
                let cmd = Cli::try_parse_from(args).unwrap().cmd.unwrap();
                let engine = match &cmd {
                    Cmd::Generate { engine, .. }
                    | Cmd::Bench { engine, .. }
                    | Cmd::Score { engine, .. }
                    | Cmd::Perplexity { engine, .. }
                    | Cmd::Serve { engine, .. } => engine,
                    _ => unreachable!(),
                };
                assert_eq!(engine.weight_stream, Some(expected));
                engine.validate_streaming_cli().unwrap();
            }
        }

        // 2. Invalid --weight-stream argument value rejected at parse time.
        assert!(Cli::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--weight-stream", "turbo"
        ]).is_err());

        // 3. --weight-stream without --resident-layers must be rejected.
        for mode_str in ["sync", "async"] {
            let Cmd::Generate { engine, .. } = Cli::try_parse_from([
                "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--weight-stream", mode_str,
            ]).unwrap().cmd.unwrap() else { unreachable!() };
            let msg = engine.validate_streaming_cli().unwrap_err().to_string();
            assert!(msg.contains("--weight-stream requires --resident-layers"), "{msg}");
        }

        // 4. An omitted mode uses one async slot on supported GPUs and sync elsewhere.
        let Cmd::Generate { engine: def_engine, .. } = Cli::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12",
        ]).unwrap().cmd.unwrap() else { unreachable!() };
        let cap = AsyncCopyCapability::DedicatedCopyQueue;
        let no_cal = &serde_json::Value::Null;
        assert_eq!(def_engine.stream_config_with(no_cal, cap, None, None).unwrap(), Some(WeightStreamConfig::async_single()));
        assert_eq!(def_engine.stream_config_with(no_cal, AsyncCopyCapability::SingleQueueGpuAsync, None, None).unwrap(), Some(WeightStreamConfig::async_single()));
        assert_eq!(def_engine.stream_config_with(no_cal, AsyncCopyCapability::Unsupported, None, None).unwrap(), Some(WeightStreamConfig::sync()));
        assert_eq!(def_engine.stream_config_with(no_cal, cap, Some("2"), None).unwrap(), Some(WeightStreamConfig::async_double()));
        let mut ordinary = def_engine.clone();
        ordinary.resident_layers = None;
        assert_eq!(ordinary.stream_config_with(no_cal, cap, Some("invalid"), None).unwrap(), None);
        let sync_engine = def_engine.with(&serde_json::json!({"weight_stream": "sync"})).unwrap();
        assert_eq!(sync_engine.stream_config_with(no_cal, cap, None, None).unwrap(), Some(WeightStreamConfig::sync()));
        assert_eq!(sync_engine.stream_config_with(no_cal, cap, Some("1"), Some("0")).unwrap(), Some(WeightStreamConfig::sync()));
        assert!(sync_engine.stream_config_with(no_cal, cap, Some("2"), Some("0")).unwrap_err().to_string().contains("STRATA_WEIGHT_BUFFERS=1"));
        assert!(sync_engine.stream_config_with(no_cal, cap, Some("1"), Some("1")).unwrap_err().to_string().contains("requires STRATA_WEIGHT_PREFETCH=0"));

        // 5. Async single-buffer, double-buffer, and invalid env rejection.
        let Cmd::Generate { engine: async_engine, .. } = Cli::try_parse_from([
            "rustingstrata", "generate", "--model", "m.gguf", "--prompt", "hi", "--gpu", "--resident-layers", "12", "--weight-stream", "async",
        ]).unwrap().cmd.unwrap() else { unreachable!() };
        assert_eq!(async_engine.stream_config_with(no_cal, cap, None, None).unwrap(), Some(WeightStreamConfig::async_double()));
        assert_eq!(async_engine.stream_config_with(no_cal, cap, Some("1"), Some("0")).unwrap(), Some(WeightStreamConfig::async_single()));
        assert_eq!(async_engine.stream_config_with(no_cal, cap, Some("2"), Some("0")).unwrap(), Some(WeightStreamConfig::async_double()));
        assert!(async_engine.stream_config_with(no_cal, cap, Some("0"), Some("0")).is_err());
        assert!(async_engine.stream_config_with(no_cal, cap, Some("3"), Some("0")).is_err());
        assert_eq!(async_engine.stream_config_with(no_cal, cap, Some("2"), Some("1")).unwrap(), Some(WeightStreamConfig::async_double_prefetch()));
        assert!(async_engine.stream_config_with(no_cal, cap, Some("1"), Some("1")).is_err());
        assert!(async_engine.stream_config_with(no_cal, cap, Some("2"), Some("2")).is_err());

        // 6. /api/load JSON support for weight_stream.
        let Cmd::Serve { engine: srv, .. } = Cli::try_parse_from([
            "rustingstrata", "serve", "--gpu", "--resident-layers", "12",
        ]).unwrap().cmd.unwrap() else { unreachable!() };
        let srv_async = srv.with(&serde_json::json!({"weight_stream": "async", "ple_rows": "disk"})).unwrap();
        assert_eq!(srv_async.weight_stream, Some(WeightStreamMode::Async));
        assert_eq!(srv_async.ple_rows().unwrap(), rusting_strata::gguf::PleRows::Disk);
        srv_async.validate_streaming_cli().unwrap();
        assert!(srv.with(&serde_json::json!({"weight_stream": "invalid"})).is_err());

        // 7. Benchmark JSON reports effective configuration and telemetry cleanly.
        let sample_stats = DenseStreamStats {
            resident_layers: 12,
            total_layers: 32,
            mode: WeightStreamMode::Async,
            buffers: 2,
            prefetch: 0,
            capability: AsyncCopyCapability::DedicatedCopyQueue,
            copy_queue_overlap: true,
            staging_slot_bytes: 62_555_136,
            staging_total_bytes: 104_498_176,
            staging_slot_capacities: [62_555_136, 41_943_040],
            packed_host_bytes: 1_233_400_000,
            host_slab_bytes: 1_233_403_904,
            host_pinned: true,
            pinned_host_bytes: 1_233_403_904,
            htod_bytes: 2_466_800_000,
            htod_transfers: 40,
            per_layer_host_syncs: 0,
            consumed_waits: 36,
            ready_waits: 40,
            slot_transfers: [20, 20],
            overlap_opportunities: 38,
            ping_pong_switches: 38,
            transfer_submit_ns: 12_500_000,
            sync_wait_ns: 3_200_000,
            layer_compute_dispatch_ns: 45_000_000,
            op_wall_ns: 60_000_000,
            device_op_ns: 55_000_000,
            device_op_samples: 2,
            measured_rss_bytes: Some(2_000_000_000),
            measured_hwm_bytes: Some(2_100_000_000),
        };
        let j = dense_stream_bench_json(
            Some(sample_stats),
            12,
            32,
            WeightStreamConfig::async_double(),
            AsyncCopyCapability::DedicatedCopyQueue,
        );
        assert_eq!(j["active"], true);
        assert_eq!(j["mode"], "async");
        assert_eq!(j["buffers"], 2);
        assert_eq!(j["prefetch"], 0);
        assert_eq!(j["async_capability"], "dedicated_copy_queue");
        assert_eq!(j["copy_queue_overlap"], true);
        assert_eq!(j["per_layer_host_syncs"], 0);
        assert_eq!(j["staging_slot_bytes"], 62_555_136);
        assert_eq!(j["staging_bytes"], 104_498_176);
        assert_eq!(j["staging_slot_capacities"], serde_json::json!([62_555_136, 41_943_040]));
        assert_eq!(j["slot_transfers"], serde_json::json!([20, 20]));
        assert_eq!(j["overlap_opportunities"], 38);
    }

    #[test]
    fn dense_stream_margin_defaults_only_when_omitted() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        assert_eq!(s.stream_margin_mb().unwrap(), 512);
        s.vram_margin = vec!["0".into()];
        assert_eq!(s.stream_margin_mb().unwrap(), 0);
        s.vram_margin = vec!["0:400".into()];
        assert_eq!(s.stream_margin_mb().unwrap(), 400);
        s.vram_margin = vec!["1:400".into()];
        assert!(s.stream_margin_mb().is_err());
    }

    #[test]
    fn calibrate_parses_dense_streaming_flags() {
        let cli = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf",
            "--dense-stream", "--weight-stream", "async", "--resident-layers-values", "0,6,12",
        ]).unwrap();
        let Some(Cmd::Calibrate { dense_stream, resident_layers_values, setup, .. }) = cli.cmd else {
            panic!("expected calibrate");
        };
        assert!(dense_stream);
        assert_eq!(resident_layers_values, Some(vec![0, 6, 12]));
        assert_eq!(setup.resident_layers, None);
        assert_eq!(setup.weight_stream, Some(WeightStreamMode::Async));

        let cli2 = Cli::try_parse_from([
            "rustingstrata", "calibrate", "--model", "m.gguf", "--resident-layers", "12",
        ]).unwrap();
        let Some(Cmd::Calibrate { dense_stream, resident_layers_values, setup, .. }) = cli2.cmd else {
            panic!("expected calibrate");
        };
        assert!(!dense_stream);
        assert_eq!(resident_layers_values, None);
        assert_eq!(setup.resident_layers, Some(12));
        // `CalibSetup::args()` does not emit --resident-layers or --weight-stream so bench_sample_args never duplicates them.
        assert!(!setup.args().iter().any(|a| a == "--resident-layers" || a == "--weight-stream"));
    }

    #[test]
    fn dense_stream_space_baseline_and_bench_args() {
        let mut s = CalibSettings::new(PathBuf::from("m.gguf"));
        s.dense_stream = true;
        s.ctx = 256;
        s.pp = vec![128];
        s.tg = 64;
        s.extra = vec!["--ple-rows".into(), "disk".into()];
        s.chunk_values = vec![32, 64, 128, 256, 512];
        s.resident_layers_values = vec![0, 6, 12];
        s.stream_configs = vec![
            WeightStreamConfig::sync(),
            WeightStreamConfig::async_single(),
            WeightStreamConfig::async_double(),
        ];

        let space = build_space("qwen3", &s, true);
        let names: Vec<&str> = space.iter().map(|k| k.name.as_str()).collect();
        assert_eq!(names, vec!["chunk", "resident_layers", "stream_cfg"]);
        assert_eq!(space[0].values, vec![32.0, 64.0, 128.0]); // 256 and 512 dropped (> max pp 128)
        assert!(!space[0].reload);
        assert!(space[1].reload);
        assert!(space[2].reload);

        let base = baseline_knobs_for(&space, "qwen3", &s);
        assert_eq!(base.i("chunk"), Some(32));
        assert_eq!(base.i("resident_layers"), Some(12));
        assert_eq!(base.i("stream_cfg"), Some(0)); // sync

        let mut cand = base.clone();
        cand.set("chunk", 64.0);
        cand.set("resident_layers", 6.0);
        cand.set("stream_cfg", 2.0); // async-2
        let args: Vec<String> = bench_sample_args(&s, &cand, &[128], 2, Path::new("out.json"), None)
            .into_iter().map(|a| a.to_string_lossy().into_owned()).collect();
        let val = |flag: &str| args.windows(2).find(|w| w[0] == flag).map(|w| w[1].as_str());
        assert_eq!(val("--chunk"), Some("64"));
        assert_eq!(val("--mtp"), Some("0"));
        assert_eq!(val("--short"), Some("2"));
        assert_eq!(val("--resident-layers"), Some("6"));
        assert_eq!(val("--weight-stream"), Some("async"));
        assert_eq!(val("--ple-rows"), Some("disk"));
        assert_eq!(s.resolve_stream_config(&cand), Some(WeightStreamConfig::async_double()));
    }

    #[test]
    fn dense_stream_calibration_merge_and_load_preserve_existing_knobs() {
        let old = serde_json::json!({
            "schema": 2,
            "chunk": 4096,
            "mtp": 2,
            "short": 32,
            "spec": {"prose": {"spec_type": "ngram-simple"}}
        });
        let ds = serde_json::json!({
            "resident_layers": 12,
            "weight_stream": "async",
            "buffers": 2,
            "chunk": 64,
            "short": 2,
        });
        let merged = merge_dense_stream_calibration(
            old,
            &ds,
            &serde_json::json!({"samples_used": 10, "score": 2.1}),
            &serde_json::json!([{"pp": 128, "tg": 64, "task": "prose"}]),
            "qwen3",
            "GTX 1050",
            12345,
        );
        // Existing non-streaming knobs and spec section stay intact.
        assert_eq!(merged["chunk"], 4096);
        assert_eq!(merged["mtp"], 2);
        assert_eq!(merged["spec"]["prose"]["spec_type"], "ngram-simple");
        assert_eq!(merged["dense_stream"]["resident_layers"], 12);
        assert_eq!(merged["dense_stream"]["chunk"], 64);

        // Loader picks up calibrated async-2 when no CLI/env overrides are given.
        assert_eq!(
            calibrated_dense_stream_config(&merged, None, AsyncCopyCapability::DedicatedCopyQueue, None, None).unwrap(),
            WeightStreamConfig::async_double()
        );
        // Explicit env STRATA_WEIGHT_BUFFERS=1 overrides calibrated buffers=2.
        assert_eq!(
            calibrated_dense_stream_config(&merged, None, AsyncCopyCapability::DedicatedCopyQueue, Some("1"), None).unwrap(),
            WeightStreamConfig::async_single()
        );
        // Explicit CLI --weight-stream sync ignores incompatible calibrated buffers=2 cleanly.
        assert_eq!(
            calibrated_dense_stream_config(&merged, Some(WeightStreamMode::Sync), AsyncCopyCapability::DedicatedCopyQueue, None, None).unwrap(),
            WeightStreamConfig::sync()
        );
    }

    #[test]
    fn serve_calib_settings_forwards_dense_stream_options() {
        let Cli { cmd: Some(Cmd::Serve { engine, .. }), .. } = Cli::try_parse_from([
            "rustingstrata", "serve", "--gpu", "--ctx", "256", "--resident-layers", "12", "--weight-stream", "async",
        ]).unwrap() else { panic!("expected serve") };
        let s = serve_calib_settings(Path::new("m.gguf"), &engine, &[256]);
        assert!(s.dense_stream_active());
        assert_eq!(s.resident_layers, Some(12));
        assert_eq!(s.weight_stream, Some(WeightStreamMode::Async));
        assert_eq!(s.chunk_values, vec![32, 64, 128, 256, 512]);
        assert_eq!(s.pp, vec![192]); // 256 - 64 = 192 fits ctx
    }
}
