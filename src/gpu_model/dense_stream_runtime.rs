use super::{GpuModel, WeightStreamConfig, WeightStreamMode};
use super::dense_stream::{self, DensePlacementPlan, DenseStream, DenseStreamLayout, SlotState, StreamHealth};
#[cfg(test)]
use super::StreamFault;
use crate::backend::{Backend, GpuTensor};
use crate::expert_cache::ExpertCache;
use crate::model::Model;
use anyhow::{Context, bail, ensure};
use std::collections::HashMap;

pub(super) fn initialize(
    m: &Model<'_>,
    gpu: &dyn Backend,
    stream_layout: Option<(DenseStreamLayout, WeightStreamConfig)>,
) -> anyhow::Result<(Option<DenseStream>, HashMap<(usize, &'static str), GpuTensor>)> {
    let Some((layout, cfg)) = stream_layout.filter(|(layout, _)| layout.has_streamed_layers()) else {
        return Ok((None, HashMap::new()));
    };
    let (stream, tensors) = dense_stream::build_dense_stream(m, gpu, layout, cfg)?;
    if cfg.mode == WeightStreamMode::Async { gpu.enable_stream_copy(); }
    Ok((Some(stream), tensors))
}

impl<'a> GpuModel<'a> {
    /// Single-device load that coordinates dense streaming promotion with the shared `gpu_arena::DeviceBudget`
    /// contract before allocating weights or staging buffers, promoting to the upstream fully-resident dense
    /// path when `coordinate_dense_and_expert_budget` proves full residency fits while protecting `expert_cache_bytes`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_promoted_stream_config(
        m: &'a Model<'a>,
        gpu: Box<dyn Backend>,
        ctx: usize,
        chunk: usize,
        vram_margin: usize,
        k: usize,
        resident_layers: usize,
        stream_config: WeightStreamConfig,
        host_cap: Option<u64>,
        expert_cache_bytes: usize,
    ) -> anyhow::Result<GpuModel<'a>> {
        dense_stream::validate_resident_layers(m, resident_layers)?;
        let effective_res = if resident_layers < m.cfg.n_layer {
            let experts = Self::planned_expert_reservation(m, &*gpu, expert_cache_bytes)?;
            let base_eval = dense_stream::evaluate_placement(
                m,
                &*gpu,
                ctx,
                chunk,
                vram_margin,
                stream_config,
                DensePlacementPlan::prefix(m, resident_layers)?,
                experts.effective_protected_bytes()?,
            )?;
            let cap = gpu
                .mem_info()
                .ok()
                .map(|(free, _)| free)
                .filter(|&free| free >= base_eval.total_vram_bytes)
                .unwrap_or(base_eval.total_vram_bytes);
            let coord = dense_stream::coordinate_dense_and_expert_budget(
                m,
                &*gpu,
                ctx,
                chunk,
                resident_layers,
                vram_margin,
                stream_config,
                experts,
                cap,
            )?;
            if coord.optimized.promoted_full_residency {
                crate::say!(
                    "dense streaming: promoted {resident_layers}/{} -> {}/{} fully resident (complete VRAM {:.1} MiB <= {:.1} MiB, eliminated {:.1} MiB staging, experts protected {:.1} MiB)",
                    m.cfg.n_layer,
                    m.cfg.n_layer,
                    m.cfg.n_layer,
                    coord.optimized.selected.total_vram_bytes as f64 / 1048576.0,
                    coord.optimized.baseline.total_vram_bytes as f64 / 1048576.0,
                    coord.optimized.baseline.staging_alloc_bytes as f64 / 1048576.0,
                    coord.selected_budget.expert_cache_bytes as f64 / 1048576.0,
                );
                m.cfg.n_layer
            } else {
                resident_layers
            }
        } else {
            resident_layers
        };
        Self::load_with_stream_config(m, gpu, ctx, chunk, vram_margin, k, effective_res, stream_config, host_cap)
    }

    /// Single-device load with explicit resident dense layer count `resident_layers` (`0..=n_layer`) using sync streaming.
    /// When `resident_layers == n_layer`, validates the dense budget and keeps default resident execution.
    #[cfg(test)]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn load_with_resident_layers(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, resident_layers: usize, host_cap: Option<u64>) -> anyhow::Result<GpuModel<'a>> {
        Self::load_with_stream_config(m, gpu, ctx, chunk, vram_margin, k, resident_layers, WeightStreamConfig::sync(), host_cap)
    }

    /// Single-device load with explicit resident dense layer count `resident_layers` and `WeightStreamConfig`.
    /// Rejects invalid combinations and unsupported async backend capabilities without silent fallback.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_stream_config(m: &'a Model<'a>, gpu: Box<dyn Backend>, ctx: usize, chunk: usize, vram_margin: usize, k: usize, resident_layers: usize, stream_config: WeightStreamConfig, host_cap: Option<u64>) -> anyhow::Result<GpuModel<'a>> {
        dense_stream::validate_resident_layers(m, resident_layers)?;
        let placement = DensePlacementPlan::prefix(m, resident_layers)?;
        Self::load_with_placement(m, gpu, ctx, chunk, vram_margin, k, placement, stream_config, host_cap)
    }

    /// Single-device load with an explicit per-tensor `DensePlacementPlan` (supports full residency,
    /// prefix residency, partially resident layers, and non-contiguous streamed-layer schedules).
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_placement(
        m: &'a Model<'a>,
        gpu: Box<dyn Backend>,
        ctx: usize,
        chunk: usize,
        vram_margin: usize,
        k: usize,
        placement: DensePlacementPlan,
        stream_config: WeightStreamConfig,
        host_cap: Option<u64>,
    ) -> anyhow::Result<GpuModel<'a>> {
        stream_config.validate()?;
        let snap = std::env::var_os("STRATA_SPEC_SNAP").is_some();
        Self::load_part_with_placement(m, gpu, ctx, chunk, vram_margin, k, 0..m.cfg.n_layer, 1, None, snap, Some((placement, stream_config)), host_cap, None)
    }
}

fn driver_context_lost(error: &anyhow::Error) -> bool {
    {
        use cudarc::driver::{result::DriverError, sys::CUresult::*};
        if error
            .chain()
            .filter_map(|cause| cause.downcast_ref::<DriverError>())
            .any(|err| {
                matches!(
                    err.0,
                    CUDA_ERROR_ECC_UNCORRECTABLE
                        | CUDA_ERROR_ILLEGAL_ADDRESS
                        | CUDA_ERROR_LAUNCH_TIMEOUT
                        | CUDA_ERROR_CONTEXT_IS_DESTROYED
                        | CUDA_ERROR_ASSERT
                        | CUDA_ERROR_HARDWARE_STACK_ERROR
                        | CUDA_ERROR_ILLEGAL_INSTRUCTION
                        | CUDA_ERROR_MISALIGNED_ADDRESS
                        | CUDA_ERROR_INVALID_ADDRESS_SPACE
                        | CUDA_ERROR_INVALID_PC
                        | CUDA_ERROR_LAUNCH_FAILED
                        | CUDA_ERROR_NVLINK_UNCORRECTABLE
                )
            })
        {
            return true;
        }
    }
    let msg = format!("{error:#}").to_lowercase();
    [
        "error_device_lost",
        "device lost",
        "context is destroyed",
        "illegal memory access",
        "unspecified launch failure",
        "drain failed",
    ]
    .iter()
    .any(|needle| msg.contains(needle))
}

impl GpuModel<'_> {
    pub(super) fn check_stream_ready(&self) -> anyhow::Result<()> {
        self.check_reload()?;
        match self.stream.as_ref().map(|s| s.health) {
            Some(StreamHealth::ResetRequired) => {
                bail!("streamed dense sequence state is invalid; reset the sequence before continuing")
            }
            Some(StreamHealth::ReloadRequired) => {
                bail!("streamed dense GPU recovery failed or the context is unusable; reload the model or restart the process")
            }
            _ => Ok(()),
        }
    }

    fn invalidate_stream(&mut self, health: StreamHealth) {
        let Some(stream) = self.stream.as_mut() else { return };
        if stream.health != StreamHealth::ReloadRequired {
            stream.health = health;
        }
        stream.saved_valid = false;
        stream.in_operation = false;
        self.saved_pos = 0;
        self.saved_ids.clear();
        self.checkpoints.clear();
        let _ = self.parked.clear();
        self.reply_base.clear();
        self.reply_mark = 0;
        self.reply_kept = false;
    }

    /// Drain any in-flight async copy and compute queues before releasing or reusing DMA buffers,
    /// always running `sync_freed` even if `copy_join` fails, and marking all staging slots idle.
    pub(super) fn drain_stream_queues(&self) -> (Option<anyhow::Error>, Option<anyhow::Error>) {
        let join_err = if self.stream.is_some() { self.gpu.copy_join().err() } else { None };
        let sync_err = self.gpu.sync_freed().err();
        if let Some(s) = self.stream.as_ref() {
            s.mark_all_slots_idle();
        }
        (join_err, sync_err)
    }

    /// Execute a GPU operation on a streamed dense model within a synchronized health boundary.
    pub(super) fn stream_operation<T>(&mut self, work: impl FnOnce(&mut Self) -> anyhow::Result<T>) -> anyhow::Result<T> {
        self.check_stream_ready()?;
        let Some(stream) = &mut self.stream else { return work(self) };
        // Nested calls share the outer operation's timer, drain and failure handling.
        if stream.in_operation { return work(self); }
        stream.in_operation = true;
        let op_start = std::time::Instant::now();
        let mut dev_timer = self.gpu.device_timer().ok().flatten();
        let result = work(self).and_then(|value| {
            self.check_stream_ready()?;
            self.gpu.copy_join()?;
            if let Some(t) = dev_timer.as_mut() {
                let _ = t.stop();
            }
            let sync_start = std::time::Instant::now();
            self.gpu.sync()?;
            let sync_ns = sync_start.elapsed().as_nanos() as u64;
            let device_ns = dev_timer
                .as_ref()
                .and_then(|t| t.elapsed().ok())
                .map(|d| d.as_nanos() as u64);
            if let Some(s) = self.stream.as_ref() {
                s.record_sync_wait(sync_ns);
                s.record_op_timing(op_start.elapsed().as_nanos() as u64, device_ns);
                s.mark_all_slots_idle();
            }
            #[cfg(test)]
            self.inject_stream_fault(StreamFault::FinalSync)?;
            Ok(value)
        });
        if let Some(s) = self.stream.as_mut() {
            s.in_operation = false;
        }
        // A stopped prompt ended between complete forwards. Drain and reset the
        // sequence here so the next request can enter check_stream_ready normally.
        if result.as_ref().is_err_and(|e| e.is::<crate::serve::ClientGone>()) {
            self.reset()?;
            return result;
        }
        result.map_err(|error| {
            let (join_err, sync_err) = self.drain_stream_queues();
            let drain_err = join_err.or(sync_err);
            if driver_context_lost(&error)
                || drain_err.is_some()
                || self.stream.as_ref().is_some_and(|s| s.health == StreamHealth::ReloadRequired)
            {
                self.invalidate_stream(StreamHealth::ReloadRequired);
                error.context("unrecoverable streamed dense GPU error; reload the model or restart the process")
            } else {
                self.invalidate_stream(StreamHealth::ResetRequired);
                error.context("streamed dense sequence invalidated; reset before continuing")
            }
        })
    }

    #[cfg(test)]
    pub(super) fn inject_stream_fault(&self, point: StreamFault) -> anyhow::Result<()> {
        if let Some(stream) = &self.stream && stream.fault.get() == Some(point) {
            stream.fault.set(None);
            bail!("injected dense stream failure: {point:?}");
        }
        Ok(())
    }

    pub(super) fn check_moe_stream_cache(gpu: &dyn Backend, cache: Option<&ExpertCache>) -> anyhow::Result<()> {
        ensure!(
            cache.is_some_and(|cache| !cache.mapped() && (cache.fully_resident() || gpu.moe_stream_partial_cache_supported())),
            "MoE layer streaming on {} currently requires every expert to be resident in the GPU cache; CPU expert miss recovery is not supported",
            gpu.name()
        );
        Ok(())
    }

    /// Submit the next streamed layer without joining the copy queue yet.
    fn prefetch_stream_layer(&self, il: usize) -> anyhow::Result<()> {
        self.prepare_stream_layer(il, true)
    }

    /// Early-submit the first streamed layer before resident-layer compute when lookahead is active.
    pub(super) fn prefetch_first_stream_layer(&self, start_layer: usize) -> anyhow::Result<()> {
        let Some(ds) = &self.stream else { return Ok(()) };
        if ds.lookahead_enabled() {
            if let Some(&first_il) = ds.streamed_layers.first() {
                if first_il >= start_layer && (first_il > start_layer || ds.slots.len() >= 2) {
                    self.prefetch_stream_layer(first_il)?;
                }
            }
        }
        Ok(())
    }

    /// Acquire streamed layer `il` for compute and, when lookahead is active on a dedicated copy
    /// queue, immediately prefetch the next actual streamed layer into the alternate staging slot.
    pub(super) fn begin_stream_layer(&self, il: usize) -> anyhow::Result<()> {
        self.stage_stream_layer(il)?;
        if let Some(ds) = &self.stream {
            if ds.lookahead_enabled() && ds.slots.len() >= 2 && ds.stream_idx_for_layer(il).is_some() {
                if let Some(next_il) = ds.next_streamed_layer(il) {
                    self.prefetch_stream_layer(next_il)?;
                }
            }
        }
        Ok(())
    }

    /// Acquire the layer's staging slot and order its upload before compute.
    pub(super) fn stage_stream_layer(&self, il: usize) -> anyhow::Result<()> {
        self.prepare_stream_layer(il, false)
    }

    /// The same slot transition handles immediate use and lookahead. Sync waits on the host for
    /// both slot reuse and upload completion. Async uses queue ordering and can defer its join.
    fn prepare_stream_layer(&self, il: usize, lookahead: bool) -> anyhow::Result<()> {
        let Some(ds) = &self.stream else { return Ok(()) };
        if lookahead && !ds.lookahead_enabled() { return Ok(()); }
        let idx = ds.stream_idx_for_layer(il);
        if self.m.cfg.is_moe() && (!lookahead || idx.is_some()) {
            Self::check_moe_stream_cache(&*self.gpu, self.cache.as_ref())?;
        }
        let Some(idx) = idx else { return Ok(()); };
        ensure!(!self.gpu.capturing(), "dense layer streaming cannot run during GPU graph capture");
        ensure!(!self.gpu.beside_active(), "dense layer streaming cannot run while an async side queue is active");
        let slot_idx = ds.slot_for_stream_idx(idx);
        let slot = ds.slots.get(slot_idx).with_context(|| format!("missing dense stream staging slot {slot_idx}"))?;
        let state = slot.state.get();
        let synchronous = ds.config.mode == WeightStreamMode::Sync;
        let ready_wait = || -> anyhow::Result<u64> {
            if !synchronous {
                #[cfg(test)]
                self.inject_stream_fault(StreamFault::BeforeCopyJoin(il))?;
                if !ds.copy_queue_overlap { return Ok(0); }
            }
            let start = std::time::Instant::now();
            if synchronous { self.gpu.sync()?; } else { self.gpu.copy_join()?; }
            Ok(start.elapsed().as_nanos() as u64)
        };

        if let SlotState::Prefetching(prefetched) = state {
            if lookahead {
                ensure!(prefetched == il,
                    "dense stream staging slot {slot_idx} already has pending prefetch for layer {prefetched} before layer {il}");
                return Ok(());
            }
            ensure!(prefetched == il,
                "dense stream staging slot {slot_idx} holds prefetched layer {prefetched}, expected layer {il}");
            ds.record_ready_wait(ready_wait()?);
        } else {
            if let SlotState::InUse(layer) = state {
                let action = if lookahead { "prefetch" } else { "reuse" };
                bail!("dense stream staging slot {slot_idx} is still in use by layer {layer} (premature {action} prevented before layer {il})");
            }
            let bytes = ds.layer_slice(idx)?;
            ensure!(bytes.len() <= slot.buf.len(),
                "dense stream layer {il} ({} B) exceeds staging slot {slot_idx} ({} B)", bytes.len(), slot.buf.len());

            let reuse = state == SlotState::Consumed;
            let start = std::time::Instant::now();
            let mut wait_ns = match state {
                SlotState::Marked(mark) => {
                    self.gpu.copy_waits(mark)?;
                    start.elapsed().as_nanos() as u64
                }
                SlotState::Consumed if synchronous => {
                    self.gpu.sync()?;
                    start.elapsed().as_nanos() as u64
                }
                _ => 0,
            };

            let start = std::time::Instant::now();
            let mut upload = || self.gpu.htod(bytes, &slot.buf, 0);
            if !ds.copy_queue_overlap {
                // Sync uploads directly, and single-queue async orders copies with native barriers.
                upload()?;
            } else if reuse {
                self.gpu.copy_beside(&mut upload)?;
            } else {
                self.gpu.copy_independent(&mut upload)?;
            }
            let submit_ns = start.elapsed().as_nanos() as u64;

            let switched = ds.last_slot.get().is_some_and(|prev| prev != slot_idx);
            let overlap = if lookahead {
                slot.state.set(SlotState::Prefetching(il));
                switched || (ds.streamed_layers.first() == Some(&il) && il > 0)
                    || ds.slots.iter().enumerate().any(|(i, s)| {
                        i != slot_idx && matches!(s.state.get(), SlotState::InUse(_))
                    })
            } else {
                wait_ns += ready_wait()?;
                ds.copy_queue_overlap && switched
            };
            ds.record_transfer(
                slot_idx, bytes.len(), submit_ns, wait_ns,
                if synchronous { 1 + u64::from(reuse) } else { 0 },
                u64::from(!synchronous && state != SlotState::Idle),
                u64::from(!lookahead && ds.copy_queue_overlap),
                overlap, switched,
            )?;
            if lookahead { return Ok(()); }
        }
        slot.state.set(SlotState::InUse(il));
        ds.last_slot.set(Some(slot_idx));
        ds.active_layer_start.set(Some(std::time::Instant::now()));
        #[cfg(test)]
        self.inject_stream_fault(StreamFault::AfterUpload(il))?;
        Ok(())
    }

    /// Mark streamed layer `il`'s staging slot as consumed on the compute queue after all of layer `il`'s
    /// kernels have been enqueued, recording the GPU-side consumed dependency for safe future reuse.
    pub(super) fn finish_stream_layer(&self, il: usize) -> anyhow::Result<()> {
        let Some(ds) = &self.stream else { return Ok(()) };
        let Some(idx) = ds.stream_idx_for_layer(il) else { return Ok(()); };
        let slot_idx = ds.slot_for_stream_idx(idx);
        let slot = ds.slots.get(slot_idx).with_context(|| format!("missing dense stream staging slot {slot_idx}"))?;
        ensure!(
            slot.state.get() == SlotState::InUse(il),
            "dense stream finish_stream_layer({il}) called while slot {slot_idx} was {:?}", slot.state.get()
        );
        if let Some(start) = ds.active_layer_start.take() {
            ds.layer_compute_dispatch_ns
                .set(ds.layer_compute_dispatch_ns.get().saturating_add(start.elapsed().as_nanos() as u64));
        }
        slot.state.set(if ds.config.mode == WeightStreamMode::Sync {
            SlotState::Consumed
        } else if !ds.copy_queue_overlap {
            SlotState::Idle
        } else if ds.slots.len() == 1 {
            SlotState::Consumed
        } else {
            SlotState::Marked(self.gpu.main_mark()?)
        });
        Ok(())
    }

    /// Clear KV and recurrent state (and forget the `prefill_cached` prefix, whose KV this zeroes).
    pub fn reset(&mut self) -> anyhow::Result<()> {
        self.check_reload()?;
        if self.stream.as_ref().is_some_and(|s| s.health == StreamHealth::ReloadRequired) {
            bail!("streamed dense GPU recovery failed or the context is unusable; reload the model or restart the process");
        }
        if self.stream.is_some() {
            let (join_err, sync_err) = self.drain_stream_queues();
            if let Some(e) = join_err.or(sync_err) {
                self.invalidate_stream(StreamHealth::ReloadRequired);
                return Err(e.context("dense stream reset sync failed; reload the model or restart the process"));
            }
        }
        let r = self.reset_inner().and_then(|()| {
            if self.m.cfg.hc_n > 0 && self.stream.as_ref().is_some_and(|s| s.health == StreamHealth::ResetRequired) {
                // A failed forward may have skipped the deferred write that clears mo.
                self.hc_pend.set(0);
                self.hc_defer.set(false);
                self.gpu.memset(&self.bufs["mo"])?;
                if let Some(pf) = &self.pf { pf.clear_hc_output(&*self.gpu)?; }
            }
            if self.stream.is_some() {
                self.gpu.copy_join()?;
                self.gpu.sync_freed()?;
                #[cfg(test)]
                self.inject_stream_fault(StreamFault::ResetSync)?;
            }
            Ok(())
        });
        match r {
            Ok(()) => {
                if let Some(stream) = &mut self.stream {
                    stream.health = StreamHealth::Ready;
                    stream.saved_valid = false;
                    stream.mark_all_slots_idle();
                }
                Ok(())
            }
            Err(e) => {
                self.invalidate_stream(StreamHealth::ReloadRequired);
                Err(e.context("dense stream reset failed; reload the model or restart the process"))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::AsyncCopyCapability;
    use crate::gpu_model::dense_stream::{HOST_PAGE_ALIGN, compute_budget, layer_dense_tensor_names, stream_layer_layout};
    use crate::gpu_model::dense_stream::tests::{
        MockEvent, MockGpu, MockHandle, Qwen35Opts, TempDir, stable_stats,
        write_qwen35_gguf,
    };
    use crate::gpu_model::{DensePlacementPlan, WeightStreamConfig};
    use crate::{gguf::Gguf, model::Model};
    use std::sync::atomic::Ordering;

    #[test]
    fn destructor_drain_failures() {
        let dir = TempDir::new("drop_drain_failure");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let gm = GpuModel::load_with_stream_config(
            &m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, 0,
            WeightStreamConfig::async_double(), None,
        ).unwrap();
        gm.stage_stream_layer(0).unwrap();
        let (slab_addr, slab_len) = {
            let stream = gm.stream.as_ref().unwrap();
            (stream.host_slab.as_ptr() as usize, stream.host_slab.len())
        };
        assert!(mock.is_range_pinned(slab_addr, slab_len));

        // A failed join is recoverable at destruction only when the full queue drain succeeds.
        *mock.fail_copy_join.lock().unwrap() = Some("injected copy_join failure".into());
        mock.take_events();
        drop(gm);
        let events = mock.take_events();
        let join = events.iter().position(|e| *e == MockEvent::CopyJoin).unwrap();
        let drain = events.iter().position(|e| *e == MockEvent::SyncFreed).unwrap();
        let unpin = events.iter().position(|e| matches!(e, MockEvent::UnpinHost { .. })).unwrap();
        assert!(join < drain && drain < unpin);
        assert!(!mock.is_range_pinned(slab_addr, slab_len));

        // A failed full drain must abort before GpuModel fields or backend Drop can unpin/free
        // storage still reachable by DMA. Exercise the real destructor in a child process.
        let sentinel = dir.path().join("unpin-after-failed-drain");
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .arg("--exact")
            .arg("gpu_model::dense_stream_runtime::tests::destructor_sync_freed_failure_child")
            .arg("--nocapture")
            .env("STRATA_TEST_FAILED_FINAL_DRAIN", "1")
            .env("STRATA_TEST_UNPIN_SENTINEL", &sentinel)
            .output().unwrap();
        assert!(!output.status.success(), "failed final drain must not return normally");
        assert!(String::from_utf8_lossy(&output.stderr).contains("final GPU drain failed"));
        assert!(!sentinel.exists(), "failed final drain must not unpin the DMA source");
        #[cfg(unix)] {
            use std::os::unix::process::ExitStatusExt;
            assert_eq!(output.status.signal(), Some(6), "failed final drain must abort");
        }
    }

    #[test]
    fn destructor_sync_freed_failure_child() {
        if std::env::var_os("STRATA_TEST_FAILED_FINAL_DRAIN").is_none() { return; }
        let dir = TempDir::new("drop_full_drain_failure");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let gm = GpuModel::load_with_stream_config(
            &m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, 0,
            WeightStreamConfig::async_double(), None,
        ).unwrap();
        gm.stage_stream_layer(0).unwrap();
        *mock.fail_sync_freed.lock().unwrap() = Some("injected sync_freed failure".into());
        drop(gm);
        panic!("failed full drain must abort before this line");
    }

    #[test]
    fn async_event_ordering_staging_ownership_and_host_lifetime() {
        let dir = TempDir::new("async_order");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let layer_sum: usize = (0..4).map(|il| stream_layer_layout(&m, il, "cuda").unwrap().1).sum();

        // 1. Synchronous reference (1 buffer, prefetch 0): one sync per upload plus one before each reuse, 0 GPU waits, unpinned slab.
        {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(
                &m,
                Box::new(MockHandle(mock.clone())),
                64,
                4,
                0,
                0,
                0,
                WeightStreamConfig::sync(),
                None,
            )
            .unwrap();
            let st0 = gm.stream_stats().unwrap();
            assert_eq!((st0.mode, st0.buffers, st0.prefetch, st0.host_pinned), (WeightStreamMode::Sync, 1, 0, false));
            mock.take_events();
            gm.step(1).unwrap();
            let st = gm.stream_stats().unwrap();
            assert_eq!(st.htod_transfers, 4);
            assert_eq!(st.htod_bytes, layer_sum as u64);
            assert_eq!(st.per_layer_host_syncs, 7);
            assert_eq!(st.ready_waits, 0);
            assert_eq!(st.consumed_waits, 0);
            assert_eq!(st.overlap_opportunities, 0);
            assert_eq!(st.slot_transfers, [4, 0]);
            let slot = &gm.stream.as_ref().unwrap().slots[0].buf;
            let in_slot = |addr: u64| (slot.addr()..slot.addr() + slot.len() as u64).contains(&addr);
            let events = mock.take_events();
            let uploads: Vec<_> = events.iter().enumerate().filter_map(|(i, ev)| match ev {
                MockEvent::Htod { dst_addr, in_copy, .. } if in_slot(*dst_addr) => {
                    assert!(!in_copy);
                    Some(i)
                }
                _ => None,
            }).collect();
            assert_eq!(uploads.len(), 4);
            for (i, &upload) in uploads.iter().enumerate() {
                let next = uploads.get(i + 1).copied();
                let segment = &events[upload + 1..next.unwrap_or(events.len())];
                let reads = |ev: &MockEvent| matches!(ev, MockEvent::ComputeWeightRead { weight_addr } if in_slot(*weight_addr));
                let sync = |ev: &MockEvent| *ev == MockEvent::Sync;
                assert!(segment.iter().position(sync).unwrap() < segment.iter().position(reads).unwrap(),
                    "sync must complete the upload before compute reads the slot");
                if next.is_some() {
                    assert!(segment.iter().rposition(sync).unwrap() > segment.iter().rposition(reads).unwrap(),
                        "sync must drain readers before the next upload overwrites the slot");
                }
            }
        }

        // 2. Async single-buffer (1 buffer, prefetch 0) on DedicatedCopyQueue:
        //    0 per-layer host syncs, pinned host slab, L0 uses CopyIndependent, L1..3 use CopyBeside,
        //    every transfer is followed by CopyJoin before compute reads slot 0.
        {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(
                &m,
                Box::new(MockHandle(mock.clone())),
                64,
                4,
                0,
                0,
                0,
                WeightStreamConfig::async_single(),
                None,
            )
            .unwrap();
            let (slab_addr, slab_len) = {
                let ds = gm.stream.as_ref().unwrap();
                let sl = ds.host_slab.as_ref();
                (sl.as_ptr() as usize, sl.len())
            };
            let slot0_lo = gm.stream.as_ref().unwrap().slots[0].buf.addr();
            let slot0_hi = slot0_lo + gm.stream.as_ref().unwrap().slots[0].buf.len() as u64;
            let load_events = mock.take_events();
            assert!(load_events.contains(&MockEvent::Sync));
            assert!(
                load_events.contains(&MockEvent::PinHostRw { addr: slab_addr, len: slab_len }),
                "async mode on CUDA must pin page-aligned host slab"
            );
            assert_eq!(slab_addr % HOST_PAGE_ALIGN, 0);
            assert_eq!(slab_len % HOST_PAGE_ALIGN, 0);

            gm.step(1).unwrap();
            let evs = mock.take_events();
            let st = gm.stream_stats().unwrap();
            assert_eq!((st.mode, st.buffers, st.prefetch), (WeightStreamMode::Async, 1, 0));
            assert!(st.host_pinned && st.pinned_host_bytes == slab_len);
            assert_eq!(st.htod_transfers, 4);
            assert_eq!(st.htod_bytes, layer_sum as u64);
            assert_eq!(st.per_layer_host_syncs, 0, "async single-buffer must issue ZERO per-layer host syncs");
            assert_eq!(st.ready_waits, 4);
            assert_eq!(st.consumed_waits, 3);
            assert_eq!(st.overlap_opportunities, 0);
            assert_eq!(st.slot_transfers, [4, 0]);
            assert_eq!(mock.graph_calls.load(Ordering::Relaxed), 0);

            // Inspect exact copy/wait ordering: 1 CopyIndependent + 3 CopyBeside, each inside copy queue,
            // reading from pinned host slab, writing to slot0, followed by CopyJoin before ComputeWeightRead(slot0).
            let mut n_ind = 0usize;
            let mut n_beside = 0usize;
            let mut n_sync_before_end = 0usize;
            let mut last_htod_idx = None;
            let mut last_wait_idx = None;
            let mut htod_count = 0usize;
            for (idx, ev) in evs.iter().enumerate() {
                match *ev {
                    MockEvent::CopyIndependentStart => n_ind += 1,
                    MockEvent::CopyBesideStart => n_beside += 1,
                    MockEvent::Htod { in_copy, src_addr, src_len, dst_addr, src_pinned, .. } => {
                        if dst_addr >= slot0_lo && dst_addr < slot0_hi {
                            assert!(in_copy, "streamed layer H2D must execute on copy queue");
                            assert!(src_pinned, "streamed layer H2D must read from pinned host slab");
                            assert!(src_addr >= slab_addr && src_addr + src_len <= slab_addr + slab_len);
                            last_htod_idx = Some(idx);
                            htod_count += 1;
                        }
                    }
                    MockEvent::CopyJoin => {
                        if last_htod_idx.is_some_and(|h| h < idx) {
                            last_wait_idx = Some(idx);
                        }
                    }
                    MockEvent::ComputeWeightRead { weight_addr } => {
                        if weight_addr >= slot0_lo && weight_addr < slot0_hi {
                            assert!(
                                last_wait_idx.is_some_and(|w| w > last_htod_idx.unwrap() && w < idx),
                                "compute read from slot 0 must occur AFTER CopyJoin for the latest H2D"
                            );
                        }
                    }
                    MockEvent::Sync if htod_count < 4 => n_sync_before_end += 1,
                    _ => {}
                }
            }
            assert_eq!((n_ind, n_beside, htod_count, n_sync_before_end), (1, 3, 4, 0));

            // Host-buffer lifetime on Drop: CopyJoin -> SyncFreed -> UnpinHost in strict order!
            drop(gm);
            let drop_evs = mock.take_events();
            let pos_join = drop_evs.iter().position(|e| *e == MockEvent::CopyJoin).expect("Drop must call copy_join");
            let pos_sync = drop_evs.iter().position(|e| *e == MockEvent::SyncFreed).expect("Drop must call sync_freed");
            let pos_unpin = drop_evs
                .iter()
                .position(|e| *e == MockEvent::UnpinHost { addr: slab_addr, len: slab_len })
                .expect("Drop must unpin host slab");
            assert!(pos_join < pos_sync && pos_sync < pos_unpin, "Drop drain order violated: {drop_evs:?}");
        }

        // 3. Async double-buffer (2 buffers, prefetch 0) on DedicatedCopyQueue:
        //    Independent disjoint slots, per-slot consumed_mark (L2 waits on L0's mark, L3 waits on L1's mark),
        //    concurrent-queue CopyIndependent transfers, multi-chunk prefill continuity, and mid-transfer fault drain!
        {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(
                &m,
                Box::new(MockHandle(mock.clone())),
                64,
                4,
                0,
                0,
                0,
                WeightStreamConfig::async_double(),
                None,
            )
            .unwrap();
            let slot0_lo = gm.stream.as_ref().unwrap().slots[0].buf.addr();
            let slot0_hi = slot0_lo + gm.stream.as_ref().unwrap().slots[0].buf.len() as u64;
            let slot1_lo = gm.stream.as_ref().unwrap().slots[1].buf.addr();
            let slot1_hi = slot1_lo + gm.stream.as_ref().unwrap().slots[1].buf.len() as u64;
            assert!(slot0_hi <= slot1_lo || slot1_hi <= slot0_lo);
            assert!(mock.take_events().contains(&MockEvent::Sync), "finish slot initialization before independent DMA");

            // Single forward pass over 4 streamed layers: L0(s0), L1(s1), L2(s0), L3(s1).
            gm.step(1).unwrap();
            let evs = mock.take_events();
            let st = gm.stream_stats().unwrap();
            assert_eq!((st.mode, st.buffers, st.prefetch), (WeightStreamMode::Async, 2, 0));
            assert!(st.copy_queue_overlap);
            assert_eq!(st.htod_transfers, 4);
            assert_eq!(st.per_layer_host_syncs, 0);
            assert_eq!(st.ready_waits, 4);
            assert_eq!(st.consumed_waits, 2, "only L2 (slot0) and L3 (slot1) reuse a slot in a 4-layer pass");
            assert_eq!(st.slot_transfers, [2, 2]);
            assert_eq!(st.ping_pong_switches, 3);
            assert_eq!(st.overlap_opportunities, 3, "L1, L2, L3 schedule onto alternate slot on dedicated queue");

            // Extract exact event sequence for slot transfers, main_marks, and copy_waits!
            let mut marks_in_order = Vec::new();
            let mut waits_in_order = Vec::new();
            let mut layer_slots = Vec::new();
            let mut active_slot: Option<usize> = None;
            let mut waited_for_active = false;
            for ev in &evs {
                match *ev {
                    MockEvent::CopyBesideStart => panic!("double-buffer async must use copy_waits + copy_independent, not copy_beside"),
                    MockEvent::CopyWaits(mark) => waits_in_order.push(mark),
                    MockEvent::Htod { in_copy, dst_addr, .. } if dst_addr == slot0_lo || dst_addr == slot1_lo => {
                        assert!(in_copy);
                        let s = if dst_addr == slot0_lo { 0 } else { 1 };
                        layer_slots.push(s);
                        active_slot = Some(s);
                        waited_for_active = false;
                    }
                    MockEvent::CopyJoin => {
                        if active_slot.is_some() {
                            waited_for_active = true;
                        }
                    }
                    MockEvent::ComputeWeightRead { weight_addr } => {
                        let in_s0 = weight_addr >= slot0_lo && weight_addr < slot0_hi;
                        let in_s1 = weight_addr >= slot1_lo && weight_addr < slot1_hi;
                        if in_s0 || in_s1 {
                            assert!(waited_for_active, "compute read weight before CopyJoin");
                            let read_slot = if in_s0 { 0 } else { 1 };
                            assert_eq!(Some(read_slot), active_slot, "layer read wrong staging slot");
                        }
                    }
                    MockEvent::MainMark(id) => marks_in_order.push(id),
                    _ => {}
                }
            }
            assert_eq!(layer_slots, vec![0, 1, 0, 1], "ping-pong slot order must alternate 0, 1, 0, 1");
            assert_eq!(marks_in_order.len(), 4, "4 layers -> 4 consumed MainMarks");
            // L2 (slot 0) MUST wait on marks[0] (L0), and L3 (slot 1) MUST wait on marks[1] (L1)!
            assert_eq!(waits_in_order, vec![marks_in_order[0], marks_in_order[1]]);

            // Multi-chunk prefill (6 tokens with chunk=4 -> 2 chunks = 8 transfers inside ONE stream_operation):
            // Chunk 1's L0 (slot 0) must wait on chunk 0's L2 mark (slot 0), and chunk 1's L1 on chunk 0's L3 mark!
            mock.take_events();
            gm.prefill(&[1, 2, 3, 4, 5, 6]).unwrap();
            let pf_evs = mock.take_events();
            let pf_marks: Vec<usize> = pf_evs.iter().filter_map(|e| if let MockEvent::MainMark(id) = *e { Some(id) } else { None }).collect();
            let pf_waits: Vec<usize> = pf_evs.iter().filter_map(|e| if let MockEvent::CopyWaits(id) = *e { Some(id) } else { None }).collect();
            assert_eq!(pf_marks.len(), 8);
            assert_eq!(pf_waits, pf_marks[..6].to_vec(), "every slot reuse across chunks must wait on its own slot's 2-layers-ago mark");

            // Mid-transfer fault injection (BeforeCopyJoin): must drain via CopyJoin + SyncFreed and lock out until reset!
            mock.take_events();
            gm.stream.as_mut().unwrap().fault.set(Some(StreamFault::BeforeCopyJoin(2)));
            let err = gm.step(1).unwrap_err();
            assert!(format!("{err:#}").contains("reset before continuing"), "{err:#}");
            let fault_evs = mock.take_events();
            let fj = fault_evs.iter().rposition(|e| *e == MockEvent::CopyJoin).expect("fault must drain with copy_join");
            let fs = fault_evs.iter().rposition(|e| *e == MockEvent::SyncFreed).expect("fault must drain with sync_freed");
            assert!(fj < fs, "fault drain must run copy_join before sync_freed");
            // Slots must be idle after fault drain and retries locked out with 0 H2D!
            let before = stable_stats(&gm);
            assert!(gm.step(2).is_err());
            assert_eq!(stable_stats(&gm), before);
            gm.reset().unwrap();
            gm.step(2).unwrap();

            // If SyncFreed fails during error drain, health must escalate immediately to ReloadRequired!
            *mock.fail_sync_freed.lock().unwrap() = Some("simulated device lost during drain".into());
            gm.stream.as_mut().unwrap().fault.set(Some(StreamFault::BeforeCopyJoin(1)));
            let fatal = gm.step(3).unwrap_err();
            assert!(format!("{fatal:#}").contains("reload the model"), "{fatal:#}");
            assert!(gm.reset().unwrap_err().to_string().contains("reload the model"));
        }
    }

    #[test]
    fn mock_h2d_counts_graph_disablement_and_fault_recovery() {
        let dir = TempDir::new("mock_flow");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        // Default execution & full-resident (`resident_layers == n_layer`) regression: graphs allowed, no streaming state.
        let mock_def = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let mut gm_def = GpuModel::load(&m, Box::new(MockHandle(mock_def.clone())), 64, 16, 0, 0).unwrap();
        assert!(gm_def.stream_stats().is_none());
        gm_def.step(1).unwrap();
        assert!(mock_def.graph_calls.load(Ordering::Relaxed) >= 1);

        let mock_n = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let mut gm_n = GpuModel::load_with_resident_layers(&m, Box::new(MockHandle(mock_n.clone())), 64, 16, 0, 0, 4, None).unwrap();
        assert!(gm_n.stream_stats().is_none());
        gm_n.step(1).unwrap();
        assert!(mock_n.graph_calls.load(Ordering::Relaxed) >= 1);

        // Streamed (`resident_layers = 1` of 4 layers -> 3 streamed layers) across sync, async-1, and async-2!
        let layer_sum: usize = (1..4).map(|il| stream_layer_layout(&m, il, "cuda").unwrap().1).sum();
        let max_layer: usize = (1..4).map(|il| stream_layer_layout(&m, il, "cuda").unwrap().1).max().unwrap();
        for cfg in [
            WeightStreamConfig::sync(),
            WeightStreamConfig::async_single(),
            WeightStreamConfig::async_double(),
        ] {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(&m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, 1, cfg, None).unwrap();
            assert_eq!(gm.graph_allowed(), false);
            let st0 = gm.stream_stats().unwrap();
            assert_eq!((st0.resident_layers, st0.total_layers, st0.htod_bytes, st0.htod_transfers), (1, 4, 0, 0));
            assert_eq!(st0.staging_total_bytes, max_layer * cfg.buffers);

            // Prefill 4 tokens (1 chunk of 4) + 2 decode steps = 3 passes = 9 streamed layer H2D transfers.
            gm.prefill(&[1, 2, 3, 4]).unwrap();
            let st_pf = gm.stream_stats().unwrap();
            assert_eq!(st_pf.htod_bytes, layer_sum as u64);
            assert_eq!(st_pf.htod_transfers, 3);
            gm.save_state().unwrap();
            gm.step(5).unwrap();
            gm.step_greedy(6).unwrap();
            assert_eq!(mock.graph_calls.load(Ordering::Relaxed), 0, "graphs must stay off during streaming");
            let st_dec = gm.stream_stats().unwrap();
            assert_eq!(st_dec.htod_transfers, 9);
            assert_eq!(st_dec.htod_bytes, 3 * layer_sum as u64);
            gm.restore_state().unwrap();

            // Fault injection mid-forward -> sequence locked to ResetRequired without any extra H2D on retry.
            let mut faults = vec![
                StreamFault::AfterUpload(2),
                StreamFault::AfterRecurrent(2),
                StreamFault::BetweenLayers(2),
                StreamFault::ReadLogits,
                StreamFault::FinalSync,
            ];
            if cfg.mode == WeightStreamMode::Async {
                faults.insert(0, StreamFault::BeforeCopyJoin(2));
            }
            for fault in faults {
                gm.stream.as_mut().unwrap().fault.set(Some(fault));
                let err = gm.step(1).unwrap_err();
                assert!(format!("{err:#}").contains("reset before continuing"), "{err:#}");
                let before = stable_stats(&gm);
                let err2 = gm.step(2).unwrap_err();
                assert!(format!("{err2:#}").contains("reset the sequence"), "{err2:#}");
                assert!(gm.restore_state().is_err());
                assert_eq!(stable_stats(&gm), before, "rejected operations must issue zero H2D transfers");
                gm.reset().unwrap();
                assert!(gm.restore_state().unwrap_err().to_string().contains("no valid dense stream checkpoint"));
            }

            // Unrecoverable failure on reset transitions to ReloadRequired and blocks subsequent reset.
            gm.stream.as_mut().unwrap().fault.set(Some(StreamFault::ResetSync));
            let err = gm.reset().unwrap_err();
            assert!(format!("{err:#}").contains("reload the model"), "{err:#}");
            assert!(gm.reset().unwrap_err().to_string().contains("reload the model"));
            assert!(gm.step(1).unwrap_err().to_string().contains("reload the model"));
        }
    }

    #[test]
    fn streamed_stash_and_unstash_share_the_operation_boundary() {
        let dir = TempDir::new("stream_stash");
        let path = dir.path().join("qwen35.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts::default());
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
        let mut gm = GpuModel::load_with_stream_config(
            &m, Box::new(MockHandle(mock.clone())), 64, 4, 0, 0, 1,
            WeightStreamConfig::async_double(), None,
        ).unwrap();

        let ids = [1, 2, 3, 4];
        gm.prefill(&ids).unwrap();
        mock.take_events();
        gm.stream_operation(|model| {
            model.stash(&ids)?;
            assert!(model.stream.as_ref().unwrap().saved_valid);
            assert!(model.stream.as_ref().unwrap().in_operation);
            assert!(!mock.take_events().iter().any(|e| matches!(e, MockEvent::CopyJoin | MockEvent::Sync)));
            Ok(())
        }).unwrap();
        assert_eq!(mock.take_events(), vec![MockEvent::CopyJoin, MockEvent::Sync]);
        gm.step(5).unwrap();
        gm.save_state().unwrap();
        assert_eq!(gm.saved_pos, ids.len() + 1);
        gm.unstash().unwrap();
        assert_eq!(gm.pos, ids.len());
        assert_eq!(gm.saved_ids, ids);
        assert!(gm.stream.as_ref().unwrap().saved_valid);

        mock.take_events();
        mock.fail_dtod.store(true, Ordering::Relaxed);
        let err = gm.stash(&ids).unwrap_err();
        assert!(format!("{err:#}").contains("injected device copy failure"));
        let stream = gm.stream.as_ref().unwrap();
        assert_eq!(stream.health, StreamHealth::ResetRequired);
        assert!(!stream.saved_valid && !stream.in_operation);
        assert!(gm.checkpoints.is_empty());
        assert_eq!(mock.take_events(), vec![MockEvent::CopyJoin, MockEvent::SyncFreed]);
        gm.reset().unwrap();
        assert!(gm.unstash().unwrap_err().to_string().contains("unstash without stash"));
    }

    #[test]
    fn per_slot_staging_runtime_h2d_ordering_and_fault_recovery() {
        let dir = TempDir::new("per_slot_runtime");
        let p = dir.path().join("asym_runtime.gguf");
        write_qwen35_gguf(
            &p,
            &Qwen35Opts {
                layers: 4,
                ..Qwen35Opts::default()
            },
        );
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        let mut h2d_summary = Vec::new();
        for cfg in [WeightStreamConfig::sync(), WeightStreamConfig::async_single(), WeightStreamConfig::async_double()] {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let budget = compute_budget(&m, &MockHandle(mock.clone()), 64, 16, 2, 0, cfg).unwrap();
            let mut gm = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 2, cfg, None,
            ).unwrap();
            let st0 = gm.stream_stats().unwrap();
            assert_eq!(st0.staging_total_bytes, budget.staging);
            assert_eq!(st0.staging_slot_bytes, budget.staging_slot);
            assert_eq!(st0.staging_slot_capacities, budget.staging_slot_capacities);
            if cfg.buffers == 2 {
                assert_ne!(st0.staging_slot_capacities[0], st0.staging_slot_capacities[1]);
                assert!(st0.staging_total_bytes < 2 * st0.staging_slot_bytes);
            }

            let logits = gm.stream_operation(|model| {
                for _pass in 0..2 {
                    for il in 2..model.m.cfg.n_layer {
                        model.stage_stream_layer(il)?;
                        model.finish_stream_layer(il)?;
                    }
                }
                Ok(vec![0.0f32; 4])
            }).unwrap();
            assert_eq!(logits.len(), 4);
            let st1 = gm.stream_stats().unwrap();
            h2d_summary.push((st1.htod_transfers, st1.htod_bytes));
            if cfg == WeightStreamConfig::async_double() {
                assert_eq!(st1.slot_transfers, [2, 2]);
                assert_eq!(st1.ready_waits, 4);
                assert_eq!(st1.consumed_waits, 2);

                // Fault injection & reset recovery must leave slots idle and model usable.
                gm.stream.as_ref().unwrap().fault.set(Some(StreamFault::AfterUpload(3)));
                assert!(gm.stream_operation(|model| {
                    model.stage_stream_layer(2)?;
                    model.finish_stream_layer(2)?;
                    model.stage_stream_layer(3)
                }).is_err());
                gm.reset().unwrap();
                for slot in &gm.stream.as_ref().unwrap().slots {
                    assert_eq!(slot.state.get(), SlotState::Idle);
                }
            }
        }
        assert_eq!(h2d_summary[0], h2d_summary[1]);
        assert_eq!(h2d_summary[1], h2d_summary[2]);
        assert_eq!(h2d_summary[0].0, 4);
    }

    #[test]
    fn async_lookahead_event_ordering_asymmetric_slots_and_fault_recovery() {
        let dir = TempDir::new("async_lookahead");
        let p = dir.path().join("q35_lookahead.gguf");
        // 5-layer Qwen3.5 hybrid gives odd/even streamed counts and asymmetric per-slot capacities.
        write_qwen35_gguf(&p, &Qwen35Opts { layers: 5, ..Qwen35Opts::default() });
        let g = Gguf::open(&p).unwrap();
        let m = Model::load(&g).unwrap();

        // 1. DedicatedCopyQueue with resident_layers=1 (4 streamed layers: L1..L4, even count):
        //    First streamed layer L1 must be prefetched BEFORE resident layer L0 compute, and L2..L4
        //    must be prefetched BEFORE the preceding streamed layer's compute finishes.
        let cfg_p0 = WeightStreamConfig::async_double();
        let cfg_p1 = WeightStreamConfig::async_double_prefetch();
        for res in [0usize, 1, 2] {
            let mock0 = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm0 = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock0.clone())), 64, 16, 0, 0, res, cfg_p0, None,
            ).unwrap();
            let mock1 = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm1 = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock1.clone())), 64, 16, 0, 0, res, cfg_p1, None,
            ).unwrap();
            let st0_init = gm0.stream_stats().unwrap();
            let st1_init = gm1.stream_stats().unwrap();
            assert_eq!(st1_init.staging_slot_capacities, st0_init.staging_slot_capacities, "lookahead must not increase staging capacity");
            assert_eq!(st1_init.staging_total_bytes, st0_init.staging_total_bytes);
            assert_eq!(st0_init.prefetch, 0);
            assert_eq!(st1_init.prefetch, 1);

            let _ = mock1.take_events();
            gm0.step(1).unwrap();
            gm1.step(1).unwrap();
            let evs = mock1.take_events();
            let st0 = gm0.stream_stats().unwrap();
            let st1 = gm1.stream_stats().unwrap();
            let n_streamed = (5 - res) as u64;
            assert_eq!(st1.htod_transfers, n_streamed);
            assert_eq!(st1.htod_bytes, st0.htod_bytes, "lookahead must not change H2D bytes");
            assert_eq!(st1.ready_waits, n_streamed);
            assert_eq!(st1.per_layer_host_syncs, 0);

            let slot0_lo = gm1.stream.as_ref().unwrap().slots[0].buf.addr();
            let slot1_lo = gm1.stream.as_ref().unwrap().slots[1].buf.addr();
            let first_htod = evs.iter().position(|e| matches!(e, MockEvent::Htod { in_copy: true, dst_addr, .. } if *dst_addr == slot0_lo)).unwrap();
            let first_compute = evs.iter().position(|e| matches!(e, MockEvent::ComputeWeightRead { .. })).unwrap();
            assert!(first_htod < first_compute, "res={res}: first streamed layer must submit H2D before compute starts");
            // Second streamed layer (slot 1) must submit before first streamed layer's MainMark.
            if 5 - res >= 2 {
                let first_mark = evs.iter().position(|e| matches!(e, MockEvent::MainMark(_))).unwrap();
                let second_htod = evs.iter().position(|e| matches!(e, MockEvent::Htod { in_copy: true, dst_addr, .. } if *dst_addr == slot1_lo)).unwrap();
                assert!(second_htod < first_mark, "res={res}: next streamed layer must prefetch before current layer completes");
            }
            // No pending Prefetching slots left after stream_operation exits.
            for slot in &gm1.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
        }

        // 2. SingleQueueGpuAsync (Vulkan without dedicated transfer queue): lookahead must stay disabled.
        {
            let mock_sq = MockGpu::with_capability("vulkan", 512 << 20, 1024 << 20, AsyncCopyCapability::SingleQueueGpuAsync);
            let mut gm_sq = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock_sq.clone())), 64, 16, 0, 0, 1, cfg_p1, None,
            ).unwrap();
            let _ = mock_sq.take_events();
            gm_sq.step(1).unwrap();
            let st_sq = gm_sq.stream_stats().unwrap();
            assert_eq!(st_sq.prefetch, 0, "SingleQueueGpuAsync must not activate hardware lookahead");
            assert_eq!(st_sq.htod_transfers, 4);
            assert_eq!(st_sq.ready_waits, 0);
        }

        // 3. Pending-transfer fault recovery during in-flight prefetch: must drain via copy_join + sync_freed
        //    and reset all slots to Idle so subsequent steps succeed after reset().
        {
            let mock_f = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm_f = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock_f.clone())), 64, 16, 0, 0, 1, cfg_p1, None,
            ).unwrap();
            let _ = mock_f.take_events();
            // Fault right after L1 while L2 is Prefetching in slot 1.
            gm_f.stream.as_ref().unwrap().fault.set(Some(StreamFault::BetweenLayers(1)));
            assert!(gm_f.step(1).is_err());
            let evs = mock_f.take_events();
            assert!(evs.contains(&MockEvent::CopyJoin));
            assert!(evs.contains(&MockEvent::SyncFreed));
            for slot in &gm_f.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
            gm_f.reset().unwrap();
            gm_f.step(1).unwrap();
            for slot in &gm_f.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
        }

        // 4. Non-contiguous schedule with lookahead: L0 resident, L1 partial, L2 resident (gap!),
        //    L3 streamed, L4 streamed -> lookahead must jump across L2 (prefetch L3 during L1).
        {
            let mut promoted = vec![(1, "attn_qkv.weight")];
            for name in layer_dense_tensor_names(&m, 2) {
                promoted.push((2, name));
            }
            let plan = DensePlacementPlan::with_promoted(&m, 1, &promoted).unwrap();
            let mock_nc = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm_nc = GpuModel::load_with_placement(
                &m, Box::new(MockHandle(mock_nc.clone())), 64, 16, 0, 0, plan, cfg_p1, None,
            ).unwrap();
            assert_eq!(gm_nc.stream.as_ref().unwrap().streamed_layers, vec![1, 3, 4]);
            let _ = mock_nc.take_events();
            gm_nc.step(1).unwrap();
            let st_nc = gm_nc.stream_stats().unwrap();
            assert_eq!(st_nc.prefetch, 1);
            assert_eq!(st_nc.htod_transfers, 3);
            assert_eq!(st_nc.slot_transfers, [2, 1]);
            assert_eq!(st_nc.ready_waits, 3);
            for slot in &gm_nc.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
        }
    }

    #[test]
    fn failed_async_transfer_drains_and_quarantines_on_drain_failure() {
        let dir = TempDir::new("async_transfer_fault");
        let path = dir.path().join("q35_fault.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts { layers: 4, ..Qwen35Opts::default() });
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();
        let cfg = WeightStreamConfig::async_double_prefetch();

        // 1. Recoverable async transfer submission error inside `copy_independent`:
        //    stream_operation drains via copy_join + sync_freed, resets slots to Idle, and recovers on reset().
        {
            let mock = MockGpu::new("cuda", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 1, cfg, None,
            ).unwrap();
            let _ = mock.take_events();
            *mock.fail_htod_in_copy.lock().unwrap() = Some("injected async transfer error".into());
            let err = gm.step(1).unwrap_err();
            assert!(format!("{err:#}").contains("reset before continuing"));
            let evs = mock.take_events();
            let pos_join = evs.iter().rposition(|e| *e == MockEvent::CopyJoin).expect("must drain via copy_join");
            let pos_sync = evs.iter().rposition(|e| *e == MockEvent::SyncFreed).expect("must drain via sync_freed");
            assert!(pos_join < pos_sync, "copy_join must run before sync_freed");
            assert_eq!(gm.stream.as_ref().unwrap().health, StreamHealth::ResetRequired);
            for slot in &gm.stream.as_ref().unwrap().slots {
                assert_eq!(slot.state.get(), SlotState::Idle);
            }
            gm.reset().unwrap();
            assert_eq!(gm.stream.as_ref().unwrap().health, StreamHealth::Ready);
            gm.step(1).unwrap();
        }

        // 2. Partial submission error where backend copy-queue drain itself failed:
        //    must quarantine immediately to ReloadRequired so neither step() nor reset() reuses buffers.
        {
            let mock = MockGpu::new("hip", 512 << 20, 1024 << 20);
            let mut gm = GpuModel::load_with_stream_config(
                &m, Box::new(MockHandle(mock.clone())), 64, 16, 0, 0, 1, cfg, None,
            ).unwrap();
            let _ = mock.take_events();
            *mock.fail_htod_in_copy.lock().unwrap() = Some("hip copy drain failed after partial submission".into());
            let err = gm.step(1).unwrap_err();
            assert!(format!("{err:#}").contains("unrecoverable streamed dense GPU error"));
            assert_eq!(gm.stream.as_ref().unwrap().health, StreamHealth::ReloadRequired);
            assert!(gm.step(1).is_err());
            assert!(gm.reset().is_err());
        }
    }

    #[test]
    fn first_full_prefill_explicit_margin_two_gib_budget_and_vulkan_residency_guard() {
        let dir = TempDir::new("first_prefill_vulkan_guard");
        let path = dir.path().join("q35_moe.gguf");
        write_qwen35_gguf(&path, &Qwen35Opts { layers: 4, moe: true, ..Qwen35Opts::default() });
        let g = Gguf::open(&path).unwrap();
        let m = Model::load(&g).unwrap();

        // 1. Simulated 2 GiB CUDA budget with explicit 256 MiB VRAM margin:
        //    `DeviceBudget` accounts separately for resident weights, staging, KV, saved state,
        //    prefill scratch, expert metadata, and explicit margin; first full prefill succeeds cleanly.
        let explicit_margin = 256usize << 20;
        let cap_2g = 2usize << 30;
        let mock_cuda = MockGpu::new("cuda", cap_2g, cap_2g);
        let experts = ExpertCache::planned_budget_reservation(&m, 16 << 20, false, false).unwrap();
        let coord = GpuModel::coordinate_stream_budget(
            &m,
            &MockHandle(mock_cuda.clone()),
            64,
            16,
            2,
            explicit_margin,
            WeightStreamConfig::async_double_prefetch(),
            experts,
            cap_2g,
        ).unwrap();
        assert!(coord.baseline_budget.check_invariants());
        assert!(coord.selected_budget.check_invariants());
        assert!(coord.baseline_budget.resident_dense_bytes > 0);
        assert!(coord.baseline_budget.staging_bytes > 0);
        assert!(coord.baseline_budget.kv_cache_bytes > 0);
        assert!(coord.baseline_budget.saved_state_bytes > 0);
        assert!(coord.baseline_budget.prefill_scratch_bytes > 0);
        assert!(coord.baseline_budget.expert_metadata_bytes > 0);
        assert_eq!(coord.baseline_budget.reserve_bytes, explicit_margin);

        let mut gm_cuda = GpuModel::load_with_stream_config(
            &m,
            Box::new(MockHandle(mock_cuda.clone())),
            64,
            16,
            explicit_margin,
            0,
            2,
            WeightStreamConfig::async_double_prefetch(),
            None,
        ).unwrap();
        // First full prefill allocates saved state + runs full chunk without violating explicit margin.
        let tokens: Vec<u32> = (1..=16).collect();
        gm_cuda.prefill(&tokens).unwrap();
        gm_cuda.step(17).unwrap();

        // 2. Vulkan MoE streaming residency guard: neither `vram_reserve` nor `shrink_for_warmup`
        //    may evict required resident experts when `moe_stream_partial_cache_supported()` is false.
        let mock_vk = MockGpu::with_capability("vulkan", cap_2g, cap_2g, AsyncCopyCapability::SingleQueueGpuAsync);
        let mut gm_vk = GpuModel::load_with_stream_config(
            &m,
            Box::new(MockHandle(mock_vk.clone())),
            64,
            16,
            explicit_margin,
            0,
            2,
            WeightStreamConfig::async_single(),
            None,
        ).unwrap();
        assert!(!gm_vk.can_reclaim_experts());
        let slots_before = gm_vk.cache.as_ref().unwrap().slots();
        assert!(gm_vk.cache.as_ref().unwrap().fully_resident());
        assert!(!gm_vk.shrink_for_warmup().unwrap(), "warmup shrink must not evict required Vulkan MoE streaming experts");
        assert_eq!(gm_vk.cache.as_ref().unwrap().slots(), slots_before);
        // Asking `/v1/vram` to reclaim almost all VRAM must fail closed without shrinking the expert cache.
        let err = gm_vk.vram_reserve(Some(cap_2g - (1 << 20))).unwrap_err();
        assert!(format!("{err:#}").contains("full expert residency"));
        assert_eq!(gm_vk.cache.as_ref().unwrap().slots(), slots_before);
        assert!(gm_vk.cache.as_ref().unwrap().fully_resident());
        gm_vk.prefill(&tokens).unwrap();
    }
}
