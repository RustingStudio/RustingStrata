use crate::backend::{Backend, Buf};
use crate::model::Model;

/// The GPU's share of the experts that missed the cache: in a layer where a token misses at least `hmin`
/// experts, `moe_route` gives the last of them to the GPU, which runs it with `moe_gemv` over the expert's weights in
/// pinned host memory (read over PCIe, beside the CPU worker's experts) instead of leaving it to the CPU. Needs the
/// model file in anonymous memory (`--arena`, gguf.rs), which the backend pins (`host_register`).
/// `--host-share N` sets `hmin` (default 0: off; with the pinned CPU pool it measured slower).
pub(super) struct HostShare {
    pub(super) hid: Buf,
    pub(super) hmin: i32,
    pub(super) layers: Vec<Option<HostLayer>>,
}

/// Thread blocks of a host-share GEMV (per matrix): enough loads in flight to fill the PCIe link, few SMs held.
pub(super) const HOST_BLOCKS: usize = 8;

/// One layer's expert tensors in host memory: gate and up (`up_off` bytes after gate, the same stride), down.
#[derive(Clone, Copy)]
pub(super) struct HostLayer {
    pub(super) gate: u64,
    pub(super) up_off: i64,
    pub(super) down: u64,
    pub(super) stride_gu: usize,
    pub(super) stride_d: usize,
}

/// Translate a tensor contained entirely in one registered span into its device address.
fn host_device_address(data: &[u8], pinned: &[(usize, usize, u64)]) -> Option<u64> {
    let start = data.as_ptr() as usize;
    pinned.iter().find_map(|&(host, len, device)| {
        let offset = start.checked_sub(host)?;
        if offset > len.checked_sub(data.len())? {
            return None;
        }
        device.checked_add(offset as u64)
    })
}

impl HostShare {
    /// Whether `new` can build a share for this model, without registering or allocating anything: `--host-share` at 2
    /// or more, a backend that pins the arena, the model's expert arena there, no hadamard rotation and no LoRA. The
    /// load asks this to size the room the share's hidden buffer takes after the expert slots.
    pub(super) fn will_build(m: &Model, gpu: &dyn Backend) -> bool {
        m.w.g.moe.host_share >= 2 && gpu.host_share() && !m.w.g.anon_spans().is_empty()
            && m.cfg.hadamard.is_none() && m.loras.is_empty()
    }

    /// Bytes `new` allocates on the GPU for this model: the hidden buffer, a `TMAX` x `n_expert_used` i32 table.
    pub(super) fn device_bytes(m: &Model) -> usize { 4 * crate::cpu_worker::TMAX * m.cfg.n_expert_used }

    pub(super) fn new(
        m: &Model,
        gpu: &dyn Backend,
        moe_layers: &[usize],
    ) -> anyhow::Result<Option<HostShare>> {
        let c = &m.cfg;
        let hmin = m.w.g.moe.host_share;
        // The arena is pinned with or without the share: prompt staging then copies from it with one DMA. This runs
        // before the build conditions, so a model without a share still gets the pinned staging.
        let mut pinned = Vec::new();
        if gpu.host_share() {
            for (host, len) in m.w.g.anon_spans() {
                if let Some(device) = gpu.host_register(host, len)? {
                    pinned.push((host, len, device));
                }
            }
        }
        // `will_build` holds the conditions that do not need the arena registered, and it is what the load asks to
        // size the room after the expert slots, so the two cannot disagree.
        if !Self::will_build(m, gpu) || pinned.is_empty() {
            return Ok(None);
        }
        let device_address = |data: &[u8]| host_device_address(data, &pinned);
        let mut layers = vec![None; c.n_layer + 1];
        for &il in moe_layers {
            let (Ok(g), Ok(u), Ok(d)) = (
                m.w.layer(il, "ffn_gate_exps.weight"),
                m.w.layer(il, "ffn_up_exps.weight"),
                m.w.layer(il, "ffn_down_exps.weight"),
            ) else {
                continue;
            };
            if g.ty != u.ty || g.data.len() != u.data.len() {
                continue;
            }
            let (Some(gate), Some(up), Some(down)) = (
                device_address(g.data),
                device_address(u.data),
                device_address(d.data),
            ) else {
                continue;
            };
            layers[il] = Some(HostLayer {
                gate,
                up_off: up.wrapping_sub(gate) as i64,
                down,
                stride_gu: g.data.len() / c.n_expert,
                stride_d: d.data.len() / c.n_expert,
            });
        }
        let n = layers.iter().flatten().count();
        if n == 0 {
            return Ok(None);
        }
        crate::say!(
            "host share: {n} MoE layers read a missed expert over PCIe when a token misses at least {hmin} (--host-share)"
        );
        Ok(Some(HostShare {
            hid: gpu.zeros::<i32>(Self::device_bytes(m) / 4)?,
            hmin,
            layers,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::host_device_address;

    #[test]
    fn host_device_address_uses_the_cuda_base_of_each_span() {
        let bytes = [0u8; 16];
        let host = bytes.as_ptr() as usize;
        let spans = [(host, 4, 0x1000), (host + 8, 4, 0x2000)];

        assert_eq!(host_device_address(&bytes[2..4], &spans), Some(0x1002));
        assert_eq!(host_device_address(&bytes[9..12], &spans), Some(0x2001));
        assert_eq!(host_device_address(&bytes[3..5], &spans), None);
        assert_eq!(host_device_address(&bytes[7..9], &spans), None);
        assert_eq!(host_device_address(&bytes[2..10], &spans), None);
    }
}
