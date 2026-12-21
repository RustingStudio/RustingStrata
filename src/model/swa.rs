use super::cpu_kv::KvBuf;

/// Map logical token position `pos` to its physical row slot in a KV cache.
/// - `window == 0`: full-attention unbounded storage (slot = `pos`).
/// - `window > 0`: bounded sliding-window ring buffer (slot = `pos % window`).
#[inline]
pub(crate) fn ring_slot(pos: usize, window: usize) -> usize {
    if window > 0 { pos % window } else { pos }
}

/// Store one K or V row at logical position `pos`.
/// - `window == 0`: full-attention unbounded append (physical slot = `pos`).
/// - `window > 0`: bounded sliding-window ring buffer of at most `window` rows (physical slot = `pos % window`),
///   growing with exact capacity up to `window * row.len()` and reusing expired slots in place thereafter.
pub(crate) fn write_row(buf: &mut KvBuf, pos: usize, row: &[f32], window: usize) {
    if window == 0 {
        buf.push_f32(row);
        return;
    }
    let width = row.len();
    let max_elems = window * width;
    let slot = ring_slot(pos, window);
    let off = slot * width;
    if buf.len() < max_elems && off == buf.len() {
        if buf.len() + width > buf.capacity() {
            let target = (buf.capacity() * 2).max(width).min(max_elems);
            buf.reserve_exact(target - buf.len());
        }
        buf.push_f32(row);
    } else {
        if buf.len() < off + width {
            let need = (off + width).min(max_elems);
            if need > buf.capacity() {
                buf.reserve_exact(need - buf.len());
            }
            buf.resize_zero(need);
        }
        buf.write_slice_f32(off, row);
    }
}
