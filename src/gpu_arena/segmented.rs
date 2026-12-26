//! Independently allocated segment planning for indirect expert storage (PR #525).
//!
//! Shared by CUDA, HIP, and non-sparse Vulkan so pools can shrink/grow incrementally
//! without sparse virtual address ranges.

/// Default segment size for independently allocated segmented expert caches (64 MiB).
pub const DEFAULT_SEGMENT: usize = 64 << 20;

/// Pure sizing plan for partitioning `slots` of `slot_bytes` across independent GPU segments.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SegmentPlan {
    pub slot_bytes: usize,
    pub slots_per_segment: usize,
    pub segment_slots: Vec<usize>,
    pub address_table_bytes: usize,
}

impl SegmentPlan {
    /// Plan initial segments for `slots` resident experts out of `capacity` logical slots,
    /// matching PR #525's split rule (at least 2 segments when `slots >= 2` so shrink can retire tails).
    pub fn build(slot_bytes: usize, capacity: usize, slots: usize, seg_target: usize) -> Self {
        let mut per_seg = (seg_target / slot_bytes.max(1)).max(1);
        if slots >= 2 && per_seg >= slots {
            per_seg = (slots / 2).max(1);
        }
        let mut segment_slots = Vec::new();
        let mut left = slots;
        while left > 0 {
            let take = left.min(per_seg);
            segment_slots.push(take);
            left -= take;
        }
        Self {
            slot_bytes,
            slots_per_segment: per_seg,
            segment_slots,
            address_table_bytes: capacity.max(slots) * std::mem::size_of::<u64>(),
        }
    }

    pub fn total_slot_bytes(&self) -> usize {
        self.segment_slots.iter().map(|&n| n * self.slot_bytes).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segment_plan_splits_multi_slot_pools_and_sizes_table() {
        let p = SegmentPlan::build(1 << 20, 12, 8, DEFAULT_SEGMENT);
        assert_eq!(p.segment_slots, vec![4, 4]);
        assert_eq!(p.total_slot_bytes(), 8 << 20);
        assert_eq!(p.address_table_bytes, 12 * 8);

        let p2 = SegmentPlan::build(16 << 20, 10, 10, 32 << 20);
        assert_eq!(p2.segment_slots, vec![2, 2, 2, 2, 2]);
        assert_eq!(p2.total_slot_bytes(), 160 << 20);
    }
}
