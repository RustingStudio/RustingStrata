//! Runtime MSL 3.2 shader sources for the Metal backend.

pub(crate) const DEQ_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/deq.metal")
);
pub(crate) const GEMV_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/deq.metal"),
    "\n",
    include_str!("shaders/gemv.metal")
);
pub(crate) const OPS_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/ops.metal")
);
pub(crate) const ATTN_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/attn.metal")
);
