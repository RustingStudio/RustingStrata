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
pub(crate) const GEMM_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/deq.metal"),
    "\n",
    include_str!("shaders/gemm.metal")
);
pub(crate) const OPS_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/kv.metal"),
    "\n",
    include_str!("shaders/ops.metal")
);
pub(crate) const ATTN_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/kv.metal"),
    "\n",
    include_str!("shaders/attn.metal")
);
pub(crate) const HC_PLE_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/hc_ple.metal")
);
pub(crate) const DELTANET_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/deltanet.metal")
);
pub(crate) const MOE_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/moe.metal")
);
pub(crate) const QSA_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/qsa.metal")
);
pub(crate) const NEMO_MSL: &str = concat!(
    include_str!("shaders/common.metal"),
    "\n",
    include_str!("shaders/nemo.metal")
);
