// Host-mapped memory that the host reads or writes while kernels run (the CPU expert mailbox).
layout(buffer_reference, std430, buffer_reference_align = 4) coherent volatile buffer MB { uint v[]; };
