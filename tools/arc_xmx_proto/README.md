# Intel Arc XMX (cooperative matrix) GEMM prototypes

Standalone Vulkan programs (C + GLSL) that measure int8 / f16 cooperative-matrix GEMMs on an Intel Arc A770 (DG2, Mesa 26.2).
They are measurement tools, not part of the engine. Build: `glslc --target-env=vulkan1.3 -O -o x.spv x.comp; gcc -O2 -o x x.c -lvulkan`.

- `coopq.c`: lists the cooperative-matrix shapes (DG2: 8x8x16 f16 -> f32, 8x8x32 s8/u8 -> s32, subgroup size 8).
- `xmx.c` + `xmx2.comp`: int8 GEMM, tile staged in SLM. `xmx3.c` + `xmx3.comp`: the same with per-32-block float scales (Q8_0-like).
- `xmxf.c` + `xmxf.comp`: f16 expert GEMM over a ragged tile list (about 40 positions per expert, as in MoE prefill).

Findings (1024 x 8192 x 2048 int8: 17.1 TOPS with scaling vs 7.9 for `gemmi_mm`; 205 experts x 512 rows x K 2048 f16:
4.8 ms vs 16 ms for `gemm_f_mm`): see docs/SUPPORTED_GPUS.md#intel-arc-vulkan. The accumulator layout on Intel is component e of lane l = C[row e][column l].
A 8x8 int32 / f32 accumulator takes 8 GRFs, so more than 2 x 2 accumulators per subgroup spill (128 GRF).
