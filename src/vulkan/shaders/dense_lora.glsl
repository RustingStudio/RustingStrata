// B A of a LoRA adapter for 16 rows of its matrix, for the kernels that turn the weights into the format a prompt chunk's products read: with B A added there,
// the products carry the adapter at no cost of their own. As `AdapterSteps` has the factors: A [rank][cols] and B [rows][bs] in F32, B with zeros past the
// rank; multiplied as halves, summed in f32, and as halves into shared memory. TILES: 16 x 16 tiles a subgroup, so that a call makes 128 TILES columns.
#define LORA_TILES (8 * 16 * TILES)
shared uint dd[8 * LORA_TILES], ixs[128];  // dd: column after column, 16 rows each
#define LACC coopmat<float, gl_ScopeSubgroup, 16, 16, gl_MatrixUseAccumulator>
#define LB coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseA>
#define LA coopmat<float16_t, gl_ScopeSubgroup, 16, 16, gl_MatrixUseB>
void lora_table() { for (uint i = gl_LocalInvocationID.x; i < 128; i += 256) ixs[i] = packFloat2x16(f16vec2(2 * i, 2 * i + 1)); }
// Rows r0 .. r0 + 15, columns c0 ..; barriers around it are the caller's. An invocation holds rows 8 (lane / 16) .. + 7 of column lane % 16 of a B matrix and of an
// accumulator (`coop_layout` checks it); where it holds an A matrix the table says.
void lora(uint r0, uint c0) {
    F32 a = F32(p.la), b = F32(p.lb);
    uint lane = LANE, lo = 8 * (lane >> 4), cw = 16 * TILES * WARP + (lane & 15);
    LB at;
    coopMatLoad(at, ixs, 0, 8, gl_CooperativeMatrixLayoutRowMajor);
    LACC c[TILES];
    [[unroll]] for (uint j = 0; j < TILES; j++) c[j] = LACC(0.0);
    for (uint k0 = 0; k0 < p.rank; k0 += 16) {
        LB bm;
        [[unroll]] for (uint e = 0; e < 8; e++) { uint v = uint(at[e]); bm[e] = float16_t(b.v[(r0 + (v >> 4)) * p.bs + k0 + (v & 15)]); }
        [[unroll]] for (uint j = 0; j < TILES; j++) {
            LA am;
            uint col = min(c0 + cw + 16 * j, p.cols - 1);
            [[unroll]] for (uint e = 0; e < 8; e++) am[e] = float16_t(a.v[min(k0 + lo + e, p.rank - 1) * p.cols + col]);
            c[j] = coopMatMulAdd(bm, am, c[j]);
        }
    }
    [[unroll]] for (uint j = 0; j < TILES; j++) [[unroll]] for (uint e = 0; e < 4; e++) dd[8 * (cw + 16 * j) + lo / 2 + e] = packFloat2x16(f16vec2(c[j][2 * e], c[j][2 * e + 1]));
}
float lora_at(uint r, uint c) { return unpackHalf2x16(dd[8 * c + r / 2])[r & 1]; }
