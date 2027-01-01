// Q4SHR001 stores a 128-byte global code and one 384-byte residual per layer pair.
// Use the portable RoPE implementation, including on devices without FP64.
#define NO_FP64
#define NO_FP16
#include "common.glsl"
const vec2 KV_FREQ = vec2(0.6042963862419128, 3.996220021562635e-9); // 10^(-7/32), hi and lo
uint selected_count(I32 sel, I32 step) { return uint(sel.v[0] < 0 ? step.v[0]+1 : sel.v[0]); }
uint cell(I32 sel, uint t) { return sel.v[0] < 0 ? t : uint(sel.v[t+1]); }
int exact_row(uint pos, uint base) { return pos<4 ? int(pos) : (pos>=base ? int(pos-base+4) : -1); }
uint code_at(U8 global_band, U8 pair_band, uint pos, uint j) {
    return j<128 ? uint(global_band.v[(pos-4)*128+j]) : uint(pair_band.v[(pos-4)*384+j-128]);
}
float level(uint x) { return float(x&15u)*2.0-15.0; }
