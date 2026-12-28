"""Test the shared ordinary-Q activation and dot code with the Q2_K host warp shim."""

import os
import runpy
import subprocess
import tempfile
from pathlib import Path

# Running the existing fixture also verifies that the neighboring D2S6 implementation is unchanged.
q2k = runpy.run_path(str(Path(__file__).with_name("q2k_mmq_host.py")))
s = q2k["source"]

def between(start, end):
    return s[s.index(start):s.index(end, s.index(start) + len(start))]

shared = (
    r"""
struct float4 { float x, y, z, w; };
struct int2 { int x, y; };
struct int4 { int x, y, z, w; };
int2 make_int2(int a, int b) { return {a, b}; }
int4 make_int4(int a,int b,int c,int d) { return {a,b,c,d}; }
int __float2int_rn(float x) { return int(std::nearbyint(x)); }
unsigned __activemask() { return 0xffffffffu; }
u32 ld16(const u8* p) { u16 v; std::memcpy(&v,p,2); return v; }
float ldh(const u8* p) { return h2f(u16(ld16(p))); }
u32 add_bytes(u32 a, u32 b, int sign) {
    u32 v = 0;
    for (int j=0; j<32; j+=8) v |= u32(u8((a>>j) + sign*int(u8(b>>j)))) << j;
    return v;
}
u32 __vadd4(u32 a, u32 b) { return add_bytes(a,b,1); }
u32 __vsub4(u32 a, u32 b) { return add_bytes(a,b,-1); }
float warp_sum(float x) {
    for (int b=16; b>0; b/=2) x += __shfl_xor_sync(0xffffffff,x,b);
    return x;
}
#define Q8_ROW(cols) ((cols) + (cols)/8 + (cols)/4)
"""
    + between("template <int T> __device__ __forceinline__ const u8* q41_blk", "template <int T> __device__ __forceinline__ void deq8_q41")
    + between("template <int T> struct QI41", "template <int T> __device__ __forceinline__ void deq8_q40")
    + between("template <bool Q8_1 = false, bool DS = false>", "// Quantize x[0, n)")
    + between("template <int T>\n__device__ __forceinline__ float ordinary_mmvq_dot", "// A super-block read split")
    + between("template <int Layout = 0>", "// grid = rows of x, block = 256")
    + between("#if (STRATA_HIP && STRATA_WMMA) ||", "// int8 tensor-core mma")
)

fixture = r"""
constexpr int tokens=9;
void quantize(int cols, const std::vector<float>& v, std::vector<signed char>& codes, std::vector<u32>& ds) {
    for (int t=0; t<tokens; ++t) {
        for (int base=0; base<cols; base+=256) {
            std::array<signed char,256> q{};
            std::array<float,8> d{};
            wave(0,{},[&](int lane) {
                float f[8]{};
                for (int j=0; j<8 && base+lane*8+j<cols; ++j) f[j]=v[t*cols+base+lane*8+j];
                quant8<true,true>({f[0],f[1],f[2],f[3]},{f[4],f[5],f[6],f[7]},lane*8,q.data(),d.data());
            });
            int n=std::min(256,cols-base);
            std::copy_n(q.begin(),n,codes.begin()+t*cols+base);
            std::memcpy(ds.data()+(t*cols+base)/32,d.data(),n/8);
        }
        for (int b=0; b<cols; b+=32) {
            float peak=0;
            for (int i=0;i<32;++i) peak=std::max(peak,std::abs(v[t*cols+b+i]));
            float d=peak/127;
            int sum=0;
            for (int i=0;i<32;++i) {
                int c=d?int(std::round(v[t*cols+b+i]/d)):0;
                assert(c==codes[t*cols+b+i]);
                sum+=c;
            }
            assert(ds[(t*cols+b)/32]==(u32(f2h(d)) | (u32(f2h(d*sum))<<16)));
        }
    }
    // Zero block, then exact positive and negative half ties.
    assert(ds[0]==0 && ds[1]==(0x57f0u<<16 | 0x3c00u));
    assert(codes[32]==127 && codes[33]==1 && codes[34]==-1 && codes[35]==3 && codes[36]==-3);
    // Q8_0's optimized reader widens the same half scale and never reads the sum.
    std::array<signed char,256> q8{};
    std::array<float,8> scale{};
    wave(0,{},[&](int lane) {
        const float* x = v.data()+8*lane;
        quant8<true,false>({x[0],x[1],x[2],x[3]},{x[4],x[5],x[6],x[7]},8*lane,q8.data(),scale.data());
    });
    assert(std::equal(q8.begin(),q8.end(),codes.begin()));
    for (int b=0;b<8;++b) assert(scale[b]==h2f(u16(ds[b])));
}
template<int Layout> void check_prefill(int cols, const std::vector<float>& v) {
    std::vector<u8> row(Q8_ROW(cols)+512,0xff);
    for (int at=0; at<cols; at+=512) wave(0,{},[&](int lane) {
        int i=at+lane*16;
        float values[16]{};
        if (i<cols) std::copy_n(v.data()+i,16,values);
        // Keep lanes active for the host shuffle, but give padded pairs private scratch.
        std::vector<u8> pad(Q8_ROW(cols)+512);
        q8_row16<Layout>(values,i,i<cols?row.data():pad.data(),cols);
    });
    for (int b=0;b<cols;b+=32) {
        float peak=0;
        for(int i=0;i<32;++i) peak=std::max(peak,std::abs(v[b+i]));
        float inverse=peak?127/peak:0, d=inverse?1/inverse:0;
        int sum=0;
        for(int i=0;i<32;++i) {
            int q=int(std::round(v[b+i]*inverse));
            assert(q==int8_t(row[b+i]));
            sum+=q;
        }
        float scale;
        std::memcpy(&scale,row.data()+cols+b/8,4);
        assert(scale==(Layout==1?d:h2f(f2h(d))));
        if constexpr(Layout==2) {
            float halves[2];
            std::memcpy(halves,row.data()+cols+cols/8+b/4,8);
            assert(halves[0]==h2f(f2h(d*sum)) && halves[1]==0);
        }
    }
}
template<int T,int Bytes> void check_dot(int cols,const std::vector<signed char>& x,const std::vector<u32>& ds) {
    constexpr bool affine=T==3||T==7, q5=T==6||T==7;
    std::vector<u8> w(cols/32*Bytes);
    for(int b=0;b<cols/32;++b) {
        auto p=w.data()+b*Bytes;
        u16 d=f2h((b&1)?0.03129f:0.02431f), m=f2h(-0.1373f);
        std::memcpy(p,&d,2);
        if constexpr(affine) std::memcpy(p+2,&m,2);
        if constexpr(q5) std::fill_n(p+(affine?4:2),4,0xff);
        std::fill_n(p+(affine?4:2)+(q5?4:0),16,0x39);
    }
    std::array<float,tokens*2> y;
    y.fill(99);
    wave(0,{},[&](int) { gemv_row_ordinary<T,Bytes*8>(w.data(),x.data(),(const float*)ds.data(),y.data(),0,cols,tokens,2); });
    double max_error=0;
    for(int t=0;t<tokens;++t) {
        double expected=0;
        for(int b=0;b<cols/32;++b) {
            int dot=0;
            for(int i=0;i<32;++i) dot+=(q5?16+(i<16?9:3):(i<16?9:3))*x[t*cols+b*32+i];
            u32 a=ds[t*cols/32+b];
            float xd=h2f(u16(a)), xs=h2f(u16(a>>16)), wd=ldh(w.data()+b*Bytes);
            if constexpr(affine) {
                float m=ldh(w.data()+b*Bytes+2);
#if STRATA_HIP || __CUDA_ARCH__ != 610
                expected+=double(dot)*h2f(f2h(wd*xd))+h2f(f2h(m*xs));
#else
                expected+=double(dot)*(wd*xd)+m*xs;
#endif
            } else expected+=wd*(double(dot)*xd-(q5?16:8)*xs);
        }
        double error=std::abs(y[t*2]-expected);
        assert(error<0.01 && y[t*2+1]==99);
        max_error=std::max(max_error,error);
    }
    std::printf("Q%d_%d width %d max MMVQ dot error %.9g\n",q5?5:4,affine?1:0,cols,max_error);
}
int main() {
    for(int cols:{896,2304}) {
        std::vector<float> x(tokens*cols);
        for(int t=0;t<tokens;++t) for(int i=0;i<cols;++i) x[t*cols+i]=float((t*13+i*17)%503-251)/(29+t);
        std::fill_n(x.begin(),64,0);
        x[32]=127;x[33]=.5f;x[34]=-.5f;x[35]=2.5f;x[36]=-2.5f;
        std::vector<signed char> q(x.size());
        std::vector<u32> ds(x.size()/32);
        quantize(cols,x,q,ds);
        check_prefill<1>(cols,x); check_prefill<2>(cols,x);
        check_dot<2,18>(cols,q,ds); check_dot<3,20>(cols,q,ds);
        check_dot<6,22>(cols,q,ds); check_dot<7,24>(cols,q,ds);
    }
    const float wd=.03125f, xd=.0625f, xs=-1.5f, wm=.25f, dot=148;
    assert((ordinary_mmq_fold<6>(0,dot,wd,0,xd,0)==dot*wd*xd));
    assert((ordinary_mmq_fold<8>(0,dot,wd,0,xd,0)==dot*wd*xd));
    assert((ordinary_mmq_fold<3>(0,dot,wd,wm,xd,xs)==dot*wd*xd-wm*xs));
    assert((ordinary_mmq_fold<7>(0,dot,wd,wm,xd,xs)==dot*wd*xd-wm*xs));
    if constexpr(ordinary_mmq_mma) assert((ordinary_mmq_fold<2>(0,dot,wd,0,xd,xs)==dot*wd*xd));
    else assert((ordinary_mmq_fold<2>(0,dot,wd,0,xd,xs)==wd*(dot*xd-8*xs)));
}
"""

with tempfile.TemporaryDirectory(prefix="strata-ordinary-q-") as tmp:
    src=Path(tmp)/"fixture.cpp"
    exe=Path(tmp)/"fixture"
    src.write_text(q2k["SHIM"]+shared+fixture)
    for label, flags in (
        ("Pascal",["-DSTRATA_HIP=0","-D__CUDA_ARCH__=610"]),
        ("Volta",["-DSTRATA_HIP=0","-D__CUDA_ARCH__=700"]),
        ("NVIDIA MMA",["-DSTRATA_HIP=0","-D__CUDA_ARCH__=800"]),
        ("AMD WMMA",["-DSTRATA_HIP=1","-DSTRATA_WMMA=1"]),
    ):
        print(label,flush=True)
        subprocess.run([os.environ.get("CXX","c++"),"-std=c++20","-O2","-ffp-contract=off","-pthread",*flags,str(src),"-o",str(exe)],check=True)
        subprocess.run([str(exe)],check=True)
