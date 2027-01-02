typedef unsigned short H;
typedef unsigned char U;
__device__ float to_float(H x) {
    float v;
    asm("cvt.f32.f16 %0,%1;" : "=f"(v) : "h"(x));
    return v;
}
__device__ H to_half(float x) {
    H v;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(v) : "f"(x));
    return v;
}
__device__ int quantize(float v) {
    return min(15, max(0, __float2int_rn((v + 15.f) * .5f)));
}
extern "C" __global__ void shared_append(const float *row,H *exact,const int *step,int base) {
    int i=blockIdx.x*256+threadIdx.x;
    exact[(4+step[0]-base)*512+i]=to_half(row[i]);
}

// Q4SHR001: 256 coordinates common to all ten attention layers and
// 768 residual coordinates per consecutive pair. One code per position.
// Qwen4 uses a fixed RoPE base. Store the double-precision CUDA values
// of pow(1.e7, -lane / 32.) once instead of repeating it per position.
__device__ static const double rope_frequency[32] = {
    1.0, 0.6042963902381328, 0.36517412725483767, 0.220673406908459,
    0.1333521432163324, 0.08058421877614819, 0.04869675251658631, 0.029427271762092817,
    0.01778279410038923, 0.010746078283213174, 0.006493816315762113, 0.003924189758484535,
    0.0023713737056616554, 0.0014330125702369627, 0.0008659643233600653, 0.0005232991146814947,
    0.00031622776601683794, 0.00019109529749704405, 0.00011547819846894581, 6.978305848598664e-05,
    4.216965034285822e-05, 2.5482967479793464e-05, 1.539926526059492e-05, 9.305720409296989e-06,
    5.62341325190349e-06, 3.3982083289425593e-06, 2.0535250264571465e-06, 1.2409377607517195e-06,
    7.498942093324558e-07, 4.531583637600818e-07, 2.738419634264361e-07, 1.6548170999431816e-07,
};
__device__ float rotated(const float *mean, int i, int pos) {
    if ((i&255)>=64) return mean[i];
    double sn,cs;
    sincos((double)pos*rope_frequency[i&31],&sn,&cs);
    return mean[i]*(float)cs + (i&32 ? 1.f:-1.f)*mean[i^32]*(float)sn;
}
// Same head-major byte layout and half rounding as ldkv in kernels.cu.
// Only the sinks and tail are materialized. Other values feed the current tile.
__device__ H read_input(const H *src, unsigned index, unsigned mode) {
    if(mode==0)return src[index];
    unsigned col=index%256, bytes=mode==1?256:128;
    const U *head=(const U*)src+(index/256)*(bytes+16);
    float scale=to_float(((const H*)(head+bytes))[col/32]);
    int q=mode==1?(int)((const signed char*)head)[col]
                 :(int)((head[col/2]>>((col&1)*4))&15)-8;
    return to_half(scale*q);
}
extern "C" __global__ void shared_keep(const H *src,H *dst,unsigned base,unsigned mode) {
    unsigned t=blockIdx.x,col=blockIdx.y*256+threadIdx.x;
    unsigned pos=t<4?t:base+t-4;
    dst[t*512+col]=read_input(src,pos*512+col,mode);
}
extern "C" __global__ void shared_center(const H *src,const float *mean,float *out,int start,int key,unsigned mode) {
    int col=blockIdx.y*256+threadIdx.x, pos=start+blockIdx.x;
    out[blockIdx.x*512+col]=to_float(read_input(src,pos*512+col,mode))-(key?rotated(mean,col,pos):mean[col]);
}
extern "C" __global__ void shared_pack(const float *src,U *dst,int start,unsigned width) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    dst[(start-4)*width+j]=quantize(src[2*j])|(quantize(src[2*j+1])<<4);
}
__device__ float level(int v){return (v&15)*2-15;}
extern "C" __global__ void shared_global(const U *src,float *dst,int start) {
    int j=blockIdx.x*128+threadIdx.x;
    U b=src[(start-4)*128+j];
    dst[2*j]=level(b);
    dst[2*j+1]=level(b>>4);
}

__device__ float sum32(float x) {
    for(int d=16;d;d>>=1) x+=__shfl_xor_sync(0xffffffff,x,d);
    return x;
}
__device__ int count_selected(const int *sel,const int *step) {
    return sel[0]<0? step[0]+1:sel[0];
}
__device__ int cell(const int *sel,int i) {return sel[0]<0?i:sel[1+i];}
__device__ int exact_index(int p,int base){
    return p<4?p:(p>=base?p-base+4:-1);
}
__device__ U code(const U *global,const U *local,int p,int j) {
    return j<128?global[(p-4)*128+j]:local[(p-4)*384+j-128];
}

// Fold the key decoder through the query once per head.
extern "C" __global__ void shared_fold(const float *q,const float *wk,float *fold,int heads) {
    // Four query heads in a GQA group can reuse each decoder load.
    int g=blockIdx.y%2, start=(blockIdx.y/2)*4, h=g*(heads/2)+start;
    int k=8*blockIdx.x+threadIdx.x/32,lane=threadIdx.x%32;
    float v[4]={};
    for(int i=lane;i<256;i+=32){
        float w=wk[k*512+g*256+i];
        #pragma unroll
        for(int r=0;r<4;r++)if(start+r<heads/2)v[r]+=w*q[(h+r)*256+i];
    }
    #pragma unroll
    for(int r=0;r<4;r++)if(start+r<heads/2){
        float x=sum32(v[r]);
        if(!lane)fold[(h+r)*1024+k]=x;
    }
}
// All query heads use the same RoPE angles at a selected position.
extern "C" __global__ void shared_phases(const int *sel,const int *step,float2 *angles,int base){
    int t=8*blockIdx.x+threadIdx.x/32,lane=threadIdx.x%32;
    if(t>=count_selected(sel,step))return;
    int p=cell(sel,t);
    if(exact_index(p,base)>=0)return;
    double sn,cs;
    sincos((double)p*rope_frequency[lane],&sn,&cs);
    angles[32*t+lane]=make_float2((float)sn,(float)cs);
}
// Historical logits are dot products in code space. Exact sinks, suffix
// and generated rows compete with those logits in the same softmax.
extern "C" __global__ void shared_scores(const float *q,const float *fold,const float *mean,
    const U *global,const U *local,const H *exact,const int *sel,const int *step,
    const float2 *angles,float *scores,int base,int heads){
    int t=8*blockIdx.x+threadIdx.x/32,lane=threadIdx.x%32;
    if(t>=count_selected(sel,step))return;
    int g=blockIdx.y%2,start=(blockIdx.y/2)*2,h=g*(heads/2)+start;
    int p=cell(sel,t),r=exact_index(p,base);
    bool next=start+1<heads/2;
    float v=0,w=0;
    if(r>=0){
        for(int i=lane;i<256;i+=32){
            float x=to_float(exact[r*512+g*256+i]);
            v+=q[h*256+i]*x;
            if(next)w+=q[(h+1)*256+i]*x;
        }
    }else{
        // A pair of heads shares the gather, nibble conversion and RoPE.
        #pragma unroll
        for(int j=lane;j<512;j+=32){
            U b=code(global,local,p,j);
            float lo=level(b),hi=level(b>>4);
            const float2 *row=(const float2*)fold+h*512+j;
            v+=row[0].x*lo+row[0].y*hi;
            if(next)w+=row[512].x*lo+row[512].y*hi;
        }
        float2 sc=angles[32*t+lane];
        const float *m=mean+g*256;
        const float *x=q+h*256;
        float a=m[lane]*sc.y-m[lane+32]*sc.x;
        float b=m[lane+32]*sc.y+m[lane]*sc.x;
        v+=x[lane]*a;
        v+=x[lane+32]*b;
        if(next){
            w+=x[256+lane]*a;
            w+=x[256+lane+32]*b;
        }
        for(int i=lane+64;i<256;i+=32){
            v+=x[i]*m[i];
            if(next)w+=x[256+i]*m[i];
        }
    }
    v=sum32(v);
    if(next)w=sum32(w);
    if(!lane){
        scores[h*2052+t]=v*(1.f/16);
        if(next)scores[(h+1)*2052+t]=w*(1.f/16);
    }
}
extern "C" __global__ void shared_softmax(float *scores,const int *sel,const int *step){
    int i=threadIdx.x,n=count_selected(sel,step);
    float *s=scores+blockIdx.x*2052;
    __shared__ float buf[256];
    float peak=-3.4e38f;
    for(int t=i;t<n;t+=256)peak=fmaxf(peak,s[t]);
    buf[i]=peak;
    __syncthreads();
    for(int d=128;d;d>>=1){
        if(i<d)buf[i]=fmaxf(buf[i],buf[i+d]);
        __syncthreads();
    }
    peak=buf[0];
    __syncthreads();
    float z=0;
    for(int t=i;t<n;t+=256){s[t]=expf(s[t]-peak); z+=s[t];}
    buf[i]=z;
    __syncthreads();
    for(int d=128;d;d>>=1){
        if(i<d)buf[i]+=buf[i+d];
        __syncthreads();
    }
    for(int t=i;t<n;t+=256)s[t]/=buf[0];
}
// Each split accumulates a weighted latent vector, an exact value vector,
// and the total probability assigned to historical rows.
extern "C" __global__ void shared_pool(const float *scores,const U *global,const U *local,
    const H *exact,const int *sel,const int *step,float *partial,int base,int heads){
    int g=blockIdx.y%2,start=(blockIdx.y/2)*2,h=g*(heads/2)+start,i=threadIdx.x;
    int begin=blockIdx.x*128,n=min(128,count_selected(sel,step)-begin);
    bool next=start+1<heads/2;
    // Load positions and probabilities in coalesced transactions once per split.
    __shared__ int pos[128];
    __shared__ float weight[2][128];
    if(i<n){
        pos[i]=cell(sel,begin+i);
        weight[0][i]=scores[h*2052+begin+i];
        if(next)weight[1][i]=scores[(h+1)*2052+begin+i];
    }
    __syncthreads();
    float a[2]={},b[2]={},c[2]={},d[2]={},y[2]={},mass[2]={};
    #pragma unroll 8
    for(int t=0;t<n;t++){
        int p=pos[t],r=exact_index(p,base);
        if(r>=0){
            float value=to_float(exact[r*512+g*256+i]);
            y[0]+=weight[0][t]*value;
            if(next)y[1]+=weight[1][t]*value;
        }else{
            // Each warp stays in one band. The second byte always belongs
            // to the local band, whose first 128 bytes follow the global band.
            const U *src=i<128?global:local;
            int width=i<128?128:384;
            U l=src[(p-4)*width+(i&127)],u=local[(p-4)*384+128+i];
            #pragma unroll
            for(int j=0;j<2;j++)if(j==0 || next){
                float w=weight[j][t];
                a[j]+=w*level(l);b[j]+=w*level(l>>4);
                c[j]+=w*level(u);d[j]+=w*level(u>>4);
                mass[j]+=w;
            }
        }
    }
    #pragma unroll
    for(int j=0;j<2;j++)if(j==0 || next){
        float *dst=partial+((h+j)*17+blockIdx.x)*1281;
        dst[2*i]=a[j];dst[2*i+1]=b[j];dst[512+2*i]=c[j];dst[513+2*i]=d[j];
        dst[1024+i]=y[j];
        if(!i)dst[1280]=mass[j];
    }
}
extern "C" __global__ void shared_merge(const float *partial,float *u){
    int j=blockIdx.x*256+threadIdx.x,h=blockIdx.y;
    if(j>=1281)return;
    float x=0;
    for(int r=0;r<17;r++)x+=partial[(h*17+r)*1281+j];
    u[h*1281+j]=x;
}
extern "C" __global__ void shared_output(const float *u,const float *wv,const float *mean,
    const float *gate,float *out,int heads){
    int g=blockIdx.y%2, start=(blockIdx.y/2)*4, h=g*(heads/2)+start;
    int i=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32,j=g*256+i;
    float v[4]={};
    for(int k=lane;k<1024;k+=32){
        float w=wv[1024*j+k];
        #pragma unroll
        for(int r=0;r<4;r++)if(start+r<heads/2)v[r]+=u[1281*(h+r)+k]*w;
    }
    #pragma unroll
    for(int r=0;r<4;r++)if(start+r<heads/2){
        float x=sum32(v[r]);
        const float *row=u+1281*(h+r);
        if(!lane)out[(h+r)*256+i]=(x+row[1280]*mean[j]+row[1024+i])/(1.f+expf(-gate[(h+r)*512+256+i]));
    }
}
