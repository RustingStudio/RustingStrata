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
__device__ float rotated(const float *mean, int i, int pos) {
    if ((i&255)>=64) return mean[i];
    double sn,cs;
    sincos((double)pos*pow(1.e7,-(double)(i&31)/32.),&sn,&cs);
    return mean[i]*(float)cs + (i&32 ? 1.f:-1.f)*mean[i^32]*(float)sn;
}
extern "C" __global__ void shared_center(const H *src,const float *mean,float *out,int start,int key) {
    int col=blockIdx.y*256+threadIdx.x, pos=start+blockIdx.x;
    out[blockIdx.x*512+col]=to_float(src[pos*512+col])-(key?rotated(mean,col,pos):mean[col]);
}
extern "C" __global__ void shared_pack(const float *src,U *dst,int start) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    dst[(start-4)*blockDim.x+j]=quantize(src[2*j])|(quantize(src[2*j+1])<<4);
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
    int h=blockIdx.y,k=8*blockIdx.x+threadIdx.x/32,lane=threadIdx.x%32;
    int g=h/(heads/2);
    float v=0;
    for(int i=lane;i<256;i+=32) v+=wk[k*512+g*256+i]*q[h*256+i];
    v=sum32(v);
    if(!lane) fold[h*1024+k]=v;
}
// All query heads use the same RoPE angles at a selected position.
extern "C" __global__ void shared_phases(const int *sel,const int *step,float2 *angles,int base){
    int t=8*blockIdx.x+threadIdx.x/32,lane=threadIdx.x%32;
    if(t>=count_selected(sel,step))return;
    int p=cell(sel,t);
    if(exact_index(p,base)>=0)return;
    double sn,cs;
    sincos((double)p*pow(1.e7,-(double)lane/32.),&sn,&cs);
    angles[32*t+lane]=make_float2((float)sn,(float)cs);
}
// Historical logits are dot products in code space. Exact sinks, suffix
// and generated rows compete with those logits in the same softmax.
extern "C" __global__ void shared_scores(const float *q,const float *fold,const float *mean,
    const U *global,const U *local,const H *exact,const int *sel,const int *step,
    const float2 *angles,float *scores,int base,int heads){
    int h=blockIdx.y,t=8*blockIdx.x+threadIdx.x/32,lane=threadIdx.x%32;
    if(t>=count_selected(sel,step))return;
    int g=h/(heads/2),p=cell(sel,t),r=exact_index(p,base);
    float v=0;
    if(r>=0){
        for(int i=lane;i<256;i+=32)v+=q[h*256+i]*to_float(exact[r*512+g*256+i]);
    }else{
        for(int j=lane;j<512;j+=32){
            U b=code(global,local,p,j);
            v+=fold[h*1024+2*j]*level(b)+fold[h*1024+2*j+1]*level(b>>4);
        }
        float2 sc=angles[32*t+lane];
        const float *m=mean+g*256;
        const float *x=q+h*256;
        v+=x[lane]*(m[lane]*sc.y-m[lane+32]*sc.x);
        v+=x[lane+32]*(m[lane+32]*sc.y+m[lane]*sc.x);
        for(int i=lane+64;i<256;i+=32)v+=x[i]*m[i];
    }
    v=sum32(v);
    if(!lane)scores[h*2052+t]=v*(1.f/16);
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
    int h=blockIdx.y,g=h/(heads/2),i=threadIdx.x;
    int begin=blockIdx.x*128,end=min(count_selected(sel,step),begin+128);
    float a=0,b=0,c=0,d=0,y=0,mass=0;
    for(int t=begin;t<end;t++){
        int p=cell(sel,t),r=exact_index(p,base);
        float w=scores[h*2052+t];
        if(r>=0){y+=w*to_float(exact[r*512+g*256+i]);}
        else {
            U l=code(global,local,p,i),u=code(global,local,p,256+i);
            a+=w*level(l);b+=w*level(l>>4);c+=w*level(u);d+=w*level(u>>4);
            mass+=w;
        }
    }
    float *dst=partial+(h*17+blockIdx.x)*1281;
    dst[2*i]=a;dst[2*i+1]=b;dst[512+2*i]=c;dst[513+2*i]=d;
    dst[1024+i]=y;
    if(!i)dst[1280]=mass;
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
    int h=blockIdx.y,g=h/(heads/2),i=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    const float *row=u+1281*h;
    int j=g*256+i;
    float v=0;
    for(int k=lane;k<1024;k+=32)v+=row[k]*wv[1024*j+k];
    v=sum32(v);
    if(!lane)out[h*256+i]=(v+row[1280]*mean[j]+row[1024+i])/(1.f+expf(-gate[h*512+256+i]));
}
