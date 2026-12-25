#pragma once
// Shared, correctness-first CUDA kernels from the qualified SM75 probes.
// No GGML runtime dependency. Activation type IDs: Q8_0=8, Q8_K=15.
#include "gated_delta.hpp"
#include "head_planes.hpp"
#include "kpack.hpp"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <iostream>
#include <stdexcept>
namespace strata::qwen4::cuda_probe {
using W=GdnWeights;
static constexpr size_t S=W::HV*W::D*W::D;
static constexpr size_t IN=2*W::Q+2*W::V+2*W::HV;
static constexpr size_t OUT=2*W::V;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}

template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n){check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};

__device__ float sigmoid_device(float x) {
    if(x>=0) return 1.f/(1.f+expf(-x));
    const float e=expf(x); return e/(1.f+e);
}

// Projected input: [QKV,Z,beta raw,alpha raw]. Packed recurrent input:
// [Q,K,V,beta,gate,Z]. History is token-major, oldest first.
__global__ void gdn_prepare_conv(float* history,const float* projected,
                                 const float* conv,float* packed) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=W::C)return;
    float sum=0;
    for(int t=0;t<W::K-1;++t)
        sum=__fadd_rn(sum,__fmul_rn(history[t*W::C+c],conv[c*W::K+t]));
    sum=__fadd_rn(sum,__fmul_rn(projected[c],conv[c*W::K+W::K-1]));
    packed[c]=sum*sigmoid_device(sum);
    for(int t=0;t<W::K-2;++t)history[t*W::C+c]=history[(t+1)*W::C+c];
    history[(W::K-2)*W::C+c]=projected[c];
    if(c<W::V)packed[W::C+2*W::HV+c]=projected[W::C+c];
}
__global__ void gdn_prepare_heads(float* packed,const float* projected,
                                  const float* dt,const float* aa,float eps) {
    const int h=blockIdx.x,j=threadIdx.x;
    float* p=packed+h*W::D;
    __shared__ float inv;
    if(j==0){
        double ss=0;
        for(int i=0;i<W::D;++i)ss+=double(p[i])*double(p[i]);
        inv=1.f/sqrtf(float(ss)+eps);
        const float* ba=projected+W::C+W::V;
        const float x=ba[W::HV+h]+dt[h];
        packed[W::C+h]=sigmoid_device(ba[h]);
        packed[W::C+W::HV+h]=aa[h]*(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
    }
    __syncthreads();
    p[j]*=inv;
}

// State layout on device: [head][key][value], transposed vs CPU [head][value][key].
// One CTA per value head, each lane owns one value coordinate; accesses across
// lanes are coalesced. Double sums are intentional correctness-first baselines.
template<bool Keep=false>
__global__ void gdn_step(float* state,const float* in,const float* norm,float eps,float* out) {
    constexpr int D=W::D,HK=W::HK,HV=W::HV,Q=W::Q,V=W::V;
    const int h=blockIdx.x,j=threadIdx.x;
    const float* q=in+(h%HK)*D;
    const float* k=in+Q+(h%HK)*D;
    const float* v=in+2*Q;
    const float* beta=v+V;
    const float* gate=beta+HV;
    const float* z=gate+HV;
    const float decay=expf(gate[h]);
    double pred=0;
    // A lane owns its column until the final store. Keep the rounded
    // products live without changing the order of either FP64 sum.
    float column[Keep?D:1];
    if constexpr(Keep){
        #pragma unroll
        for(int i=0;i<D;++i){
            column[i]=__fmul_rn(state[(h*D+i)*D+j],decay);
            pred+=double(column[i])*double(k[i]);
        }
    }else{
        for(int i=0;i<D;++i){
            float& m=state[(h*D+i)*D+j];
            m=__fmul_rn(m,decay);
            pred+=double(m)*double(k[i]);
        }
    }
    const int p=h*D+j;
    const float delta=__fmul_rn(__fsub_rn(v[p],float(pred)),beta[h]);
    double sum=0;
    if constexpr(Keep){
        #pragma unroll
        for(int i=0;i<D;++i){
            float& m=state[(h*D+i)*D+j];
            m=__fadd_rn(column[i],__fmul_rn(delta,k[i]));
            sum+=double(m)*double(q[i]);
        }
    }else{
        for(int i=0;i<D;++i){
            float& m=state[(h*D+i)*D+j];
            m=__fadd_rn(m,__fmul_rn(delta,k[i]));
            sum+=double(m)*double(q[i]);
        }
    }
    const float y=float(sum)/sqrtf(float(D));
    out[p]=y;
    __shared__ float values[D];
    __shared__ float inv;
    values[j]=y;
    __syncthreads();
    if(j==0){
        double ss=0;
        for(int i=0;i<D;++i)ss+=double(values[i])*double(values[i]);
        inv=1.f/sqrtf(float(ss/D)+eps);
    }
    __syncthreads();
    const float zz=z[p];
    const float sig=zz>=0?1.f/(1.f+expf(-zz)):expf(zz)/(1.f+expf(zz));
    out[V+p]=((y*inv)*norm[j])*sig;
}

__device__ unsigned u32(const uint8_t* p) {
    return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
}
__device__ float f32(const uint8_t* p){return __uint_as_float(u32(p));}
__device__ float f16(const uint8_t* p){
    return __half2float(__ushort_as_half(static_cast<unsigned short>(unsigned(p[0])|(unsigned(p[1])<<8))));
}
__device__ int signed_byte(unsigned x){return x<128?int(x):int(x)-256;}

__device__ void put16(uint8_t* p,unsigned v){p[0]=uint8_t(v);p[1]=uint8_t(v>>8);}
__device__ void put32(uint8_t* p,unsigned v){for(int i=0;i<4;++i)p[i]=uint8_t(v>>(8*i));}

// Explicit IEEE binary16 round-to-nearest-even conversion for a nonnegative
// float scale. Avoid dependence on the CUDA half intrinsics / byte-store
// lowering in this compatibility path. Covers zero, subnormals and overflow.
__device__ uint16_t scale_fp16_rne(float x){
    const unsigned bits=__float_as_uint(x);
    const unsigned exp=(bits>>23)&255u,frac=bits&0x7fffffu;
    if(exp==255u)return frac?0x7e00u:0x7c00u;
    if(exp==0u)return 0;
    const int e=int(exp)-127;
    if(e>15)return 0x7c00u;
    if(e<-25)return 0;
    if(e<-14){
        const unsigned m=frac|0x800000u;
        const int shift=-e-1;
        const unsigned base=m>>shift,rem=m&((1u<<shift)-1u),half=1u<<(shift-1);
        return uint16_t(base+(rem>half||(rem==half&&(base&1u))));
    }
    const unsigned base=(unsigned(e+15)<<10)|(frac>>13);
    const unsigned rem=frac&8191u;
    return uint16_t(base+(rem>4096u||(rem==4096u&&(base&1u))));
}
__global__ void test_scale_conversion(const float* x,uint16_t* out,int n){
    int i=threadIdx.x;
    if(i<n)out[i]=scale_fp16_rne(x[i]);
}
static void check_scale_conversion(){
    const float x[]={0.f,1.f,1.f+0x1p-11f,1.f+0x3p-11f,
                     0x1p-24f,0x1p-25f,0x3p-25f,65504.f,65520.f,
                     0x1.8e8p-9f};
    const uint16_t expected[]={0,0x3c00,0x3c00,0x3c02,1,0,2,0x7bff,0x7c00,0x1a3a};
    constexpr int n=sizeof(x)/sizeof(x[0]);
    Device<float> dx(n);Device<uint16_t> dy(n);
    uint16_t got[n]{};
    check(cudaMemcpy(dx.p,x,sizeof(x),cudaMemcpyHostToDevice));
    test_scale_conversion<<<1,32>>>(dx.p,dy.p,n);check(cudaGetLastError());
    check(cudaMemcpy(got,dy.p,sizeof(got),cudaMemcpyDeviceToHost));
    for(int i=0;i<n;++i)if(got[i]!=expected[i]){
        std::cerr<<"FP16 case="<<i<<" got="<<got[i]<<" expected="<<expected[i]<<'\n';
        throw std::runtime_error("FP16 scale conversion self-test failed");
    }
    std::cout<<"FP16 SCALE CONVERSION SELF-TEST: PASS "<<n<<"/"<<n<<'\n';
}

// Q8_0: unsigned scale and signed code. Q8_K: scale sign follows
// the signed extremum, with first-index tie breaking, and 16 block sums.
// Exact CPU compatibility is measured, not assumed.
template<int N,bool Planes=false>
__global__ void pack_q8(const float* x,uint8_t* dst){
    static_assert(!Planes||N==32);
    const int j=threadIdx.x;
    const float v=x[blockIdx.x*N+j];
    __shared__ float vals[N];
    __shared__ int index[N],codes[N];
    __shared__ float inv;
    vals[j]=v;index[j]=j;
    __syncthreads();
    for(int off=N/2;off;off/=2){
        if(j<off){
            const float a=fabsf(vals[j]),b=fabsf(vals[j+off]);
            if(b>a||(b==a&&index[j+off]<index[j])){
                vals[j]=vals[j+off];index[j]=index[j+off];
            }
        }
        __syncthreads();
    }
    uint8_t* p=dst+size_t(blockIdx.x)*(N==32?34:292);
    if(j==0){
        const float m=vals[0];
        float d=0;
        if constexpr(N==32){
            d=__fdiv_rn(fabsf(m),127.f);
            inv=m==0?0:__fdiv_rn(127.f,fabsf(m));
            // Q8_0 stride 34 and cudaMalloc base are both 2-byte aligned.
            auto* scale_dst=Planes?dst+head_planes::activation_scale(blockIdx.x):p;
            *reinterpret_cast<uint16_t*>(scale_dst)=scale_fp16_rne(d);
        }else{
            inv=m==0?0:__fdiv_rn(-127.f,m);
            d=m==0?0:__fdiv_rn(1.f,inv);
            put32(p,__float_as_uint(d));
        }
    }
    __syncthreads();
    const int r=__float2int_rn(__fmul_rn(v,inv));
    const int q=r<-128?-128:r>127?127:r;
    codes[j]=q;
    if constexpr(Planes)dst[head_planes::activation_byte(blockIdx.x,j)]=uint8_t(q);
    else p[(N==32?2:4)+j]=uint8_t(q);
    if constexpr(N==256){
        __syncthreads();
        if(j<16){
            int sum=0;for(int k=0;k<16;++k)sum+=codes[j*16+k];
            put16(p+260+j*2,unsigned(sum));
        }
    }
}
static void launch_pack(uint32_t at,const float* x,int in,uint8_t* p){
    if(at==8)pack_q8<32><<<in/32,32>>>(x,p);
    else if(at==15)pack_q8<256><<<in/256,256>>>(x,p);
    else throw std::runtime_error("unsupported GPU pack type");
    check(cudaGetLastError());
}
// One warp per output row. Each lane handles eight K-block elements
// with constant sub-block scale, or a full Q8_0 block. DP4A uses signed
// bytes for both operands (Q4/Q5 codes are nonnegative and fit in int8).
template<int TYPE,bool Packed=false>
__global__ void dense_dot(const uint8_t* weights,const uint8_t* activation,
                          int width,int rows,size_t stride,float* out) {
    const int lane=threadIdx.x&31;
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows)return; // whole warp is inactive
    const uint8_t* w=weights+size_t(row)*stride;
    float sum=0;
    if constexpr(TYPE==0){
        for(int j=lane;j<width;j+=32)
            sum+=f32(w+4*j)*f32(activation+4*j);
    }else if constexpr(TYPE==8){
        for(int b=lane;b<width/32;b+=32){
            const auto* p=w+34*b;const auto* a=activation+34*b;
            int dot=0;
            for(int j=0;j<32;j+=4)
                dot=__dp4a(int(u32(p+2+j)),int(u32(a+2+j)),dot);
            sum+=(f16(p)*f16(a))*dot;
        }
    }else{
        constexpr int B=TYPE==12?144:TYPE==13?176:210;
        for(int b=0;b<width/256;++b){
            const auto* p=w+B*b;const auto* a=activation+292*b;
            const int i=lane*8;
            int dot=0,asum=0;
            for(int k=0;k<8;k+=4){
                unsigned qpack=0;
                if constexpr(Packed)qpack=kpack::unpack<TYPE>(p,i+k);
                else for(int j=0;j<4;++j){
                    int t=i+k+j,v;
                    if constexpr(TYPE==14){
                        const int h=t/128,q=(t%128)/32,l=t%32;
                        unsigned lo=p[h*64+(q%2)*32+l];
                        lo=(lo>>(q>=2?4:0))&15;
                        unsigned hi=(p[128+h*32+l]>>(2*q))&3;
                        v=int(lo|(hi<<4))-32;
                    }else{
                        const int g=t/32,l=t%32;
                        const auto* q=p+(TYPE==12?16:48);
                        v=(q[(g/2)*32+l]>>(g%2?4:0))&15;
                        if constexpr(TYPE==13) if(p[16+l]&(1u<<g))v+=16;
                    }
                    qpack|=(unsigned(v)&255u)<<(8*j);
                }
                const int ap=int(Packed?kpack::load<false>(a+4+i+k):u32(a+4+i+k));
                dot=__dp4a(int(qpack),ap,dot);
                if constexpr(TYPE!=14)asum=__dp4a(0x01010101,ap,asum);
            }
            if constexpr(TYPE==14){
                sum+=(f16(p+208)*f32(a))*float(signed_byte(p[192+i/16])*dot);
            }else{
                const int g=i/32;
                const auto* s=p+4;
                const int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                const int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
                sum+=(f16(p)*f32(a))*float(scale*dot)-(f16(p+2)*f32(a))*float(mn*asum);
            }
        }
    }
    for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffu,sum,delta);
    if(lane==0)out[row]=sum;
}
static void launch(uint32_t type,const uint8_t* w,const uint8_t* a,int in,int out,size_t stride,float* y){
    const int blocks=(out+3)/4;
    switch(type){
        case 0:dense_dot<0><<<blocks,128>>>(w,a,in,out,stride,y);break;
        case 8:dense_dot<8><<<blocks,128>>>(w,a,in,out,stride,y);break;
        case 12:dense_dot<12><<<blocks,128>>>(w,a,in,out,stride,y);break;
        case 13:dense_dot<13><<<blocks,128>>>(w,a,in,out,stride,y);break;
        case 14:dense_dot<14><<<blocks,128>>>(w,a,in,out,stride,y);break;
        default:throw std::runtime_error("unsupported GPU projection type");
    }
    check(cudaGetLastError());
}

} // namespace strata::qwen4::cuda_probe
