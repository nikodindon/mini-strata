#pragma once
#include "cuda_probe_kernels.cuh"

namespace strata::qwen4 {
namespace head_planes {
using namespace cuda_probe;
// One warp owns a disjoint 1088-byte tile. Load the entire tile before
// overwriting it, including when repacking the activation scratch buffer.
__global__ void transpose(uint8_t* data,int tiles){
    int t=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(t>=tiles)return;
    const int lane=threadIdx.x&31;
    auto* dst=data+size_t(t)*tile;
    const auto* src=dst+34*lane;
    const uint16_t d=uint16_t(src[0])|(uint16_t(src[1])<<8);
    unsigned q[words];
    #pragma unroll
    for(int j=0;j<words;++j)q[j]=u32(src+2+4*j);
    __syncwarp();
    *reinterpret_cast<uint16_t*>(dst+scale(lane))=d;
    #pragma unroll
    for(int j=0;j<words;++j)*reinterpret_cast<unsigned*>(dst+code(lane,j))=q[j];
}
template<int Tiles,bool Pair=false>
__global__ void project(const uint8_t* __restrict__ w,const uint8_t* __restrict__ x,
                        float* out,int rows,const uint8_t* second=nullptr,float* second_out=nullptr){
    int r=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if constexpr(Pair){
        if(r>=rows){
            r-=rows;
            w=second;
            out=second_out;
        }
    }
    if(r>=rows)return;
    const int lane=threadIdx.x&31;
    float sum=0;
    #pragma unroll
    for(int t=0;t<Tiles;++t){
        const auto* p=w+(size_t(r)*Tiles+t)*tile;
        const auto* a=x+t*tile;
        int dot=0;
        #pragma unroll
        for(int j=0;j<words;++j){
            int k=code(lane,j);
            dot=__dp4a(*reinterpret_cast<const int*>(p+k),*reinterpret_cast<const int*>(a+k),dot);
        }
        sum+=(f16(p+scale(lane))*f16(a+scale(lane)))*dot;
    }
    for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffu,sum,delta);
    if(lane==0)out[r]=sum;
}
// Four HC rows or two shared-expert rows per warp.
template<int Width>
__global__ void project_short(const uint8_t* w,const uint8_t* x,float* out){
    const int tid=blockIdx.x*blockDim.x+threadIdx.x;
    static_assert(Width==8||Width==16);
    const int lane=tid&31, sub=lane&(Width-1);
    const auto* p=w+(tid/32)*tile;
    int dot=0;
    #pragma unroll
    for(int j=0;j<words;++j){
        dot=__dp4a(*reinterpret_cast<const int*>(p+code(lane,j)),
                    *reinterpret_cast<const int*>(x+code(sub,j)),dot);
    }
    float sum=0;
    sum+=(f16(p+scale(lane))*f16(x+scale(sub)))*dot;
    for(int delta=Width/2;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffu,sum,delta,Width);
    if(sub==0)out[tid/Width]=sum;
}
}
}
