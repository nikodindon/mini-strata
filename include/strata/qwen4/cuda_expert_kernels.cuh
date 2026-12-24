#pragma once
// SM75 IQ2_S / IQ3_S / IQ4_XS directly on original GGUF blocks.
// Shared Q8_K activation pack and DP4A signed dot helpers.
#include "cuda_probe_kernels.cuh"
#include "iq_codebooks.hpp"
#include "iq_signs.hpp"

namespace strata::qwen4::cuda_probe {
struct ExpertCodebooks {
    Device<uint64_t> iq2{1024};
    Device<uint32_t> iq3{512};
    ExpertCodebooks(){
        check(cudaMemcpy(iq2.p,iq2s_grid,sizeof(iq2s_grid),cudaMemcpyHostToDevice));
        check(cudaMemcpy(iq3.p,iq3s_grid,sizeof(iq3s_grid),cudaMemcpyHostToDevice));
    }
};

template<int TYPE,bool Packed=false>
__device__ __forceinline__ float expert_row(const uint8_t* weights,const uint8_t* activation,
                                           int width,int row,size_t stride,
                                           const uint64_t* grid2,const uint32_t* grid3){
    constexpr int B=TYPE==22?82:TYPE==21?110:136;
    const int lane=threadIdx.x&31;
    const auto* w=weights+size_t(row)*stride;
    const int i=lane*8;
    float sum=0;
    for(int b=0;b<width/256;++b){
        const auto* p=w+B*b;const auto* a=activation+292*b;
        const int g=i/32;
        float scale;
        if constexpr(TYPE==22){
            const int sc=(p[74+g]>>(4*((i%32)/16)))&15;
            scale=(0.5f+sc)*0.25f;
        }else if constexpr(TYPE==21){
            const int sc=(p[106+g/2]>>(4*(g%2)))&15;
            scale=float(1+2*sc);
        }else{
            const unsigned hi=unsigned(p[2])|(unsigned(p[3])<<8);
            const unsigned lo=(p[4+g/2]>>(4*(g%2)))&15;
            scale=float(int(lo|(((hi>>(2*g))&3u)<<4))-32);
        }
        int dot=0;
        for(int k=0;k<8;k+=4){
            unsigned packed=0;
            if constexpr(TYPE==22){
                const int v=i/8;
                unsigned ix=p[2+v]|(((p[66+g]>>(2*(v%4)))&3u)<<8);
                const uint64_t code=grid2[ix];
                if constexpr(Packed)packed=iq_signed_word(uint32_t(code>>(8*k)),p[34+v]>>k);
                else for(int j=0;j<4;++j){
                    int mag=int((code>>(8*(k+j)))&255u);
                    if(p[34+v]&(1u<<(k+j)))mag=-mag;
                    packed|=(unsigned(mag)&255u)<<(8*j);
                }
            }else if constexpr(TYPE==21){
                const int v=(i+k)/4;
                unsigned ix=p[2+v]|(((p[66+g]>>(v%8))&1u)<<8);
                const uint32_t code=grid3[ix];
                if constexpr(Packed)packed=iq_signed_word(code,p[74+i/8]>>k);
                else for(int j=0;j<4;++j){
                    int mag=int((code>>(8*j))&255u);
                    if(p[74+i/8]&(1u<<(k+j)))mag=-mag;
                    packed|=(unsigned(mag)&255u)<<(8*j);
                }
            }else{
                constexpr int values[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
                for(int j=0;j<4;++j){
                    int t=i+k+j,l=t%32;
                    const unsigned q=(p[8+g*16+l%16]>>(4*(l/16)))&15;
                    packed|=(unsigned(values[q])&255u)<<(8*j);
                }
            }
            const auto* ap=a+4+i+k;
            dot=__dp4a(int(packed),int(Packed?kpack::load<false>(ap):u32(ap)),dot);
        }
        sum+=(f16(p)*f32(a))*scale*float(dot);
    }
    for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffu,sum,delta);
    return sum;
}

template<int TYPE>
__global__ void expert_dot(const uint8_t* weights,const uint8_t* activation,
                           int width,int rows,size_t stride,float* out,
                           const uint64_t* grid2,const uint32_t* grid3){
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows)return;
    const int lane=threadIdx.x&31;
    const float sum=expert_row<TYPE>(weights,activation,width,row,stride,grid2,grid3);
    if(lane==0)out[row]=sum;
}

static void launch_expert(uint32_t type,const uint8_t* w,const uint8_t* a,
                          int in,int out,size_t stride,float* y,const ExpertCodebooks& books){
    if(in<=0||in%256||out<=0)throw std::runtime_error("invalid expert dot shape");
    const int b=(out+3)/4;
    switch(type){
        case 22:expert_dot<22><<<b,128>>>(w,a,in,out,stride,y,books.iq2.p,books.iq3.p);break;
        case 21:expert_dot<21><<<b,128>>>(w,a,in,out,stride,y,books.iq2.p,books.iq3.p);break;
        case 23:expert_dot<23><<<b,128>>>(w,a,in,out,stride,y,books.iq2.p,books.iq3.p);break;
        default:throw std::runtime_error("unsupported expert type");
    }
    check(cudaGetLastError());
}
} // namespace strata::qwen4::cuda_probe
