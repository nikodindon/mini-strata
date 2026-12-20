#pragma once
// Scalar row decoding for Qwen4 35B IQ2_M expert storage.
// GGML layouts and codebooks from llama.cpp b12974 (MIT; see iq_codebooks.hpp).
#include "embedding.hpp"
#include "iq_codebooks.hpp"

namespace strata::qwen4 {
inline size_t expert_quant_block_bytes(uint32_t type) {
    switch(type) {
        case 2:return 18;   // Q4_0, 32 elements
        case 22:return 82;  // IQ2_S, 256 elements
        case 21:return 110; // IQ3_S, 256 elements
        case 23:return 136; // IQ4_XS, 256 elements
        default:return 0;
    }
}
inline void decode_expert_quant_block(uint32_t type,const uint8_t* src,float* dst) {
    const float d=embedding_fp16(src);
    constexpr int iq4[]={-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    if(type==2) {
        for(size_t j=0;j<16;++j) {
            dst[j]=d*(int(src[2+j]&15)-8);
            dst[j+16]=d*(int(src[2+j]>>4)-8);
        }
    } else if(type==22) {
        for(size_t i=0;i<256;++i) {
            size_t g=i/32,v=i/8,lane=i%8;
            unsigned ix=src[2+v]|(((src[66+g]>>(2*(v%4)))&3u)<<8);
            unsigned mag=unsigned((iq2s_grid[ix]>>(8*lane))&255);
            unsigned sc=(src[74+g]>>(4*((i%32)/16)))&15;
            float scale=d*(0.5f+sc)*0.25f;
            dst[i]=scale*mag*((src[34+v]&(1u<<lane))?-1.f:1.f);
        }
    } else if(type==21) {
        for(size_t i=0;i<256;++i) {
            size_t g=i/32,v=i/4,lane=i%4;
            unsigned ix=src[2+v]|(((src[66+g]>>(v%8))&1u)<<8);
            unsigned mag=(iq3s_grid[ix]>>(8*lane))&255;
            unsigned sc=(src[106+g/2]>>(4*(g%2)))&15;
            dst[i]=(d*(1+2*sc))*mag*((src[74+i/8]&(1u<<(i%8)))?-1.f:1.f);
        }
    } else if(type==23) {
        unsigned high=unsigned(src[2])|(unsigned(src[3])<<8);
        for(size_t i=0;i<256;++i) {
            size_t g=i/32,lane=i%32;
            unsigned low=(src[4+g/2]>>(4*(g%2)))&15;
            int sc=int(low|(((high>>(2*g))&3u)<<4))-32;
            unsigned ix=(src[8+g*16+lane%16]>>(4*(lane/16)))&15;
            dst[i]=(d*sc)*iq4[ix];
        }
    } else throw std::invalid_argument("unsupported expert quant block");
    for(size_t i=0;i<(type==2?32u:256u);++i)
        if(!std::isfinite(dst[i]))throw std::runtime_error("nonfinite expert quant weight");
}
} // namespace strata::qwen4
