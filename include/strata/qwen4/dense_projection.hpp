#pragma once
// Scalar CPU correctness path for F32 activations and GGUF weight rows.
// Default: no activation quantization, CUDA, or dependency on GGML kernels.
#include "embedding.hpp"
#include "expert_quant.hpp"
#include "llama_dot.hpp"
#include <cstring>
#include <vector>

namespace strata::qwen4 {
inline size_t dense_row_bytes(uint32_t type,size_t width) {
    size_t block=0,bytes=0;
    switch(type) {
        case 0: block=1;bytes=4;break;
        case 1: case 30: block=1;bytes=2;break;
        case 20: block=32;bytes=18;break;
        case 8: block=32;bytes=34;break;
        case 12: block=256;bytes=144;break;
        case 13: block=256;bytes=176;break;
        case 14: block=256;bytes=210;break;
        default:
            bytes=expert_quant_block_bytes(type);
            if(!bytes)throw std::invalid_argument("unsupported dense weight type");
            block=type==2?32:256;
            break;
    }
    if(!width || width%block || width/block>SIZE_MAX/bytes)
        throw std::invalid_argument("invalid dense row width");
    return width/block*bytes;
}
inline void decode_dense_row(uint32_t type,const uint8_t* src,size_t bytes,
                             float* dst,size_t width) {
    if(!src || !dst || bytes!=dense_row_bytes(type,width))
        throw std::invalid_argument("invalid dense row");
    if(type==0) {std::memcpy(dst,src,bytes);return;}
    if(type==8 || type==20) {decode_embedding_row(type,src,bytes,dst,width);return;}
    if(type==1 || type==30) {
        for(size_t j=0;j<width;++j) {
            if(type==1) dst[j]=embedding_fp16(src+2*j);
            else {
                const uint32_t bits=(uint32_t(src[2*j])|uint32_t(src[2*j+1])<<8)<<16;
                std::memcpy(dst+j,&bits,sizeof(bits));
            }
            if(!std::isfinite(dst[j])) throw std::runtime_error("nonfinite dense weight");
        }
        return;
    }
    if(size_t block=expert_quant_block_bytes(type)) {
        const size_t values=type==2?32:256;
        for(size_t i=0;i<width/values;++i)
            decode_expert_quant_block(type,src+i*block,dst+i*values);
        return;
    }
    const size_t block= dense_row_bytes(type,256);
    for(size_t b=0;b<width/256;++b,src+=block,dst+=256) {
        if(type==14) {
            const float d=embedding_fp16(src+208);
            for(size_t i=0;i<256;++i) {
                size_t h=i/128,quarter=(i%128)/32,lane=i%32;
                unsigned low=src[h*64+(quarter%2)*32+lane];
                low=(low>>(quarter>=2?4:0))&15;
                unsigned high=(src[128+h*32+lane]>>(2*quarter))&3;
                int scale=src[192+i/16];
                if(scale>=128) scale-=256;
                dst[i]=(d*scale)*(int(low|high<<4)-32);
            }
        } else {
            const float d=embedding_fp16(src),dm=embedding_fp16(src+2);
            const auto* s=src+4;
            const auto* q=src+(type==12?16:48);
            for(size_t i=0;i<256;++i) {
                const size_t g=i/32,lane=i%32;
                const int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                const int min=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
                int v=(q[(g/2)*32+lane]>>(g%2?4:0))&15;
                if(type==13 && (src[16+lane]&(1u<<g))) v+=16;
                dst[i]=(d*scale)*v-dm*min;
            }
        }
        for(size_t j=0;j<256;++j)
            if(!std::isfinite(dst[j])) throw std::runtime_error("nonfinite dense weight");
    }
}
struct DenseProjection {
    uint32_t type;
    const uint8_t* data;
    size_t bytes,in,out;
    size_t validate() const {
        const size_t row=dense_row_bytes(type,in);
        if(!data || !out || out>SIZE_MAX/row || bytes!=row*out)
            throw std::invalid_argument("invalid dense matrix");
        return row;
    }
    std::vector<float> project(const std::vector<float>& x,size_t nt) const {
        const size_t row=validate();
        if(!nt || nt>SIZE_MAX/in || nt>SIZE_MAX/out || x.size()!=nt*in)
            throw std::invalid_argument("invalid projection input");
        #ifdef STRATA_Q4_LLAMA_DOT
        return llama_dot_project(type,data,row,in,out,x,nt);
#else
        std::vector<float> y(nt*out),w(in);
        for(size_t r=0;r<out;++r) {
            decode_dense_row(type,data+r*row,row,w.data(),in);
            for(size_t t=0;t<nt;++t) {
                double sum=0;
                for(size_t j=0;j<in;++j) sum+=double(w[j])*x[t*in+j];
                y[t*out+r]=float(sum);
                if(!std::isfinite(y[t*out+r])) throw std::runtime_error("nonfinite projection");
            }
        }
        return y;
#endif
    }
};
} // namespace strata::qwen4

