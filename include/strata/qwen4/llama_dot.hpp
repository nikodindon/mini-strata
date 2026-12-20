#pragma once
// Optional parity diagnostic ONLY: use the matching GGML CPU activation
// packing and dot products. The default native scalar path is unchanged.
// Not a CUDA backend and not independent of GGML when enabled.
#ifdef STRATA_Q4_LLAMA_DOT
#include "ggml-cpu.h"
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
namespace strata::qwen4 {
inline std::vector<float> llama_dot_project(uint32_t type,const uint8_t* data,
        size_t stride,size_t in,size_t out,const std::vector<float>& x,size_t nt) {
    if(!data||!in||!out||!nt||in>size_t(std::numeric_limits<int>::max())||
       nt>SIZE_MAX/in||nt>SIZE_MAX/out||x.size()!=nt*in||type>=GGML_TYPE_COUNT)
        throw std::invalid_argument("invalid diagnostic dot geometry");
    auto wt=static_cast<ggml_type>(type);
    if(in%ggml_blck_size(wt)||stride!=ggml_row_size(wt,in))
        throw std::invalid_argument("invalid diagnostic dot row");
    const auto* tr=ggml_get_type_traits_cpu(wt);
    if(!tr||!tr->vec_dot)throw std::runtime_error("missing GGML CPU dot");
    auto at=tr->vec_dot_type;
    if(in%ggml_blck_size(at))throw std::runtime_error("invalid activation packing width");
    const auto* pack=ggml_get_type_traits_cpu(at);
    const auto bytes=ggml_row_size(at,in);
    std::vector<uint64_t> scratch((bytes+7)/8);
    std::vector<float> y(nt*out);
    for(size_t t=0;t<nt;++t) {
        const float* src=x.data()+t*in;
        const void* packed=src;
        if(at!=GGML_TYPE_F32) {
            if(!pack||!pack->from_float)throw std::runtime_error("missing GGML CPU activation packer");
            pack->from_float(src,scratch.data(),in);
            packed=scratch.data();
        }
        for(size_t r=0;r<out;++r) {
            float v=0;
            tr->vec_dot(int(in),&v,0,data+r*stride,0,packed,0,1);
            if(!std::isfinite(v))throw std::runtime_error("nonfinite diagnostic dot");
            y[t*out+r]=v;
        }
    }
    return y;
}
}
#endif

