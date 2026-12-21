#pragma once
// CPU correctness baseline for Qwen4's four-stream residual.
// Matrix dimensions use GGUF order: input dimension first, output rows second.
#include "strata/qwen4/embedding.hpp"
#include "strata/qwen4/llama_dot.hpp"
#include <algorithm>
#include <cstring>
#include <vector>

namespace strata::qwen4 {
inline float hc_sigmoid(float x) {
    if (x >= 0) return 1.0f / (1.0f + std::exp(-x));
    const float e = std::exp(x);
    return e / (1.0f + e);
}
// Read a single encoded matrix row. The audited trunk uses Q8_0 and
// the final HC mixer uses BF16. No activation quantization in this baseline.
inline void hc_decode_row(uint32_t type,const uint8_t* src,size_t bytes,
                          float* dst,size_t n) {
    if (type == 8) { decode_embedding_row(type,src,bytes,dst,n); return; }
    if (type != 30 || bytes%2 || bytes/2 != n || !src || !dst)
        throw std::invalid_argument("unsupported HC matrix row");
    for(size_t j=0;j<n;++j) {
        uint32_t bits=(uint32_t(src[2*j])<<16)|(uint32_t(src[2*j+1])<<24);
        std::memcpy(dst+j,&bits,sizeof(float));
        if(!std::isfinite(dst[j])) throw std::runtime_error("nonfinite BF16");
    }
}
struct HcMatrix {
    uint32_t type;
    const uint8_t* data;
    size_t bytes, in, out;
    void multiply(const std::vector<float>& x,std::vector<float>& y) const {
        if(!data || !in || !out || x.size()!=in || bytes%out)
            throw std::invalid_argument("invalid HC matrix dimensions");
        const size_t stride=bytes/out;
#ifdef STRATA_Q4_LLAMA_DOT
        y=llama_dot_project(type,data,stride,in,out,x,1);
#else
        std::vector<float> row(in);
        y.resize(out);
        for(size_t r=0;r<out;++r) {
            hc_decode_row(type,data+r*stride,stride,row.data(),in);
            double sum=0;
            for(size_t j=0;j<in;++j) sum+=double(row[j])*x[j];
            y[r]=float(sum);
        }
#endif
    }
};
struct HcMix {
    std::vector<float> norm, projected, low, gate, mixed;
    std::array<float,4> inject{};
    bool has_inject=false;
};
inline std::vector<float> hc_init(const std::vector<float>& token) {
    std::vector<float> result;
    result.reserve(token.size()*4);
    for(int s=0;s<4;++s) result.insert(result.end(),token.begin(),token.end());
    return result;
}
inline HcMix hc_mix(const std::vector<float>& x,const std::vector<float>& gamma,
                    const HcMatrix& down,const HcMatrix& up,float eps,bool inject) {
    if(x.empty() || x.size()%4 || gamma.size()!=x.size() ||
       !std::isfinite(eps) || eps<=0 || down.in!=x.size() ||
       up.out!=x.size() || down.out<=(inject?4u:0u) ||
       down.out-(inject?4:0)!=up.in)
        throw std::invalid_argument("invalid HC mix geometry");
    HcMix r;
    r.has_inject=inject;
    const size_t n=x.size()/4, rank=up.in;
    r.norm.resize(x.size());
    for(size_t s=0;s<4;++s) {
        double ss=0;
        for(size_t j=0;j<n;++j) {
            const float v=x[s*n+j];
            ss+=double(v)*v;
        }
        const float k=1.f/std::sqrt(float(ss/n)+eps);
        for(size_t j=0;j<n;++j) r.norm[s*n+j]=(x[s*n+j]*k)*gamma[s*n+j];
    }
    down.multiply(r.norm,r.projected);
    for(auto& v:r.projected) v*=0.25f;
    if(inject) std::copy_n(r.projected.data()+rank,4,r.inject.data());
    r.low.resize(rank);
    for(size_t j=0;j<rank;++j) r.low[j]=r.projected[j]*hc_sigmoid(r.projected[j]);
    up.multiply(r.low,r.gate);
    r.mixed.resize(n);
    for(size_t j=0;j<n;++j) {
        float v=0;
        for(size_t s=0;s<4;++s)
            v+=r.norm[s*n+j]*hc_sigmoid(r.gate[s*n+j]);
        r.mixed[j]=v*0.25f;
    }
    return r;
}
inline std::vector<float> hc_combine(const std::vector<float>& residual,
                                     const std::vector<float>& block,
                                     const HcMix& mix) {
    if(!mix.has_inject || residual.size()%4 || residual.size()/4!=block.size())
        throw std::invalid_argument("invalid HC residual combine");
    auto out=residual;
    for(size_t s=0;s<4;++s) {
        const float w=2.f*hc_sigmoid(mix.inject[s]);
        for(size_t j=0;j<block.size();++j) out[s*block.size()+j]+=block[j]*w;
    }
    return out;
}
// Match GGML's sigmoid, scale, multiply, add order. The intermediate
// product must round to float before addition, even with -march=native.
inline std::vector<float> hc_combine_exact(const std::vector<float>& residual,
                                            const std::vector<float>& block,
                                            const HcMix& mix) {
    if(!mix.has_inject || block.empty() || residual.size()%4 || residual.size()/4!=block.size())
        throw std::invalid_argument("invalid HC residual combine");
    std::vector<float> out(residual.size());
    for(size_t s=0;s<4;++s) {
        const float w=2.f*(1.f/(1.f+std::exp(-mix.inject[s])));
        float* row=out.data()+s*block.size();
        for(size_t j=0;j<block.size();++j) row[j]=block[j]*w;
        for(size_t j=0;j<block.size();++j) row[j]=residual[s*block.size()+j]+row[j];
    }
    return out;
}
} // namespace strata::qwen4

