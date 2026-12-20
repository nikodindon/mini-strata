#pragma once
// Scalar correctness baseline for the Qwen4 35B PLE mixer.
// Reference graph: llama.cpp b12974, qwen4exp build_ple.
// Token-major input/output; history oldest first. Single text sequence.
#include "dense_projection.hpp"
#include <algorithm>

namespace strata::qwen4 {
struct PleWeights {
    static constexpr size_t N=2048,H=4,C=N*H,K=4,DIL=3,HIST=(K-1)*DIL;
    std::vector<float> norm_key,norm_query,norm_conv,conv;
    float eps=1e-6f;
    void validate() const {
        if(norm_key.size()!=C || norm_query.size()!=C || norm_conv.size()!=C ||
           conv.size()!=K*C || !std::isfinite(eps) || eps<=0)
            throw std::invalid_argument("invalid PLE weights");
    }
};
struct PleResult {
    std::vector<float> key,query,gate,gated,normalized,conv,output;
};
inline float ple_sigmoid(float x) {return 1.f/(1.f+std::exp(-x));}
inline void ple_norm(const float* x,const float* w,float* out,size_t n,float eps) {
    double sum=0;
    for(size_t j=0;j<n;++j) sum+=double(x[j])*x[j];
    float scale=1.f/std::sqrt(float(sum/n)+eps);
    for(size_t j=0;j<n;++j) out[j]=(x[j]*scale)*w[j];
}
class PleState {
    using W=PleWeights;
    std::vector<float> hist_=std::vector<float>(W::HIST*W::C,0.f);
public:
    const std::vector<float>& history() const {return hist_;}
    void reset() {std::fill(hist_.begin(),hist_.end(),0.f);}
    // key/value are already projected from the raw embedding; hidden is HC residual.
    PleResult step(const W& w,const std::vector<float>& key,const std::vector<float>& value,
                   const std::vector<float>& hidden) {
        w.validate();
        if(key.size()!=W::C || value.size()!=W::N || hidden.size()!=W::C)
            throw std::invalid_argument("invalid PLE input");
        PleResult r;
        r.key.resize(W::C);r.query.resize(W::C);r.gate.resize(W::H);
        r.gated.resize(W::C);r.normalized.resize(W::C);r.conv.resize(W::C);r.output.resize(W::C);
        for(size_t h=0;h<W::H;++h) {
            const size_t off=h*W::N;
            ple_norm(key.data()+off,w.norm_key.data()+off,r.key.data()+off,W::N,w.eps);
            ple_norm(hidden.data()+off,w.norm_query.data()+off,r.query.data()+off,W::N,w.eps);
            double sum=0;
            for(size_t j=off;j<off+W::N;++j) sum+=double(r.key[j])*r.query[j];
            const float dot=float(sum)/std::sqrt(float(W::N));
            const float mag=std::sqrt(std::max(std::abs(dot),1e-6f));
            r.gate[h]=ple_sigmoid(dot==0.f?0.f:std::copysign(mag,dot));
            for(size_t j=0;j<W::N;++j) r.gated[off+j]=value[j]*r.gate[h];
            ple_norm(r.gated.data()+off,w.norm_conv.data()+off,r.normalized.data()+off,W::N,w.eps);
        }
        for(size_t j=0;j<W::C;++j) {
            double sum=0;
            for(size_t k=0;k<W::K-1;++k)
                sum+=double(w.conv[j*W::K+k])*hist_[(k*W::DIL)*W::C+j];
            sum+=double(w.conv[j*W::K+W::K-1])*r.normalized[j];
            const float x=float(sum);
            r.conv[j]=x*ple_sigmoid(x);
            r.output[j]=hidden[j]+(r.gated[j]+r.conv[j]);
            if(!std::isfinite(r.output[j])) throw std::runtime_error("nonfinite PLE output");
        }
        std::move(hist_.begin()+W::C,hist_.end(),hist_.begin());
        std::copy(r.normalized.begin(),r.normalized.end(),hist_.end()-W::C);
        return r;
    }
};
} // namespace strata::qwen4
