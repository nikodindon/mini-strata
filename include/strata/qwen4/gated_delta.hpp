#pragma once
// Qwen4 35B text, one sequence / one recurrent layer. CPU FP32 baseline.
// All layouts are explicit; no projection, quantized activations or CUDA.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace strata::qwen4 {
struct GdnWeights {
    static constexpr size_t D=128, HK=16, HV=32, K=4;
    static constexpr size_t Q=D*HK, V=D*HV, C=2*Q+V;
    std::vector<float> conv, dt, a, norm; // conv: [channel][tap], a already negative
    float eps=1e-6f;
    void validate() const {
        if(conv.size()!=C*K || dt.size()!=HV || a.size()!=HV ||
           norm.size()!=D || !std::isfinite(eps) || eps<=0)
            throw std::invalid_argument("invalid GDN weights");
        for(const auto* xs:{&conv,&dt,&a,&norm})
            for(float x:*xs) if(!std::isfinite(x)) throw std::invalid_argument("nonfinite GDN weight");
        for(float x:a) if(x>0) throw std::invalid_argument("GDN A must already be nonpositive");
    }
};
inline float gdn_sigmoid(float x) {
    if(x>=0) return 1.f/(1.f+std::exp(-x));
    float e=std::exp(x); return e/(1.f+e);
}
inline float gdn_softplus(float x) {
    return std::max(x,0.f)+std::log1p(std::exp(-std::abs(x)));
}
struct GdnResult {
    std::vector<float> conv, activated, q, k, v, beta, gate, output, gated;
};
class GdnState {
public:
    using W=GdnWeights;
    // History oldest first, token-major. Matrix [head][value][key] as GGML.
    std::vector<float> history=std::vector<float>((W::K-1)*W::C);
    std::vector<float> matrix=std::vector<float>(W::HV*W::D*W::D);
    void reset() {
        std::fill(history.begin(),history.end(),0.f);
        std::fill(matrix.begin(),matrix.end(),0.f);
    }
    GdnResult step(const GdnWeights& w,const std::vector<float>& qkvz,
                   const std::vector<float>& ba) {
        w.validate();
        if(qkvz.size()!=W::C+W::V || ba.size()!=2*W::HV ||
           history.size()!=(W::K-1)*W::C || matrix.size()!=W::HV*W::D*W::D)
            throw std::invalid_argument("invalid GDN input/state geometry");
        for(const auto* xs:{&qkvz,&ba})
            for(float x:*xs) if(!std::isfinite(x)) throw std::invalid_argument("nonfinite GDN input");
        GdnResult r;
        r.conv.resize(W::C); r.activated.resize(W::C);
        for(size_t c=0;c<W::C;++c) {
            float sum=0;
            for(size_t j=0;j<W::K-1;++j) sum+=history[j*W::C+c]*w.conv[c*W::K+j];
            sum+=qkvz[c]*w.conv[c*W::K+W::K-1];
            r.conv[c]=sum;
            r.activated[c]=sum*gdn_sigmoid(sum);
        }
        // Only QKV traverses convolution; Z bypasses it.
        std::move(history.begin()+W::C,history.end(),history.begin());
        std::copy_n(qkvz.begin(),W::C,history.end()-W::C);
        r.q.assign(r.activated.begin(),r.activated.begin()+W::Q);
        r.k.assign(r.activated.begin()+W::Q,r.activated.begin()+2*W::Q);
        r.v.assign(r.activated.begin()+2*W::Q,r.activated.end());
        for(auto* xs:{&r.q,&r.k}) for(size_t h=0;h<W::HK;++h) {
            float* p=xs->data()+h*W::D;
            double ss=0;
            for(size_t i=0;i<W::D;++i) ss+=double(p[i])*p[i];
            float inv=1.f/std::sqrt(float(ss)+w.eps);
            for(size_t i=0;i<W::D;++i) p[i]*=inv;
        }
        r.beta.resize(W::HV); r.gate.resize(W::HV);
        r.output.resize(W::V); r.gated.resize(W::V);
        for(size_t h=0;h<W::HV;++h) {
            r.beta[h]=gdn_sigmoid(ba[h]);
            r.gate[h]=w.a[h]*gdn_softplus(ba[W::HV+h]+w.dt[h]);
            const float decay=std::exp(r.gate[h]);
            const float* q=r.q.data()+(h%W::HK)*W::D;
            const float* k=r.k.data()+(h%W::HK)*W::D;
            for(size_t j=0;j<W::D;++j) {
                float* m=matrix.data()+(h*W::D+j)*W::D;
                double pred=0;
                for(size_t i=0;i<W::D;++i) {
                    m[i]*=decay;
                    pred+=double(m[i])*k[i];
                }
                const float delta=(r.v[h*W::D+j]-float(pred))*r.beta[h];
                double y=0;
                for(size_t i=0;i<W::D;++i) {
                    m[i]+=delta*k[i];
                    y+=double(m[i])*q[i];
                }
                r.output[h*W::D+j]=float(y)/std::sqrt(float(W::D));
            }
            double ss=0;
            for(size_t j=0;j<W::D;++j) {
                float y=r.output[h*W::D+j]; ss+=double(y)*y;
            }
            const float inv=1.f/std::sqrt(float(ss/W::D)+w.eps);
            for(size_t j=0;j<W::D;++j) {
                const size_t p=h*W::D+j;
                r.gated[p]=(r.output[p]*inv)*w.norm[j]*gdn_sigmoid(qkvz[W::C+p]);
            }
        }
        return r;
    }
};
} // namespace strata::qwen4
