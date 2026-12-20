#pragma once
// Qwen4 35B text-only QSA FP32 oracle path; chronological, contiguous
// single-sequence positions, no cache quantization or YaRN scaling.
// Reference: llama.cpp b12974 qwen4exp build_qsa_sel / build_layer_attn.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace strata::qwen4 {
struct QsaWeights {
    static constexpr size_t D=256,H=16,HK=2,I=128,IH=4,P=4;
    std::vector<float> q_norm,k_norm,iq_norm,ik_norm;
    float eps=1e-6f,base=1000000.f,scale=1.f/16;
    size_t rotary=64;
    void validate() const {
        if(q_norm.size()!=D || k_norm.size()!=D || iq_norm.size()!=I || ik_norm.size()!=I ||
           !std::isfinite(eps)||eps<=0 || !std::isfinite(base)||base<=0 ||
           !std::isfinite(scale)||scale<=0 || !rotary || rotary%2 || rotary>I)
            throw std::invalid_argument("invalid QSA weights");
    }
};
inline void qsa_norm_rope(float* x,const std::vector<float>& gamma,size_t pos,const QsaWeights& w) {
    double sum=0;
    for(size_t j=0;j<gamma.size();++j) sum+=double(x[j])*x[j];
    float scale=1.f/std::sqrt(float(sum/gamma.size())+w.eps);
    for(size_t j=0;j<gamma.size();++j) x[j]=(x[j]*scale)*gamma[j];
    // Text positions are equal across the IMRoPE axes, so sections do not
    // change the angles. NeoX pairs span the first rotary dimensions only.
    size_t half=w.rotary/2;
    for(size_t j=0;j<half;++j) {
        float theta=float(pos)*std::pow(w.base,-float(j)/float(half));
        float a=x[j],b=x[j+half],c=std::cos(theta),s=std::sin(theta);
        x[j]=a*c-b*s;x[j+half]=a*s+b*c;
    }
}
inline std::vector<size_t> qsa_select(const std::vector<float>& scores,size_t visible,size_t budget) {
    if(!visible || visible/QsaWeights::P!=scores.size() || !budget || budget%QsaWeights::P)
        throw std::invalid_argument("invalid QSA selection");
    std::vector<size_t> order(scores.size());
    std::iota(order.begin(),order.end(),0);
    for(float s:scores) if(!std::isfinite(s)) throw std::runtime_error("nonfinite QSA score");
    std::sort(order.begin(),order.end(),[&](size_t a,size_t b){
        return scores[a]!=scores[b]?scores[a]>scores[b]:a<b;
    });
    order.resize(std::min(order.size(),budget/QsaWeights::P));
    std::vector<size_t> cells;
    for(size_t p:order) for(size_t j=0;j<QsaWeights::P;++j) cells.push_back(p*QsaWeights::P+j);
    for(size_t j=scores.size()*QsaWeights::P;j<visible;++j) cells.push_back(j);
    std::sort(cells.begin(),cells.end());
    return cells;
}
struct QsaResult {
    std::vector<float> q,iq,score,pregate,gated;
    std::vector<size_t> cells;
};
class QsaState {
    using W=QsaWeights;
    std::vector<float> k_,v_,pools_,raw_;
    size_t used_=0;
public:
    size_t size() const {return used_;}
    const std::vector<float>& keys() const {return k_;}
    const std::vector<float>& values() const {return v_;}
    const std::vector<float>& pools() const {return pools_;}
    void reset(){k_.clear();v_.clear();pools_.clear();raw_.clear();used_=0;}
    void append(const W& w,std::vector<float> k,const std::vector<float>& v,const std::vector<float>& ik) {
        w.validate();
        if(k.size()!=W::HK*W::D || v.size()!=k.size() || ik.size()!=W::I)
            throw std::invalid_argument("bad QSA KV shape");
        for(size_t h=0;h<W::HK;++h) qsa_norm_rope(k.data()+h*W::D,w.k_norm,used_,w);
        k_.insert(k_.end(),k.begin(),k.end());v_.insert(v_.end(),v.begin(),v.end());
        raw_.insert(raw_.end(),ik.begin(),ik.end());++used_;
        if(used_%W::P==0) {
            std::vector<float> pooled(W::I,0);
            for(size_t j=0;j<W::I;++j) {
                for(size_t t=0;t<W::P;++t) pooled[j]+=raw_[t*W::I+j];
                pooled[j]/=float(W::P);
            }
            qsa_norm_rope(pooled.data(),w.ik_norm,used_-W::P,w);
            pools_.insert(pools_.end(),pooled.begin(),pooled.end());raw_.clear();
        }
    }
    QsaResult query(const W& w,const std::vector<float>& qgate,std::vector<float> iq,size_t budget=2048) const {
        w.validate();
        if(!used_ || qgate.size()!=2*W::H*W::D || iq.size()!=W::IH*W::I)
            throw std::invalid_argument("bad QSA query shape");
        QsaResult r;
        r.q.resize(W::H*W::D);
        for(size_t h=0;h<W::H;++h) {
            std::copy_n(qgate.data()+2*h*W::D,W::D,r.q.data()+h*W::D);
            qsa_norm_rope(r.q.data()+h*W::D,w.q_norm,used_-1,w);
        }
        for(size_t h=0;h<W::IH;++h) qsa_norm_rope(iq.data()+h*W::I,w.iq_norm,used_-1,w);
        r.iq=std::move(iq);
        r.score.resize(pools_.size()/W::I);
        for(size_t p=0;p<r.score.size();++p) {
            float sum=0;
            for(size_t h=0;h<W::IH;++h) {
                double d=0;
                for(size_t j=0;j<W::I;++j) d+=double(r.iq[h*W::I+j])*pools_[p*W::I+j];
                sum+=std::max(0.f,float(d))/std::sqrt(float(W::I));
            }
            r.score[p]=sum;
        }
        r.cells=qsa_select(r.score,used_,budget);
        r.pregate.resize(W::H*W::D);r.gated.resize(r.pregate.size());
        std::vector<float> logits(r.cells.size());
        for(size_t h=0;h<W::H;++h) {
            size_t kh=h/(W::H/W::HK);
            for(size_t i=0;i<r.cells.size();++i) {
                const float* k=k_.data()+(r.cells[i]*W::HK+kh)*W::D;
                double d=0;for(size_t j=0;j<W::D;++j)d+=double(k[j])*r.q[h*W::D+j];
                logits[i]=float(d)*w.scale;
            }
            float maxv=*std::max_element(logits.begin(),logits.end());
            double total=0;for(float& l:logits){l=std::exp(l-maxv);total+=l;}
            for(size_t j=0;j<W::D;++j) {
                double out=0;
                for(size_t i=0;i<r.cells.size();++i)
                    out+=double(logits[i])*v_[(r.cells[i]*W::HK+kh)*W::D+j];
                size_t d=h*W::D+j; r.pregate[d]=float(out/total);
                r.gated[d]=r.pregate[d]/(1.f+std::exp(-qgate[(2*h+1)*W::D+j]));
                if(!std::isfinite(r.gated[d])) throw std::runtime_error("nonfinite QSA output");
            }
        }
        return r;
    }
};
} // namespace strata::qwen4
