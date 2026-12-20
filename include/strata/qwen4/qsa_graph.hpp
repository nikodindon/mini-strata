#pragma once
// GGML short-context dense attention diagnostic for Qwen4 QSA.
// All visible cells must fit in the index budget: no sparse selection claim.
#ifdef STRATA_Q4_LLAMA_DOT
#include "qsa.hpp"
#include "hc_graph.hpp"
namespace strata::qwen4 {
class QsaGraphState {
    using W=QsaWeights;
    std::vector<float> keys_,values_;
    size_t used_=0;
    static std::vector<float> norm_rope(const std::vector<float>& x,
                       const std::vector<float>& gamma,size_t heads,size_t pos,const W& w) {
        using namespace hc_graph_detail;
        Context c;
        auto* n=ggml_mul(c,ggml_rms_norm(c,f32(c,x,gamma.size(),heads),w.eps),f32(c,gamma,gamma.size()));
        auto* p=ggml_new_tensor_1d(c,GGML_TYPE_I32,4);
        std::fill_n(static_cast<int32_t*>(p->data),4,int32_t(pos));
        int sections[4]={11,11,10,0};
        auto* r=ggml_rope_multi(c,n,p,nullptr,w.rotary,sections,GGML_ROPE_TYPE_IMROPE,
                                  0,w.base,1.f,0.f,1.f,32.f,1.f);
        compute(c,r);return get(r);
    }
public:
    void append(const W& w,std::vector<float> k,const std::vector<float>& v,const std::vector<float>& ik) {
        w.validate();
        if(k.size()!=W::HK*W::D||v.size()!=k.size()||ik.size()!=W::I||used_>=128)
            throw std::invalid_argument("QSA graph KV geometry or short-context limit");
        auto key=norm_rope(k,w.k_norm,W::HK,used_,w);
        keys_.insert(keys_.end(),key.begin(),key.end());
        values_.insert(values_.end(),v.begin(),v.end());++used_;
    }
    QsaResult query(const W& w,const std::vector<float>& qgate,std::vector<float> iq,size_t budget=2048) const {
        using namespace hc_graph_detail;
        w.validate();
        if(!used_||budget<used_||budget%W::P||qgate.size()!=2*W::H*W::D||iq.size()!=W::IH*W::I)
            throw std::invalid_argument("QSA graph requires all visible cells within budget");
        QsaResult r;std::vector<float> raw(W::H*W::D),gate(raw.size());
        for(size_t h=0;h<W::H;++h){
            std::copy_n(qgate.data()+2*h*W::D,W::D,raw.data()+h*W::D);
            std::copy_n(qgate.data()+(2*h+1)*W::D,W::D,gate.data()+h*W::D);
        }
        r.q=norm_rope(raw,w.q_norm,W::H,used_-1,w);
        r.iq=norm_rope(iq,w.iq_norm,W::IH,used_-1,w);
        r.cells.resize(used_);std::iota(r.cells.begin(),r.cells.end(),0);
        // All complete pages and the partial page are visible. Index scores
        // are intentionally not evaluated in this dense-only diagnostic.
        Context c;
        std::vector<ggml_tensor*> pre,gated;
        for(size_t h=0;h<W::H;++h){
            size_t kh=h/(W::H/W::HK);
            std::vector<float> k(used_*W::D),v(used_*W::D);
            for(size_t t=0;t<used_;++t){
                auto off=(t*W::HK+kh)*W::D;
                std::copy_n(keys_.data()+off,W::D,k.data()+t*W::D);
                for(size_t j=0;j<W::D;++j)v[j*used_+t]=values_[off+j];
            }
            auto* q=f32(c,std::vector<float>(r.q.begin()+h*W::D,r.q.begin()+(h+1)*W::D),W::D);
            auto* g=f32(c,std::vector<float>(gate.begin()+h*W::D,gate.begin()+(h+1)*W::D),W::D);
            auto* score=ggml_mul_mat(c,f32(c,k,W::D,used_),q);
            auto* prob=ggml_soft_max(c,ggml_scale(c,score,w.scale));
            auto* p=ggml_mul_mat(c,f32(c,v,used_,W::D),prob);
            pre.push_back(p);gated.push_back(ggml_mul(c,p,ggml_sigmoid(c,g)));
        }
        auto* graph=ggml_new_graph(c);
        for(auto* a:gated)ggml_build_forward_expand(graph,a);
        if(ggml_graph_compute_with_ctx(c,graph,6)!=GGML_STATUS_SUCCESS)throw std::runtime_error("QSA graph compute failed");
        for(size_t h=0;h<W::H;++h){
            auto a=get(pre[h]),b=get(gated[h]);
            r.pregate.insert(r.pregate.end(),a.begin(),a.end());r.gated.insert(r.gated.end(),b.begin(),b.end());
        }
        return r;
    }
};
}
#endif
