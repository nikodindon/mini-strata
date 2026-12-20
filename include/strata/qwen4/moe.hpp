#pragma once
// Scalar floating-activation Qwen4 MoE: 256 routed experts, 8 chosen,
// normalized softmax weights, SwiGLU, plus sigmoid-gated shared expert.
#include "dense_projection.hpp"
#include <algorithm>
#include <numeric>
namespace strata::qwen4 {
struct MoeRoute {
    std::vector<float> probs,weights;
    std::vector<size_t> ids;
};
inline MoeRoute moe_route(const std::vector<float>& logits,size_t k=8,float scale=1.f,float eps=0.f) {
    if(!k || k>logits.size() || !std::isfinite(scale)||scale<0 || !std::isfinite(eps)||eps<0)
        throw std::invalid_argument("invalid MoE routing config");
    for(float x:logits)if(!std::isfinite(x))throw std::invalid_argument("nonfinite router logit");
    MoeRoute r;
    r.probs.resize(logits.size());
    const float max=*std::max_element(logits.begin(),logits.end());
    double sum=0;
    for(size_t i=0;i<logits.size();++i) {r.probs[i]=std::exp(logits[i]-max);sum+=r.probs[i];}
    for(float& p:r.probs)p=float(p/sum);
    r.ids.resize(logits.size());std::iota(r.ids.begin(),r.ids.end(),0);
    std::partial_sort(r.ids.begin(),r.ids.begin()+k,r.ids.end(),[&](size_t a,size_t b){
        return r.probs[a]!=r.probs[b]?r.probs[a]>r.probs[b]:a<b;
    });
    r.ids.resize(k);r.weights.resize(k);
    double denom=0;
    for(size_t id:r.ids)denom+=r.probs[id];
    denom=eps>0?denom+eps:std::max(denom,6.103515625e-5);
    for(size_t i=0;i<k;++i)r.weights[i]=float(r.probs[r.ids[i]]/denom)*(scale==0?1.f:scale);
    return r;
}
struct MoeExpert {
    DenseProjection gate,up,down;
};
struct MoeExpertResult {std::vector<float> gate,up,hidden,output;};
inline float moe_sigmoid(float x){return 1.f/(1.f+std::exp(-x));}
inline MoeExpertResult moe_expert(const MoeExpert& e,const std::vector<float>& x,float clamp=0) {
    if(e.gate.in!=x.size() || e.up.in!=x.size() || e.gate.out!=e.up.out ||
       e.down.in!=e.gate.out || e.down.out!=x.size() || !std::isfinite(clamp)||clamp<0)
        throw std::invalid_argument("invalid MoE expert geometry");
    MoeExpertResult r;
    r.gate=e.gate.project(x,1);r.up=e.up.project(x,1);r.hidden.resize(r.gate.size());
    for(size_t i=0;i<r.hidden.size();++i) {
        float g=r.gate[i],u=r.up[i];
        float act=g*moe_sigmoid(g);
        if(clamp>1e-6f){act=std::min(act,clamp);u=std::max(-clamp,std::min(u,clamp));}
        r.hidden[i]=act*u;
    }
    r.output=e.down.project(r.hidden,1);return r;
}
struct MoeResult {
    MoeRoute route;
    std::vector<MoeExpertResult> experts;
    MoeExpertResult shared;
    float shared_gate=0;
    std::vector<float> routed,output;
};
// A callback supplies independently typed (gate/up/down) views for the selected
// IDs. No conversion or duplicate permanent expert storage is required.
template<class Lookup>
MoeResult moe_forward(const DenseProjection& router,const DenseProjection& shared_gate,
                      const MoeExpert& shared,Lookup lookup,const std::vector<float>& x,
                      size_t k=8,float scale=1.f,float eps=0.f,float clamp=0.f,float shared_clamp=0.f) {
    if(router.in!=x.size()||shared_gate.in!=x.size()||shared_gate.out!=1)
        throw std::invalid_argument("invalid MoE router geometry");
    MoeResult r;
    r.route=moe_route(router.project(x,1),k,scale,eps);
    r.routed.assign(x.size(),0);
    for(size_t j=0;j<r.route.ids.size();++j) {
        r.experts.push_back(moe_expert(lookup(r.route.ids[j]),x,clamp));
        for(size_t i=0;i<x.size();++i)
            r.routed[i]+=r.route.weights[j]*r.experts.back().output[i];
    }
    r.shared=moe_expert(shared,x,shared_clamp);
    r.shared_gate=moe_sigmoid(shared_gate.project(x,1)[0]);
    r.output=r.routed;
    for(size_t i=0;i<x.size();++i) {
        r.output[i]+=r.shared_gate*r.shared.output[i];
        if(!std::isfinite(r.output[i]))throw std::runtime_error("nonfinite MoE output");
    }
    return r;
}
} // namespace strata::qwen4
