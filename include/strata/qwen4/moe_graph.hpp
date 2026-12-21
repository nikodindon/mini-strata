#pragma once
// GGML diagnostic for MoE using the original quantized weight rows.
// Separate from native scalar path. Single-token, ungrouped routing.
#ifdef STRATA_Q4_LLAMA_DOT
#include "moe.hpp"
#include "hc_graph.hpp"
#include <limits>
namespace strata::qwen4 {
namespace moe_graph_detail {
inline ggml_tensor* weight(ggml_context* c,const DenseProjection& m) {
    m.validate();
    return hc_graph_detail::resident_weight(c,m.type,m.in,m.out,m.data,m.bytes);
}
inline ggml_tensor* project(ggml_context* c,const DenseProjection& m,ggml_tensor* x) {
    return ggml_mul_mat(c,weight(c,m),x);
}
}
inline MoeRoute moe_route_graph(const DenseProjection& router,const std::vector<float>& x,
                                 size_t k,float scale,float eps) {
    using namespace hc_graph_detail;
    if(!k||k>router.out||x.size()!=router.in||!std::isfinite(scale)||scale<0||!std::isfinite(eps)||eps<0)
        throw std::invalid_argument("MoE graph routing geometry");
    Context c;
    auto* logits=moe_graph_detail::project(c,router,f32(c,x,x.size()));
    auto* probs=ggml_soft_max(c,logits);
    auto* ids=ggml_argsort_top_k(c,probs,k);
    auto* selected=ggml_reshape_2d(c,ggml_get_rows(c,ggml_reshape_3d(c,probs,1,router.out,1),ids),k,1);
    auto* denom=ggml_sum_rows(c,selected);
    denom=eps>0?ggml_scale_bias(c,denom,1.f,eps):ggml_clamp(c,denom,6.103515625e-5f,std::numeric_limits<float>::infinity());
    auto* weights=ggml_div(c,selected,denom);
    if(scale!=0&&scale!=1)weights=ggml_scale(c,weights,scale);
    compute(c,weights);
    MoeRoute r;r.probs=get(probs);r.weights=get(weights);
    const auto* idx=static_cast<const int32_t*>(ids->data);
    for(size_t j=0;j<k;++j){
        if(idx[j]<0||size_t(idx[j])>=router.out)throw std::runtime_error("MoE graph ID");
        r.ids.push_back(size_t(idx[j]));
    }
    return r;
}
inline MoeExpertResult moe_expert_graph(const MoeExpert& e,const std::vector<float>& x,float limit) {
    using namespace hc_graph_detail;
    Context c;
    auto* input=f32(c,x,x.size());
    auto* gate=moe_graph_detail::project(c,e.gate,input);
    auto* up=moe_graph_detail::project(c,e.up,input);
    auto* hidden=limit>1e-6f?ggml_mul(c,ggml_clamp(c,ggml_silu(c,gate),-std::numeric_limits<float>::infinity(),limit),ggml_clamp(c,up,-limit,limit))
                            :ggml_swiglu_split(c,gate,up);
    auto* output=moe_graph_detail::project(c,e.down,hidden);
    compute(c,output);return {get(gate),get(up),get(hidden),get(output)};
}
inline MoeResult moe_finish_graph(MoeResult r,const DenseProjection& shared_gate,
                                  const std::vector<float>& x,size_t k){
    using namespace hc_graph_detail;
    Context c;
    auto* sigmoid=ggml_sigmoid(c,moe_graph_detail::project(c,shared_gate,f32(c,x,x.size())));
    ggml_tensor* routed=nullptr;
    for(size_t j=0;j<k;++j){
        auto* term=ggml_scale(c,f32(c,r.experts[j].output,x.size()),r.route.weights[j]);
        routed=routed?ggml_add(c,routed,term):term;
    }
    auto* output=ggml_add(c,routed,ggml_mul(c,f32(c,r.shared.output,x.size()),sigmoid));
    compute(c,output);r.shared_gate=get(sigmoid).at(0);r.routed=get(routed);r.output=get(output);return r;
}
template<class Lookup>
MoeResult moe_forward_graph(const DenseProjection& router,const DenseProjection& shared_gate,
                            const MoeExpert& shared,Lookup lookup,const std::vector<float>& x,
                            size_t k,float scale,float eps,float clamp,float shared_clamp) {
    MoeResult r;r.route=moe_route_graph(router,x,k,scale,eps);
    for(auto id:r.route.ids)r.experts.push_back(moe_expert_graph(lookup(id),x,clamp));
    r.shared=moe_expert_graph(shared,x,shared_clamp);
    return moe_finish_graph(std::move(r),shared_gate,x,k);
}
}
#endif
