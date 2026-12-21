#pragma once
// Optional GGML operation graphs for diagnostic PLE and GDN state updates.
// Single token, single sequence. Scalar state implementations stay independent.
#ifdef STRATA_Q4_LLAMA_DOT
#include "hc_graph.hpp"
#include "gated_delta.hpp"
#include "ple_forward.hpp"
#include <limits>
namespace strata::qwen4 {
namespace state_graph_detail {
inline ggml_tensor* tensor(ggml_context* c,const std::vector<float>& data,size_t n,size_t h=1,size_t t=1,size_t b=1) {
    auto* a=ggml_new_tensor_4d(c,GGML_TYPE_F32,n,h,t,b);
    if(ggml_nbytes(a)!=data.size()*sizeof(float))throw std::runtime_error("state graph tensor shape");
    std::memcpy(a->data,data.data(),ggml_nbytes(a));return a;
}
}
class GdnGraphState {
    using W=GdnWeights;
    std::vector<float> history=std::vector<float>((W::K-1)*W::C);
    std::vector<float> state=std::vector<float>(W::HV*W::D*W::D);
public:
    GdnResult step(const W& w,const std::vector<float>& qkvz,const std::vector<float>& ba){
        using namespace hc_graph_detail;
        using state_graph_detail::tensor;
        w.validate();
        if(qkvz.size()!=W::C+W::V||ba.size()!=2*W::HV)throw std::runtime_error("GDN graph geometry");
        Context c;
        std::vector<float> packed(W::K*W::C);
        for(size_t j=0;j<W::C;++j){
            for(size_t k=0;k<W::K-1;++k)packed[j*W::K+k]=history[k*W::C+j];
            packed[j*W::K+W::K-1]=qkvz[j];
        }
        auto* raw=ggml_ssm_conv(c,tensor(c,packed,W::K,W::C),tensor(c,w.conv,W::K,W::C));
        auto* act=ggml_silu(c,raw);
        auto slice=[&](size_t heads,size_t offset){
            return ggml_cont(c,ggml_view_3d(c,act,W::D,heads,1,W::D*4,W::C*4,offset*4));
        };
        auto l2=[&](ggml_tensor* t){
            return ggml_scale(c,ggml_rms_norm(c,t,w.eps/W::D),1.f/std::sqrt(float(W::D)));
        };
        auto* q=l2(slice(W::HK,0));auto* k=l2(slice(W::HK,W::Q));auto* v=slice(W::HV,2*W::Q);
        auto* beta=ggml_sigmoid(c,tensor(c,std::vector<float>(ba.begin(),ba.begin()+W::HV),1,W::HV,1));
        auto* alpha=ggml_add(c,tensor(c,std::vector<float>(ba.begin()+W::HV,ba.end()),W::HV),tensor(c,w.dt,W::HV));
        auto* gate=ggml_reshape_3d(c,ggml_mul(c,ggml_softplus(c,alpha),tensor(c,w.a,W::HV)),1,W::HV,1);
        auto* delta=ggml_gated_delta_net_ext(c,q,k,v,gate,beta,tensor(c,state,W::D,W::D,W::HV),nullptr,nullptr,nullptr,nullptr,false);
        auto* output=ggml_view_3d(c,delta,W::D,W::HV,1,W::D*4,W::V*4,0);
        auto* next=ggml_view_1d(c,delta,state.size(),W::V*4);
        auto* gated=ggml_mul(c,ggml_mul(c,ggml_rms_norm(c,output,w.eps),tensor(c,w.norm,W::D)),
                             ggml_sigmoid(c,tensor(c,std::vector<float>(qkvz.begin()+W::C,qkvz.end()),W::D,W::HV,1)));
        auto* graph=ggml_new_graph(c);
        ggml_build_forward_expand(graph,gated);
        ggml_build_forward_expand(graph,next);
        if(ggml_graph_compute_with_ctx(c,graph,6)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("GDN graph compute failed");
        GdnResult r;r.conv=get(raw);r.activated=get(act);r.q=get(q);r.k=get(k);r.v=get(v);
        r.beta=get(beta);r.gate=get(gate);r.output=get(output);r.gated=get(gated);
        state=get(next);
        std::move(history.begin()+W::C,history.end(),history.begin());
        std::copy_n(qkvz.begin(),W::C,history.end()-W::C);
        return r;
    }
};
class PleGraphState {
    using W=PleWeights;
    std::vector<float> history=std::vector<float>(W::HIST*W::C);
public:
    PleResult step(const W& w,const std::vector<float>& k,const std::vector<float>& v,const std::vector<float>& h){
        using namespace hc_graph_detail;
        using state_graph_detail::tensor;
        w.validate();
        if(k.size()!=W::C||v.size()!=W::N||h.size()!=W::C)throw std::runtime_error("PLE graph geometry");
        Context c;
        auto norm=[&](ggml_tensor* x,const std::vector<float>& gamma){
            return ggml_mul(c,ggml_rms_norm(c,x,w.eps),tensor(c,gamma,W::N,W::H));
        };
        auto* key=norm(tensor(c,k,W::N,W::H,1),w.norm_key);
        auto* hidden=tensor(c,h,W::N,W::H,1);
        auto* query=norm(hidden,w.norm_query);
        auto* dots=ggml_scale(c,ggml_sum_rows(c,ggml_mul(c,key,query)),1.f/std::sqrt(float(W::N)));
        auto* gate=ggml_sigmoid(c,ggml_mul(c,ggml_sgn(c,dots),ggml_sqrt(c,ggml_clamp(c,ggml_abs(c,dots),1e-6f,std::numeric_limits<float>::infinity()))));
        auto* gated=ggml_mul(c,ggml_repeat_4d(c,tensor(c,v,W::N,1,1),W::N,W::H,1,1),gate);
        auto* normalized=norm(gated,w.norm_conv);compute(c,normalized);
        PleResult r;r.key=get(key);r.query=get(query);r.gate=get(gate);r.gated=get(gated);r.normalized=get(normalized);
        Context cc;
        // Reference CPU replay (32 positions, 262144 outputs): round each
        // product to F32, sum in F64, round once to F32 before GGML SiLU.
        // The small standalone GGML matmul used here previously followed a
        // different accumulation path. Volatile enforces the product rounding
        // boundary and prevents contraction into a fused multiply-add.
        std::vector<float> raw(W::C);
        for(size_t j=0;j<W::C;++j){
            double sum=0;
            for(size_t tap=0;tap<W::K;++tap){
                const float x=tap==W::K-1?r.normalized[j]
                                         :history[(tap*W::DIL)*W::C+j];
                const volatile float product=x*w.conv[j*W::K+tap];
                sum+=double(product);
            }
            raw[j]=float(sum);
        }
        auto* conv=ggml_silu(cc,tensor(cc,raw,W::N,W::H,1));
        auto* output=ggml_add(cc,tensor(cc,h,W::N,W::H,1),ggml_add(cc,tensor(cc,r.gated,W::N,W::H,1),conv));
        compute(cc,output);r.conv=get(conv);r.output=get(output);
        std::move(history.begin()+W::C,history.end(),history.begin());
        std::copy(r.normalized.begin(),r.normalized.end(),history.end()-W::C);
        return r;
    }
};
} // namespace strata::qwen4
#endif
