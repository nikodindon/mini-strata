#pragma once
// Diagnostic GGML operation graph for HC. Not a native/CUDA implementation.
#ifdef STRATA_Q4_LLAMA_DOT
#include "hyper_connection.hpp"
#include <memory>
#include <cstdint>
#include <cstddef>
namespace strata::qwen4 {
namespace hc_graph_detail {
struct Context {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx;
    Context():ctx(ggml_init({32u<<20,nullptr,false}),&ggml_free){
        if(!ctx)throw std::runtime_error("HC graph allocation failed");
    }
    operator ggml_context*()const{return ctx.get();}
};
inline ggml_tensor* f32(ggml_context* c,const std::vector<float>& data,size_t n,size_t rows=1) {
    auto* t=ggml_new_tensor_2d(c,GGML_TYPE_F32,n,rows);
    if(ggml_nbytes(t)!=data.size()*sizeof(float))throw std::runtime_error("HC graph F32 size");
    std::memcpy(t->data,data.data(),ggml_nbytes(t));return t;
}
// Diagnostic opt-in: borrow an aligned, immutable resident weight for read-only
// mul_mat nodes. The Resident owns the storage until all graph contexts die.
// Only the tensor metadata lives in the graph arena; all activations still
// allocate normally. Do not use this for in-place operations or GPU backends.
struct WeightAccess {
    bool borrow=false;
    uint64_t borrowed_bytes=0,copied_bytes=0,borrowed_tensors=0,copied_tensors=0;
};
inline thread_local WeightAccess weight_access;
inline ggml_tensor* resident_weight(ggml_context* c,uint32_t type,size_t in,size_t out,
                                    const uint8_t* data,size_t bytes) {
    if(!data||!bytes||!in||!out||ggml_get_no_alloc(c))
        throw std::runtime_error("invalid resident graph weight");
    // Match the normal GGML arena alignment; unaligned views use the original copy path.
    const bool borrow=weight_access.borrow&&(reinterpret_cast<uintptr_t>(data)%16==0);
    if(borrow)ggml_set_no_alloc(c,true);
    auto* t=ggml_new_tensor_2d(c,static_cast<ggml_type>(type),in,out);
    if(borrow)ggml_set_no_alloc(c,false);
    if(!t||ggml_nbytes(t)!=bytes)throw std::runtime_error("resident graph weight size");
    if(borrow){
        if(t->data)throw std::runtime_error("unexpected allocated borrowed tensor");
        t->data=const_cast<uint8_t*>(data);
        ++weight_access.borrowed_tensors;weight_access.borrowed_bytes+=bytes;
    }else{
        if(!t->data)throw std::runtime_error("missing copied weight storage");
        std::memcpy(t->data,data,bytes);
        ++weight_access.copied_tensors;weight_access.copied_bytes+=bytes;
    }
    return t;
}
inline ggml_tensor* weight(ggml_context* c,const HcMatrix& m) {
    return resident_weight(c,m.type,m.in,m.out,m.data,m.bytes);
}
inline std::vector<float> get(const ggml_tensor* t){
    if(t->type!=GGML_TYPE_F32||!ggml_is_contiguous(t))throw std::runtime_error("HC graph output shape");
    auto* p=static_cast<const float*>(t->data);return {p,p+ggml_nelements(t)};
}
// Opt-in executable-local graph pool; one graph at a time on the caller.
// The legacy helper still owns its temporary threadpool when disabled.
#ifdef STRATA_Q4_PERSISTENT_GRAPH_POOL
struct GraphExecutor;
inline thread_local GraphExecutor* active_graph_executor=nullptr;
struct GraphExecutor {
    std::unique_ptr<ggml_threadpool,decltype(&ggml_threadpool_free)> pool{nullptr,&ggml_threadpool_free};
    std::vector<std::max_align_t> workspace;
    uint64_t calls=0,grows=0;
    explicit GraphExecutor(bool enable){
        if(!enable)return;
        if(active_graph_executor)throw std::logic_error("nested graph executor");
        auto params=ggml_threadpool_params_default(6);
        params.poll=0; // parked workers, not busy-spinning during trunk matvecs
        pool.reset(ggml_threadpool_new(&params));
        if(!pool)throw std::runtime_error("GGML graph threadpool allocation failed");
        active_graph_executor=this;
    }
    ~GraphExecutor(){if(active_graph_executor==this)active_graph_executor=nullptr;}
    GraphExecutor(const GraphExecutor&)=delete;
    GraphExecutor& operator=(const GraphExecutor&)=delete;
    ggml_status compute(ggml_cgraph* graph){
        auto plan=ggml_graph_plan(graph,6,pool.get());
        const size_t units=plan.work_size/sizeof(std::max_align_t)+(plan.work_size%sizeof(std::max_align_t)!=0);
        if(units>workspace.size()){workspace.resize(units);++grows;}
        plan.work_data=plan.work_size?reinterpret_cast<uint8_t*>(workspace.data()):nullptr;
        ++calls;
        return ggml_graph_compute(graph,&plan);
    }
};
#endif
inline ggml_status compute_graph(ggml_context* c,ggml_cgraph* g){
#ifdef STRATA_Q4_PERSISTENT_GRAPH_POOL
    if(active_graph_executor)return active_graph_executor->compute(g);
#endif
    return ggml_graph_compute_with_ctx(c,g,6);
}
inline void compute(ggml_context* c,ggml_tensor* x){
    auto* g=ggml_new_graph(c);ggml_build_forward_expand(g,x);
    if(compute_graph(c,g)!=GGML_STATUS_SUCCESS)throw std::runtime_error("HC graph compute failed");
}
}
inline HcMix hc_mix_graph(const std::vector<float>& x,const std::vector<float>& gamma,
        const HcMatrix& down,const HcMatrix& up,float eps,bool inject) {
    using namespace hc_graph_detail;
    if(x.empty()||x.size()%4||gamma.size()!=x.size()||eps<=0||down.in!=x.size()||
       up.out!=x.size()||down.out!=up.in+(inject?4:0))
        throw std::runtime_error("HC graph geometry");
    Context c;const size_t n=x.size()/4, rank=up.in;
    auto* xx=f32(c,x,n,4);
    auto* norm=ggml_reshape_2d(c,ggml_mul(c,ggml_rms_norm(c,xx,eps),f32(c,gamma,n,4)),x.size(),1);
    auto* projected=ggml_scale(c,ggml_mul_mat(c,weight(c,down),norm),0.25f);
    auto* low=ggml_silu(c,ggml_view_1d(c,projected,rank,0));
    auto* gate=ggml_mul_mat(c,weight(c,up),low);
    auto* gated=ggml_mul(c,norm,ggml_sigmoid(c,gate));
    auto* mixed=ggml_view_1d(c,gated,n,0);
    for(size_t s=1;s<4;++s)mixed=ggml_add(c,mixed,ggml_view_1d(c,gated,n,s*n*sizeof(float)));
    mixed=ggml_scale(c,mixed,0.25f);compute(c,mixed);
    HcMix r;r.has_inject=inject;r.norm=get(norm);r.projected=get(projected);
    r.low=get(low);r.gate=get(gate);r.mixed=get(mixed);
    if(inject)std::copy_n(r.projected.data()+rank,4,r.inject.data());
    return r;
}
inline std::vector<float> hc_combine_graph(const std::vector<float>& residual,const std::vector<float>& block,const HcMix& mix){
    using namespace hc_graph_detail;
    if(!mix.has_inject||block.empty()||residual.size()!=4*block.size())throw std::runtime_error("HC graph residual geometry");
    Context c;
    auto* xx=f32(c,residual,block.size(),4);
    auto* bb=f32(c,block,block.size(),1);
    auto* inject=f32(c,std::vector<float>(mix.inject.begin(),mix.inject.end()),4,1);
    auto* factors=ggml_reshape_2d(c,ggml_scale(c,ggml_sigmoid(c,inject),2.f),1,4);
    auto* tiled=ggml_repeat(c,bb,xx);
    auto* y=ggml_add(c,xx,ggml_mul(c,tiled,factors));compute(c,y);return get(y);
}
} // namespace strata::qwen4
#endif
