// Qwen4 HC mathematical parity on actual weights; reference uses GGML
// dequantized F32 matmuls, not llama.cpp's quantized activation dot products.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/hyper_connection.hpp"
#include "ggml-cpu.h"
#include <iostream>

using namespace strata;
using namespace strata::qwen4;
constexpr size_t N=2048,C=4,D=N*C,R=256;
static TensorInfo checked(const GgufFile& g,const std::string& name,
                                const std::vector<uint64_t>& shape,uint32_t type) {
    auto* t=g.find(name);
    if(!t || t->shape!=shape || t->type!=type)
        throw std::runtime_error("unexpected tensor "+name);
    auto n=tensor_payload_bytes(*t),limit=g.file_size()-g.data_start();
    if(!n || t->offset>limit || n>limit-t->offset)
        throw std::runtime_error("invalid tensor extent "+name);
    return *t;
}
static HcMatrix matrix(const GgufFile& g,const std::string& name,size_t in,size_t out,uint32_t type) {
    auto t=checked(g,name,{in,out},type);
    return {type,g.tensor_data(t),size_t(tensor_payload_bytes(t)),in,out};
}
static ggml_tensor* f32(ggml_context* ctx,const std::vector<float>& data,int64_t width,int64_t rows=1) {
    auto* t=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,rows);
    if(ggml_nbytes(t)!=data.size()*sizeof(float)) throw std::runtime_error("F32 size");
    std::memcpy(t->data,data.data(),ggml_nbytes(t));
    return t;
}
static ggml_tensor* ref_matrix(ggml_context* ctx,const HcMatrix& m) {
    auto* t=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,m.in,m.out);
    const auto* traits=ggml_get_type_traits(static_cast<ggml_type>(m.type));
    if(!traits || !traits->to_float) throw std::runtime_error("reference dequant unavailable");
    for(size_t r=0;r<m.out;++r)
        traits->to_float(m.data+r*(m.bytes/m.out),static_cast<float*>(t->data)+r*m.in,m.in);
    return t;
}
static bool compare(const char* label,const float* a,size_t n,const ggml_tensor* b) {
    if(ggml_nelements(b)!=int64_t(n) || !ggml_is_contiguous(b))
        throw std::runtime_error("reference shape/stride");
    auto* p=static_cast<const float*>(b->data);
    float max_abs=0; double mse=0; size_t failures=0;
    for(size_t j=0;j<n;++j) {
        const float delta=std::abs(a[j]-p[j]);
        if(!std::isfinite(a[j]) || !std::isfinite(p[j]))
            throw std::runtime_error("nonfinite HC value");
        max_abs=std::max(max_abs,delta); mse+=double(delta)*delta;
        if(delta>2e-4f+2e-4f*std::abs(p[j])) ++failures;
    }
    std::cout<<"  "<<label<<" values="<<n<<" max_abs="<<max_abs
             <<" rmse="<<std::sqrt(mse/n)<<" outside="<<failures<<'\n';
    return failures==0;
}
static bool probe(const GgufFile& g,const std::string& prefix,bool head,
                  const std::vector<float>& x,float eps) {
    std::cout<<"HC "<<prefix<<'\n';
    auto nt=checked(g,prefix+"_norm.weight",{D},0);
    std::vector<float> gamma(D),block(N);
    std::memcpy(gamma.data(),g.tensor_data(nt),D*sizeof(float));
    const auto d=matrix(g,prefix+(head?"_down.weight":"_down_inject.weight"),D,R+(head?0:C),head?30:8);
    const auto u=matrix(g,prefix+"_up.weight",R,D,head?30:8);
    for(size_t j=0;j<N;++j) block[j]=float(int(j%29)-14)*0.03125f;
    const auto native=hc_mix(x,gamma,d,u,eps,!head);
    // F32 oracle graph, with separate input/weight allocations. Single token.
    auto* ctx=ggml_init({64u<<20,nullptr,false});
    if(!ctx) throw std::runtime_error("GGML context allocation failed");
    std::unique_ptr<ggml_context,decltype(&ggml_free)> guard(ctx,&ggml_free);
    auto* xx=f32(ctx,x,N,C);
    auto* norm=ggml_reshape_2d(ctx,ggml_mul(ctx,ggml_rms_norm(ctx,xx,eps),f32(ctx,gamma,N,C)),D,1);
    auto* projected=ggml_scale(ctx,ggml_mul_mat(ctx,ref_matrix(ctx,d),norm),0.25f);
    auto* low=ggml_silu(ctx,ggml_view_1d(ctx,projected,R,0));
    auto* gate=ggml_mul_mat(ctx,ref_matrix(ctx,u),low);
    auto* gated=ggml_mul(ctx,norm,ggml_sigmoid(ctx,gate));
    auto* mixed=ggml_view_1d(ctx,gated,N,0);
    for(size_t s=1;s<C;++s) mixed=ggml_add(ctx,mixed,ggml_view_1d(ctx,gated,N,s*N*sizeof(float)));
    mixed=ggml_scale(ctx,mixed,0.25f);
    auto* graph=ggml_new_graph(ctx);
    ggml_build_forward_expand(graph,mixed);
    ggml_tensor* inject=nullptr;
    std::array<ggml_tensor*,C> combined{};
    if(!head) {
        inject=ggml_view_1d(ctx,projected,C,R*sizeof(float));
        auto* factors=ggml_scale(ctx,ggml_sigmoid(ctx,inject),2.f);
        auto* bb=f32(ctx,block,N);
        for(size_t s=0;s<C;++s) {
            auto* factor=ggml_view_1d(ctx,factors,1,s*sizeof(float));
            auto* add=ggml_mul(ctx,bb,factor);
            auto* residual=ggml_view_1d(ctx,xx,N,s*N*sizeof(float));
            combined[s]=ggml_add(ctx,residual,add);
            ggml_build_forward_expand(graph,combined[s]);
        }
    }
    if(ggml_graph_compute_with_ctx(ctx,graph,2)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("GGML graph failed");
    bool ok=true;
    auto check=[&](const char* name,const std::vector<float>& v,ggml_tensor* t){
        ok=compare(name,v.data(),v.size(),t)&&ok;
    };
    check("norm",native.norm,norm); check("projected",native.projected,projected);
    check("low",native.low,low); check("gate",native.gate,gate); check("mixed",native.mixed,mixed);
    if(!head) {
        ok=compare("inject",native.inject.data(),C,inject)&&ok;
        const auto y=hc_combine(x,block,native);
        for(size_t s=0;s<C;++s) ok=compare("combine",y.data()+s*N,N,combined[s])&&ok;
    }
    return ok;
}
int main(int argc,char** argv) {
    if(argc!=2) {std::cerr<<"usage: q4-hc MODEL.gguf\n";return 2;}
    try {
        GgufFile g(argv[1]);
        auto* arch=g.get("general.architecture");
        auto* eps=g.get("qwen4exp.attention.layer_norm_rms_epsilon");
        auto* hc=g.get("qwen4exp.hyper_connection.count");
        auto* rank=g.get("qwen4exp.hyper_connection.low_rank");
        if(!arch || arch->s!="qwen4exp" || !eps || !hc || hc->u!=C || !rank || rank->u!=R)
            throw std::runtime_error("unexpected HC architecture");
        const auto t=checked(g,"token_embd.weight",{N,248320},8);
        constexpr size_t stride=N/32*34;
        std::vector<float> emb(N);
        decode_embedding_row(8,g.tensor_data(t)+42*stride,stride,emb.data(),N);
        auto x=hc_init(emb);
        auto varied=x;
        // Real embedding input plus deterministic perturbation to exercise
        // different residual streams, not a purported real layer activation.
        for(size_t s=0;s<C;++s) for(size_t j=0;j<N;++j)
            varied[s*N+j]+=0.003f*float(int((j+7*s)%17)-8)*float(s+1);
        ggml_cpu_init();
        bool ok=true;
        ok=probe(g,"blk.0.hc_attn",false,x,float(eps->f))&&ok;
        for(const auto* name:{"blk.0.hc_ffn","blk.1.hc_attn","blk.3.hc_attn","blk.39.hc_ffn"})
            ok=probe(g,name,false,varied,float(eps->f))&&ok;
        ok=probe(g,"output_hc",true,varied,float(eps->f))&&ok;
        std::cout<<"QWEN4 HC F32 GRAPH PARITY: "<<(ok?"PASS":"FAIL")<<'\n';
        return ok?0:1;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
