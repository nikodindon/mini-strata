// Default: recurrent core with common GGML input projections.
// --full: independent scalar native and GGML F32-activation projections.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/gated_delta.hpp"
#include "strata/qwen4/dense_projection.hpp"
#include "ggml-cpu.h"
#include <iostream>

using namespace strata;
using namespace strata::qwen4;
using W=GdnWeights;
constexpr size_t N=2048,T=7;
static TensorInfo checked(const GgufFile& g,const std::string& n,
                          const std::vector<uint64_t>& shape) {
    auto* p=g.find(n);
    if(!p || p->shape!=shape) throw std::runtime_error("unexpected tensor "+n);
    auto bytes=tensor_payload_bytes(*p),limit=g.file_size()-g.data_start();
    if(!bytes || p->offset>limit || bytes>limit-p->offset) throw std::runtime_error("invalid extent "+n);
    return *p;
}
static std::vector<float> fweights(const GgufFile& g,const std::string& n,
                                   const std::vector<uint64_t>& shape) {
    auto t=checked(g,n,shape);
    if(t.type!=0) throw std::runtime_error("not F32 "+n);
    std::vector<float> v(tensor_payload_bytes(t)/4);
    std::memcpy(v.data(),g.tensor_data(t),v.size()*4);
    return v;
}
struct Context {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx;
    explicit Context(size_t bytes):ctx(ggml_init({bytes,nullptr,false}),&ggml_free) {
        if(!ctx) throw std::runtime_error("GGML context failed");
    }
    operator ggml_context*() const { return ctx.get(); }
};
static ggml_tensor* f32(ggml_context* c,const std::vector<float>& x,
                       int64_t d,int64_t h=1,int64_t t=1,int64_t b=1) {
    auto* a=ggml_new_tensor_4d(c,GGML_TYPE_F32,d,h,t,b);
    if(ggml_nbytes(a)!=x.size()*4) throw std::runtime_error("unexpected F32 size");
    std::memcpy(a->data,x.data(),x.size()*4);
    return a;
}
static ggml_tensor* weight(ggml_context* c,const GgufFile& g,const std::string& n,
                           size_t in,size_t out) {
    auto t=checked(g,n,{in,out});
    if(t.type!=0 && t.type!=12 && t.type!=13 && t.type!=14)
        throw std::runtime_error("unsupported reference projection "+n);
    auto* a=ggml_new_tensor_2d(c,static_cast<ggml_type>(t.type),in,out);
    if(ggml_nbytes(a)!=tensor_payload_bytes(t)) throw std::runtime_error("unexpected weight bytes");
    std::memcpy(a->data,g.tensor_data(t),ggml_nbytes(a));
    return a;
}
static DenseProjection native_weight(const GgufFile& g,const std::string& n,
                                     size_t in,size_t out) {
    auto t=checked(g,n,{in,out});
    DenseProjection m{t.type,reinterpret_cast<const uint8_t*>(g.tensor_data(t)),
                      size_t(tensor_payload_bytes(t)),in,out};
    m.validate();
    return m;
}
static ggml_tensor* f32_weight(ggml_context* c,const DenseProjection& m,bool& ok) {
    const size_t row=m.validate();
    auto* a=ggml_new_tensor_2d(c,GGML_TYPE_F32,m.in,m.out);
    auto* dst=static_cast<float*>(a->data);
    const auto* tr=ggml_get_type_traits(static_cast<ggml_type>(m.type));
    if(m.type!=0 && (!tr || !tr->to_float)) throw std::runtime_error("missing dequant reference");
    std::vector<float> decoded(m.in);
    float maxabs=0;
    size_t bad=0,exact=0;
    for(size_t r=0;r<m.out;++r) {
        const auto* src=m.data+r*row;
        auto* ref=dst+r*m.in;
        if(m.type==0) std::memcpy(ref,src,row);
        else tr->to_float(src,ref,m.in);
        decode_dense_row(m.type,src,row,decoded.data(),m.in);
        for(size_t j=0;j<m.in;++j) {
            if(!std::isfinite(decoded[j]) || !std::isfinite(ref[j]))
                throw std::runtime_error("nonfinite decoded row");
            const float d=std::abs(decoded[j]-ref[j]);
            maxabs=std::max(maxabs,d);
            exact+=d==0;
            bad+=d>1e-6f+1e-6f*std::abs(ref[j]);
        }
    }
    std::cout<<"  WEIGHT type="<<m.type<<" values="<<m.in*m.out
             <<" exact="<<exact<<" max_abs="<<maxabs<<" outside="<<bad<<'\n';
    ok=bad==0&&ok;
    return a;
}
static void compute(ggml_context* c,std::initializer_list<ggml_tensor*> outputs) {
    auto* graph=ggml_new_graph(c);
    for(auto* a:outputs) ggml_build_forward_expand(graph,a);
    if(ggml_graph_compute_with_ctx(c,graph,2)!=GGML_STATUS_SUCCESS)
        throw std::runtime_error("GGML compute failed");
}
static std::vector<float> get(const ggml_tensor* t) {
    if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t)) throw std::runtime_error("bad reference tensor");
    auto* p=static_cast<const float*>(t->data);
    return {p,p+ggml_nelements(t)};
}
static bool compare(const char* label,const std::vector<float>& a,const std::vector<float>& b) {
    if(a.size()!=b.size() || a.empty()) throw std::runtime_error("reference dimension mismatch");
    size_t bad=0; double sum=0; float maxabs=0;
    for(size_t j=0;j<a.size();++j) {
        if(!std::isfinite(a[j])||!std::isfinite(b[j])) throw std::runtime_error("nonfinite reference/native");
        const float delta=std::abs(a[j]-b[j]);
        if(delta>2e-4f+2e-4f*std::abs(b[j])) ++bad;
        maxabs=std::max(maxabs,delta); sum+=double(delta)*delta;
    }
    std::cout<<"  "<<label<<" values="<<a.size()<<" max_abs="<<maxabs
             <<" rmse="<<std::sqrt(sum/a.size())<<" outside="<<bad<<'\n';
    return bad==0;
}
static void append(std::vector<float>& a,const std::vector<float>& b) {
    a.insert(a.end(),b.begin(),b.end());
}
static bool run_chunk(const W& w,const std::vector<float>& qkvz,
                      const std::vector<float>& ba,size_t first,size_t nt,
                      GdnState& native,GdnState& ref,
                      const std::vector<float>& nqkvz,const std::vector<float>& nba,
                      const DenseProjection* projection) {
    // Pack the continuation convolution input with the previous three raw QKV tokens.
    Context c(64u<<20);
    const size_t L=nt+W::K-1;
    std::vector<float> packed(L*W::C),bt(nt*W::HV),al(bt.size()),z(nt*W::V);
    constexpr size_t stride=W::C+W::V;
    GdnResult n;
    for(size_t ch=0;ch<W::C;++ch) {
        for(size_t j=0;j<W::K-1;++j) packed[ch*L+j]=ref.history[j*W::C+ch];
        for(size_t j=0;j<nt;++j) packed[ch*L+W::K-1+j]=qkvz[(first+j)*stride+ch];
    }
    for(size_t j=0;j<nt;++j) {
        auto* p=qkvz.data()+(first+j)*stride;
        auto* b=ba.data()+(first+j)*2*W::HV;
        std::copy_n(b,W::HV,bt.data()+j*W::HV);
        std::copy_n(b+W::HV,W::HV,al.data()+j*W::HV);
        std::copy_n(p+W::C,W::V,z.data()+j*W::V);
        auto* np=nqkvz.data()+(first+j)*stride;
        auto* nb=nba.data()+(first+j)*2*W::HV;
        auto r=native.step(w,{np,np+stride},{nb,nb+2*W::HV});
        append(n.conv,r.conv); append(n.activated,r.activated);
        append(n.q,r.q); append(n.k,r.k); append(n.v,r.v);
        append(n.beta,r.beta); append(n.gate,r.gate);
        append(n.output,r.output); append(n.gated,r.gated);
    }
    auto* raw=ggml_ssm_conv(c,f32(c,packed,L,W::C),f32(c,w.conv,W::K,W::C));
    auto* act=ggml_silu(c,raw);
    auto slice=[&](size_t heads,size_t offset) {
        return ggml_cont(c,ggml_view_3d(c,act,W::D,heads,nt,W::D*4,W::C*4,offset*4));
    };
    auto l2=[&](ggml_tensor* t) {
        return ggml_scale(c,ggml_rms_norm(c,t,w.eps/W::D),1.f/std::sqrt(float(W::D)));
    };
    auto* q=l2(slice(W::HK,0));
    auto* k=l2(slice(W::HK,W::Q));
    auto* v=slice(W::HV,2*W::Q);
    auto* beta=ggml_sigmoid(c,f32(c,bt,1,W::HV,nt));
    auto* alpha=ggml_add(c,f32(c,al,W::HV,nt),f32(c,w.dt,W::HV));
    auto* gate=ggml_reshape_3d(c,ggml_mul(c,ggml_softplus(c,alpha),f32(c,w.a,W::HV)),1,W::HV,nt);
    auto* state=f32(c,ref.matrix,W::D,W::D,W::HV);
    auto* delta=ggml_gated_delta_net_ext(c,q,k,v,gate,beta,state,nullptr,nullptr,nullptr,nullptr,false);
    auto* output=ggml_view_3d(c,delta,W::D,W::HV,nt,W::D*4,W::V*4,0);
    auto* next=ggml_view_1d(c,delta,ref.matrix.size(),nt*W::V*4);
    auto* gated=ggml_mul(c,ggml_mul(c,ggml_rms_norm(c,output,w.eps),f32(c,w.norm,W::D)),
                         ggml_sigmoid(c,f32(c,z,W::D,W::HV,nt)));
    bool ok=true;
    ggml_tensor* projected=nullptr;
    if(projection) {
        projected=ggml_mul_mat(c,f32_weight(c,*projection,ok),
                                ggml_reshape_2d(c,gated,W::V,nt));
        compute(c,{projected,next});
    } else compute(c,{gated,next});
    ref.matrix=get(next);
    for(size_t j=0;j<W::K-1;++j)
        for(size_t ch=0;ch<W::C;++ch) ref.history[j*W::C+ch]=packed[ch*L+nt+j];
    auto check=[&](const char* l,const std::vector<float>& a,ggml_tensor* b){ok=compare(l,a,get(b))&&ok;};
    std::cout<<" CHUNK first="<<first<<" tokens="<<nt<<'\n';
    check("conv",n.conv,raw); check("silu",n.activated,act);
    check("q",n.q,q);check("k",n.k,k);check("v",n.v,v);
    check("beta",n.beta,beta);check("gate",n.gate,gate);
    check("recurrent",n.output,output);check("gated",n.gated,gated);
    ok=compare("state",native.matrix,ref.matrix)&&ok;
    ok=compare("history",native.history,ref.history)&&ok;
    if(projection) check("ssm_out",projection->project(n.gated,nt),projected);
    return ok;
}
int main(int argc,char** argv) {
    const bool full=argc==3 && std::string(argv[2])=="--full";
    if(argc!=2 && !full) {std::cerr<<"usage: q4-gdn MODEL.gguf [--full]\n";return 2;}
    try {
        GgufFile g(argv[1]);
        auto* arch=g.get("general.architecture");
        auto* eps=g.get("qwen4exp.attention.layer_norm_rms_epsilon");
        if(!arch || arch->s!="qwen4exp" || !eps) throw std::runtime_error("unexpected architecture");
        ggml_cpu_init();
        bool ok=true;
        for(int layer:{0,1,10}) {
            const std::string p="blk."+std::to_string(layer)+".";
            W w;
            w.eps=float(eps->f);
            w.conv=fweights(g,p+"ssm_conv1d.weight",{W::K,W::C});
            w.dt=fweights(g,p+"ssm_dt.bias",{W::HV});
            w.a=fweights(g,p+"ssm_a",{W::HV});
            w.norm=fweights(g,p+"ssm_norm.weight",{W::D});
            w.validate();
            // The input is deterministic, not a purported layer activation.
            std::vector<float> x(N*T);
            for(size_t t=0;t<T;++t) for(size_t j=0;j<N;++j)
                x[t*N+j]=0.1f*std::sin(float(j+17*t)*0.013f)+0.05f*std::cos(float(j+31*t)*0.071f);
            std::vector<float> qkvz,ba,nqkvz,nba;
            std::cout<<"GDN layer="<<layer<<(full?" (independent F32 projections)":" (GGML projected input)")<<'\n';
            DenseProjection proj{};
            if(full) proj=native_weight(g,p+"ssm_out.weight",W::V,N);
            {
                Context c((full?160u:64u)<<20);
                auto* input=f32(c,x,N,T);
                ggml_tensor *q,*b;
                if(full) {
                    auto qm=native_weight(g,p+"attn_qkv_gate.weight",N,W::C+W::V);
                    auto bm=native_weight(g,p+"ssm_beta_alpha.weight",N,2*W::HV);
                    nqkvz=qm.project(x,T);nba=bm.project(x,T);
                    q=ggml_mul_mat(c,f32_weight(c,qm,ok),input);
                    b=ggml_mul_mat(c,f32_weight(c,bm,ok),input);
                } else {
                    q=ggml_mul_mat(c,weight(c,g,p+"attn_qkv_gate.weight",N,W::C+W::V),input);
                    b=ggml_mul_mat(c,weight(c,g,p+"ssm_beta_alpha.weight",N,2*W::HV),input);
                }
                compute(c,{q,b}); qkvz=get(q); ba=get(b);
                if(full) {
                    ok=compare("qkv_gate projection",nqkvz,qkvz)&&ok;
                    ok=compare("beta_alpha projection",nba,ba)&&ok;
                } else {nqkvz=qkvz;nba=ba;}
            }
            GdnState native,ref;
            ok=run_chunk(w,qkvz,ba,0,3,native,ref,nqkvz,nba,full?&proj:nullptr)&&ok;
            ok=run_chunk(w,qkvz,ba,3,4,native,ref,nqkvz,nba,full?&proj:nullptr)&&ok;
            // Reset and replay must reproduce the native state bit-exactly.
            auto previous=native.matrix; auto hist=native.history;
            native.reset();
            for(size_t t=0;t<T;++t) {
                auto* q=nqkvz.data()+t*(W::C+W::V); auto* b=nba.data()+t*2*W::HV;
                native.step(w,{q,q+W::C+W::V},{b,b+2*W::HV});
            }
            bool reproducible=previous==native.matrix && hist==native.history;
            std::cout<<" RESET_REPLAY "<<(reproducible?"PASS":"FAIL")<<'\n';
            ok=reproducible&&ok;
        }
        std::cout<<(full?"QWEN4 GDN FULL F32 PARITY: ":"QWEN4 GDN RECURRENT CORE PARITY: ")<<(ok?"PASS":"FAIL")<<'\n';
        return ok?0:1;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}

