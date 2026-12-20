// Real-weight F32 QSA text-only, unscaled IMRoPE oracle.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/dense_projection.hpp"
#include "strata/qwen4/qsa.hpp"
#include "ggml-cpu.h"
#include <iostream>
#include <iterator>

using namespace strata;
using namespace strata::qwen4;
using W=QsaWeights;
static constexpr size_t T=19,N=2048;
static const MetaValue& meta(const GgufFile& g,const char* key) {
    auto* p=g.get(key);
    if(!p) throw std::runtime_error(std::string("missing metadata ")+key);
    return *p;
}
static TensorInfo checked(const GgufFile& g,const std::string& n,
                                 const std::vector<uint64_t>& shape) {
    auto* p=g.find(n);
    if(!p || p->shape!=shape) throw std::runtime_error("unexpected tensor "+n);
    auto bytes=tensor_payload_bytes(*p),limit=g.file_size()-g.data_start();
    if(!bytes || p->offset>limit || bytes>limit-p->offset) throw std::runtime_error("bad extent "+n);
    return *p;
}
static DenseProjection matrix(const GgufFile& g,const std::string& n,size_t in,size_t out) {
    auto t=checked(g,n,{in,out});
    DenseProjection m{t.type,g.tensor_data(t),size_t(tensor_payload_bytes(t)),in,out};
    m.validate();return m;
}
static void ref_decode(uint32_t type,const uint8_t* src,float* dst,size_t n) {
    if(type==0) {std::memcpy(dst,src,n*4);return;}
    auto* tr=ggml_get_type_traits(static_cast<ggml_type>(type));
    if(!tr || !tr->to_float) throw std::runtime_error("missing reference dequantizer");
    tr->to_float(src,dst,n);
}
static bool compare(const char* label,const std::vector<float>& a,const std::vector<float>& b,
                    float tol=2e-4f) {
    if(a.size()!=b.size() || a.empty()) throw std::runtime_error("dimension mismatch");
    size_t bad=0;float maxabs=0;double sum=0;
    for(size_t j=0;j<a.size();++j) {
        if(!std::isfinite(a[j])||!std::isfinite(b[j])) throw std::runtime_error("nonfinite QSA value");
        float d=std::abs(a[j]-b[j]);
        bad+=d>tol+tol*std::abs(b[j]);maxabs=std::max(maxabs,d);sum+=double(d)*d;
    }
    std::cout<<"  "<<label<<" values="<<a.size()<<" max_abs="<<maxabs
             <<" rmse="<<std::sqrt(sum/a.size())<<" outside="<<bad<<'\n';
    return bad==0;
}
static std::vector<float> small_weight(const GgufFile& g,const std::string& n,
                                      const std::vector<uint64_t>& shape) {
    auto t=checked(g,n,shape);
    // Norms and short convolution rows are F32 in the audited layout;
    // also permit F16/BF16 scalar storage without activation quantization.
    if(t.type!=0 && t.type!=1 && t.type!=30) throw std::runtime_error("unsupported scalar weight "+n);
    size_t count=1;for(auto d:shape) count*=d;
    std::vector<float> w(count),r(count);
    decode_dense_row(t.type,g.tensor_data(t),tensor_payload_bytes(t),w.data(),count);
    ref_decode(t.type,g.tensor_data(t),r.data(),count);
    if(!compare(n.c_str(),w,r,0)) throw std::runtime_error("scalar weight mismatch");
    return w;
}
struct Context {
    std::unique_ptr<ggml_context,decltype(&ggml_free)> ctx;
    explicit Context(size_t bytes):ctx(ggml_init({bytes,nullptr,false}),&ggml_free) {
        if(!ctx) throw std::runtime_error("GGML allocation failed");
    }
    operator ggml_context*() const {return ctx.get();}
};
static ggml_tensor* f32(ggml_context* c,const std::vector<float>& x,
                       int64_t d,int64_t h=1,int64_t t=1,int64_t b=1) {
    auto* a=ggml_new_tensor_4d(c,GGML_TYPE_F32,d,h,t,b);
    if(ggml_nbytes(a)!=x.size()*4) throw std::runtime_error("invalid reference tensor shape");
    std::memcpy(a->data,x.data(),x.size()*4);return a;
}
static std::vector<float> get(const ggml_tensor* t) {
    if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t)) throw std::runtime_error("bad reference tensor");
    auto* p=static_cast<const float*>(t->data);return {p,p+ggml_nelements(t)};
}
static void compute(ggml_context* c,std::initializer_list<ggml_tensor*> out) {
    auto* graph=ggml_new_graph(c);
    for(auto* a:out) ggml_build_forward_expand(graph,a);
    if(ggml_graph_compute_with_ctx(c,graph,2)!=GGML_STATUS_SUCCESS) throw std::runtime_error("GGML compute failed");
}
static ggml_tensor* ref_weight(ggml_context* c,const DenseProjection& m,bool& ok) {
    size_t row=m.validate(),bad=0,exact=0;float maxabs=0;
    auto* a=ggml_new_tensor_2d(c,GGML_TYPE_F32,m.in,m.out);
    auto* dst=static_cast<float*>(a->data);std::vector<float> w(m.in);
    for(size_t r=0;r<m.out;++r) {
        const auto* src=m.data+r*row;
        ref_decode(m.type,src,dst+r*m.in,m.in);
        decode_dense_row(m.type,src,row,w.data(),m.in);
        for(size_t j=0;j<m.in;++j) {
            float v=dst[r*m.in+j],d=std::abs(w[j]-v);
            if(!std::isfinite(w[j])||!std::isfinite(v)) throw std::runtime_error("nonfinite weight");
            maxabs=std::max(maxabs,d);exact+=d==0;bad+=d>1e-6f+1e-6f*std::abs(v);
        }
    }
    std::cout<<"  WEIGHT type="<<m.type<<" values="<<m.in*m.out<<" exact="<<exact
             <<" max_abs="<<maxabs<<" outside="<<bad<<'\n';
    ok=bad==0&&ok;return a;
}
static void append(std::vector<float>& a,const std::vector<float>& b) {
    a.insert(a.end(),b.begin(),b.end());
}
static std::vector<float> slice(const std::vector<float>& v,size_t w,size_t first,size_t nt) {
    return {v.begin()+first*w,v.begin()+(first+nt)*w};
}
static ggml_tensor* norm_rope(ggml_context* c,ggml_tensor* x,const std::vector<float>& gamma,
                             const std::vector<int32_t>& pos,const W& w) {
    auto* n=ggml_mul(c,ggml_rms_norm(c,x,w.eps),f32(c,gamma,gamma.size()));
    auto* p=ggml_new_tensor_1d(c,GGML_TYPE_I32,4*pos.size());
    auto* dst=static_cast<int32_t*>(p->data);
    for(size_t a=0;a<4;++a) std::copy(pos.begin(),pos.end(),dst+a*pos.size());
    int sections[4]={11,11,10,0};
    return ggml_rope_multi(c,n,p,nullptr,w.rotary,sections,GGML_ROPE_TYPE_IMROPE,
                           0,w.base,1.f,0.f,1.f,32.f,1.f);
}
struct Projected {std::vector<float> qg,k,v,iq,ik;};
struct RefPrepared {std::vector<float> q,k,v,iq,pools,gate;};
static RefPrepared prepare_reference(const Projected& r,const W& w) {
    Context c(32u<<20);
    std::vector<int32_t> pos(T);std::iota(pos.begin(),pos.end(),0);
    auto* full=f32(c,r.qg,2*W::D,W::H,T);
    auto* q=ggml_cont(c,ggml_view_3d(c,full,W::D,W::H,T,full->nb[1],full->nb[2],0));
    auto* gate=ggml_cont(c,ggml_view_3d(c,full,W::D,W::H,T,full->nb[1],full->nb[2],W::D*4));
    auto* qr=norm_rope(c,q,w.q_norm,pos,w);
    auto* kr=norm_rope(c,f32(c,r.k,W::D,W::HK,T),w.k_norm,pos,w);
    auto* iqr=norm_rope(c,f32(c,r.iq,W::I,W::IH,T),w.iq_norm,pos,w);
    // Pool raw (unrotated) keys, then normalize and rotate to first member.
    const size_t np=T/W::P;
    auto* raw=f32(c,r.ik,W::I,T);
    ggml_tensor* pool=nullptr;
    for(size_t j=0;j<W::P;++j) {
        auto* member=ggml_view_2d(c,raw,W::I,np,W::P*W::I*4,j*W::I*4);
        pool=pool?ggml_add(c,pool,member):ggml_cont(c,member);
    }
    pool=ggml_scale(c,pool,1.f/W::P);
    std::vector<int32_t> pp(np);for(size_t p=0;p<np;++p)pp[p]=p*W::P;
    auto* pr=norm_rope(c,ggml_reshape_3d(c,pool,W::I,1,np),w.ik_norm,pp,w);
    compute(c,{qr,kr,iqr,pr,gate});
    return {get(qr),get(kr),r.v,get(iqr),get(pr),get(gate)};
}
struct RefSelection {std::vector<float> scores;std::vector<size_t> cells;};
static RefSelection select_reference(const RefPrepared& r,size_t t,size_t budget) {
    RefSelection out;
    size_t np=(t+1)/W::P;
    if(np) {
        Context c(4u<<20);
        auto* keys=f32(c,slice(r.pools,W::I,0,np),W::I,1,np);
        auto* q=f32(c,slice(r.iq,W::I*W::IH,t,1),W::I,W::IH,1);
        auto* weights=f32(c,std::vector<float>(W::IH,1.f/std::sqrt(float(W::I))),W::IH);
        auto* mask=ggml_new_tensor_2d(c,GGML_TYPE_F16,np,1);
        std::memset(mask->data,0,ggml_nbytes(mask));
        auto* score=ggml_lightning_indexer(c,q,keys,weights,mask);
        size_t keep=std::min(np,budget/W::P);
        auto* top=ggml_top_k(c,score,keep);
        compute(c,{top});
        out.scores=get(score);
        const auto* idx=static_cast<const int32_t*>(top->data);
        for(size_t p=0;p<keep;++p) {
            if(idx[p]<0 || size_t(idx[p])>=np)throw std::runtime_error("invalid reference pool");
            for(size_t j=0;j<W::P;++j)out.cells.push_back(size_t(idx[p])*W::P+j);
        }
    }
    for(size_t j=np*W::P;j<=t;++j)out.cells.push_back(j);
    std::sort(out.cells.begin(),out.cells.end());return out;
}
static std::pair<std::vector<float>,std::vector<float>> attention_reference(
        const RefPrepared& r,size_t t,const std::vector<size_t>& cells,float scale) {
    Context c(16u<<20);
    std::vector<ggml_tensor*> out;
    const size_t nc=cells.size();
    for(size_t h=0;h<W::H;++h) {
        size_t kh=h/(W::H/W::HK);
        std::vector<float> k(nc*W::D),v(W::D*nc);
        for(size_t i=0;i<nc;++i) {
            size_t cell=cells[i];
            if(cell>t)throw std::runtime_error("future reference cell");
            auto off=(cell*W::HK+kh)*W::D;
            std::copy_n(r.k.data()+off,W::D,k.data()+i*W::D);
            for(size_t j=0;j<W::D;++j)v[j*nc+i]=r.v[off+j];
        }
        auto* qt=f32(c,slice(r.q,W::D,t*W::H+h,1),W::D);
        auto* gt=f32(c,slice(r.gate,W::D,t*W::H+h,1),W::D);
        auto* score=ggml_mul_mat(c,f32(c,k,W::D,nc),qt);
        auto* prob=ggml_soft_max(c,ggml_scale(c,score,scale));
        auto* pre=ggml_mul_mat(c,f32(c,v,nc,W::D),prob);
        auto* gated=ggml_mul(c,pre,ggml_sigmoid(c,gt));
        out.push_back(pre);out.push_back(gated);
    }
    auto* graph=ggml_new_graph(c);
    for(auto* a:out)ggml_build_forward_expand(graph,a);
    if(ggml_graph_compute_with_ctx(c,graph,2)!=GGML_STATUS_SUCCESS)throw std::runtime_error("attention graph failed");
    std::vector<float> pre,gated;
    for(size_t i=0;i<out.size();i+=2){append(pre,get(out[i]));append(gated,get(out[i+1]));}
    return {pre,gated};
}
int main(int argc,char** argv) {
    if(argc!=2){std::cerr<<"usage: q4-qsa MODEL.gguf\n";return 2;}
    try {
        GgufFile g(argv[1]);ggml_cpu_init();
        if(meta(g,"general.architecture").s!="qwen4exp" ||
           meta(g,"qwen4exp.rope.dimension_count").u!=64 ||
           meta(g,"qwen4exp.attention.indexer.top_k").u!=2048)
            throw std::runtime_error("unexpected QSA model");
        const auto& sections=meta(g,"qwen4exp.rope.dimension_sections");
        if(sections.items.size()!=4 || sections.items[0].u!=11 || sections.items[1].u!=11 ||
           sections.items[2].u!=10 || sections.items[3].u!=0)throw std::runtime_error("unexpected IMRoPE sections");
        W w;w.eps=float(meta(g,"qwen4exp.attention.layer_norm_rms_epsilon").f);
        w.base=float(meta(g,"qwen4exp.rope.freq_base").f);
        if(auto* scale=g.get("qwen4exp.attention.scale");scale && scale->f!=0)w.scale=float(scale->f);
        std::cout<<"QSA text-only unscaled IMRoPE base="<<w.base<<" scale="<<w.scale<<'\n';
        bool ok=true;
        const std::string p="blk.3.";
        w.q_norm=small_weight(g,p+"attn_q_norm.weight",{W::D});
        w.k_norm=small_weight(g,p+"attn_k_norm.weight",{W::D});
        w.iq_norm=small_weight(g,p+"indexer.q_norm.weight",{W::I});
        w.ik_norm=small_weight(g,p+"indexer.k_norm.weight",{W::I});
        w.validate();
        std::vector<float> x(T*N);
        for(size_t t=0;t<T;++t)for(size_t j=0;j<N;++j)
            x[t*N+j]=0.13f*std::sin(float(j)*0.019f)+0.04f*std::cos(float(j+27*t)*0.023f)
                      +0.015f*std::sin(float(j*3+t*37)*0.013f);
        Projected a,b;
        {
            Context c(160u<<20);
            auto* in=f32(c,x,N,T);
            auto project=[&](const char* name,size_t n,std::vector<float>& nr,std::vector<float>& rr) {
                auto m=matrix(g,p+name,N,n);
                nr=m.project(x,T);
                auto* y=ggml_mul_mat(c,ref_weight(c,m,ok),in);
                compute(c,{y});rr=get(y);
                ok=compare(name,nr,rr)&&ok;
            };
            project("attn_q.weight",2*W::H*W::D,a.qg,b.qg);
            project("attn_k.weight",W::HK*W::D,a.k,b.k);
            project("attn_v.weight",W::HK*W::D,a.v,b.v);
            project("indexer.q_proj.weight",W::IH*W::I,a.iq,b.iq);
            project("indexer.k_proj.weight",W::I,a.ik,b.ik);
        }
        auto ref=prepare_reference(b,w);
        QsaState state;
        std::vector<float> nas,refs,ndense,rdense;
        for(size_t t=0;t<T;++t) {
            state.append(w,slice(a.k,W::HK*W::D,t,1),slice(a.v,W::HK*W::D,t,1),slice(a.ik,W::I,t,1));
            std::cout<<"TOKEN "<<t<<" pools="<<(t+1)/W::P<<'\n';
            for(size_t budget:{8u,2048u}) {
                auto n=state.query(w,slice(a.qg,2*W::H*W::D,t,1),slice(a.iq,W::IH*W::I,t,1),budget);
                auto sel=select_reference(ref,t,budget);
                // GGML top-k leaves ties unordered. Require exact masks except
                // where different selected pools have equivalent reference scores.
                bool exact=n.cells==sel.cells,tie=false;
                if(!exact && n.cells.size()==sel.cells.size()) {
                    std::vector<size_t> only_n,only_r;
                    std::set_difference(n.cells.begin(),n.cells.end(),sel.cells.begin(),sel.cells.end(),std::back_inserter(only_n));
                    std::set_difference(sel.cells.begin(),sel.cells.end(),n.cells.begin(),n.cells.end(),std::back_inserter(only_r));
                    tie=!only_n.empty() && only_n.size()==only_r.size();
                    for(auto i:only_n)for(auto j:only_r) {
                        size_t u=i/W::P,v=j/W::P;
                        if(u>=sel.scores.size() || v>=sel.scores.size() ||
                           std::abs(sel.scores[u]-sel.scores[v])>1e-6f)
                            tie=false;
                    }
                }
                std::cout<<"  budget="<<budget<<" selected="<<n.cells.size()
                         <<" mask="<<(exact?"PASS":tie?"TIE_EQUIVALENT":"FAIL")<<'\n';
                ok=(exact||tie)&&ok;
                if(budget==8) {
                    ok=compare("query norm+rope",n.q,slice(ref.q,W::H*W::D,t,1))&&ok;
                    ok=compare("index query norm+rope",n.iq,slice(ref.iq,W::IH*W::I,t,1))&&ok;
                    if(!n.score.empty())ok=compare("index scores",n.score,sel.scores)&&ok;
                }
                auto r=attention_reference(ref,t,tie?n.cells:sel.cells,w.scale);
                ok=compare("attention",n.pregate,r.first)&&ok;
                ok=compare("sigmoid gated",n.gated,r.second)&&ok;
                if(budget==8){append(nas,n.gated);append(refs,r.second);}
                else {append(ndense,n.gated);append(rdense,r.second);}
            }
        }
        ok=compare("KV keys",state.keys(),ref.k)&&ok;
        ok=compare("KV values",state.values(),ref.v)&&ok;
        ok=compare("pooled keys",state.pools(),ref.pools)&&ok;
        {
            Context c(64u<<20);
            auto m=matrix(g,p+"attn_output.weight",W::H*W::D,N);
            auto* weight=ref_weight(c,m,ok);
            auto forward=[&](const std::vector<float>& n,const std::vector<float>& r) {
                auto* y=ggml_mul_mat(c,weight,f32(c,r,W::H*W::D,T));compute(c,{y});
                ok=compare("output projection",m.project(n,T),get(y))&&ok;
            };
            forward(nas,refs);forward(ndense,rdense);
        }
        auto saved=state.pools();state.reset();
        std::vector<float> replay;
        for(size_t t=0;t<T;++t) {
            state.append(w,slice(a.k,W::HK*W::D,t,1),slice(a.v,W::HK*W::D,t,1),slice(a.ik,W::I,t,1));
            append(replay,state.query(w,slice(a.qg,2*W::H*W::D,t,1),slice(a.iq,W::IH*W::I,t,1),8).gated);
        }
        bool same=replay==nas && state.pools()==saved;
        std::cout<<"RESET_REPLAY "<<(same?"PASS":"FAIL")<<'\n';ok=same&&ok;
        std::cout<<"QWEN4 QSA TEXT F32 PARITY: "<<(ok?"PASS":"FAIL")<<'\n';return ok?0:1;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
