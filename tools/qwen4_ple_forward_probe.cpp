// Qwen4 35B text PLE real-weight oracle: independent native scalar and GGML
// F32 graph. Uses mapped sample rows only, not the resident allocator.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/ple_hash.hpp"
#include "strata/qwen4/ple_forward.hpp"
#include "ggml-cpu.h"
#include <iostream>

using namespace strata;
using namespace strata::qwen4;
using W=PleWeights;
static constexpr size_t T=13;
static const MetaValue& meta(const GgufFile& g,const char* key) {
    auto* p=g.get(key);
    if(!p) throw std::runtime_error(std::string("missing metadata ")+key);
    return *p;
}
template<class V,size_t N>
static void array_meta(const GgufFile& g,const char* key,std::array<V,N>& a) {
    auto& v=meta(g,key);
    if(v.type!=MetaType::ARRAY || v.items.size()!=N) throw std::runtime_error("invalid PLE array");
    for(size_t i=0;i<N;++i) {
        auto x=v.items[i].u;
        if(x>std::numeric_limits<V>::max()) throw std::runtime_error("metadata overflow");
        a[i]=V(x);
    }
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
        if(!std::isfinite(a[j])||!std::isfinite(b[j])) throw std::runtime_error("nonfinite PLE value");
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
static PleResult run_native(PleState& s,const W& w,const std::vector<float>& k,
                            const std::vector<float>& v,const std::vector<float>& h,size_t first,size_t nt) {
    PleResult out;
    for(size_t t=first;t<first+nt;++t) {
        auto r=s.step(w,slice(k,W::C,t,1),slice(v,W::N,t,1),slice(h,W::C,t,1));
        append(out.key,r.key);append(out.query,r.query);append(out.gate,r.gate);
        append(out.gated,r.gated);append(out.normalized,r.normalized);
        append(out.conv,r.conv);append(out.output,r.output);
    }
    return out;
}
static PleResult run_reference(const W& w,std::vector<float>& history,const std::vector<float>& k,
                               const std::vector<float>& v,const std::vector<float>& h,size_t first,size_t nt) {
    Context c(64u<<20);
    auto norm=[&](ggml_tensor* x,const std::vector<float>& gamma) {
        return ggml_mul(c,ggml_rms_norm(c,x,w.eps),f32(c,gamma,W::N,W::H));
    };
    auto* key=norm(f32(c,slice(k,W::C,first,nt),W::N,W::H,nt),w.norm_key);
    auto* hidden=f32(c,slice(h,W::C,first,nt),W::N,W::H,nt);
    auto* query=norm(hidden,w.norm_query);
    auto* dots=ggml_scale(c,ggml_sum_rows(c,ggml_mul(c,key,query)),1.f/std::sqrt(float(W::N)));
    auto* gate=ggml_sigmoid(c,ggml_mul(c,ggml_sgn(c,dots),
                       ggml_sqrt(c,ggml_clamp(c,ggml_abs(c,dots),1e-6f,INFINITY))));
    auto* value=f32(c,slice(v,W::N,first,nt),W::N,1,nt);
    auto* gated=ggml_mul(c,ggml_repeat_4d(c,value,W::N,W::H,nt,1),gate);
    auto* normalized=norm(gated,w.norm_conv);
    compute(c,{normalized});
    PleResult r;
    r.key=get(key);r.query=get(query);r.gate=get(gate);r.gated=get(gated);r.normalized=get(normalized);
    // Independent reference convolution graph: channels as batch, time-major
    // per channel, im2col with dilation 3, then per-channel dot product.
    size_t L=W::HIST+nt;
    std::vector<float> packed(L*W::C);
    for(size_t j=0;j<W::C;++j) {
        for(size_t t=0;t<W::HIST;++t) packed[j*L+t]=history[t*W::C+j];
        for(size_t t=0;t<nt;++t) packed[j*L+W::HIST+t]=r.normalized[t*W::C+j];
    }
    for(size_t t=0;t<W::HIST;++t)
        for(size_t j=0;j<W::C;++j) history[t*W::C+j]=packed[j*L+nt+t];
    // Match graph's im2col layout [K, nt, channels]; conv weights [K,1,C].
    Context cc(64u<<20);
    auto* kernel=f32(cc,w.conv,W::K,1,W::C);
    auto* shape=ggml_new_tensor_2d(cc,GGML_TYPE_F32,W::K,1);
    auto* cols=ggml_im2col(cc,shape,f32(cc,packed,L,1,W::C),1,0,0,0,W::DIL,0,false,GGML_TYPE_F32);
    auto* x=ggml_reshape_4d(cc,cols,W::K,nt,W::C,1);
    auto* y=ggml_mul_mat(cc,kernel,x);
    auto* z=ggml_reshape_3d(cc,ggml_cont(cc,ggml_permute(cc,y,2,1,0,3)),W::N,W::H,nt);
    auto* conv=ggml_silu(cc,z);
    auto* output=ggml_add(cc,f32(cc,slice(h,W::C,first,nt),W::N,W::H,nt),
                  ggml_add(cc,f32(cc,r.gated,W::N,W::H,nt),conv));
    compute(cc,{output});r.conv=get(conv);r.output=get(output);return r;
}
int main(int argc,char** argv) {
    if(argc!=2) {std::cerr<<"usage: q4-ple-forward MODEL.gguf\n";return 2;}
    try {
        GgufFile g(argv[1]);ggml_cpu_init();
        if(meta(g,"general.architecture").s!="qwen4exp" ||
           meta(g,"qwen4exp.ple.ngram_size").u!=W::DIL ||
           meta(g,"qwen4exp.ple.conv_kernel").u!=W::K ||
           meta(g,"qwen4exp.ple.heads_per_ngram").u!=8)
            throw std::runtime_error("unexpected PLE architecture");
        PleHashConfig cfg{};
        cfg.logical_rows=160003086;cfg.physical_rows=160003584;cfg.vocab_size=248320;
        cfg.eos=int32_t(meta(g,"qwen4exp.ple.eos_token_id").u);
        array_meta(g,"qwen4exp.ple.layer_multipliers",cfg.multipliers);
        array_meta(g,"qwen4exp.ple.head_offsets",cfg.offsets);
        array_meta(g,"qwen4exp.ple.head_vocab_sizes",cfg.sizes);
        PleHash hash(cfg);
        auto table=checked(g,"per_layer_token_embd.weight",{128,cfg.physical_rows});
        if(table.type!=20 || g.find("per_layer_token_embd.scale"))
            throw std::runtime_error("unexpected PLE table/scale");
        auto tok=checked(g,"token_embd.weight",{W::N,uint64_t(cfg.vocab_size)});
        if(tok.type!=8) throw std::runtime_error("unexpected token embedding type");
        const std::array<int32_t,T> ids={0,42,1024,cfg.eos,17,42,248319,1024,64,42,99,17,1024};
        std::vector<float> emb,ref_emb,hidden;
        for(size_t t=0;t<T;++t) {
            auto rows=hash.rows(ids[t],t?ids[t-1]:-1,t>1?ids[t-2]:-1);
            auto raw=gather_ple(rows,cfg.logical_rows,[&](uint32_t r,uint8_t* p,size_t n) {
                std::memcpy(p,g.tensor_data(table)+size_t(r)*72,n);
            });
            emb.insert(emb.end(),raw.begin(),raw.end());
            std::vector<float> ref(W::N);
            for(size_t j=0;j<16;++j) ref_decode(20,g.tensor_data(table)+size_t(rows[j])*72,ref.data()+128*j,128);
            append(ref_emb,ref);
            std::vector<float> token(W::N);
            constexpr size_t stride=W::N/32*34;
            decode_embedding_row(8,g.tensor_data(tok)+size_t(ids[t])*stride,stride,token.data(),W::N);
            // Distinct deterministic HC streams, not actual layer-1 activations.
            for(size_t h=0;h<W::H;++h)
                for(size_t j=0;j<W::N;++j)
                    hidden.push_back(token[j]*(1.f+0.07f*h)+0.01f*std::sin(float(j+17*h+3*t)*0.03f));
        }
        bool ok=compare("raw PLE embedding",emb,ref_emb,0);
        std::string p="blk.1.";
        W w;w.eps=float(meta(g,"qwen4exp.attention.layer_norm_rms_epsilon").f);
        w.norm_key=small_weight(g,p+"ple_norm_key.weight",{W::C});
        w.norm_query=small_weight(g,p+"ple_norm_query.weight",{W::C});
        w.norm_conv=small_weight(g,p+"ple_norm_conv.weight",{W::C});
        w.conv=small_weight(g,p+"ple_conv1d.weight",{W::K,W::C});
        w.validate();
        auto km=matrix(g,p+"ple_key.weight",W::N,W::C),vm=matrix(g,p+"ple_value.weight",W::N,W::N);
        auto k=km.project(emb,T),v=vm.project(emb,T);
        std::vector<float> rk,rv;
        {
            Context c(128u<<20);
            auto* re=f32(c,ref_emb,W::N,T);
            auto* kr=ggml_mul_mat(c,ref_weight(c,km,ok),re);
            auto* vr=ggml_mul_mat(c,ref_weight(c,vm,ok),re);
            compute(c,{kr,vr});rk=get(kr);rv=get(vr);
        }
        ok=compare("key projection",k,rk)&&ok;ok=compare("value projection",v,rv)&&ok;
        PleState state;std::vector<float> rh(W::HIST*W::C),all,ref_all;
        size_t first=0;
        for(size_t nt:{3u,4u,6u}) {
            std::cout<<"CHUNK first="<<first<<" tokens="<<nt<<'\n';
            auto a=run_native(state,w,k,v,hidden,first,nt);
            auto b=run_reference(w,rh,rk,rv,hidden,first,nt);
            ok=compare("key norm",a.key,b.key)&&ok;ok=compare("query norm",a.query,b.query)&&ok;
            ok=compare("gate",a.gate,b.gate)&&ok;ok=compare("gated value",a.gated,b.gated)&&ok;
            ok=compare("conv norm",a.normalized,b.normalized)&&ok;
            ok=compare("conv SiLU",a.conv,b.conv)&&ok;ok=compare("HC residual",a.output,b.output)&&ok;
            ok=compare("history",state.history(),rh)&&ok;
            append(all,a.output);append(ref_all,b.output);first+=nt;
        }
        auto tail=state.history();state.reset();
        auto replay=run_native(state,w,k,v,hidden,0,T);
        bool same=replay.output==all && state.history()==tail;
        std::cout<<"NATIVE RESET/REPLAY "<<(same?"PASS":"FAIL")<<'\n';ok=same&&ok;
        std::fill(rh.begin(),rh.end(),0);
        auto monolithic=run_reference(w,rh,rk,rv,hidden,0,T);
        ok=compare("GGML one-shot vs chunks",monolithic.output,ref_all)&&ok;
        ok=compare("final history",state.history(),rh)&&ok;
        std::cout<<"QWEN4 PLE FULL F32 PARITY: "<<(ok?"PASS":"FAIL")<<'\n';
        return ok?0:1;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
