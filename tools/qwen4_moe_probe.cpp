// Real-weight MoE oracle: reference-dequantized GGML F32 graph.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/dense_projection.hpp"
#include "strata/qwen4/moe.hpp"
#include "ggml-cpu.h"
#include <iostream>
#include <iterator>

using namespace strata;
using namespace strata::qwen4;
static constexpr size_t N=2048,F=512,E=256,K=8;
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
        if(!std::isfinite(a[j])||!std::isfinite(b[j])) throw std::runtime_error("nonfinite MoE value");
        float d=std::abs(a[j]-b[j]);
        bad+=d>tol+tol*std::abs(b[j]);maxabs=std::max(maxabs,d);sum+=double(d)*d;
    }
    std::cout<<"  "<<label<<" values="<<a.size()<<" max_abs="<<maxabs
             <<" rmse="<<std::sqrt(sum/a.size())<<" outside="<<bad<<'\n';
    return bad==0;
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
static float optional(const GgufFile& g,const char* key,size_t layer=0) {
    auto* p=g.get(key);
    if(!p)return 0;
    if(p->type==MetaType::ARRAY) {
        if(layer>=p->items.size())throw std::runtime_error("invalid layer metadata");
        return float(p->items[layer].num());
    }
    return float(p->num());
}
struct Bank {
    DenseProjection first;
    size_t count;
    DenseProjection expert(size_t id) const {
        if(id>=count)throw std::out_of_range("invalid expert ID");
        auto m=first;m.data+=id*m.bytes;return m;
    }
};
static Bank bank(const GgufFile& g,const std::string& n,size_t in,size_t out) {
    auto t=checked(g,n,{in,out,E});
    size_t row=dense_row_bytes(t.type,in);
    if(row*out*E!=tensor_payload_bytes(t))throw std::runtime_error("unexpected expert byte stride");
    std::cout<<"  BANK "<<n<<" type="<<t.type<<" bytes/expert="<<row*out<<'\n';
    return {{t.type,g.tensor_data(t),row*out,in,out},E};
}
static DenseProjection shared_router(const GgufFile& g,const std::string& n) {
    auto t=checked(g,n,{N});
    DenseProjection m{t.type,g.tensor_data(t),size_t(tensor_payload_bytes(t)),N,1};
    m.validate();return m;
}
static bool quant_fixtures() {
    bool ok=true;
    for(uint32_t type:{2u,21u,22u,23u}) {
        const size_t width=type==2?32:256,bytes=dense_row_bytes(type,width);
        std::vector<uint8_t> raw(bytes*7);
        uint32_t rng=123+type;
        for(auto& x:raw){rng=1664525u*rng+1013904223u;x=uint8_t(rng>>24);}
        for(size_t b=0;b<7;++b){raw[b*bytes]=0;raw[b*bytes+1]=0x38;}
        std::vector<float> a(width*7),r(a.size());
        decode_dense_row(type,raw.data(),raw.size(),a.data(),a.size());
        ref_decode(type,raw.data(),r.data(),r.size());
        std::cout<<"FIXTURE type="<<type<<'\n';
        ok=compare("decoded blocks",a,r,0)&&ok;
    }
    return ok;
}
struct RefRoute {MoeRoute route;std::vector<float> logits;};
static RefRoute route_reference(const DenseProjection& router,const std::vector<float>& x,
                                 float scale,float eps,bool& ok) {
    Context c(16u<<20);
    auto* logits=ggml_mul_mat(c,ref_weight(c,router,ok),f32(c,x,N));
    auto* probs=ggml_soft_max(c,logits);
    auto* ids=ggml_argsort_top_k(c,probs,K);
    auto* selected=ggml_reshape_2d(c,ggml_get_rows(c,ggml_reshape_3d(c,probs,1,E,1),ids),K,1);
    auto* denom=ggml_sum_rows(c,selected);
    denom=eps>0?ggml_scale_bias(c,denom,1.f,eps):ggml_clamp(c,denom,6.103515625e-5f,INFINITY);
    auto* weights=ggml_div(c,selected,denom);
    if(scale!=0 && scale!=1)weights=ggml_scale(c,weights,scale);
    compute(c,{weights});
    RefRoute r;r.logits=get(logits);r.route.probs=get(probs);r.route.weights=get(weights);
    const auto* idx=static_cast<int32_t*>(ids->data);
    for(size_t i=0;i<K;++i){
        if(idx[i]<0||idx[i]>=int(E))throw std::runtime_error("invalid reference router ID");
        r.route.ids.push_back(size_t(idx[i]));
    }
    return r;
}
static MoeExpertResult expert_reference(const MoeExpert& e,const std::vector<float>& x,
                                        float limit,bool& ok) {
    Context c(32u<<20);
    auto* input=f32(c,x,N);
    auto* g=ggml_mul_mat(c,ref_weight(c,e.gate,ok),input);
    auto* u=ggml_mul_mat(c,ref_weight(c,e.up,ok),input);
    ggml_tensor* h;
    if(limit>1e-6f)
        h=ggml_mul(c,ggml_clamp(c,ggml_silu(c,g),-INFINITY,limit),ggml_clamp(c,u,-limit,limit));
    else h=ggml_swiglu_split(c,g,u);
    auto* y=ggml_mul_mat(c,ref_weight(c,e.down,ok),h);
    compute(c,{y});
    return {get(g),get(u),get(h),get(y)};
}
static bool compare_expert(const MoeExpertResult& a,const MoeExpertResult& b) {
    bool ok=compare("gate projection",a.gate,b.gate);
    ok=compare("up projection",a.up,b.up)&&ok;
    ok=compare("SwiGLU",a.hidden,b.hidden)&&ok;
    ok=compare("down projection",a.output,b.output)&&ok;
    return ok;
}
int main(int argc,char** argv) {
    if(argc!=2){std::cerr<<"usage: q4-moe MODEL.gguf\n";return 2;}
    try {
        GgufFile g(argv[1]);ggml_cpu_init();
        if(meta(g,"general.architecture").s!="qwen4exp" ||
           meta(g,"qwen4exp.expert_count").u!=E ||
           meta(g,"qwen4exp.expert_used_count").u!=K ||
           optional(g,"qwen4exp.expert_group_count")>1)
            throw std::runtime_error("unexpected MoE architecture");
        bool ok=quant_fixtures();
        float scale=optional(g,"qwen4exp.expert_weights_scale"),
              eps=optional(g,"qwen4exp.expert_weights_norm_eps");
        std::cout<<"MOE router scale="<<scale<<" norm_eps="<<eps<<'\n';
        for(size_t layer:{0u,3u,39u}) {
            std::string p="blk."+std::to_string(layer)+".";
            float clamp=optional(g,"qwen4exp.swiglu_clamp_exp",layer),
                  sclamp=optional(g,"qwen4exp.swiglu_clamp_shexp",layer);
            std::cout<<"LAYER "<<layer<<" clamp="<<clamp<<" shared_clamp="<<sclamp<<'\n';
            auto router=matrix(g,p+"ffn_gate_inp.weight",N,E);
            auto sg=shared_router(g,p+"ffn_gate_inp_shexp.weight");
            MoeExpert shared{matrix(g,p+"ffn_gate_shexp.weight",N,F),
                             matrix(g,p+"ffn_up_shexp.weight",N,F),
                             matrix(g,p+"ffn_down_shexp.weight",F,N)};
            auto gate=bank(g,p+"ffn_gate_exps.weight",N,F);
            auto up=bank(g,p+"ffn_up_exps.weight",N,F);
            auto down=bank(g,p+"ffn_down_exps.weight",F,N);
            auto lookup=[&](size_t id){return MoeExpert{gate.expert(id),up.expert(id),down.expert(id)};};
            for(size_t t=0;t<2;++t) {
                std::vector<float> x(N);
                for(size_t j=0;j<N;++j)x[j]=0.13f*std::sin(float(j+31*t)*0.019f)
                                             +0.06f*std::cos(float(j*(t+1)+7)*0.031f);
                std::cout<<" TOKEN "<<t<<'\n';
                auto a=moe_forward(router,sg,shared,lookup,x,K,scale,eps,clamp,sclamp);
                auto b=route_reference(router,x,scale,eps,ok);
                ok=compare("router logits",router.project(x,1),b.logits)&&ok;
                ok=compare("router probabilities",a.route.probs,b.route.probs)&&ok;
                bool ids=a.route.ids==b.route.ids;
                std::cout<<"  TOP8 "<<(ids?"PASS":"FAIL")<<" ids=";
                for(auto id:a.route.ids)std::cout<<id<<' ';
                std::cout<<'\n';
                if(!ids)throw std::runtime_error("different router order; inspect logits before comparing experts");
                ok=compare("normalized routing weights",a.route.weights,b.route.weights)&&ok;
                std::vector<std::vector<float>> outputs;
                for(size_t j=0;j<K;++j) {
                    size_t id=b.route.ids[j];
                    std::cout<<"  EXPERT "<<id<<'\n';
                    auto e=expert_reference(lookup(id),x,clamp,ok);
                    ok=compare_expert(a.experts[j],e)&&ok;
                    outputs.push_back(std::move(e.output));
                }
                std::cout<<"  SHARED\n";
                auto se=expert_reference(shared,x,sclamp,ok);
                ok=compare_expert(a.shared,se)&&ok;
                Context c(4u<<20);
                auto* gsig=ggml_sigmoid(c,ggml_mul_mat(c,ref_weight(c,sg,ok),f32(c,x,N)));
                ggml_tensor* routed=nullptr;
                for(size_t j=0;j<K;++j) {
                    auto* term=ggml_scale(c,f32(c,outputs[j],N),b.route.weights[j]);
                    routed=routed?ggml_add(c,routed,term):term;
                }
                auto* output=ggml_add(c,routed,ggml_mul(c,f32(c,se.output,N),gsig));
                compute(c,{output});
                ok=compare("shared sigmoid",{a.shared_gate},get(gsig))&&ok;
                ok=compare("routed sum",a.routed,get(routed))&&ok;
                ok=compare("final MoE output",a.output,get(output))&&ok;
            }
        }
        std::cout<<"QWEN4 MOE FULL F32 PARITY: "<<(ok?"PASS":"FAIL")<<'\n';
        return ok?0:1;
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
