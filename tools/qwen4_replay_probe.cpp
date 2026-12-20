// Teacher-forced real-activation diagnostic. Only selected GDN/MoE layer
// weights are touched in the mapped GGUF; not a resident inference engine.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/gated_delta.hpp"
#include "strata/qwen4/moe.hpp"
#include <fstream>
#include <iostream>

using namespace strata;
using namespace strata::qwen4;
using Vec=std::vector<float>;
using W=GdnWeights;
constexpr size_t N=2048,F=512,E=256;
struct Trace {
    std::map<std::pair<uint32_t,std::string>,std::vector<Vec>> records;
    explicit Trace(const char* path) {
        std::ifstream f(path,std::ios::binary);
        char magic[8]; if(!f.read(magic,8)||std::memcmp(magic,"Q4TRACE1",8))throw std::runtime_error("invalid trace magic");
        uint32_t h[3];
        while(f.read(reinterpret_cast<char*>(h),sizeof h)) {
            if(h[0]>=128||!h[1]||h[1]>128||!h[2]||h[2]>1000000)throw std::runtime_error("invalid trace record");
            std::string name(h[1],' '); Vec v(h[2]);
            if(!f.read(name.data(),h[1])||!f.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(float)))throw std::runtime_error("truncated trace");
            for(float x:v)if(!std::isfinite(x))throw std::runtime_error("nonfinite trace");
            records[{h[0],name}].push_back(std::move(v));
        }
        if(!f.eof()||f.gcount()!=0||records.empty())throw std::runtime_error("truncated or empty trace");
    }
    const Vec& get(uint32_t pos,const std::string& n,size_t count,size_t occurrence=0,size_t copies=1)const {
        auto i=records.find({pos,n});
        if(i==records.end()||i->second.size()!=copies||occurrence>=copies||i->second[occurrence].size()!=count)
            throw std::runtime_error("missing or ambiguous reference trace: "+n+" step="+std::to_string(pos));
        return i->second[occurrence];
    }
    size_t steps()const {
        size_t n=0; for(auto& p:records)n=std::max(n,size_t(p.first.first)+1);return n;
    }
};
static TensorInfo checked(const GgufFile& g,const std::string& n,const std::vector<uint64_t>& shape) {
    auto* p=g.find(n);if(!p||p->shape!=shape)throw std::runtime_error("unexpected tensor "+n);
    auto bytes=tensor_payload_bytes(*p),limit=g.file_size()-g.data_start();
    if(!bytes||p->offset>limit||bytes>limit-p->offset)throw std::runtime_error("bad extent "+n);
    return *p;
}
static DenseProjection matrix(const GgufFile& g,const std::string& n,size_t in,size_t out) {
    auto t=checked(g,n,out==1?std::vector<uint64_t>{in}:std::vector<uint64_t>{in,out});
    DenseProjection m{t.type,g.tensor_data(t),size_t(tensor_payload_bytes(t)),in,out};m.validate();return m;
}
static Vec small(const GgufFile& g,const std::string& n,const std::vector<uint64_t>& shape) {
    auto t=checked(g,n,shape);Vec v(t.elements());
    if(t.type!=0&&t.type!=1&&t.type!=30)throw std::runtime_error("unexpected scalar type "+n);
    decode_dense_row(t.type,g.tensor_data(t),tensor_payload_bytes(t),v.data(),v.size());return v;
}
static DenseProjection expert(const GgufFile& g,const std::string& n,size_t in,size_t out,size_t id) {
    auto t=checked(g,n,{in,out,E});size_t bytes=dense_row_bytes(t.type,in)*out;
    if(id>=E||bytes*E!=tensor_payload_bytes(t))throw std::runtime_error("invalid expert stride");
    return {t.type,g.tensor_data(t)+bytes*id,bytes,in,out};
}
static float opt(const GgufFile& g,const char* key,size_t layer=0) {
    auto* p=g.get(key);if(!p)return 0;
    return float(p->type==MetaType::ARRAY?p->items.at(layer).num():p->num());
}
static void compare(const char* n,const Vec& a,const Vec& b) {
    if(a.size()!=b.size()||a.empty())throw std::runtime_error("comparison size");
    double ss=0,sb=0;float m=0;size_t exact=0;
    for(size_t i=0;i<a.size();++i){
        if(!std::isfinite(a[i])||!std::isfinite(b[i]))throw std::runtime_error("nonfinite comparison");
        double d=double(a[i])-b[i];ss+=d*d;sb+=double(b[i])*b[i];m=std::max(m,float(std::abs(d)));exact+=d==0;
    }
    std::cout<<"  "<<n<<" exact="<<exact<<"/"<<a.size()<<" max_abs="<<m<<" nrmse="<<std::sqrt(ss/std::max(sb,1e-30))<<'\n';
}
int main(int argc,char** argv) {
    try {
        if(argc!=3)throw std::runtime_error("usage: q4-replay MODEL reference.f32.trace");
#ifdef STRATA_Q4_LLAMA_DOT
        ggml_cpu_init();std::cout<<"MODE GGML_CPU_DOT\n";
#else
        std::cout<<"MODE NATIVE_F32\n";
#endif
        Trace t(argv[2]);GgufFile g(argv[1]);
        auto* arch=g.get("general.architecture");
        if(!arch||arch->s!="qwen4exp"||opt(g,"qwen4exp.embedding_length")!=N||
           opt(g,"qwen4exp.expert_count")!=E||opt(g,"qwen4exp.expert_used_count")!=8)
            throw std::runtime_error("wrong model contract");
        for(size_t layer:{0u,2u,6u}) {
            const std::string p="blk."+std::to_string(layer)+".",suffix="-"+std::to_string(layer);
            W w;w.eps=opt(g,"qwen4exp.attention.layer_norm_rms_epsilon");
            w.conv=small(g,p+"ssm_conv1d.weight",{W::K,W::C});
            w.dt=small(g,p+"ssm_dt.bias",{W::HV});w.a=small(g,p+"ssm_a",{W::HV});w.norm=small(g,p+"ssm_norm.weight",{W::D});
            auto q=matrix(g,p+"attn_qkv_gate.weight",N,W::C+W::V);
            auto ba=matrix(g,p+"ssm_beta_alpha.weight",N,2*W::HV);
            auto out=matrix(g,p+"ssm_out.weight",W::V,N);
            auto router=matrix(g,p+"ffn_gate_inp.weight",N,E);
            auto sg=matrix(g,p+"ffn_gate_inp_shexp.weight",N,1);
            MoeExpert shared{matrix(g,p+"ffn_gate_shexp.weight",N,F),matrix(g,p+"ffn_up_shexp.weight",N,F),matrix(g,p+"ffn_down_shexp.weight",F,N)};
            auto lookup=[&](size_t e){return MoeExpert{expert(g,p+"ffn_gate_exps.weight",N,F,e),expert(g,p+"ffn_up_exps.weight",N,F,e),expert(g,p+"ffn_down_exps.weight",F,N,e)};};
            GdnState state;
            for(uint32_t pos=0;pos<t.steps();++pos) {
                std::cout<<"LAYER "<<layer<<" STEP "<<pos<<std::endl;
                const auto& x=t.get(pos,"hc_mixed"+suffix,N,0,2);
                const auto& rq=t.get(pos,"linear_attn_qkvz"+suffix,W::C+W::V);
                const auto& rb=t.get(pos,"beta_alpha"+suffix,2*W::HV);
                compare("qkvz given ref hc",q.project(x,1),rq);
                compare("beta_alpha given ref hc",ba.project(x,1),rb);
                auto r=state.step(w,rq,rb);
                const auto& rg=t.get(pos,"final_output"+suffix,W::V);
                compare("conv given ref projections",r.conv,t.get(pos,"conv_output_raw"+suffix,W::C));
                compare("gdn gated given ref projections",r.gated,rg);
                compare("ssm_out given ref gated",out.project(rg,1),t.get(pos,"linear_attn_out"+suffix,N));
                const auto& fx=t.get(pos,"hc_mixed"+suffix,N,1,2);
                auto m=moe_forward(router,sg,shared,lookup,fx,8,opt(g,"qwen4exp.expert_weights_scale"),
                    opt(g,"qwen4exp.expert_weights_norm_eps"),opt(g,"qwen4exp.swiglu_clamp_exp",layer),
                    opt(g,"qwen4exp.swiglu_clamp_shexp",layer));
                compare("moe probs given ref hc",m.route.probs,t.get(pos,"ffn_moe_probs"+suffix,E));
                const auto it=t.records.find({pos,"ffn_moe_topk"+suffix});
                const Vec& ids=it!=t.records.end()?t.get(pos,"ffn_moe_topk"+suffix,8):t.get(pos,"ffn_moe_argsort"+suffix,E);
                size_t common=0;
                for(size_t e:m.route.ids) common+=std::find(ids.begin(),ids.begin()+8,float(e))!=ids.begin()+8;
                std::cout<<"  teacher forced router common="<<common<<"/8\n";
                compare("moe output given ref hc",m.output,t.get(pos,"ffn_out"+suffix,N));
            }
        }
        std::cout<<"REPLAY COMPLETE (diagnostic, no parity threshold)\n";
        return 0;
    } catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
