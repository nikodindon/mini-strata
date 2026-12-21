// Teacher-forced real-activation diagnostic. Only selected GDN/MoE layer
// weights are touched in the mapped GGUF; not a resident inference engine.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/gated_delta.hpp"
#include "strata/qwen4/moe.hpp"
#include "strata/qwen4/hc_graph.hpp"
#include "strata/qwen4/state_graph.hpp"
#include "strata/qwen4/moe_graph.hpp"
#include "strata/qwen4/qsa.hpp"
#include "strata/qwen4/qsa_graph.hpp"
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>

using namespace strata;
using namespace strata::qwen4;
using Vec=std::vector<float>;
using W=GdnWeights;
constexpr size_t N=2048,F=512,E=256;
struct Trace {
    std::map<std::pair<uint32_t,std::string>,std::vector<Vec>> records;
    explicit Trace(const char* path,bool hc_only=false) {
        std::ifstream f(path,std::ios::binary);
        char magic[8]; if(!f.read(magic,8)||std::memcmp(magic,"Q4TRACE1",8))throw std::runtime_error("invalid trace magic");
        f.seekg(0,std::ios::end);const auto end=f.tellg();f.seekg(8);
        if(!f||end<8)throw std::runtime_error("invalid trace extent");
        uint32_t h[3];
        while(f.read(reinterpret_cast<char*>(h),sizeof h)) {
            if(h[0]>=128||!h[1]||h[1]>128||!h[2]||h[2]>1000000)throw std::runtime_error("invalid trace record");
            std::string name(h[1],' ');
            if(!f.read(name.data(),h[1]))throw std::runtime_error("truncated trace name");
            const auto off=f.tellg();const auto bytes=std::streamoff(h[2])*std::streamoff(sizeof(float));
            if(off<0||end-off<std::streamoff(bytes))throw std::runtime_error("truncated trace payload");
            if(hc_only) {
                bool pos=h[0]==0||h[0]==1||h[0]==2||h[0]==9||h[0]==69||h[0]==117;
                bool keep=pos&&(name=="hc_init"||name=="hc_mixed-0"||name=="linear_attn_out-0");
                keep|=h[0]==0&&(name=="l_last-6"||name=="hc_mixed-7"||name=="attn_output-7");
                if(!keep){f.seekg(std::streamoff(bytes),std::ios::cur);if(!f)throw std::runtime_error("trace seek failed");continue;}
            }
            Vec v(h[2]);
            if(!f.read(reinterpret_cast<char*>(v.data()),v.size()*sizeof(float)))throw std::runtime_error("truncated trace");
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
// Inspect the exact integer payload produced by the same packer used in the
// diagnostic dot path. Scale bytes and integer codes are reported separately.
// Q8_K also has block sums, which are derived from the integer codes.
#ifdef STRATA_Q4_LLAMA_DOT
static void packing(const char* label,const DenseProjection& m,const Vec& a,const Vec& b) {
    if(a.size()!=m.in||b.size()!=m.in)throw std::runtime_error("packing input shape");
    const auto* tr=ggml_get_type_traits_cpu(static_cast<ggml_type>(m.type));
    if(!tr)throw std::runtime_error("missing weight traits");
    auto at=tr->vec_dot_type;
    size_t width=0,scale=0,block=0;
    if(at==GGML_TYPE_Q8_0){width=32;scale=2;block=34;}
    else if(at==GGML_TYPE_Q8_K){width=256;scale=4;block=292;}
    else {std::cout<<"  PACK "<<label<<" activation_type="<<at<<" (not Q8)\n";return;}
    if(m.in%width||ggml_blck_size(at)!=int64_t(width)||ggml_row_size(at,m.in)!=block*m.in/width)
        throw std::runtime_error("unexpected Q8 packing layout");
    auto* pack=ggml_get_type_traits_cpu(at);
    if(!pack||!pack->from_float)throw std::runtime_error("missing packer");
    size_t n=m.in/width, bytes=n*block;
    std::vector<uint64_t> aa((bytes+7)/8),bb((bytes+7)/8);
    pack->from_float(a.data(),aa.data(),m.in);pack->from_float(b.data(),bb.data(),m.in);
    auto* x=reinterpret_cast<const uint8_t*>(aa.data());auto* y=reinterpret_cast<const uint8_t*>(bb.data());
    size_t scale_diff=0,code_diff=0,changed_blocks=0,max_code_delta=0;
    for(size_t j=0;j<n;++j) {
        size_t off=j*block;bool changed=false;
        scale_diff+=std::memcmp(x+off,y+off,scale)!=0;
        for(size_t k=0;k<width;++k) {
            int u=x[off+scale+k],v=y[off+scale+k];
            if(u>=128)u-=256;
            if(v>=128)v-=256;
            if(u!=v){++code_diff;changed=true;max_code_delta=std::max(max_code_delta,size_t(std::abs(u-v)));}
        }
        changed_blocks+=changed;
    }
    std::cout<<"  PACK "<<label<<" weight_type="<<m.type<<" activation_type="<<at
             <<" codes_changed="<<code_diff<<"/"<<m.in<<" code_blocks="<<changed_blocks<<"/"<<n
             <<" scales_changed="<<scale_diff<<"/"<<n<<" max_code_delta="<<max_code_delta<<'\n';
}
static void hc_probe(const GgufFile& g,const Trace& ref) {
    const float eps=opt(g,"qwen4exp.attention.layer_norm_rms_epsilon");
    auto mix=[&](const std::string& p,const Vec& x,bool inject,bool graph){
        auto d=matrix(g,p+(inject?"_down_inject.weight":"_down.weight"),4*N,256+(inject?4:0));
        auto u=matrix(g,p+"_up.weight",256,4*N);
        HcMatrix hd{d.type,d.data,d.bytes,d.in,d.out},hu{u.type,u.data,u.bytes,u.in,u.out};
        auto gamma=small(g,p+"_norm.weight",{4*N});
        return graph?hc_mix_graph(x,gamma,hd,hu,eps,inject):hc_mix(x,gamma,hd,hu,eps,inject);
    };
    for(uint32_t pos=0;pos<ref.steps();++pos)for(size_t layer:{0u,8u,9u,10u}) {
        const std::string p="blk."+std::to_string(layer)+".",suffix="-"+std::to_string(layer);
        std::cout<<"HC STEP "<<pos<<" LAYER "<<layer<<'\n';
        const auto& x=layer?ref.get(pos,"l_last-"+std::to_string(layer-1),4*N):ref.get(pos,"hc_init",4*N);
        const auto& a=ref.get(pos,"hc_mixed"+suffix,N,0,2);
        const auto& b=ref.get(pos,"hc_mixed"+suffix,N,1,2);
        const auto& ao=ref.get(pos,"linear_attn_out"+suffix,N);
        const auto& fo=ref.get(pos,"ffn_out"+suffix,N);
        const auto& end=ref.get(pos,"l_last"+suffix,4*N);
        auto sa=mix(p+"hc_attn",x,true,false),ga=mix(p+"hc_attn",x,true,true);
        compare("scalar attention mix",sa.mixed,a);compare("graph attention mix",ga.mixed,a);
        auto sx=hc_combine(x,ao,sa),gx=hc_combine_graph(x,ao,ga);
        auto sf=mix(p+"hc_ffn",sx,true,false),gf=mix(p+"hc_ffn",gx,true,true);
        compare("scalar ffn mix",sf.mixed,b);compare("graph ffn mix",gf.mixed,b);
        compare("scalar residual",hc_combine(sx,fo,sf),end);
        compare("graph residual",hc_combine_graph(gx,fo,gf),end);
    }
    for(uint32_t pos=0;pos<ref.steps();++pos){
        std::cout<<"HC OUTPUT STEP "<<pos<<'\n';
        const auto& x=ref.get(pos,"l_last-39",4*N);
        const auto& y=ref.get(pos,"result_norm",N);
        compare("scalar output mix",mix("output_hc",x,false,false).mixed,y);
        compare("graph output mix",mix("output_hc",x,false,true).mixed,y);
    }
    std::cout<<"HC GRAPH REPLAY COMPLETE (diagnostic, no parity threshold)\n";
}
// Teacher-forced states: same reference inputs at each step, separate
// recurrent histories. Compare both intermediate and next projection errors.
static void state_probe(const GgufFile& g,const Trace& t) {
    const float eps=opt(g,"qwen4exp.attention.layer_norm_rms_epsilon");
    for(size_t layer:{0u,1u,2u,4u,6u}) {
        const std::string p="blk."+std::to_string(layer)+".",suffix="-"+std::to_string(layer);
        W w;w.eps=eps;
        w.conv=small(g,p+"ssm_conv1d.weight",{W::K,W::C});
        w.dt=small(g,p+"ssm_dt.bias",{W::HV});
        w.a=small(g,p+"ssm_a",{W::HV});
        w.norm=small(g,p+"ssm_norm.weight",{W::D});
        auto out=matrix(g,p+"ssm_out.weight",W::V,N);
        GdnState scalar;GdnGraphState graph;
        for(uint32_t pos=0;pos<t.steps();++pos) {
            std::cout<<"GDN STATE LAYER "<<layer<<" STEP "<<pos<<std::endl;
            const auto& q=t.get(pos,"linear_attn_qkvz"+suffix,W::C+W::V);
            const auto& b=t.get(pos,"beta_alpha"+suffix,2*W::HV);
            auto s=scalar.step(w,q,b),r=graph.step(w,q,b);
            const auto& c=t.get(pos,"conv_output_raw"+suffix,W::C);
            const auto& gated=t.get(pos,"final_output"+suffix,W::V);
            const auto& projected=t.get(pos,"linear_attn_out"+suffix,N);
            compare("scalar conv",s.conv,c);compare("graph conv",r.conv,c);
            compare("scalar gated",s.gated,gated);compare("graph gated",r.gated,gated);
            compare("scalar projected",out.project(s.gated,1),projected);
            compare("graph projected",out.project(r.gated,1),projected);
        }
    }
    using P=PleWeights;P w;w.eps=eps;
    const std::string p="blk.1.";
    w.norm_key=small(g,p+"ple_norm_key.weight",{P::C});
    w.norm_query=small(g,p+"ple_norm_query.weight",{P::C});
    w.norm_conv=small(g,p+"ple_norm_conv.weight",{P::C});
    w.conv=small(g,p+"ple_conv1d.weight",{P::K,P::C});
    auto key=matrix(g,p+"ple_key.weight",N,P::C);
    auto value=matrix(g,p+"ple_value.weight",N,N);
    auto d=matrix(g,p+"hc_attn_down_inject.weight",P::C,260);
    auto u=matrix(g,p+"hc_attn_up.weight",256,P::C);
    HcMatrix hd{d.type,d.data,d.bytes,d.in,d.out},hu{u.type,u.data,u.bytes,u.in,u.out};
    auto gamma=small(g,p+"hc_attn_norm.weight",{P::C});
    PleState scalar;PleGraphState graph;
    for(uint32_t pos=0;pos<t.steps();++pos) {
        std::cout<<"PLE STATE STEP "<<pos<<std::endl;
        const auto& e=t.get(pos,"ple_embd",N);
        const auto& h=t.get(pos,"l_last-0",P::C);
        auto k=key.project(e,1),v=value.project(e,1);
        auto s=scalar.step(w,k,v,h),r=graph.step(w,k,v,h);
        const auto& gate=t.get(pos,"ple_gate-1",P::H);
        const auto& gated=t.get(pos,"ple_gated_value-1",P::C);
        const auto& conv=t.get(pos,"ple_conv_out-1",P::C);
        const auto& mixed=t.get(pos,"hc_mixed-1",N,0,2);
        compare("scalar gate",s.gate,gate);compare("graph gate",r.gate,gate);
        compare("scalar gated",s.gated,gated);compare("graph gated",r.gated,gated);
        compare("scalar conv",s.conv,conv);compare("graph conv",r.conv,conv);
        compare("scalar PLE -> HC graph",hc_mix_graph(s.output,gamma,hd,hu,eps,true).mixed,mixed);
        compare("graph PLE -> HC graph",hc_mix_graph(r.output,gamma,hd,hu,eps,true).mixed,mixed);
    }
    std::cout<<"STATE GRAPH REPLAY COMPLETE (diagnostic, no parity threshold)\n";
}
// Teacher-force the already-gated PLE activations to isolate just the
// normalization, four dilated taps, rounding order and SiLU. No projections
// or other model layers are evaluated and no full weight load is required.
static void ple_conv_probe(const GgufFile& g,const Trace& t) {
    using P=PleWeights;
    using namespace hc_graph_detail;
    constexpr size_t M=8;
    const char* labels[M]={"f32 forward","f32 reverse","f32 pairwise","fma forward",
                           "fma reverse","f64 products","f64 rounded products","ggml dot"};
    auto gamma=small(g,"blk.1.ple_norm_conv.weight",{P::C});
    auto weights=small(g,"blk.1.ple_conv1d.weight",{P::K,P::C});
    float eps=opt(g,"qwen4exp.attention.layer_norm_rms_epsilon");
    std::vector<Vec> normalized;
    std::array<size_t,M> counts{};
    for(uint32_t pos=0;pos<t.steps();++pos) {
        const auto& gated=t.get(pos,"ple_gated_value-1",P::C);
        const auto& ref=t.get(pos,"ple_conv_out-1",P::C);
        Context c;
        auto* n=ggml_mul(c,ggml_rms_norm(c,f32(c,gated,P::N,P::H),eps),
                             f32(c,gamma,P::N,P::H));
        compute(c,n);normalized.push_back(get(n));
        std::array<Vec,M> raw;
        for(auto& v:raw)v.resize(P::C);
        Vec taps(P::K*P::C);
        for(size_t j=0;j<P::C;++j) {
            float x[P::K],w[P::K],p[P::K];
            for(size_t k=0;k<P::K;++k) {
                size_t d=(P::K-1-k)*P::DIL;
                x[k]=pos>=d?normalized[pos-d][j]:0.f;
                w[k]=weights[j*P::K+k];
                volatile float rounded=x[k]*w[k];
                p[k]=rounded;taps[j*P::K+k]=x[k];
            }
            volatile float a=0,b=0;
            float fa=0,fb=0;double da=0,db=0;
            for(size_t k=0;k<P::K;++k) {
                size_t r=P::K-1-k;
                a=a+p[k];b=b+p[r];
                fa=std::fma(x[k],w[k],fa);fb=std::fma(x[r],w[r],fb);
                da+=double(x[k])*double(w[k]);db+=double(p[k]);
            }
            volatile float l=p[0]+p[1],r=p[2]+p[3];
            raw[0][j]=a;raw[1][j]=b;raw[2][j]=l+r;
            raw[3][j]=fa;raw[4][j]=fb;raw[5][j]=float(da);raw[6][j]=float(db);
        }
        // Equivalent per-channel matrix shape to the current im2col path.
        auto* dot=ggml_mul_mat(c,state_graph_detail::tensor(c,weights,P::K,1,P::C),state_graph_detail::tensor(c,taps,P::K,1,P::C));
        compute(c,dot);raw[7]=get(dot);
        std::cout<<"PLE CONV STEP "<<pos<<'\n';
        for(size_t i=0;i<M;++i) {
            auto* out=ggml_silu(c,f32(c,raw[i],P::N,P::H));
            compute(c,out);auto values=get(out);
            compare(labels[i],values,ref);
            for(size_t j=0;j<P::C;++j)counts[i]+=values[j]==ref[j];
        }
    }
    std::cout<<"===== PLE CONV ROUNDING SUMMARY =====\n";
    for(size_t i=0;i<M;++i)std::cout<<labels[i]<<" exact="<<counts[i]<<"/"<<t.steps()*P::C<<'\n';
    std::cout<<"PLE CONV REPLAY COMPLETE (diagnostic, no parity threshold)\n";
}
// Reference inputs at every token; no accumulated cross-layer residual error.
static void moe_qsa_probe(const GgufFile& g,const Trace& t,bool qsa_only=false) {
    float scale=opt(g,"qwen4exp.expert_weights_scale"),eps=opt(g,"qwen4exp.expert_weights_norm_eps");
    if(!qsa_only) for(size_t layer:{0u,1u,2u,3u,4u,6u}) {
        const std::string p="blk."+std::to_string(layer)+".",suffix="-"+std::to_string(layer);
        auto router=matrix(g,p+"ffn_gate_inp.weight",N,E),sg=matrix(g,p+"ffn_gate_inp_shexp.weight",N,1);
        MoeExpert shared{matrix(g,p+"ffn_gate_shexp.weight",N,F),matrix(g,p+"ffn_up_shexp.weight",N,F),matrix(g,p+"ffn_down_shexp.weight",F,N)};
        auto lookup=[&](size_t id){return MoeExpert{expert(g,p+"ffn_gate_exps.weight",N,F,id),expert(g,p+"ffn_up_exps.weight",N,F,id),expert(g,p+"ffn_down_exps.weight",F,N,id)};};
        float clamp=opt(g,"qwen4exp.swiglu_clamp_exp",layer),sc=opt(g,"qwen4exp.swiglu_clamp_shexp",layer);
        for(uint32_t pos=0;pos<t.steps();++pos) {
            std::cout<<"MOE GRAPH LAYER "<<layer<<" STEP "<<pos<<std::endl;
            const auto& x=t.get(pos,"hc_mixed"+suffix,N,1,2);
            const auto& p_ref=t.get(pos,"ffn_moe_probs"+suffix,E);
            const auto& o_ref=t.get(pos,"ffn_out"+suffix,N);
            auto it=t.records.find({pos,"ffn_moe_topk"+suffix});
            const auto& ids=it!=t.records.end()?t.get(pos,"ffn_moe_topk"+suffix,8):t.get(pos,"ffn_moe_argsort"+suffix,E);
            auto a=moe_forward(router,sg,shared,lookup,x,8,scale,eps,clamp,sc);
            auto b=moe_forward_graph(router,sg,shared,lookup,x,8,scale,eps,clamp,sc);
            compare("scalar router",a.route.probs,p_ref);compare("graph router",b.route.probs,p_ref);
            size_t ordered=0;for(size_t j=0;j<8;++j)ordered+=float(b.route.ids[j])==ids[j];
            std::cout<<"  graph ordered top8 "<<ordered<<"/8\n";
            compare("scalar output",a.output,o_ref);compare("graph output",b.output,o_ref);
        }
    }
    using Q=QsaWeights;
    for(size_t layer:{3u,7u,11u}) {
        const std::string p="blk."+std::to_string(layer)+".",suffix="-"+std::to_string(layer);
        Q w;w.eps=opt(g,"qwen4exp.attention.layer_norm_rms_epsilon");w.base=opt(g,"qwen4exp.rope.freq_base");
        if(float s=opt(g,"qwen4exp.attention.scale");s!=0)w.scale=s;
        w.q_norm=small(g,p+"attn_q_norm.weight",{Q::D});w.k_norm=small(g,p+"attn_k_norm.weight",{Q::D});
        w.iq_norm=small(g,p+"indexer.q_norm.weight",{Q::I});w.ik_norm=small(g,p+"indexer.k_norm.weight",{Q::I});
        QsaState full,half;QsaGraphState graph;
        auto proj=[&](const char* n,size_t o,const Vec& x){return matrix(g,p+n,N,o).project(x,1);};
        auto out=matrix(g,p+"attn_output.weight",Q::H*Q::D,N);
        for(uint32_t pos=0;pos<t.steps();++pos) {
            std::cout<<"QSA REPLAY LAYER "<<layer<<" STEP "<<pos<<std::endl;
            const auto& x=t.get(pos,"hc_mixed"+suffix,N,0,2);
            auto q=proj("attn_q.weight",2*Q::H*Q::D,x),k=proj("attn_k.weight",Q::HK*Q::D,x);
            auto v=proj("attn_v.weight",Q::HK*Q::D,x),iq=proj("indexer.q_proj.weight",Q::IH*Q::I,x);
            auto ik=proj("indexer.k_proj.weight",Q::I,x);
            Vec rounded=v;for(float& f:rounded)f=ggml_fp16_to_fp32(ggml_fp32_to_fp16(f));
            full.append(w,k,v,ik);half.append(w,k,rounded,ik);graph.append(w,k,v,ik);
            auto a=full.query(w,q,iq),b=half.query(w,q,iq),gr=graph.query(w,q,iq);
            const auto& rq=t.get(pos,"Qcur"+suffix,Q::H*Q::D);
            const auto& rp=t.get(pos,"attn_pregate"+suffix,Q::H*Q::D);
            const auto& rg=t.get(pos,"attn_gated"+suffix,Q::H*Q::D);
            const auto& ro=t.get(pos,"attn_output"+suffix,N);
            compare("Q norm rope",a.q,rq);
            compare("graph Q norm rope",gr.q,rq);
            compare("graph pre",gr.pregate,rp);
            compare("graph gated",gr.gated,rg);
            compare("graph projected",out.project(gr.gated,1),ro);
            if(qsa_only) {
                for(size_t alignment:{0u,16u,32u,64u,128u,256u})for(bool fused:{false,true}){
                    auto variant=graph.query_batched(w,q,iq,alignment,fused);
                    std::cout<<"  MATRIX alignment="<<alignment<<" fused="<<fused<<'\n';
                    compare("matrix pre",variant.pregate,rp);
                    compare("matrix gated",variant.gated,rg);
                    compare("matrix projected",out.project(variant.gated,1),ro);
                }
            }
            compare("F32 V pre",a.pregate,rp);compare("FP16-rounded V pre",b.pregate,rp);
            compare("F32 V gated",a.gated,rg);compare("FP16-rounded V gated",b.gated,rg);
            compare("F32 V projected",out.project(a.gated,1),ro);
            compare("FP16-rounded V projected",out.project(b.gated,1),ro);
            compare("projected reference gated",out.project(rg,1),ro);
            if(pos==0) {
                // With a single visible cell attention must return V repeated
                // for each group of eight Q heads. Test the actual raw projection.
                using namespace hc_graph_detail;
                Context c;
                auto m=matrix(g,p+"attn_v.weight",N,Q::HK*Q::D);
                auto* y=moe_graph_detail::project(c,m,f32(c,x,N));compute(c,y);
                auto gv=get(y);
                Vec repeated,rounded_graph;
                for(size_t h=0;h<Q::H;++h) {
                    const size_t off=h/(Q::H/Q::HK)*Q::D;
                    for(size_t j=0;j<Q::D;++j){
                        float f=gv[off+j];repeated.push_back(f);
                        rounded_graph.push_back(ggml_fp16_to_fp32(ggml_fp32_to_fp16(f)));
                    }
                }
                compare("GGML V projection repeated",repeated,rp);
                compare("GGML V projection repeated FP16",rounded_graph,rp);
                compare("GGML V vs dot V",gv,v);
            }
        }
    }
    std::cout<<"MOE QSA REPLAY COMPLETE (diagnostic, no parity threshold)\n";
}
// Replay the first HC FFN drift using both saved forward traces. Reconstruct
// the actual HC graph from each trace's residual and attention output, then
// swap one input at a time to separate propagation from a local arithmetic bug.
static void hc_boundary_probe(const GgufFile& g,const Trace& ref,const Trace& native) {
    const float eps=opt(g,"qwen4exp.attention.layer_norm_rms_epsilon");
    size_t matches=0,cases=0;
    for(const auto& item:std::array<std::pair<size_t,uint32_t>,7>{{{0,0},{0,1},{0,2},{0,9},{0,69},{0,117},{7,0}}}) {
        const auto layer=item.first;const auto pos=item.second;
        const std::string p="blk."+std::to_string(layer)+".",suffix="-"+std::to_string(layer);
        const std::string input=layer?"l_last-"+std::to_string(layer-1):"hc_init";
        const std::string output=(layer==7?"attn_output":"linear_attn_out")+suffix;
        auto ad=matrix(g,p+"hc_attn_down_inject.weight",4*N,260);
        auto au=matrix(g,p+"hc_attn_up.weight",256,4*N);
        auto fd=matrix(g,p+"hc_ffn_down_inject.weight",4*N,260);
        auto fu=matrix(g,p+"hc_ffn_up.weight",256,4*N);
        auto ag=small(g,p+"hc_attn_norm.weight",{4*N});
        auto fg=small(g,p+"hc_ffn_norm.weight",{4*N});
        auto mix=[&](const Vec& x,const Vec& gamma,const DenseProjection& d,const DenseProjection& u) {
            return hc_mix_graph(x,gamma,{d.type,d.data,d.bytes,d.in,d.out},
                               {u.type,u.data,u.bytes,u.in,u.out},eps,true);
        };
        auto ffn=[&](const Vec& x){return mix(x,fg,fd,fu);};
        const auto& rx=ref.get(pos,input,4*N);const auto& nx=native.get(pos,input,4*N);
        const auto& ro=ref.get(pos,output,N);const auto& no=native.get(pos,output,N);
        const auto ra=mix(rx,ag,ad,au),na=mix(nx,ag,ad,au);
        const auto rmid=hc_combine_graph(rx,ro,ra),nmid=hc_combine_graph(nx,no,na);
        const auto rf=ffn(rmid),nf=ffn(nmid);
        const auto& rat=ref.get(pos,"hc_mixed"+suffix,N,0,2);
        const auto& nat=native.get(pos,"hc_mixed"+suffix,N,0,2);
        const auto& rft=ref.get(pos,"hc_mixed"+suffix,N,1,2);
        const auto& nft=native.get(pos,"hc_mixed"+suffix,N,1,2);
        std::cout<<"HC BOUNDARY LAYER "<<layer<<" STEP "<<pos<<'\n';
        compare("ref reconstructed attention vs trace",ra.mixed,rat);
        compare("native reconstructed attention vs trace",na.mixed,nat);
        compare("ref reconstructed ffn vs trace",rf.mixed,rft);
        compare("native reconstructed ffn vs trace",nf.mixed,nft);
        auto exact=[](const Vec& a,const Vec& b){return a.size()==b.size()&&
            std::memcmp(a.data(),b.data(),a.size()*sizeof(float))==0;};
        const bool ok=exact(ra.mixed,rat)&&exact(na.mixed,nat)&&exact(rf.mixed,rft)&&exact(nf.mixed,nft);
        ++cases;matches+=ok;std::cout<<"  TRACE RECONSTRUCTION "<<(ok?"BIT EXACT":"DIFFERS")<<'\n';
        compare("incoming residual native vs ref",nx,rx);
        compare("attention output native vs ref",no,ro);
        compare("attention inject native vs ref",Vec(na.inject.begin(),na.inject.end()),Vec(ra.inject.begin(),ra.inject.end()));
        compare("ffn residual before norm",nmid,rmid);
        compare("ffn norm",nf.norm,rf.norm);
        packing("HC FFN down",fd,nf.norm,rf.norm);
        compare("ffn down projected",nf.projected,rf.projected);
        compare("ffn low SiLU",nf.low,rf.low);
        packing("HC FFN up",fu,nf.low,rf.low);
        compare("ffn up gate",nf.gate,rf.gate);
        compare("ffn mixed",nf.mixed,rf.mixed);
        const auto out_only=ffn(hc_combine_graph(rx,no,ra));
        const auto residual_only=ffn(hc_combine_graph(nx,ro,na));
        compare("swap native attention output only vs ref",out_only.mixed,rf.mixed);
        compare("swap native attention output only vs native",out_only.mixed,nf.mixed);
        compare("swap native residual/inject only vs ref",residual_only.mixed,rf.mixed);
        compare("swap native residual/inject only vs native",residual_only.mixed,nf.mixed);
        packing("HC FFN down output-only",fd,out_only.norm,rf.norm);
        packing("HC FFN up output-only",fu,out_only.low,rf.low);
        packing("HC FFN down residual-only",fd,residual_only.norm,rf.norm);
        packing("HC FFN up residual-only",fu,residual_only.low,rf.low);
        // Experimental precision policy: decode the *same* Q8 weight rows
        // into F32 and let the GGML F32 matmul consume F32 activations.
        // This is a local sensitivity experiment, not a change to forward.
        auto dequant=[](const DenseProjection& m) {
            if(m.type!=8)throw std::runtime_error("expected Q8_0 HC matrix");
            const size_t stride=m.validate();
            Vec values(m.in*m.out);
            for(size_t row=0;row<m.out;++row)
                decode_dense_row(m.type,m.data+row*stride,stride,values.data()+row*m.in,m.in);
            return values;
        };
        const Vec dw=dequant(fd),uw=dequant(fu);
        auto as_f32=[](const DenseProjection& m,const Vec& v) {
            return DenseProjection{0,reinterpret_cast<const uint8_t*>(v.data()),v.size()*sizeof(float),m.in,m.out};
        };
        const auto df=as_f32(fd,dw),uf=as_f32(fu,uw);
        for(unsigned mode=1;mode<=3;++mode) {
            const auto& d=(mode&1)?df:fd;
            const auto& u=(mode&2)?uf:fu;
            const char* label=mode==1?"DOWN_F32":mode==2?"UP_F32":"BOTH_F32";
            std::cout<<"  PRECISION POLICY "<<label<<'\n';
            const auto a=mix(rmid,fg,d,u),b=mix(nmid,fg,d,u);
            compare("policy down native vs ref",b.projected,a.projected);
            compare("policy low native vs ref",b.low,a.low);
            packing("policy HC FFN down",d,b.norm,a.norm);
            packing("policy HC FFN up",u,b.low,a.low);
            compare("policy up native vs ref",b.gate,a.gate);
            compare("policy mixed native vs ref",b.mixed,a.mixed);
            compare("policy CPU mixed vs original CPU Q8",a.mixed,rf.mixed);
            compare("policy native mixed vs original native Q8",b.mixed,nf.mixed);
            compare("policy native mixed vs original CPU Q8",b.mixed,rf.mixed);
            compare("policy inject native vs ref",Vec(b.inject.begin(),b.inject.end()),Vec(a.inject.begin(),a.inject.end()));
        }
    }
    std::cout<<"HC TRACE RECONSTRUCTION BIT EXACT "<<matches<<"/"<<cases<<'\n';
    std::cout<<"HC BOUNDARY COMPLETE (diagnostic, not a forward parity gate)\n";
}
static void boundary_probe(const GgufFile& g,const Trace& ref,const Trace& native) {
    if(ref.steps()!=native.steps())throw std::runtime_error("trace step count mismatch");
    for(uint32_t pos=0;pos<ref.steps();++pos)for(size_t layer:{0u,1u,2u,4u,5u,6u,8u,9u,10u}) {
        const std::string p="blk."+std::to_string(layer)+".",suffix="-"+std::to_string(layer);
        std::cout<<"BOUNDARY STEP "<<pos<<" LAYER "<<layer<<'\n';
        auto run=[&](const char* label,const DenseProjection& m,const std::string& input,size_t occurrence,size_t copies,
                     const std::string& output) {
            const auto& a=native.get(pos,input+suffix,m.in,occurrence,copies);
            const auto& b=ref.get(pos,input+suffix,m.in,occurrence,copies);
            compare(label,a,b);packing(label,m,a,b);
            if(!output.empty()) {
                auto ap=m.project(a,1),bp=m.project(b,1);
                compare("dot native vs ref input",ap,bp);
                compare("replayed native vs native trace",ap,native.get(pos,output+suffix,m.out));
                compare("replayed ref vs ref trace",bp,ref.get(pos,output+suffix,m.out));
            }
        };
        run("attn hc -> qkvz",matrix(g,p+"attn_qkv_gate.weight",N,W::C+W::V),"hc_mixed",0,2,"linear_attn_qkvz");
        run("attn hc -> beta_alpha",matrix(g,p+"ssm_beta_alpha.weight",N,2*W::HV),"hc_mixed",0,2,"beta_alpha");
        run("gdn gated -> ssm_out",matrix(g,p+"ssm_out.weight",W::V,N),"final_output",0,1,"linear_attn_out");
        run("ffn hc -> router",matrix(g,p+"ffn_gate_inp.weight",N,E),"hc_mixed",1,2,"");
        run("ffn hc -> shared gate",matrix(g,p+"ffn_gate_shexp.weight",N,F),"hc_mixed",1,2,"");
        // Pick the first reference expert only to inspect the activation type
        // used by its bank; all experts of the bank have the same weight type.
        const auto it=ref.records.find({pos,"ffn_moe_topk"+suffix});
        const Vec& ids=it!=ref.records.end()?ref.get(pos,"ffn_moe_topk"+suffix,8):ref.get(pos,"ffn_moe_argsort"+suffix,E);
        if(ids[0]<0||ids[0]>=E||std::floor(ids[0])!=ids[0])throw std::runtime_error("bad expert ID");
        size_t e=size_t(ids[0]);
        run("ffn hc -> routed gate",expert(g,p+"ffn_gate_exps.weight",N,F,e),"hc_mixed",1,2,"");
        run("ffn hc -> routed up",expert(g,p+"ffn_up_exps.weight",N,F,e),"hc_mixed",1,2,"");
    }
    std::cout<<"BOUNDARY COMPLETE (diagnostic, no parity threshold)\n";
}
#endif
int main(int argc,char** argv) {
    try {
        const bool hc_boundary=argc==5&&std::string(argv[3])=="--hc-boundary";
        if(argc!=3&&argc!=4&&!hc_boundary)throw std::runtime_error("usage: q4-replay MODEL reference.f32.trace [native.f32.trace|--hc-graph|--state-graph|--moe-qsa|--qsa-matrix|--ple-conv|--hc-boundary native.f32.trace]");
#ifdef STRATA_Q4_LLAMA_DOT
        ggml_cpu_init();std::cout<<"MODE GGML_CPU_DOT\n";
#else
        std::cout<<"MODE NATIVE_F32\n";
#endif
        Trace t(argv[2],hc_boundary);GgufFile g(argv[1]);
        auto* arch=g.get("general.architecture");
        if(!arch||arch->s!="qwen4exp"||opt(g,"qwen4exp.embedding_length")!=N||
           opt(g,"qwen4exp.expert_count")!=E||opt(g,"qwen4exp.expert_used_count")!=8)
            throw std::runtime_error("wrong model contract");
        if(hc_boundary) {
#ifdef STRATA_Q4_LLAMA_DOT
            hc_boundary_probe(g,t,Trace(argv[4],true));return 0;
#else
            throw std::runtime_error("HC boundary mode requires STRATA_Q4_LLAMA_DOT");
#endif
        }
        if(argc==4) {
#ifdef STRATA_Q4_LLAMA_DOT
            if(std::string(argv[3])=="--hc-graph")hc_probe(g,t);
            else if(std::string(argv[3])=="--state-graph")state_probe(g,t);
            else if(std::string(argv[3])=="--ple-conv")ple_conv_probe(g,t);
            else if(std::string(argv[3])=="--moe-qsa")moe_qsa_probe(g,t);
            else if(std::string(argv[3])=="--qsa-matrix")moe_qsa_probe(g,t,true);
            else boundary_probe(g,t,Trace(argv[3]));
            return 0;
#else
            throw std::runtime_error("boundary mode requires STRATA_Q4_LLAMA_DOT");
#endif
        }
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
