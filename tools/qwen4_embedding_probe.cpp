// Raw embedding row parity against the matching llama.cpp GGML library.
// Uses a read-only mapping for targeted samples only, not a resident-load benchmark.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/embedding.hpp"
#include "strata/qwen4/ple_hash.hpp"
#include "ggml.h"
#include <iostream>
#include <numeric>

using namespace strata;
using namespace strata::qwen4;

static const MetaValue& meta(const GgufFile& g, const char* key) {
    auto* v=g.get(key);
    if (!v) throw std::runtime_error(std::string("missing metadata: ")+key);
    return *v;
}
static uint64_t integer(const MetaValue& v) {
    if (v.type != MetaType::U32 && v.type != MetaType::I32 &&
        v.type != MetaType::U64 && v.type != MetaType::I64)
        throw std::runtime_error("expected integer metadata");
    return v.u;
}
template<class T,size_t N>
static void array_meta(const GgufFile& g,const char* key,std::array<T,N>& out) {
    const auto& v=meta(g,key);
    if(v.type!=MetaType::ARRAY || v.count!=N || v.items.size()!=N)
        throw std::runtime_error(std::string("unexpected metadata array: ")+key);
    for(size_t i=0;i<N;++i) {
        auto n=integer(v.items[i]);
        if(n>std::numeric_limits<T>::max()) throw std::runtime_error("metadata overflow");
        out[i]=static_cast<T>(n);
    }
}
static const uint8_t* tensor(const GgufFile& g,const char* name,uint32_t type,
                             uint64_t width,uint64_t rows) {
    const auto* t=g.find(name);
    if(!t || t->type!=type || t->shape!=std::vector<uint64_t>{width,rows})
        throw std::runtime_error(std::string("unexpected shape/type: ")+name);
    const auto n=tensor_payload_bytes(*t), capacity=g.file_size()-g.data_start();
    if(!n || t->offset>capacity || n>capacity-t->offset)
        throw std::runtime_error("tensor extends beyond file");
    return g.tensor_data(*t);
}
static void reference(ggml_type t,const void* p,float* out,int64_t n) {
    const auto* traits=ggml_get_type_traits(t);
    if(!traits || !traits->to_float) throw std::runtime_error("GGML missing dequantizer");
    traits->to_float(p,out,n);
}
static void compare(const float* a,const float* b,size_t n,size_t& total,float& maxdiff) {
    for(size_t j=0;j<n;++j) {
        if(!std::isfinite(a[j]) || !std::isfinite(b[j]))
            throw std::runtime_error("nonfinite reference or native value");
        maxdiff=std::max(maxdiff,std::abs(a[j]-b[j]));
        ++total;
    }
}
int main(int argc,char** argv) {
    if(argc!=2) {std::cerr<<"usage: q4-embedding-probe MODEL.gguf\n";return 2;}
    try {
        GgufFile g(argv[1]);
        if(meta(g,"general.architecture").s!="qwen4exp" ||
           integer(meta(g,"qwen4exp.block_count"))!=41 ||
           integer(meta(g,"qwen4exp.ple.ngram_size"))!=3 ||
           integer(meta(g,"qwen4exp.ple.heads_per_ngram"))!=8)
            throw std::runtime_error("unexpected architecture");
        PleHashConfig c{};
        c.logical_rows=160003086; c.physical_rows=160003584; c.vocab_size=248320;
        auto eos=integer(meta(g,"qwen4exp.ple.eos_token_id"));
        if(eos>=uint64_t(c.vocab_size)) throw std::runtime_error("invalid EOS");
        c.eos=static_cast<int32_t>(eos);
        array_meta(g,"qwen4exp.ple.layer_multipliers",c.multipliers);
        array_meta(g,"qwen4exp.ple.head_offsets",c.offsets);
        array_meta(g,"qwen4exp.ple.head_vocab_sizes",c.sizes);
        PleHash hash(c);
        auto* ple=tensor(g,"per_layer_token_embd.weight",20,128,c.physical_rows);
        auto* tok=tensor(g,"token_embd.weight",8,2048,c.vocab_size);
        // Initialize GGML (including its FP16 conversion tables).
        auto* ctx=ggml_init({16384,nullptr,true});
        if(!ctx) throw std::runtime_error("GGML init failed");
        std::unique_ptr<ggml_context,decltype(&ggml_free)> guard(ctx,&ggml_free);
        const std::array<std::array<int32_t,3>,9> cases{{
            {0,-1,-1},{42,17,-1},{1024,42,17},{c.eos,1024,42},
            {42,c.eos,1024},{42,17,c.eos},{248319,42,17},
            {248319,248318,248317},{42,-1,-1}
        }};
        size_t ple_values=0,tok_values=0;
        float ple_diff=0,tok_diff=0;
        for(auto sample:cases) {
            const auto rows=hash.rows(sample[0],sample[1],sample[2]);
            auto a=gather_ple(rows,c.logical_rows,[&](uint32_t r,uint8_t* p,size_t n){
                std::memcpy(p,ple+size_t(r)*72,n);
            });
            std::array<float,2048> b{};
            for(size_t h=0;h<16;++h)
                reference(GGML_TYPE_IQ4_NL,ple+size_t(rows[h])*72,b.data()+128*h,128);
            compare(a.data(),b.data(),a.size(),ple_values,ple_diff);
            constexpr size_t stride=2048/32*34;
            const auto* row=tok+size_t(sample[0])*stride;
            decode_embedding_row(8,row,stride,a.data(),a.size());
            reference(GGML_TYPE_Q8_0,row,b.data(),b.size());
            compare(a.data(),b.data(),a.size(),tok_values,tok_diff);
            std::cout<<"TOKEN "<<sample[0]<<" PREV "<<sample[1]<<' '<<sample[2]<<" checked\n";
        }
        std::cout<<"PLE IQ4_NL values="<<ple_values<<" max_abs_diff="<<ple_diff<<'\n'
                 <<"TOKEN Q8_0 values="<<tok_values<<" max_abs_diff="<<tok_diff<<'\n';
        const bool ok=ple_diff==0 && tok_diff==0;
        std::cout<<"QWEN4 RAW EMBEDDING PARITY: "<<(ok?"PASS":"FAIL")<<'\n';
        return ok?0:1;
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
