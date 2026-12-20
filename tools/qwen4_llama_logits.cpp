// Independent full-model oracle using the matching llama.cpp public API.
// One token per decode, no sampler, no MTP, CPU, F32 K/V, lazy disabled.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

struct Backend {
    Backend(){ggml_backend_load_all();llama_backend_init();}
    ~Backend(){llama_backend_free();}
};
int main(int argc,char** argv) {
    try {
        constexpr int V=248320;
        if(argc<4||argc>131)throw std::runtime_error("usage: q4-llama MODEL OUTPUT.f32 TOKEN [TOKEN ...]");
        std::vector<llama_token> ids;
        for(int i=3;i<argc;++i) {
            size_t end=0;long v=std::stol(argv[i],&end);
            if(end!=std::strlen(argv[i])||v<0||v>=V)throw std::runtime_error("bad token");
            ids.push_back(llama_token(v));
        }
        if(std::ifstream(argv[2],std::ios::binary).good())throw std::runtime_error("output already exists; choose a fresh path");
        Backend backend;
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=0;mp.load_mtp=false;mp.lazy_mode=LLAMA_LAZY_MODE_OFF;
        mp.load_mode=LLAMA_LOAD_MODE_NONE;mp.use_extra_bufts=false;
        std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1],mp),llama_model_free);
        if(!model||llama_vocab_n_tokens(llama_model_get_vocab(model.get()))!=V)throw std::runtime_error("model load or vocab mismatch");
        auto cp=llama_context_default_params();
        cp.n_ctx=256;cp.n_batch=1;cp.n_ubatch=1;cp.n_seq_max=1;cp.n_threads=6;cp.n_threads_batch=6;
        cp.type_k=GGML_TYPE_F32;cp.type_v=GGML_TYPE_F32;cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        cp.offload_kqv=false;cp.op_offload=false;cp.moe_cache_size=0;
        std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
        if(!ctx)throw std::runtime_error("context init failed");
        std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);
        if(!out)throw std::runtime_error("cannot open logits file");
        for(size_t i=0;i<ids.size();++i) {
            auto start=std::chrono::steady_clock::now();
            // The one-sequence helper lets the model fill all positional axes
            // (including IMRoPE) in the same manner as its command-line tools.
            llama_batch batch{};
            batch.n_tokens=1;batch.token=&ids[i];
            if(llama_decode(ctx.get(),batch)!=0)throw std::runtime_error("llama_decode failed");
            const float* p=llama_get_logits_ith(ctx.get(),-1);
            if(!p)throw std::runtime_error("missing logits");
            for(int j=0;j<V;++j)if(!std::isfinite(p[j]))throw std::runtime_error("nonfinite reference logit");
            out.write(reinterpret_cast<const char*>(p),V*sizeof(float));
            if(!out)throw std::runtime_error("cannot write logits");
            size_t best=std::max_element(p,p+V)-p;
            std::cout<<"TOKEN pos="<<i<<" id="<<ids[i]<<" argmax="<<best<<" logit="<<p[best]
              <<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;
        }
        out.close();if(!out)throw std::runtime_error("logits close failed");
        std::cout<<"QWEN4 LLAMA CPU LOGITS: COMPLETE"<<std::endl;
    } catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
