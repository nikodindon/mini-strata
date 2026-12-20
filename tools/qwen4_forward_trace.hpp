#pragma once
// Diagnostic-only, optional little-endian binary records. No model values
// are written unless STRATA_Q4_TRACE=1; each output has its own sidecar.
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

class Q4Trace {
    std::ofstream out_;
public:
    explicit Q4Trace(const std::string& path){
        const char* env=std::getenv("STRATA_Q4_TRACE");
        if(!env||std::string(env)!="1")return;
        const auto sidecar=path+".trace";
        if(std::ifstream(sidecar,std::ios::binary).good())throw std::runtime_error("trace already exists");
        out_.open(sidecar,std::ios::binary);
        if(!out_)throw std::runtime_error("cannot open trace");
        out_.write("Q4TRACE1",8);
    }
    bool enabled() const{return out_.is_open();}
    static bool selected(const std::string& n){
        if(n=="hc_init"||n=="ple_embd"||n=="result_norm")return true;
        for(const char* base:{"hc_mixed-","ple_gate-","ple_gated_value-","ple_conv_out-",
            "linear_attn_qkvz-","beta_alpha-","conv_output_raw-","final_output-",
            "linear_attn_out-","Qcur-","attn_pregate-","attn_gated-","attn_output-",
            "ffn_out-","ffn_moe_probs-","ffn_moe_topk-","ffn_moe_argsort-","l_last-"}){
            if(n.rfind(base,0)==0)return true;
        }
        return false;
    }
    void put(uint32_t pos,const std::string& name,const std::vector<float>& values){
        if(!enabled())return;
        if(!selected(name)||name.size()>128||values.empty()||values.size()>1000000)
            throw std::runtime_error("invalid trace record");
        const uint32_t header[3]={pos,uint32_t(name.size()),uint32_t(values.size())};
        out_.write(reinterpret_cast<const char*>(header),sizeof(header));
        out_.write(name.data(),name.size());
        out_.write(reinterpret_cast<const char*>(values.data()),values.size()*sizeof(float));
        if(!out_)throw std::runtime_error("trace write failed");
    }
    void finish(){if(enabled()){out_.close();if(!out_)throw std::runtime_error("trace close failed");}}
};


