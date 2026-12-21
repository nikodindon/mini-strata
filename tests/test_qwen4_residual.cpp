// Build with -DSTRATA_Q4_LLAMA_DOT and link ggml-cpu + ggml-base.
#include "strata/qwen4/hc_graph.hpp"
#include <chrono>
#include <iostream>
#include <random>
using namespace strata::qwen4;
int main() {
    using Clock=std::chrono::steady_clock;
    std::mt19937 rng(75);
    std::uniform_real_distribution<float> dist(-5.f,5.f);
    double graph=0,native=0;
    size_t values=0,legacy_diff=0;
    HcMix m;
    m.has_inject=true;
    for(size_t n:{1,7,2048}) {
        std::vector<float> x(4*n),b(n);
        for(float& v:x)v=dist(rng);
        for(int i=0;i<80;++i) {
            for(float& v:b)v=dist(rng);
            for(float& v:m.inject)v=dist(rng);
            if(i==0)m.inject={-100.f,-0.f,0.f,100.f};
            auto t=Clock::now();
            auto ref=hc_combine_graph(x,b,m);
            auto u=Clock::now();
            auto y=hc_combine_exact(x,b,m);
            auto v=Clock::now();
            if(n==2048){graph+=std::chrono::duration<double>(u-t).count();native+=std::chrono::duration<double>(v-u).count();}
            auto legacy=hc_combine(x,b,m);
            if(ref.size()!=y.size())return 1;
            for(size_t j=0;j<y.size();++j){
                if(!std::isfinite(y[j])||std::memcmp(&ref[j],&y[j],sizeof(float))){
                    std::cerr<<"mismatch n="<<n<<" step="<<i<<" index="<<j<<" "<<std::hexfloat<<ref[j]<<" vs "<<y[j]<<'\n';
                    return 1;
                }
                legacy_diff+=std::memcmp(&ref[j],&legacy[j],sizeof(float))!=0;
                ++values;
            }
            x=std::move(y);
        }
    }
    try{hc_combine_exact({1},{1},m);return 1;}catch(const std::invalid_argument&){}
    m.has_inject=false;
    try{hc_combine_exact({1,2,3,4},{1},m);return 1;}catch(const std::invalid_argument&){}
    std::cout<<"HC_EXACT_PASS values="<<values<<" legacy_different="<<legacy_diff
             <<" graph_ms_80="<<graph*1000<<" native_ms_80="<<native*1000<<'\n';
}
