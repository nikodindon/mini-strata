#include "strata/qwen4/kpack.hpp"
#include <array>
#include <cassert>
#include <random>
using namespace strata::qwen4;

template<int Type> void verify(){
    constexpr int stride=Type==12?144:Type==13?176:210;
    alignas(4) std::array<uint8_t,2*stride> raw{};
    std::mt19937 rng(Type);
    for(int sample=0;sample<1024;++sample){
        for(auto& x:raw)x=sample<256?uint8_t(sample):uint8_t(rng());
        const auto* p=raw.data()+(sample%2)*stride;
        for(int i=0;i<256;i+=4){
            uint32_t packed=kpack::unpack<Type>(p,i);
            for(int j=0;j<4;++j){
                int t=i+j,g=t/32,l=t%32,v;
                if constexpr(Type==14){
                    int q=g%4,h=g/4;
                    int lo=(p[64*h+32*(q%2)+l]>>(q>=2?4:0))&15;
                    int hi=(p[128+32*h+l]>>(2*q))&3;
                    v=lo+16*hi-32;
                }else{
                    v=(p[(Type==12?16:48)+32*(g/2)+l]>>(g%2?4:0))&15;
                    if(Type==13&&(p[16+l]&(1<<g)))v+=16;
                }
                assert(uint8_t(packed>>(8*j))==uint8_t(v));
            }
        }
    }
}
int main(){verify<12>();verify<13>();verify<14>();}
