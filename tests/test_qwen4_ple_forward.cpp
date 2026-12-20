#include "strata/qwen4/ple_forward.hpp"
#include <cassert>
#include <iostream>
using namespace strata::qwen4;
using W=PleWeights;
int main() {
    W w;
    w.norm_key.assign(W::C,1);w.norm_query.assign(W::C,1);
    w.norm_conv.assign(W::C,1);w.conv.assign(W::C*W::K,0);
    // oldest tap (t-9), middle taps (t-6, t-3), current tap.
    w.conv[0]=1;w.conv[1]=2;w.conv[2]=3;w.conv[3]=4;
    std::vector<float> key(W::C,0),hidden(W::C,0),value(W::N,1),zero(W::N,0);
    PleState s;
    auto first=s.step(w,key,value,hidden);
    assert(first.gate==std::vector<float>(W::H,0.5f));
    assert(first.gated[0]==0.5f);
    auto silu=[](float v){return v/(1.f+std::exp(-v));};
    assert(std::abs(first.conv[0]-silu(4*first.normalized[0]))<1e-6f);
    for(size_t t=1;t<=10;++t) {
        auto r=s.step(w,key,zero,hidden);
        float want=t==3?3:t==6?2:t==9?1:0;
        assert(std::abs(r.conv[0]-silu(want*first.normalized[0]))<1e-6f);
        assert(r.conv[1]==0);
    }
    s.reset();
    assert(s.step(w,key,value,hidden).output==first.output);
    std::fill(key.begin(),key.end(),1);
    std::fill(hidden.begin(),hidden.begin()+W::N,1);
    std::fill(hidden.begin()+W::N,hidden.begin()+2*W::N,-1);
    auto sign=s.step(w,key,value,hidden);
    assert(sign.gate[0]>0.5f && sign.gate[1]<0.5f && sign.gate[2]==0.5f);
    bool rejected=false;
    try{s.step(w,{},value,hidden);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
    std::cout<<"QWEN4 PLE FORWARD SELF-TEST: PASS\n";
}
