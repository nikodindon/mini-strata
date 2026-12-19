#include "strata/qwen4/hyper_connection.hpp"
#include <cassert>
#include <iostream>
using namespace strata::qwen4;
int main() {
    // BF16 1, -2, 0.5 exact bit patterns.
    uint8_t raw[]{0x80,0x3f,0x00,0xc0,0x00,0x3f};
    float vals[3];
    hc_decode_row(30,raw,sizeof raw,vals,3);
    assert(vals[0]==1 && vals[1]==-2 && vals[2]==0.5);
    // Four different RMS norms; zero weights give zero logits, 0.5 gate,
    // unit scatter. Rank=1 and stream width=2 for a hand-checkable example.
    std::vector<uint8_t> db(8*5*2),ub(1*8*2);
    HcMatrix d{30,db.data(),db.size(),8,5},u{30,ub.data(),ub.size(),1,8};
    std::vector<float> x{1,1,2,-2,-3,3,4,4},g(8,1);
    auto r=hc_mix(x,g,d,u,1e-6f,true);
    assert(std::abs(r.mixed[0]-0.25f)<1e-6f);
    assert(std::abs(r.mixed[1]-0.25f)<1e-6f);
    auto y=hc_combine(x,{2,-1},r);
    for(size_t i=0;i<8;++i) assert(y[i]==x[i]+(i%2?-1:2));
    // Nonzero independent injection rows; verify scaling and scatter explicitly.
    for(size_t s=0;s<4;++s) {
        db[(1+s)*16+1]=0x3f;
        db[(1+s)*16]=0x80; // +1 at first column of every injection row
    }
    r=hc_mix(x,g,d,u,1e-6f,true);
    for(float a:r.inject) assert(std::abs(a-r.norm[0]/4.f)<1e-7f);
    y=hc_combine(x,{2,-1},r);
    assert(y[0]>3.f && y[1]<0.f);
    // Nonzero down/up path with independently known normalization and gate.
    db[0]=0x80; db[1]=0x3f; // down first row = +1 at first column
    for(size_t j=0;j<8;++j) { ub[2*j]=0x80; ub[2*j+1]=0x3f; }
    r=hc_mix(x,g,d,u,1e-6f,true);
    const double lo=0.25/std::sqrt(1.0+1e-6);
    const double gate=lo/(1+std::exp(-lo));
    assert(std::abs(r.low[0]-gate)<1e-6);
    for(float a:r.gate) assert(std::abs(a-gate)<1e-6);
    assert(std::abs(r.mixed[0]-0.5/(1+std::exp(-gate)))<1e-6);
    assert(std::abs(r.mixed[1]-0.5/(1+std::exp(-gate)))<1e-6);
    auto rep=hc_init({1,-2}); assert(rep==std::vector<float>({1,-2,1,-2,1,-2,1,-2}));
    HcMatrix head{30,db.data(),16,8,1};
    auto h=hc_mix(x,g,head,u,1e-6f,false);
    assert(!h.has_inject);
    try { hc_combine(x,{2,-1},h); assert(false); }
    catch(const std::invalid_argument&) {}
    // Q8 matvec with one block and nonzero signed values.
    uint8_t q[34]={0,0x3c}; q[2]=3; q[3]=254;
    HcMatrix m{8,q,sizeof q,32,1};
    std::vector<float> v(32,1),o; m.multiply(v,o); assert(o[0]==1);
    std::cout<<"QWEN4 HC SELF-TEST: PASS\n";
}
