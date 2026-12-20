#include "strata/qwen4/gated_delta.hpp"
#include <cassert>
#include <iostream>
using namespace strata::qwen4;
using W=GdnWeights;
int main() {
    W w;
    w.conv.resize(W::C*W::K); w.a.resize(W::HV); w.dt.resize(W::HV); w.norm.assign(W::D,1);
    for(size_t c=0;c<W::C;++c) w.conv[c*4+3]=1;
    // Sparse nonzero Q,K,V in head 0 and value head 16: modulo head mapping.
    std::vector<float> x(W::C+W::V),ba(2*W::HV);
    x[0]=1; x[W::Q]=1; x[2*W::Q]=2; x[2*W::Q+16*W::D]=3;
    GdnState s;
    auto r=s.step(w,x,ba);
    double q=1/(1+std::exp(-1.0)); q/=std::sqrt(q*q+w.eps);
    double v=2/(1+std::exp(-2.0));
    double m=0.5*v*q;
    assert(std::abs(s.matrix[0]-m)<1e-6);
    assert(std::abs(r.output[0]-m*q/std::sqrt(128.0))<1e-6);
    assert(r.output[16*W::D]>r.output[0]);
    assert(r.output[W::D]==0);
    // Z=0 => sigmoid(0)=0.5, NOT SiLU(0)=0.
    assert(r.gated[0]>0);
    auto r2=s.step(w,x,ba);
    double m2=m+0.5*(v-m*q)*q;
    assert(std::abs(s.matrix[0]-m2)<1e-6);
    assert(r2.output[0]>r.output[0]);
    // Decay-only transition, beta approximately zero.
    w.a[0]=-1; ba[0]=-100; auto old=s.matrix[0];
    s.step(w,x,ba);
    assert(std::abs(s.matrix[0]-old*0.5f)<1e-6);
    // Causal history: oldest tap cannot see current token.
    s.reset(); w.conv[3]=0; w.conv[0]=1; ba[0]=0;
    for(int t=0;t<3;++t) assert(s.step(w,x,ba).conv[0]==0);
    assert(s.step(w,x,ba).conv[0]==1);
    s.reset(); assert(s.step(w,x,ba).conv[0]==0);
    GdnState isolated; assert(isolated.matrix[0]==0);
    std::cout<<"QWEN4 GDN SELF-TEST: PASS\n";
}
