#include "strata/qwen4/qsa.hpp"
#include <cassert>
#include <iostream>
using namespace strata::qwen4;
using W=QsaWeights;
int main() {
    // All incomplete-tail cells stay visible, even beyond the pool budget.
    assert(qsa_select({1,3,2},14,8)==std::vector<size_t>({4,5,6,7,8,9,10,11,12,13}));
    assert(qsa_select({},3,2048)==std::vector<size_t>({0,1,2}));
    assert(qsa_select({1,1},8,4)==std::vector<size_t>({0,1,2,3}));
    // Actual model budget, one rejected full pool and three mandatory tail cells.
    std::vector<float> scores(513);std::iota(scores.begin(),scores.end(),0.f);
    auto cells=qsa_select(scores,2055,2048);
    assert(cells.size()==2051 && cells.front()==4 && cells.back()==2054);
    W w;w.q_norm.assign(W::D,1);w.k_norm=w.q_norm;w.iq_norm.assign(W::I,1);w.ik_norm=w.iq_norm;
    std::vector<float> q(2*W::H*W::D),k(W::HK*W::D),v(k.size()),iq(W::IH*W::I),ik(W::I);
    QsaState state;
    for(size_t t=0;t<11;++t) {
        std::fill(v.begin(),v.begin()+W::D,float(t));std::fill(v.begin()+W::D,v.end(),100.f+float(t));
        ik[0]=float(t+1);
        state.append(w,k,v,ik);
        auto r=state.query(w,q,iq);
        assert(r.cells.size()==t+1 && state.pools().size()==(t+1)/4*W::I);
        for(size_t h=0;h<W::H;++h)
            assert(r.gated[h*W::D]==(float(t)/2+(h<8?0:100.f))/2);
    }
    // Pool 0: mean raw index keys is 2.5 along coordinate 0, pos=0.
    assert(std::abs(state.pools()[0]-2.5f/std::sqrt(6.25f/W::I+w.eps))<1e-5f);
    state.reset();assert(state.size()==0 && state.keys().empty() && state.pools().empty());
    bool rejected=false;try{state.query(w,q,iq);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
    std::cout<<"QWEN4 QSA SELF-TEST: PASS\n";
}
