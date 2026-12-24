#include "strata/qwen4/cache_sweep.hpp"
#include <cassert>
using strata::qwen4::CacheSweep;

int main(){
    auto current=CacheSweep::select(1024,436);
    assert(current.a==1024&&current.b==1152);
    auto tight=CacheSweep::select(1024,301);
    assert(tight.a==896&&tight.b==1024);
    for(int base=359;base<=2048;++base)for(int free=0;free<=512;++free){
        auto p=CacheSweep::select(base,free);
        assert(p.a>=327&&p.b<=2048&&p.b>p.a&&p.b-p.a<=128);
        assert((p.b-p.a)%32==0);
        assert(p.b==base||(p.a==base&&free-(p.b-base)>=288));
    }
    for(int base:{358,2049}){
        try{CacheSweep::select(base,436);assert(false);}
        catch(const std::invalid_argument&){}
    }
}
