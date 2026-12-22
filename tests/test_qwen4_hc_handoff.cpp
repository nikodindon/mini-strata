#include "strata/qwen4/hc_handoff.hpp"
#include <cassert>
#include <cstring>

using strata::qwen4::HcHandoff;
template<class F> void reject(F action){
    try{ action(); }catch(const std::logic_error&){return;}
    assert(false);
}
int main(){
    HcHandoff link;
    std::array<float,4> inject{};
    std::vector<float> output(2052);
    reject([&]{link.finish(0,output,inject);});
    reject([&]{link.begin(0,nullptr);});
    reject([&]{link.begin(1,output.data());});
    for(size_t pos=0;pos<128;++pos)for(size_t m=0;m<80;++m){
        output.resize(2052);
        output[2047]=float(pos);
        std::array<float,4> tail{float(m),-0.f,float(pos),-1.f};
        std::copy(tail.begin(),tail.end(),output.begin()+2048);
        link.begin(m,output.data());
        assert(link.data()==output.data());
        if(!m){
            reject([&]{link.begin(m,output.data());});
            reject([&]{link.finish(m+1,output,inject);});
            std::vector<float> short_output(2048);
            reject([&]{link.finish(m,short_output,inject);});
        }
        link.finish(m,output,inject);
        assert(!link.data()&&output.size()==2048&&output.back()==float(pos));
        assert(std::memcmp(tail.data(),inject.data(),sizeof(tail))==0);
    }
    assert(link.gdn==3840&&link.qsa==1280&&link.moe==5120);
}
