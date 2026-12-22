#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace strata::qwen4 {
// Borrow HC storage only until the consumer returns its 2048 outputs and
// the four untouched injection logits in one blocking device-to-host copy.
class HcHandoff {
    float* buffer=nullptr;
    size_t pending=0;
public:
    size_t gdn=0,qsa=0,moe=0;
    float* data() const { return buffer; }
    void begin(size_t mixer,float* ptr){
        if(!ptr||buffer||mixer>=80||mixer!=(gdn+qsa+moe)%80)
            throw std::logic_error("invalid HC handoff order");
        pending=mixer;
        buffer=ptr;
    }
    void finish(size_t mixer,std::vector<float>& values,std::array<float,4>& inject){
        if(!buffer||mixer!=pending||values.size()!=2052)
            throw std::logic_error("incomplete HC handoff");
        std::copy_n(values.data()+2048,4,inject.data());
        values.resize(2048);
        if(mixer%2)++moe;
        else if(mixer%8==6)++qsa;
        else ++gdn;
        buffer=nullptr;
    }
};
}
