#pragma once
#include <array>
#include <cstddef>

namespace strata::qwen4 {
// The index is updated in router order before submission. A later eviction
// can reuse part of an earlier range, even with eight distinct expert IDs.
struct ExpertSchedule {
    struct Slot { size_t offset, bytes; bool hit; };
    std::array<Slot,8> slots{};
    bool independent() const {
        for(size_t j=0;j<slots.size();++j){
            const auto& b=slots[j];
            for(size_t i=0;i<j;++i){
                const auto& a=slots[i];
                if(a.offset<b.offset+b.bytes && b.offset<a.offset+a.bytes)return false;
            }
        }
        return true;
    }
    template<class Upload,class Compute>
    bool submit(Upload upload,Compute compute) const {
        if(!independent()){
            for(size_t j=0;j<slots.size();++j){
                if(!slots[j].hit)upload(j,false);
                compute(j,false);
            }
            return false;
        }
        for(size_t j=0;j<slots.size();++j)if(!slots[j].hit)upload(j,true);
        for(size_t j=0;j<slots.size();++j)if(slots[j].hit)compute(j,false);
        for(size_t j=0;j<slots.size();++j)if(!slots[j].hit)compute(j,true);
        return true;
    }
};
}
