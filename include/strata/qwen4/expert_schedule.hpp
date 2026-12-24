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
    // All cached experts are ready. Consume later uploads in groups, in
    // stream order, without waiting for the entire layer. Only independent
    // plans may be reordered. Each callback receives original router lanes.
    template<class Run>
    void waves(Run run,unsigned width=2) const {
        std::array<unsigned,8> lanes{};
        unsigned n=0;
        for(unsigned j=0;j<8;++j)if(slots[j].hit)lanes[n++]=j;
        if(n)run(lanes,n,false);
        n=0;
        for(unsigned j=0;j<8;++j)if(!slots[j].hit){
            lanes[n++]=j;
            if(n==width){run(lanes,n,true);n=0;}
        }
        if(n)run(lanes,n,true);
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
