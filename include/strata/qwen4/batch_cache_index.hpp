#pragma once
#include "expert_schedule.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <numeric>
#include <stdexcept>

namespace strata::qwen4 {

// One slot holds all three matrices for one expert. Every layer gets the
// same initial slot count, then the smallest payloads use remaining bytes.
class BatchCacheIndex {
    static constexpr unsigned empty=256;
    struct Layer {
        size_t base=0,bytes=0;
        std::list<unsigned> recent;
        std::array<std::list<unsigned>::iterator,256> slot;
        std::array<unsigned,256> owner{};
        std::array<bool,256> present{};
    };
    std::array<Layer,40> layers;
public:
    size_t used=0,peak=0;
    uint64_t hits=0,misses=0,evictions=0,hit_bytes=0,miss_bytes=0;
    BatchCacheIndex(const BatchCacheIndex&)=delete;
    BatchCacheIndex& operator=(const BatchCacheIndex&)=delete;

    BatchCacheIndex(size_t budget,const std::array<size_t,40>& sizes){
        size_t round=0;
        for(auto n:sizes){
            if(!n||n>budget-round)throw std::invalid_argument("invalid layer payload");
            round+=n;
        }
        const size_t count=std::min<size_t>(256,budget/round);
        if(count<8)throw std::invalid_argument("batch cache needs eight slots per layer");
        std::array<unsigned,40> order{};
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](unsigned a,unsigned b){return sizes[a]<sizes[b];});
        size_t extra=budget-count*round,base=0;
        for(auto i:order){
            auto& l=layers[i];
            l.base=base;
            l.bytes=sizes[i];
            const bool more=count<256&&extra>=l.bytes;
            if(more)extra-=l.bytes;
            l.owner.fill(empty);
            for(unsigned s=0;s<count+more;++s)l.recent.push_back(s);
            base+=l.bytes*l.recent.size();
        }
    }

    ExpertSchedule access(unsigned layer,const std::array<unsigned,8>& ids,size_t bytes){
        auto& l=layers.at(layer);
        if(bytes!=l.bytes)throw std::invalid_argument("expert payload changed");
        std::array<bool,256> seen{};
        for(auto id:ids){
            if(id>=256||seen[id])throw std::invalid_argument("invalid batch ID");
            seen[id]=true;
        }
        ExpertSchedule plan;
        // Remove all hits from the victim list before reserving any miss.
        // List splices keep iterators valid and do not allocate new nodes.
        std::list<unsigned> protected_slots;
        for(unsigned j=0;j<8;++j){
            const auto id=ids[j];
            if(!l.present[id])continue;
            const auto it=l.slot[id];
            protected_slots.splice(protected_slots.end(),l.recent,it);
            plan.slots[j]={l.base+bytes*(*it),bytes,true};
            ++hits;
            hit_bytes+=bytes;
        }
        // Insert in reverse to preserve router rank within the new entries.
        for(int j=7;j>=0;--j){
            if(plan.slots[j].hit)continue;
            const auto it=std::prev(l.recent.end());
            auto& owner=l.owner[*it];
            if(owner!=empty){
                l.present[owner]=false;
                ++evictions;
            }else used+=bytes;
            owner=ids[j];
            l.present[owner]=true;
            l.slot[owner]=it;
            l.recent.splice(l.recent.begin(),l.recent,it);
            plan.slots[j]={l.base+bytes*(*it),bytes,false};
            ++misses;
            miss_bytes+=bytes;
        }
        l.recent.splice(l.recent.begin(),protected_slots);
        peak=used; // slots never change size and empty slots are consumed first
        return plan;
    }
};
}
