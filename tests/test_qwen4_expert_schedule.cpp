#include "strata/qwen4/expert_schedule.hpp"
#include <cstdint>
#include "strata/qwen4/expert_cache_index.hpp"
#include <algorithm>
#include <cassert>
#include <random>
#include <vector>
using namespace strata::qwen4;

int main(){
    // Exercise every possible hit mask, including all hits and all misses.
    for(unsigned mask=0;mask<256;++mask){
        ExpertSchedule plan;
        std::vector<size_t> expected,actual;
        for(size_t j=0;j<8;++j){
            plan.slots[j]={4*j,4,bool(mask&(1u<<j))};
            if(plan.slots[j].hit)expected.push_back(j);
        }
        for(size_t j=0;j<8;++j)if(!plan.slots[j].hit)expected.push_back(j);
        for(unsigned width:{2u,3u}){
            std::vector<size_t> wave_order;
            unsigned hit_waves=0,miss_waves=0;
            plan.waves([&](const auto& lanes,unsigned n,bool wait){
                assert(n>0&&n<=(wait?width:8u));
                if(wait)++miss_waves;
                else {assert(!miss_waves);++hit_waves;}
                for(unsigned k=0;k<n;++k){
                    assert(plan.slots[lanes[k]].hit!=wait);
                    wave_order.push_back(lanes[k]);
                }
            },width);
            assert(wave_order==expected);
            assert(hit_waves==unsigned(mask!=0));
            assert(miss_waves==(8u-__builtin_popcount(mask)+width-1)/width);
        }
        unsigned pending=0;
        bool ok=plan.submit([&](size_t j,bool async){
            assert(async&&actual.empty()&&!plan.slots[j].hit);
            pending|=1u<<j;
        },[&](size_t j,bool wait){
            assert(wait==bool(pending&(1u<<j)));
            pending&=~(1u<<j);
            actual.push_back(j);
        });
        assert(ok&&!pending&&expected==actual);
    }
    // Compare cache contents and original output lanes to ordered execution
    // under heavy evictions, partial aliases and variable expert sizes.
    std::mt19937 rng(75);
    unsigned fallback=0,independent=0;
    for(size_t bytes:{9,25,72,160}){
        ExpertCacheIndex cache(bytes);
        std::vector<int> reference(bytes,-1),arena=reference;
        std::array<int,32> ids{};
        for(int i=0;i<32;++i)ids[i]=i;
        for(int batch=0;batch<1000;++batch){
            std::shuffle(ids.begin(),ids.end(),rng);
            ExpertSchedule plan;
            std::array<int,8> result{};
            for(size_t j=0;j<8;++j){
                size_t n=1+ids[j]%9;
                auto slot=cache.access(ids[j],n);
                plan.slots[j]={slot.offset,n,slot.hit};
                if(!slot.hit)std::fill_n(reference.begin()+slot.offset,n,ids[j]);
                assert(reference[slot.offset]==ids[j]);
            }
            bool ok=plan.submit([&](size_t j,bool){
                auto s=plan.slots[j];
                std::fill_n(arena.begin()+s.offset,s.bytes,ids[j]);
            },[&](size_t j,bool){
                auto s=plan.slots[j];
                for(size_t i=0;i<s.bytes;++i)assert(arena[s.offset+i]==ids[j]);
                result[j]=arena[s.offset];
            });
            assert(arena==reference&&std::equal(result.begin(),result.end(),ids.begin()));
            if(ok)++independent;else ++fallback;
        }
    }
    assert(fallback&&independent);
}
