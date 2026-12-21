#include "strata/qwen4/expert_cache_index.hpp"
#include <cassert>
#include <random>
#include <vector>
#include <iostream>
using namespace strata::qwen4;
int main(){
    ExpertCacheIndex small(10);
    assert(!small.access(1,4).hit);
    assert(!small.access(2,6).hit);
    assert(small.access(1,4).hit);
    assert(!small.access(3,4).hit&&small.evictions==1&&small.used==8);
    assert(small.access(1,4).hit);
    assert(!small.access(4,10).hit&&small.used==10&&small.evictions==3);
    assert(small.access(4,10).offset==0);
    // Shadow arena catches overlapping live extents and false hit contents.
    ExpertCacheIndex idx(4096);
    std::vector<unsigned> shadow(4096,0);
    std::mt19937 rng(777);
    for(unsigned i=0;i<50000;++i){
        unsigned key=rng()%128+1;
        size_t bytes=32+(key%13)*16;
        auto a=idx.access(key,bytes);
        assert(a.offset+bytes<=shadow.size()&&idx.used<=4096);
        if(a.hit)for(size_t j=0;j<bytes;++j)assert(shadow[a.offset+j]==key);
        else for(size_t j=0;j<bytes;++j)shadow[a.offset+j]=key;
    }
    assert(idx.hits+idx.misses==50000&&idx.hits&&idx.evictions&&idx.peak<=4096);
    std::cout<<"EXPERT CACHE INDEX SELF-TEST: PASS\n";
}
