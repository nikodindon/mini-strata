#include "strata/qwen4/batch_cache_index.hpp"
#include <cassert>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <vector>
using namespace strata::qwen4;

int main(int argc,char** argv){
    using IDs=std::array<unsigned,8>;
    std::array<size_t,40> sizes{};
    sizes.fill(8);
    bool rejected=false;
    try{BatchCacheIndex small(8*40*8-1,sizes);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
    BatchCacheIndex minimal(8*40*8,sizes);
    minimal.access(0,IDs{0,1,2,3,4,5,6,7},8);
    // Miss first, then all seven hits, including the oldest entry.
    auto plan=minimal.access(0,IDs{8,7,6,5,4,3,2,1},8);
    assert(plan.independent()&&minimal.hits==7&&minimal.evictions==1);
    for(size_t j=1;j<8;++j)assert(plan.slots[j].hit);
    rejected=false;
    try{minimal.access(0,IDs{},8);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected&&minimal.hits==7&&minimal.evictions==1);

    std::ifstream input;
    if(argc>1){
        input.open(argv[1],std::ios::binary);
        char magic[8]; input.read(magic,8);
        assert(input&&std::string(magic,8)=="Q4ROUTE1");
        for(auto& n:sizes){
            n=0;
            for(int j=0;j<4;++j)n|=size_t(input.get())<<(8*j);
        }
    }else{
        for(unsigned i=0;i<40;++i)sizes[i]=4096*(246+28*(i%3));
    }
    const auto start=input.tellg();
    for(size_t mib:{768,1024,1280}){
        if(argc>1)input.seekg(start);
        std::mt19937 rng(75);
        size_t budget=mib<<20;
        BatchCacheIndex cache(budget,sizes,argc>2);
        std::map<size_t,std::pair<unsigned,size_t>> contents;
        size_t waves=0;
        for(unsigned pos=0;pos<128;++pos)for(unsigned l=0;l<40;++l){
            IDs ids{};
            for(unsigned j=0;j<8;++j){
                if(argc>1)ids[j]=input.get();
                else do{ids[j]=rng()%40;}while(std::find(ids.begin(),ids.begin()+j,ids[j])!=ids.begin()+j);
            }
            auto group=cache.access(l,ids,sizes[l]);
            assert(group.independent());
            group.waves([&](auto&,unsigned,bool){++waves;});
            for(unsigned j=0;j<8;++j){
                const auto& s=group.slots[j];
                assert(s.bytes==sizes[l]&&s.offset+s.bytes<=budget);
                auto key=l*256+ids[j];
                if(s.hit)assert(contents.at(s.offset).first==key);
                contents[s.offset]={key,s.bytes};
            }
        }
        size_t total=0,end=0;
        for(const auto& [offset,entry]:contents){
            assert(offset>=end);
            end=offset+entry.second;
            total+=entry.second;
        }
        assert(total==cache.used&&total==cache.peak&&cache.hits+cache.misses==40960);
        std::cout<<mib<<" "<<cache.hits<<" "<<cache.misses<<" "<<cache.evictions<<" "<<cache.hit_bytes
                 <<" "<<cache.miss_bytes<<" "<<cache.used<<" "<<waves<<"\n";
    }
}
