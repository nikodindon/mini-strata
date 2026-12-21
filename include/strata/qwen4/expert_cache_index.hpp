#pragma once
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <stdexcept>
#include <iterator>

namespace strata::qwen4 {
// Byte-bounded LRU with coalescing free extents. Offsets refer to one
// caller-owned arena. Single-threaded; accesses must be stream ordered.
class ExpertCacheIndex {
    struct Entry {size_t offset,bytes;std::list<unsigned>::iterator order;};
    std::map<unsigned,Entry> entries;
    std::list<unsigned> recent;
    std::map<size_t,size_t> free_extents;
    size_t capacity_;
    void release(size_t off,size_t bytes){
        auto next=free_extents.lower_bound(off);
        if(next!=free_extents.begin()){
            auto prev=std::prev(next);
            if(prev->first+prev->second==off){
                off=prev->first;bytes+=prev->second;free_extents.erase(prev);
            }
        }
        if(next!=free_extents.end()&&off+bytes==next->first){
            bytes+=next->second;free_extents.erase(next);
        }
        if(!free_extents.emplace(off,bytes).second)throw std::logic_error("duplicate cache extent");
    }
public:
    size_t used=0,peak=0;
    uint64_t hits=0,misses=0,evictions=0,hit_bytes=0,miss_bytes=0;
    explicit ExpertCacheIndex(size_t capacity):capacity_(capacity){
        if(!capacity)throw std::invalid_argument("zero arena");
        free_extents.emplace(0,capacity);
    }
    ExpertCacheIndex(const ExpertCacheIndex&)=delete;
    ExpertCacheIndex& operator=(const ExpertCacheIndex&)=delete;
    struct Access{size_t offset;bool hit;};
    Access access(unsigned key,size_t bytes){
        if(!bytes||bytes>capacity_)throw std::invalid_argument("expert exceeds arena");
        auto it=entries.find(key);
        if(it!=entries.end()){
            if(it->second.bytes!=bytes)throw std::logic_error("expert size changed");
            recent.splice(recent.end(),recent,it->second.order);
            ++hits;hit_bytes+=bytes;return {it->second.offset,true};
        }
        ++misses;miss_bytes+=bytes;
        // Best fit, evict least-recently-used until a contiguous extent fits.
        for(;;){
            auto best=free_extents.end();
            for(auto i=free_extents.begin();i!=free_extents.end();++i)
                if(i->second>=bytes&&(best==free_extents.end()||i->second<best->second))best=i;
            if(best!=free_extents.end()){
                const auto off=best->first,left=best->second-bytes;
                free_extents.erase(best);
                if(left)free_extents.emplace(off+bytes,left);
                recent.push_back(key);entries.emplace(key,Entry{off,bytes,std::prev(recent.end())});
                used+=bytes;if(used>peak)peak=used;return {off,false};
            }
            if(recent.empty())throw std::logic_error("arena allocation failed");
            const auto victim=recent.front();auto old=entries.at(victim);
            recent.pop_front();entries.erase(victim);
            release(old.offset,old.bytes);used-=old.bytes;++evictions;
        }
    }
};
}
