#pragma once
#include <array>
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace strata::qwen4 {
// Pinned experiments use this contiguous backing store. Addresses do
// not change between pageable and registered passes. No second payload copy.
class ExpertArena {
    std::unique_ptr<unsigned char[]> owner;
    unsigned char* base=nullptr;
    size_t capacity, used=0, count=0;
public:
    explicit ExpertArena(size_t bytes):capacity(bytes){
        if(!bytes)return;
        constexpr size_t alignment=4096;
        if(bytes>size_t(-1)-(alignment-1))throw std::overflow_error("expert allocation");
        size_t space=bytes+alignment-1;
        owner.reset(new unsigned char[space]);
        void* p=owner.get();
        base=static_cast<unsigned char*>(std::align(alignment,bytes,p,space));
        if(!base)throw std::bad_alloc();
    }
    unsigned char* take(const std::string& name,size_t n){
        if(!base||name.rfind("blk.",0)!=0)return nullptr;
        const auto i=name.find('.',4);
        if(i==std::string::npos)return nullptr;
        const auto key=name.substr(i+1);
        if(key!="ffn_gate_exps.weight"&&key!="ffn_up_exps.weight"&&key!="ffn_down_exps.weight")
            return nullptr;
        if(!n||n>capacity-used)throw std::runtime_error("unexpected routed expert size");
        auto* p=base+used;
        used+=n;
        ++count;
        return p;
    }
    // Reserve all three banks together, then interleave them by expert ID.
    // The returned pointers address the three matrices for expert zero.
    struct Slice { unsigned char* data; size_t bytes,stride; };
    std::array<Slice,3> interleave(const std::array<std::string,3>& names,
                                   const std::array<size_t,3>& sizes,size_t experts){
        size_t total=0;
        for(auto n:sizes){
            if(!experts||!n||n%experts||n>capacity-used-total)
                throw std::runtime_error("invalid expert bank layout");
            total+=n;
        }
        auto* start=base+used;
        size_t offset=0;
        std::array<Slice,3> result{};
        for(size_t j=0;j<3;++j){
            if(!take(names[j],sizes[j]))throw std::runtime_error("invalid expert bank name");
            result[j]={start+offset,sizes[j]/experts,total/experts};
            offset+=sizes[j]/experts;
        }
        return result;
    }
    void* checked(size_t expected) const {
        if(!base||used!=capacity||expected!=count)throw std::runtime_error("incomplete routed expert arena");
        return base;
    }
};
}
