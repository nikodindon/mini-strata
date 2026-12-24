#include "strata/qwen4/expert_arena.hpp"
#include <cassert>
#include <cstdint>
using namespace strata::qwen4;
int main(){
    const std::array<std::string,3> names={"blk.0.ffn_gate_exps.weight","blk.0.ffn_up_exps.weight","blk.0.ffn_down_exps.weight"};
    constexpr size_t experts=256;
    ExpertArena packed(2*experts*13);
    for(int layer=0;layer<2;++layer){
        auto parts=packed.interleave(names,{2*experts,4*experts,7*experts},experts);
        for(unsigned j=0;j<3;++j)for(unsigned id=0;id<experts;++id)
            for(size_t k=0;k<parts[j].bytes;++k)
                parts[j].data[id*parts[j].stride+k]=uint8_t(layer+id+j);
    }
    auto* all=static_cast<uint8_t*>(packed.checked(6));
    for(int layer=0;layer<2;++layer)for(unsigned id=0;id<experts;++id)
        for(unsigned k=0;k<13;++k)
            assert(all[(layer*experts+id)*13+k]==uint8_t(layer+id+(k>=2)+(k>=6)));
    try { packed.interleave(names,{1,2,3},1);assert(false); } catch(const std::runtime_error&) {}
    ExpertArena bad(100);
    try { bad.interleave(names,{4,5,4},2);assert(false); } catch(const std::runtime_error&) {}
    ExpertArena disabled(0), arena(120*8);
    assert(!disabled.take("blk.0.ffn_gate_exps.weight",8));
    assert(!arena.take("per_layer_token_embd.weight",8));
    assert(!arena.take("blk.0.ffn_gate_shexp.weight",8));
    try { arena.checked(120); assert(false); } catch(const std::runtime_error&) {}
    unsigned char* base=nullptr;
    size_t i=0;
    for(int l=0;l<40;++l)for(auto key:{"gate","up","down"}){
        auto* p=arena.take("blk."+std::to_string(l)+".ffn_"+key+"_exps.weight",8);
        if(!i)base=p;
        assert(p==base+8*i++);
        p[7]=42;
    }
    assert(arena.checked(120)==base && uintptr_t(base)%4096==0);
    try { arena.take("blk.1.ffn_up_exps.weight",8); assert(false); } catch(const std::runtime_error&) {}
}
