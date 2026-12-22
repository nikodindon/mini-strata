#include "strata/qwen4/expert_arena.hpp"
#include <cassert>
#include <cstdint>
using namespace strata::qwen4;
int main(){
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
