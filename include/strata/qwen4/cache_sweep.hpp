#pragma once
#include <algorithm>
#include <stdexcept>

namespace strata::qwen4 {
struct CacheSweep {
    int a,b;
    // Keep at least 288 MiB in the estimate, on top of existing
    // allocation checks. If tight, use the verified budget as B.
    static CacheSweep select(int base,int free_mib){
        if(base<359||base>2048||free_mib<0)
            throw std::invalid_argument("invalid cache sweep budget");
        int extra=std::min({128,2048-base,free_mib-288});
        if(extra>=32)return {base,base+extra/32*32};
        return {base-std::min(128,(base-327)/32*32),base};
    }
};
}
