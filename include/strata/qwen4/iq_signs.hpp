#pragma once
#include <cstdint>

namespace strata::qwen4 {
// Four unsigned magnitudes (0..127) and four independent sign bits.
// The high bit in every byte prevents borrows across byte boundaries.
#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
uint32_t iq_signed_word(uint32_t magnitudes,unsigned signs){
    const uint32_t bits=((signs&15u)*0x00204081u)&0x01010101u;
    const uint32_t mask=bits*255u;
    const uint32_t neg=(0x80808080u-magnitudes)^0x80808080u;
    return (magnitudes&~mask)|(neg&mask);
}
}
