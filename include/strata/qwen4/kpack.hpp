#pragma once
#include <cstdint>
#include <cstring>

namespace strata::qwen4::kpack {
#ifdef __CUDACC__
#define STRATA_K_INLINE __host__ __device__ __forceinline__
#else
#define STRATA_K_INLINE inline
#endif
// Q6_K has a 210-byte stride. Odd blocks are only halfword aligned.
template<bool Half>
STRATA_K_INLINE uint32_t load(const uint8_t* p){
#ifdef __CUDA_ARCH__
    if constexpr(Half){
        auto h=reinterpret_cast<const uint16_t*>(p);
        return uint32_t(h[0])|(uint32_t(h[1])<<16);
    }else return *reinterpret_cast<const uint32_t*>(p);
#else
    uint32_t word;
    std::memcpy(&word,p,sizeof(word));
    return word;
#endif
}
// Four adjacent signed DP4A operands. t is a multiple of four within a K block.
template<int Type>
STRATA_K_INLINE uint32_t unpack(const uint8_t* p,int t){
    static_assert(Type==12||Type==13||Type==14);
    const int l=t%32;
    if constexpr(Type==14){
        int h=t/128,q=t/32%4;
        uint32_t lo=load<true>(p+h*64+(q%2)*32+l);
        uint32_t hi=load<true>(p+128+h*32+l);
        uint32_t v=((lo>>(4*(q/2)))&0x0f0f0f0fu)|(((hi>>(2*q))&0x03030303u)<<4);
        // Subtract 32 in each byte and sign extend without inter-byte borrows.
        v^=0x20202020u;
        return v|((v&0x20202020u)*6u);
    }else{
        int g=t/32;
        uint32_t word=load<false>(p+(Type==12?16:48)+(g/2)*32+l);
        uint32_t v=(word>>(4*(g%2)))&0x0f0f0f0fu;
        if constexpr(Type==13)v|=((load<false>(p+16+l)>>g)&0x01010101u)<<4;
        return v;
    }
}
#undef STRATA_K_INLINE
}
