#pragma once

struct Turbo3Bits {
    unsigned long long lo;
    unsigned long long hi;
};

__device__ __forceinline__
Turbo3Bits turbo3_acc_q36(
    float x, int lane, float amax
) {
    const float hd =
        __half2float(
            __float2half_rn(amax / 0.875f)
        ) * 0.25f;

    const float t =
        hd != 0.0f ? x / hd : 0.0f;

    const int q = (int) rintf(t + 3.5f);

    const unsigned long long qc =
        (unsigned long long)
        (q < 0 ? 0 : (q > 7 ? 7 : q));

    const int bit = 3 * lane;

    unsigned long long lo = 0;
    unsigned long long hi = 0;

    if (bit < 64) {
        lo = qc << bit;

        if (bit > 61)
            hi = qc >> (64 - bit);
    } else {
        hi = qc << (bit - 64);
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        lo |= __shfl_xor_sync(
            0xffffffffu, lo, o);
        hi |= __shfl_xor_sync(
            0xffffffffu, hi, o);
    }

    return {lo, hi};
}


__device__ __forceinline__ uint8_t turbo3_byte(unsigned long long lo, unsigned long long hi, int j) {
    return j < 8 ? (uint8_t) (lo >> (8 * j)) : (uint8_t) (hi >> (8 * (j - 8)));
}

