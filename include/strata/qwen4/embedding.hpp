#pragma once
// Raw CPU row gathers for the audited Qwen4 35B. No model-specific scaling,
// HC expansion or PLE projection is performed here. Little-endian GGUF bytes.
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace strata::qwen4 {
inline float embedding_fp16(const uint8_t* p) {
    const unsigned h = unsigned(p[0]) | (unsigned(p[1]) << 8);
    const unsigned exp = (h >> 10) & 31, frac = h & 1023;
    float v;
    if (exp == 31)
        v = frac ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
    else if (!exp) v = std::ldexp(float(frac), -24);
    else v = std::ldexp(float(1024 + frac), int(exp) - 25);
    return h & 0x8000 ? -v : v;
}
inline void decode_embedding_row(uint32_t type, const uint8_t* src, size_t bytes,
                                 float* dst, size_t width) {
    constexpr int iq4[] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    const size_t block = type == 20 ? 18 : type == 8 ? 34 : 0;
    if (!src || !dst || !block || !width || width % 32 || bytes / block != width / 32 ||
        bytes % block)
        throw std::invalid_argument("invalid embedding row format");
    for (size_t b = 0; b < width / 32; ++b, src += block, dst += 32) {
        const float d = embedding_fp16(src);
        if (!std::isfinite(d)) throw std::runtime_error("nonfinite quant scale");
        if (type == 20) {
            for (size_t j=0;j<16;++j) {
                dst[j] = d * iq4[src[2+j] & 15];
                dst[j+16] = d * iq4[src[2+j] >> 4];
            }
        } else {
            for (size_t j=0;j<32;++j) {
                const int q = src[2+j];
                dst[j] = d * (q < 128 ? q : q-256);
            }
        }
    }
}
template<class ReadRow>
std::array<float,2048> gather_ple(const std::array<uint32_t,16>& rows,
                                  uint32_t logical_rows, ReadRow read_row) {
    for (auto r : rows)
        if (r >= logical_rows) throw std::out_of_range("PLE row outside logical table");
    std::array<float,2048> out{};
    for (size_t h=0;h<rows.size();++h) {
        std::array<uint8_t,72> raw{};
        read_row(rows[h],raw.data(),raw.size());
        decode_embedding_row(20,raw.data(),raw.size(),out.data()+128*h,128);
    }
    return out;
}
} // namespace strata::qwen4
