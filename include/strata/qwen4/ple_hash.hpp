#pragma once

// Text-only Qwen4 35B PLE row addressing, independently callable on CPU.
// Reference semantics: llama.cpp b12974, qwen4exp.cpp, set_input().
// No cache ownership, embedding lookup or forward computation here.
#include <array>
#include <cstdint>
#include <cstddef>
#include <stdexcept>

namespace strata::qwen4 {

struct PleHashConfig {
    std::array<uint64_t, 3> multipliers;
    std::array<uint32_t, 16> offsets;
    std::array<uint32_t, 16> sizes;
    uint32_t logical_rows;
    uint32_t physical_rows;
    int32_t eos;
    int32_t vocab_size;
};

class PleHash {
    PleHashConfig c_;

public:
    explicit PleHash(const PleHashConfig &c) : c_(c) {
        if (c_.vocab_size <= 0 || c_.eos < 0 || c_.eos >= c_.vocab_size ||
            c_.logical_rows > c_.physical_rows)
            throw std::invalid_argument("invalid Qwen4 PLE dimensions or EOS");
        for (auto m : c_.multipliers)
            if (!m) throw std::invalid_argument("zero PLE hash multiplier");
        uint64_t end = 0;
        for (std::size_t h = 0; h < c_.sizes.size(); ++h) {
            if (!c_.sizes[h] || c_.offsets[h] != end)
                throw std::invalid_argument("invalid PLE head partition");
            end += c_.sizes[h];
        }
        if (end != c_.logical_rows)
            throw std::invalid_argument("invalid PLE logical row count");
    }

    // Previous tokens are ordered newest first, -1 for missing.
    // EOS in the history cuts all older history; current EOS does not.
    std::array<uint32_t, 16> rows(int32_t token, int32_t prev1 = -1,
                                  int32_t prev2 = -1) const {
        if (token < 0 || token >= c_.vocab_size ||
            prev1 >= c_.vocab_size || prev2 >= c_.vocab_size)
            throw std::out_of_range("invalid PLE token ID");
        if (prev1 < 0 || prev1 == c_.eos) {
            prev1 = prev2 = c_.eos;
        } else if (prev2 < 0 || prev2 == c_.eos) {
            prev2 = c_.eos;
        }
        // Unsigned multiplication deliberately wraps at 64 bits.
        const uint64_t bigram = uint64_t(token) * c_.multipliers[0] ^
                                uint64_t(prev1) * c_.multipliers[1];
        const uint64_t trigram = bigram ^ uint64_t(prev2) * c_.multipliers[2];
        std::array<uint32_t, 16> out{};
        for (std::size_t h = 0; h < out.size(); ++h) {
            const uint64_t hash = h < 8 ? bigram : trigram;
            out[h] = c_.offsets[h] + uint32_t(hash % c_.sizes[h]);
        }
        return out;
    }
};

} // namespace strata::qwen4
