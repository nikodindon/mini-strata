#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <array>
namespace strata::qwen4 {
// Independent from GGML and CUDA headers.
struct CudaExpertMatrix {uint32_t type;const uint8_t* data;size_t bytes,in,out;};
struct CudaExpertView {unsigned id;CudaExpertMatrix gate,up,down;};
class CudaExpertCache {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    // 0 = identical GPU computation with a staging slot, no reuse.
    explicit CudaExpertCache(size_t budget_mib);
    ~CudaExpertCache();
    CudaExpertCache(const CudaExpertCache&)=delete;
    CudaExpertCache& operator=(const CudaExpertCache&)=delete;
    std::vector<std::vector<float>> step(unsigned layer,const std::vector<CudaExpertView>& experts,
                                         const std::vector<float>& input,float clamp);
    void report(size_t tokens)const;
};
}
