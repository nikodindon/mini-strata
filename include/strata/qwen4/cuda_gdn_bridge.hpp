#pragma once
// Diagnostic GPU GDN boundary. No CUDA or GGML headers in the public interface.
#include "gated_delta.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
namespace strata::qwen4 {
struct CudaGdnMatrixView {
    uint32_t type;
    const uint8_t* data;
    size_t bytes, in, out;
};
struct CudaGdnResult {
    std::vector<float> qkvz, ba, gated, output;
};
class CudaGdnLayer {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    CudaGdnLayer(const GdnWeights&, CudaGdnMatrixView qkvz,
                 CudaGdnMatrixView ba, CudaGdnMatrixView out);
    ~CudaGdnLayer();
    CudaGdnLayer(const CudaGdnLayer&)=delete;
    CudaGdnLayer& operator=(const CudaGdnLayer&)=delete;
    CudaGdnResult step(const std::vector<float>& input, bool trace);
};
void cuda_gdn_initialize();
void cuda_gdn_report_memory();
}
