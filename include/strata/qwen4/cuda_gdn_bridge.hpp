#pragma once
// Diagnostic GPU GDN boundary. No CUDA or GGML headers in the public interface.
#include "gated_delta.hpp"
#include <array>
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
class GdnCheck {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    GdnCheck();
    ~GdnCheck();
    void compare(float* state,const float* input,const float* norm,float eps,float* out);
};
class CudaGdnLayer {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    CudaGdnLayer(const GdnWeights&, CudaGdnMatrixView qkvz,
                 CudaGdnMatrixView ba, CudaGdnMatrixView out,bool state_only=false,bool projections_only=false);
    ~CudaGdnLayer();
    CudaGdnLayer(const CudaGdnLayer&)=delete;
    CudaGdnLayer& operator=(const CudaGdnLayer&)=delete;
    CudaGdnResult step(const std::vector<float>& input, bool trace, float* hc=nullptr,
                       std::array<unsigned,3>* packed_calls=nullptr,bool keep=false,GdnCheck* audit=nullptr);
    // Separate CUDA projections with CPU state between them.
    CudaGdnResult project_input(const std::vector<float>& input);
    std::vector<float> project_output(const std::vector<float>& gated);
    // CPU projections on both sides; only the convolution/recurrent state is CUDA.
    std::vector<float> step_state(const std::vector<float>& qkvz,const std::vector<float>& beta_alpha);
};
// Standalone resident output projection, reuses the qualified dense DP4A path.
class CudaHeadProjection {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    explicit CudaHeadProjection(CudaGdnMatrixView);
    ~CudaHeadProjection();
    void enable_planes();
    CudaHeadProjection(const CudaHeadProjection&)=delete;
    CudaHeadProjection& operator=(const CudaHeadProjection&)=delete;
    std::vector<float> step(const std::vector<float>& input,int* winner=nullptr,bool verify=false);
};
// All 80 trunk HC matrix pairs share one activation workspace per sequence.
struct CudaHcWeights {
    CudaGdnMatrixView down,up;
    std::vector<float> gamma;
};
class CudaHcBank {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    explicit CudaHcBank(const std::vector<CudaHcWeights>&,float eps);
    ~CudaHcBank();
    void enable_planes();
    CudaHcBank(const CudaHcBank&)=delete;
    CudaHcBank& operator=(const CudaHcBank&)=delete;
    // Borrow 2048 activations + 4 injection logits until the next HC step.
    // The consumer replaces only the first 2048 values on the same stream.
    float* step_device(size_t mixer,const std::vector<float>& residual);
    // Returns 2048 mixed activations followed by four injection logits.
    std::vector<float> step(size_t mixer,const std::vector<float>& residual);
};
// Short-context dense QSA only. Index selection is unnecessary while all
// visible positions fit within the reference index budget.
struct CudaQsaWeights {
    CudaGdnMatrixView q,k,v,out;
    std::vector<float> q_norm,k_norm;
};
struct CudaQsaResult {
    std::vector<float> q,pregate,gated,output;
};
struct QsaPackStats {
    std::array<unsigned,3> calls{};
    unsigned reused=0;
};
class CudaQsaBank {
    struct Impl;
    std::unique_ptr<Impl> p;
public:
    explicit CudaQsaBank(const std::vector<CudaQsaWeights>&,float eps,float base,float scale);
    ~CudaQsaBank();
    CudaQsaBank(const CudaQsaBank&)=delete;
    CudaQsaBank& operator=(const CudaQsaBank&)=delete;
    CudaQsaResult step(size_t layer,size_t pos,const std::vector<float>& input,bool trace,float* hc=nullptr,
                       QsaPackStats* stats=nullptr);
};
void cuda_gdn_initialize();
void cuda_gdn_report_memory();
}

