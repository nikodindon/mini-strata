#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>
#include <array>
namespace strata::qwen4 {
class ExpertRegistration {
    void* active=nullptr;
public:
    ExpertRegistration()=default;
    ExpertRegistration(const ExpertRegistration&)=delete;
    ExpertRegistration& operator=(const ExpertRegistration&)=delete;
    void pin(void*,size_t);
    void release();
    ~ExpertRegistration();
};
// Independent from GGML and CUDA headers.
struct CudaExpertMatrix {uint32_t type;const uint8_t* data;size_t bytes,in,out;};
struct CudaExpertView {unsigned id;CudaExpertMatrix gate,up,down;};
struct CudaResidentMoeWeights {
    CudaExpertMatrix router,shared_gate,gate,up,down;
};
struct CudaResidentMoeRoute {
    std::array<unsigned,8> ids{};
    std::vector<float> probs;
};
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
    // Allocate all dense shared experts and router weights in one arena.
    void enable_resident_moe(const std::vector<CudaResidentMoeWeights>& weights,bool parallel=false);
    // The host needs only selected IDs to resolve its immutable expert weights.
    // The routing weights and input stay on the GPU until finish().
    CudaResidentMoeRoute route(unsigned layer,const std::vector<float>& input,float scale,float eps,float* hc=nullptr);
    std::vector<float> finish(unsigned layer,const std::vector<CudaExpertView>& experts,
                              float clamp,float shared_clamp);
    void enable_moe_timing();
    void enable_overlap(bool grouped=false);
    void enable_shared_planes();
    void enable_iqpack();
    void enable_single_copy(bool triples=false);
    static int free_mib();
    void enable_batch_cache(const std::array<size_t,40>& sizes,bool early_shared=false,bool decay4=false);
    unsigned last_miss_mask()const;
    void read_routed(std::vector<float>& rows)const;
    void prepare_shadow_upload();
    void upload_shadow(const std::vector<float>& rows);
    void report(size_t tokens)const;
};
}


