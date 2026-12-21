#include "strata/qwen4/cuda_expert_bridge.hpp"
#include "strata/qwen4/expert_cache_index.hpp"
#include "strata/qwen4/cuda_expert_kernels.cuh"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <chrono>
#include <set>
namespace strata::qwen4 {
using namespace cuda_probe;
// Named namespace avoids nvcc host-stub ambiguity with the GDN bridge.
namespace expert_cuda_detail {
constexpr size_t MIB=1u<<20, N=2048, F=512, K=8, STAGE=2*MIB;
size_t arena_size(size_t budget){
    if(budget>2048)throw std::invalid_argument("expert cache max 2048 MiB");
    const size_t bytes=budget?budget*MIB:STAGE;
    size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
    if(free<bytes+256*MIB)throw std::runtime_error("expert arena leaves less than 256 MiB CUDA reserve");
    return bytes;
}
__global__ void swiglu(const float* gate,const float* up,float* hidden,float clamp){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=F)return;
    const float g=gate[j];float a=g*sigmoid_device(g),b=up[j];
    if(clamp>1e-6f){a=fminf(a,clamp);b=fmaxf(-clamp,fminf(b,clamp));}
    hidden[j]=a*b;
}
size_t row(const CudaExpertMatrix& m,size_t in,size_t out){
    size_t block=m.type==22?82:m.type==21?110:m.type==23?136:0;
    if(!block||!m.data||m.in!=in||m.out!=out||m.bytes!=in/256*block*out)
        throw std::runtime_error("invalid expert matrix");
    return in/256*block;
}
}
struct CudaExpertCache::Impl {
    size_t budget,bytes;
    ExpertCacheIndex index;
    Device<uint8_t> arena,packed_input{expert_cuda_detail::N/256*292},packed_hidden{expert_cuda_detail::F/256*292};
    Device<float> input{expert_cuda_detail::N},gate{expert_cuda_detail::F},up{expert_cuda_detail::F},hidden{expert_cuda_detail::F},output{expert_cuda_detail::K*expert_cuda_detail::N};
    ExpertCodebooks books;
    uint64_t staging_misses=0,staging_bytes=0,layers=0;
    double seconds=0;
    explicit Impl(size_t mib):budget(mib),bytes(expert_cuda_detail::arena_size(mib)),index(bytes),arena(bytes){}
};
CudaExpertCache::CudaExpertCache(size_t budget):p(std::make_unique<Impl>(budget)){
    size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
    std::cout<<"CUDA_EXPERT_ARENA budget_mib="<<budget<<" allocated_bytes="<<p->bytes
             <<" free_mib="<<free/expert_cuda_detail::MIB<<" total_mib="<<total/expert_cuda_detail::MIB<<std::endl;
}
CudaExpertCache::~CudaExpertCache()=default;
std::vector<std::vector<float>> CudaExpertCache::step(unsigned layer,const std::vector<CudaExpertView>& experts,
                                                     const std::vector<float>& x,float clamp){
    if(layer>=40||experts.size()!=expert_cuda_detail::K||x.size()!=expert_cuda_detail::N||!std::isfinite(clamp)||clamp<0)
        throw std::runtime_error("invalid CUDA routed expert batch");
    auto start=std::chrono::steady_clock::now();
    auto& a=*p;
    check(cudaMemcpy(a.input.p,x.data(),expert_cuda_detail::N*sizeof(float),cudaMemcpyHostToDevice));
    launch_pack(15,a.input.p,expert_cuda_detail::N,a.packed_input.p);
    std::set<unsigned> ids;
    for(size_t j=0;j<expert_cuda_detail::K;++j){
        const auto& e=experts[j];
        if(e.id>=256||!ids.insert(e.id).second)throw std::runtime_error("invalid expert id");
        const auto rg=expert_cuda_detail::row(e.gate,expert_cuda_detail::N,expert_cuda_detail::F),ru=expert_cuda_detail::row(e.up,expert_cuda_detail::N,expert_cuda_detail::F),rd=expert_cuda_detail::row(e.down,expert_cuda_detail::F,expert_cuda_detail::N);
        size_t bytes=e.gate.bytes+e.up.bytes+e.down.bytes;
        if(bytes>a.bytes)throw std::runtime_error("expert too large");
        size_t off=0;bool hit=false;
        if(a.budget){auto slot=a.index.access(layer*256+e.id,bytes);off=slot.offset;hit=slot.hit;}
        else{++a.staging_misses;a.staging_bytes+=bytes;}
        auto* g=a.arena.p+off;auto* u=g+e.gate.bytes;auto* d=u+e.up.bytes;
        if(!hit){
            // Default stream orders overwrite/eviction after earlier reads.
            // Source pointers refer to immutable resident host weights.
            check(cudaMemcpyAsync(g,e.gate.data,e.gate.bytes,cudaMemcpyHostToDevice,0));
            check(cudaMemcpyAsync(u,e.up.data,e.up.bytes,cudaMemcpyHostToDevice,0));
            check(cudaMemcpyAsync(d,e.down.data,e.down.bytes,cudaMemcpyHostToDevice,0));
        }
        launch_expert(e.gate.type,g,a.packed_input.p,expert_cuda_detail::N,expert_cuda_detail::F,rg,a.gate.p,a.books);
        launch_expert(e.up.type,u,a.packed_input.p,expert_cuda_detail::N,expert_cuda_detail::F,ru,a.up.p,a.books);
        expert_cuda_detail::swiglu<<<2,256>>>(a.gate.p,a.up.p,a.hidden.p,clamp);check(cudaGetLastError());
        launch_pack(15,a.hidden.p,expert_cuda_detail::F,a.packed_hidden.p);
        launch_expert(e.down.type,d,a.packed_hidden.p,expert_cuda_detail::F,expert_cuda_detail::N,rd,a.output.p+j*expert_cuda_detail::N,a.books);
    }
    std::vector<float> flat(expert_cuda_detail::K*expert_cuda_detail::N);
    check(cudaMemcpy(flat.data(),a.output.p,flat.size()*sizeof(float),cudaMemcpyDeviceToHost));
    std::vector<std::vector<float>> out;
    for(size_t j=0;j<expert_cuda_detail::K;++j)out.emplace_back(flat.begin()+j*expert_cuda_detail::N,flat.begin()+(j+1)*expert_cuda_detail::N);
    for(float v:flat)if(!std::isfinite(v))throw std::runtime_error("nonfinite CUDA expert output");
    ++a.layers;a.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return out;
}
void CudaExpertCache::report(size_t tokens)const{
    const auto& a=*p;
    const auto& i=a.index;
    const uint64_t misses=i.misses+a.staging_misses,miss_bytes=i.miss_bytes+a.staging_bytes;
    std::cout<<"CUDA_EXPERT_TOTAL budget_mib="<<a.budget<<" layers="<<a.layers
             <<" hits="<<i.hits<<" misses="<<misses<<" evictions="<<i.evictions
             <<" hit_bytes="<<i.hit_bytes<<" upload_bytes="<<miss_bytes
             <<" used_bytes="<<i.used<<" peak_bytes="<<i.peak
             <<" upload_mib_per_token="<<double(miss_bytes)/expert_cuda_detail::MIB/tokens
             <<" batch_seconds="<<a.seconds<<std::endl;
}
} // namespace strata::qwen4
