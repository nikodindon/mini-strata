#include "strata/qwen4/batch_cache_index.hpp"
#include "strata/qwen4/expert_schedule.hpp"
#include "strata/qwen4/cuda_expert_bridge.hpp"
#include "strata/qwen4/expert_cache_index.hpp"
#include "strata/qwen4/cuda_grouped_experts.cuh"
#include <algorithm>
#include <cmath>
#include "strata/qwen4/cuda_planes.cuh"
#include <cstring>
#include <math_constants.h>
#include <iostream>
#include <chrono>
#include <set>
namespace strata::qwen4 {
using namespace cuda_probe;
void ExpertRegistration::pin(void* p,size_t bytes){
    if(active)throw std::logic_error("duplicate expert registration");
    check(cudaHostRegister(p,bytes,cudaHostRegisterDefault));
    active=p;
}
void ExpertRegistration::release(){
    if(!active)return;
    check(cudaHostUnregister(active));
    active=nullptr;
}
ExpertRegistration::~ExpertRegistration(){
    if(active&&cudaHostUnregister(active)!=cudaSuccess)
        std::cerr<<"expert unregistration failed during cleanup\n";
}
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
// Timing markers use stream 0. Read them only after the existing blocking
// result copy. No extra synchronization inside the expert loop.
struct MoeTiming {
    enum Phase {Pack, Upload, Hit, Miss, Shared, Merge, Count};
    struct Event {
        cudaEvent_t value{};
        Event(){check(cudaEventCreate(&value));}
        ~Event(){cudaEventDestroy(value);}
        Event(const Event&)=delete;
        Event& operator=(const Event&)=delete;
    };
    struct Interval {Event start,stop; Phase phase=Pack;};
    std::array<Interval,2*K+3> spans;
    size_t used=0;
    std::array<double,Count> elapsed{};
    std::array<uint64_t,Count> counts{};
    using Clock=std::chrono::steady_clock;
    Clock::time_point submitted;
    double upload_host=0,route_read=0,result_read=0,collect_ms=0;
    void begin(Phase phase){
        auto& span=spans.at(used);
        span.phase=phase;
        check(cudaEventRecord(span.start.value,0));
        if(phase==Upload)submitted=Clock::now();
    }
    static double ms(Clock::time_point start){
        return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    }
    void end(){
        auto& span=spans.at(used++);
        if(span.phase==Upload)upload_host+=ms(submitted);
        check(cudaEventRecord(span.stop.value,0));
    }
    void collect(){
        const auto start=Clock::now();
        for(size_t j=0;j<used;++j){
            const auto& span=spans[j];
            float dt=0;
            check(cudaEventElapsedTime(&dt,span.start.value,span.stop.value));
            elapsed[span.phase]+=dt;
            ++counts[span.phase];
        }
        used=0;
        collect_ms+=ms(start);
    }
    void report()const{
        const char* names[]={"pack","upload","hit","miss","shared","merge"};
        for(size_t j=0;j<Count;++j)
            std::cout<<"MOE_STREAM phase="<<names[j]<<" calls="<<counts[j]<<" ms="<<elapsed[j]<<'\n';
        std::cout<<"MOE_HOST_MS upload_api="<<upload_host<<" route_read="<<route_read
                 <<" result_read="<<result_read<<" collect="<<collect_ms<<std::endl;
    }
};
struct RouteData {
    float probs[256],weights[K];
    int ids[K];
};
__global__ void select_route(const float* logits,RouteData* data,float scale,float eps){
    // 256 logits; sequential stable selection, no full sort or graph allocation.
    float maximum=logits[0];
    for(int j=1;j<256;++j)maximum=fmaxf(maximum,logits[j]);
    double total=0;
    for(int j=0;j<256;++j){data->probs[j]=expf(logits[j]-maximum);total+=data->probs[j];}
    for(int j=0;j<256;++j)data->probs[j]=float(data->probs[j]/total);
    double denom=0;
    for(int k=0;k<K;++k){
        int best=-1;
        for(int j=0;j<256;++j){
            bool excluded=false;for(int z=0;z<k;++z)if(data->ids[z]==j)excluded=true;
            if(!excluded&&(best<0||data->probs[j]>data->probs[best]))best=j;
        }
        data->ids[k]=best;denom+=data->probs[best];
    }
    denom=eps>0?denom+eps:fmax(denom,6.103515625e-5);
    for(int k=0;k<K;++k)data->weights[k]=float(data->probs[data->ids[k]]/denom)*(scale==0?1.f:scale);
}
// Fixed 256-way router, 8 warps. Keep the serial reference's FP64 sum
// order and stable tie break; parallelize exp/normalization and top-k.
__device__ void route_warp_best(float& value,int& id){
    for(int delta=16;delta;delta>>=1){
        float v=__shfl_down_sync(0xffffffffu,value,delta);
        int i=__shfl_down_sync(0xffffffffu,id,delta);
        if((threadIdx.x%32)+delta<32&&(v>value||(v==value&&i<id))){
            value=v;id=i;
        }
    }
}
__global__ void select_route_parallel(const float* logits,RouteData* data,float scale,float eps){
    int j=threadIdx.x,warp=j/32,lane=j%32;
    __shared__ float warp_value[8],prob[256],maximum;
    __shared__ int warp_id[8],winner,bad;
    __shared__ double total;
    // Reject invalid input without risking an invalid index during reduction.
    if(j==0)bad=0;__syncthreads();
    float x=logits[j];
    if(!isfinite(x))atomicExch(&bad,1);
    __syncthreads();
    if(bad){
        if(j<K){data->ids[j]=-1;data->weights[j]=0;}
        data->probs[j]=0;return;
    }
    float v=x;int id=j;
    route_warp_best(v,id);
    if(lane==0){warp_value[warp]=v;warp_id[warp]=id;}
    __syncthreads();
    if(warp==0){
        v=lane<8?warp_value[lane]:-CUDART_INF_F;
        id=lane<8?warp_id[lane]:256;
        route_warp_best(v,id);
        if(lane==0)maximum=v;
    }
    __syncthreads();
    prob[j]=expf(x-maximum);
    __syncthreads();
    if(j==0){
        double s=0;for(int i=0;i<256;++i)s+=prob[i];total=s;
    }
    __syncthreads();
    float p=float(prob[j]/total);
    prob[j]=p;
    data->probs[j]=p;
    // Each lane keeps its own score in a register. Mask only the previously
    // selected lane, even when some softmax probabilities underflow to zero.
    v=p;
    for(int k=0;k<int(K);++k){
        float candidate=v;int index=j;
        route_warp_best(candidate,index);
        if(lane==0){warp_value[warp]=candidate;warp_id[warp]=index;}
        __syncthreads();
        if(warp==0){
            candidate=lane<8?warp_value[lane]:-CUDART_INF_F;
            index=lane<8?warp_id[lane]:256;
            route_warp_best(candidate,index);
            if(lane==0){winner=index;data->ids[k]=index;}
        }
        __syncthreads();
        // Copy winner before another iteration can overwrite shared storage.
        int chosen=winner;
        __syncthreads();
        if(j==chosen)v=-CUDART_INF_F;
    }
    if(j==0){
        double denom=0;
        for(int k=0;k<int(K);++k)denom+=prob[data->ids[k]];
        denom=eps>0?denom+eps:fmax(denom,6.103515625e-5);
        for(int k=0;k<int(K);++k)
            data->weights[k]=float(prob[data->ids[k]]/denom)*(scale==0?1.f:scale);
    }
}
void router_self_test(){
    Device<float> logits(256);
    Device<RouteData> a(1),b(1);
    for(int test=0;test<6;++test){
        std::vector<float> x(256);
        for(int j=0;j<256;++j){
            if(test==1)x[j]=float(j)*.04f;
            if(test==2)x[j]=float(j%13-6);
            if(test==3)x[j]=(j==19)?90.f:-90.f;
            if(test==4)x[j]=std::sin(float(j)*1.2345f)*7;
            if(test==5)x[j]=float((j*37)%256)*.0001f;
        }
        const float scale=test==4?2.f:1.f,eps=test==5?.001f:0.f;
        check(cudaMemcpy(logits.p,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
        select_route<<<1,1>>>(logits.p,a.p,scale,eps);check(cudaGetLastError());
        select_route_parallel<<<1,256>>>(logits.p,b.p,scale,eps);check(cudaGetLastError());
        RouteData ra{},rb{};
        check(cudaMemcpy(&ra,a.p,sizeof(ra),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(&rb,b.p,sizeof(rb),cudaMemcpyDeviceToHost));
        if(std::memcmp(&ra,&rb,sizeof(ra))!=0)throw std::runtime_error("parallel CUDA router synthetic mismatch case "+std::to_string(test));
    }
    std::cout<<"CUDA_ROUTER_SELF_TEST bit_exact=6/6"<<std::endl;
}
__global__ void merge_output(const float* routed,const float* shared,const float* sg,
                              const RouteData* route,float* output){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N)return;
    float sum=__fmul_rn(route->weights[0],routed[j]);
    for(int k=1;k<K;++k)sum=__fadd_rn(sum,__fmul_rn(route->weights[k],routed[k*N+j]));
    output[j]=__fadd_rn(sum,__fmul_rn(sigmoid_device(sg[0]),shared[j]));
}
size_t align_moe(size_t n){return (n+255)&~size_t(255);}
size_t dense_row_moe(const CudaExpertMatrix& m,unsigned type,size_t in,size_t out){
    size_t stride=type==0?in*4:in/32*34;
    if(m.type!=type||m.in!=in||m.out!=out||!m.data||m.bytes!=stride*out)
        throw std::runtime_error("invalid resident MoE matrix");
    return stride;
}
struct ResidentMoe {
    struct Layer {const uint8_t *router,*shared_gate; uint8_t *gate,*up,*down;};
    bool planes=false;
    Device<uint8_t> weights;
    std::vector<Layer> layers;
    Device<float> logits{256},sg{1},shared{N},result{N};
    Device<uint8_t> q8_input{N/32*34},q8_hidden{F/32*34};
    Device<RouteData> routing{1};
    RouteData selected{};
    int pending=-1;
    bool parallel=false;
    double route_seconds=0,finish_seconds=0;
    uint64_t calls=0;
    static size_t bytes(const std::vector<CudaResidentMoeWeights>& ws){
        if(ws.size()!=40)throw std::runtime_error("resident MoE requires 40 layers");
        size_t n=0;
        for(const auto& w:ws){
            dense_row_moe(w.router,0,N,256);dense_row_moe(w.shared_gate,0,N,1);
            dense_row_moe(w.gate,8,N,F);dense_row_moe(w.up,8,N,F);dense_row_moe(w.down,8,F,N);
            for(const auto* m:{&w.router,&w.shared_gate,&w.gate,&w.up,&w.down})n+=align_moe(m->bytes);
        }
        return n;
    }
    static size_t checked(const std::vector<CudaResidentMoeWeights>& w){
        size_t n=bytes(w),free=0,total=0;check(cudaMemGetInfo(&free,&total));
        if(free<n+256*MIB+128*1024)throw std::runtime_error("resident MoE leaves less than 256 MiB CUDA reserve; lower cache");
        return n;
    }
    explicit ResidentMoe(const std::vector<CudaResidentMoeWeights>& w,bool fast):weights(checked(w)),parallel(fast){
        size_t off=0,cap=bytes(w);
        auto copy=[&](const CudaExpertMatrix& m){
            if(align_moe(m.bytes)>cap-off)throw std::runtime_error("resident MoE arena overflow");
            auto* p=weights.p+off;off+=align_moe(m.bytes);
            check(cudaMemcpy(p,m.data,m.bytes,cudaMemcpyHostToDevice));return p;
        };
        for(const auto& x:w)layers.push_back({copy(x.router),copy(x.shared_gate),copy(x.gate),copy(x.up),copy(x.down)});
        size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
        if(free<128*MIB)throw std::runtime_error("resident MoE actual reserve below 128 MiB");
        std::cout<<"CUDA_MOE_RESIDENT layers="<<layers.size()<<" bytes="<<off<<" free_mib="<<free/MIB<<std::endl;
    }
};
}
namespace expert_cuda_detail {
struct TransferQueue {
    std::unique_ptr<GroupedExperts> grouped;
    cudaStream_t stream=nullptr;
    std::array<cudaEvent_t,K> ready{};
    uint64_t independent=0,fallback=0,async_copies=0,serial_copies=0;
    void init(){
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        for(auto& event:ready)check(cudaEventCreateWithFlags(&event,cudaEventDisableTiming));
    }
    ~TransferQueue(){
        // Drain pending reads of pinned host memory even on an exception.
        if(stream)cudaStreamSynchronize(stream);
        for(auto event:ready)if(event)cudaEventDestroy(event);
        if(stream)cudaStreamDestroy(stream);
    }
};
}
struct CudaExpertCache::Impl {
    size_t budget,bytes;
    ExpertCacheIndex index;
    std::unique_ptr<BatchCacheIndex> batch_cache;
    Device<uint8_t> arena,packed_input{expert_cuda_detail::N/256*292},packed_hidden{expert_cuda_detail::F/256*292};
    Device<float> input{expert_cuda_detail::N},gate{expert_cuda_detail::F},up{expert_cuda_detail::F},hidden{expert_cuda_detail::F},output{expert_cuda_detail::K*expert_cuda_detail::N};
    ExpertCodebooks books;
    std::unique_ptr<expert_cuda_detail::ResidentMoe> resident;
    std::unique_ptr<expert_cuda_detail::MoeTiming> timing;
    std::unique_ptr<expert_cuda_detail::TransferQueue> queue;
    unsigned miss_mask=0;
    std::unique_ptr<Device<float>> shadow_scratch;
    uint64_t staging_misses=0,staging_bytes=0,layers=0;
    double seconds=0;
    explicit Impl(size_t mib):budget(mib),bytes(expert_cuda_detail::arena_size(mib)),index(bytes),arena(bytes){}
    void compute_expert(size_t j,const CudaExpertView& e,float clamp,const uint8_t* g,
                        const uint8_t* u,const uint8_t* d,size_t rg,size_t ru,size_t rd){
        auto& a=*this;
        launch_expert(e.gate.type,g,a.packed_input.p,expert_cuda_detail::N,expert_cuda_detail::F,rg,a.gate.p,a.books);
        launch_expert(e.up.type,u,a.packed_input.p,expert_cuda_detail::N,expert_cuda_detail::F,ru,a.up.p,a.books);
        expert_cuda_detail::swiglu<<<2,256>>>(a.gate.p,a.up.p,a.hidden.p,clamp);check(cudaGetLastError());
        launch_pack(15,a.hidden.p,expert_cuda_detail::F,a.packed_hidden.p);
        launch_expert(e.down.type,d,a.packed_hidden.p,expert_cuda_detail::F,expert_cuda_detail::N,rd,a.output.p+j*expert_cuda_detail::N,a.books);
    }
    // Non-owning pointer valid between route and the blocking finish read.
    float* hc_input=nullptr;
    float* activations() const {return hc_input?hc_input:input.p;}
    unsigned miss_width=2;
    bool early_shared=false,single_copy=false;
    uint64_t upload_calls=0;
    uint64_t shared_calls=0,shared_before_wait=0;
    void run_shared(unsigned layer,float shared_clamp){
        using namespace expert_cuda_detail;
        auto& a=*this;
        auto& d=*resident;
        const auto& w=d.layers[layer];
        if(d.planes){
            pack_q8<32,true><<<N/32,32>>>(a.activations(),d.q8_input.p);
            check(cudaGetLastError());
            head_planes::project<2,true><<<2*F/4,128>>>(w.gate,d.q8_input.p,a.gate.p,F,w.up,a.up.p);
            check(cudaGetLastError());
        }else{
            launch_pack(8,a.activations(),N,d.q8_input.p);
            launch(8,w.gate,d.q8_input.p,N,F,N/32*34,a.gate.p);
            launch(8,w.up,d.q8_input.p,N,F,N/32*34,a.up.p);
        }
        swiglu<<<2,256>>>(a.gate.p,a.up.p,a.hidden.p,shared_clamp);check(cudaGetLastError());
        if(d.planes){
            // Input has been consumed on this stream. The short activation
            // needs one full scratch tile, larger than the raw hidden buffer.
            pack_q8<32,true><<<F/32,32>>>(a.hidden.p,d.q8_input.p);
            check(cudaGetLastError());
            head_planes::project_short<16><<<N/8,128>>>(w.down,d.q8_input.p,d.shared.p);
            check(cudaGetLastError());
        }else{
            launch_pack(8,a.hidden.p,F,d.q8_hidden.p);
            launch(8,w.down,d.q8_hidden.p,F,N,F/32*34,d.shared.p);
        }
        launch(0,w.shared_gate,reinterpret_cast<const uint8_t*>(a.activations()),N,1,N*4,d.sg.p);
        if(batch_cache)++shared_calls;
    }
    bool run_overlap(unsigned layer,const std::vector<CudaExpertView>& experts,float clamp,float shared_clamp){
        using namespace expert_cuda_detail;
        // finish() ends with a blocking result read. Every previous layer's
        // readers and their upload dependencies have therefore retired.
        launch_pack(15,activations(),N,packed_input.p);
        ExpertSchedule plan;
        std::array<unsigned,K> selected{};
        size_t payload=0;
        std::array<size_t,K> rg{},ru{},rd{};
        std::set<unsigned> ids;
        miss_mask=0;
        for(size_t j=0;j<K;++j){
            const auto& e=experts[j];
            if(!batch_cache&&(e.id>=256||!ids.insert(e.id).second))throw std::runtime_error("invalid expert id");
            rg[j]=row(e.gate,N,F);
            ru[j]=row(e.up,N,F);
            rd[j]=row(e.down,F,N);
            const size_t n=e.gate.bytes+e.up.bytes+e.down.bytes;
            if(batch_cache){
                if(j&&payload!=n)throw std::runtime_error("mixed expert sizes in one layer");
                payload=n;
                selected[j]=e.id;
                continue;
            }
            const auto slot=index.access(layer*256+e.id,n);
            plan.slots[j]={slot.offset,n,slot.hit};
            if(!slot.hit)miss_mask|=1u<<j;
        }
        if(batch_cache){
            plan=batch_cache->access(layer,selected,payload);
            if(!plan.independent())throw std::logic_error("overlapping batch cache slots");
            for(size_t j=0;j<K;++j)if(!plan.slots[j].hit)miss_mask|=1u<<j;
        }
        auto upload=[&](size_t j,bool async){
            const auto& e=experts[j];
            auto* g=arena.p+plan.slots[j].offset;
            auto* u=g+e.gate.bytes;
            auto* d=u+e.up.bytes;
            cudaStream_t stream=async?queue->stream:nullptr;
            if(single_copy){
                if(e.gate.data+e.gate.bytes!=e.up.data||e.up.data+e.up.bytes!=e.down.data||
                   plan.slots[j].bytes!=payload)
                    throw std::logic_error("non-contiguous expert upload");
                check(cudaMemcpyAsync(g,e.gate.data,payload,cudaMemcpyHostToDevice,stream));
                ++upload_calls;
            }else{
                check(cudaMemcpyAsync(g,e.gate.data,e.gate.bytes,cudaMemcpyHostToDevice,stream));
                check(cudaMemcpyAsync(u,e.up.data,e.up.bytes,cudaMemcpyHostToDevice,stream));
                check(cudaMemcpyAsync(d,e.down.data,e.down.bytes,cudaMemcpyHostToDevice,stream));
                upload_calls+=3;
            }
            if(async){
                check(cudaEventRecord(queue->ready[j],stream));
                ++queue->async_copies;
            }else ++queue->serial_copies;
        };
        if(queue->grouped&&plan.independent()){
            for(size_t j=0;j<K;++j)if(!plan.slots[j].hit)upload(j,true);
            // The shared path reads input and resident Q8_0 weights. It
            // never touches the transfer arena or grouped Q8_K scratch.
            // Issue it on the compute stream before the first upload fence.
            bool moved=false;
            plan.waves([&](const auto& lanes,unsigned count,bool wait){
                if(wait&&early_shared&&!moved){
                    run_shared(layer,shared_clamp);
                    ++shared_before_wait;
                    moved=true;
                }
                // All uploads use one FIFO. The final event covers this wave.
                if(wait)check(cudaStreamWaitEvent(0,queue->ready[lanes[count-1]],0));
                GroupedViews batch{};
                for(unsigned i=0;i<count;++i){
                    const auto j=lanes[i];
                    const auto& e=experts[j];
                    const auto* g=arena.p+plan.slots[j].offset;
                    const auto* u=g+e.gate.bytes;
                    batch.view[i]={g,u,u+e.up.bytes,e.gate.type,e.up.type,e.down.type,j};
                }
                queue->grouped->run(batch,count,packed_input.p,output.p,books,clamp);
            },miss_width);
            ++queue->independent;
            return moved;
        }
        const bool ok=plan.submit(upload,[&](size_t j,bool wait){
            if(wait)check(cudaStreamWaitEvent(0,queue->ready[j],0));
            const auto& e=experts[j];
            auto* g=arena.p+plan.slots[j].offset;
            auto* u=g+e.gate.bytes;
            // Keep the original output lane for merge_output and shadow reads.
            compute_expert(j,e,clamp,g,u,u+e.up.bytes,rg[j],ru[j],rd[j]);
        });
        if(ok)++queue->independent;else ++queue->fallback;
        return false;
    }
    void run_routed(unsigned layer,const std::vector<CudaExpertView>& experts,float clamp){
        auto& a=*this;
        miss_mask=0;
        using Timing=expert_cuda_detail::MoeTiming;
        if(timing)timing->begin(Timing::Pack);
        launch_pack(15,a.input.p,expert_cuda_detail::N,a.packed_input.p);
        if(timing)timing->end();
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
                miss_mask|=1u<<j;
                if(timing)timing->begin(Timing::Upload);
                // Default stream orders overwrite/eviction after earlier reads.
                // Source pointers refer to immutable resident host weights.
                check(cudaMemcpyAsync(g,e.gate.data,e.gate.bytes,cudaMemcpyHostToDevice,0));
                check(cudaMemcpyAsync(u,e.up.data,e.up.bytes,cudaMemcpyHostToDevice,0));
                check(cudaMemcpyAsync(d,e.down.data,e.down.bytes,cudaMemcpyHostToDevice,0));
                if(timing)timing->end();
            }
            if(timing)timing->begin(hit?Timing::Hit:Timing::Miss);
            compute_expert(j,e,clamp,g,u,d,rg,ru,rd);
            if(timing)timing->end();
        }
    }

};
CudaExpertCache::CudaExpertCache(size_t budget):p(std::make_unique<Impl>(budget)){
    size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
    std::cout<<"CUDA_EXPERT_ARENA budget_mib="<<budget<<" allocated_bytes="<<p->bytes
             <<" free_mib="<<free/expert_cuda_detail::MIB<<" total_mib="<<total/expert_cuda_detail::MIB<<std::endl;
}
CudaExpertCache::~CudaExpertCache()=default;
int CudaExpertCache::free_mib(){
    size_t available=0,total=0;
    check(cudaMemGetInfo(&available,&total));
    return int(available/expert_cuda_detail::MIB);
}
std::vector<std::vector<float>> CudaExpertCache::step(unsigned layer,const std::vector<CudaExpertView>& experts,
                                                     const std::vector<float>& x,float clamp){
    if(layer>=40||experts.size()!=expert_cuda_detail::K||x.size()!=expert_cuda_detail::N||!std::isfinite(clamp)||clamp<0)
        throw std::runtime_error("invalid CUDA routed expert batch");
    auto start=std::chrono::steady_clock::now();
    auto& a=*p;
    if(a.resident)throw std::runtime_error("legacy MoE invoked with resident mode");
    check(cudaMemcpy(a.input.p,x.data(),expert_cuda_detail::N*sizeof(float),cudaMemcpyHostToDevice));
    a.run_routed(layer,experts,clamp);
    std::vector<float> flat(expert_cuda_detail::K*expert_cuda_detail::N);
    check(cudaMemcpy(flat.data(),a.output.p,flat.size()*sizeof(float),cudaMemcpyDeviceToHost));
    std::vector<std::vector<float>> out;
    for(size_t j=0;j<expert_cuda_detail::K;++j)out.emplace_back(flat.begin()+j*expert_cuda_detail::N,flat.begin()+(j+1)*expert_cuda_detail::N);
    for(float v:flat)if(!std::isfinite(v))throw std::runtime_error("nonfinite CUDA expert output");
    ++a.layers;a.seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return out;
}
void CudaExpertCache::enable_resident_moe(const std::vector<CudaResidentMoeWeights>& weights,bool parallel){
    if(p->resident||p->layers)throw std::runtime_error("resident MoE already initialized or used");
    if(parallel)expert_cuda_detail::router_self_test();
    p->resident=std::make_unique<expert_cuda_detail::ResidentMoe>(weights,parallel);
    std::cout<<"CUDA_ROUTER_MODE="<<(parallel?"WARP_PARALLEL":"SERIAL")<<std::endl;
}
unsigned CudaExpertCache::last_miss_mask()const{return p->miss_mask;}
void CudaExpertCache::read_routed(std::vector<float>& rows)const{
    rows.resize(expert_cuda_detail::K*expert_cuda_detail::N);
    check(cudaMemcpy(rows.data(),p->output.p,rows.size()*sizeof(float),cudaMemcpyDeviceToHost));
}
void CudaExpertCache::prepare_shadow_upload(){
    p->shadow_scratch=std::make_unique<Device<float>>(expert_cuda_detail::K*expert_cuda_detail::N);
}
void CudaExpertCache::upload_shadow(const std::vector<float>& rows){
    if(!p->shadow_scratch||rows.empty()||rows.size()>expert_cuda_detail::K*expert_cuda_detail::N)
        throw std::logic_error("invalid shadow upload");
    check(cudaMemcpy(p->shadow_scratch->p,rows.data(),rows.size()*sizeof(float),cudaMemcpyHostToDevice));
    check(cudaStreamSynchronize(0));
}
void CudaExpertCache::enable_overlap(bool grouped){
    if(!p->resident||!p->budget||p->layers||p->timing||p->queue)
        throw std::runtime_error("overlap requires fresh cached resident MoE");
    p->queue=std::make_unique<expert_cuda_detail::TransferQueue>();
    p->queue->init();
    if(grouped)p->queue->grouped=std::make_unique<GroupedExperts>();
}
void CudaExpertCache::enable_batch_cache(const std::array<size_t,40>& sizes,bool early_shared,bool decay4){
    if(!p->queue||!p->queue->grouped||p->layers||p->batch_cache)
        throw std::runtime_error("batch cache requires fresh grouped MoE");
    p->batch_cache=std::make_unique<BatchCacheIndex>(p->bytes,sizes,decay4);
    p->early_shared=early_shared;
}
void CudaExpertCache::enable_single_copy(bool triples){
    if(!p->batch_cache||p->layers||!p->queue||!p->queue->grouped||!p->queue->grouped->packed_signs)
        throw std::logic_error("single copy requires fresh IQPACK cache");
    p->single_copy=true;
    p->miss_width=triples?3:2;
}
void CudaExpertCache::enable_iqpack(){
    if(!p->queue||!p->queue->grouped||p->layers||!p->batch_cache)
        throw std::logic_error("IQPACK requires fresh grouped cache");
    p->queue->grouped->packed_signs=true;
}
void CudaExpertCache::enable_shared_planes(){
    using namespace expert_cuda_detail;
    static_assert(N==2048&&F==512);
    if(!p->resident||p->resident->planes||p->layers||!p->batch_cache||!p->early_shared)
        throw std::logic_error("shared planes require fresh early shared MoE");
    constexpr int tiles=N*F/32*34/head_planes::tile;
    for(auto& layer:p->resident->layers){
        for(auto* data:{layer.gate,layer.up,layer.down}){
            head_planes::transpose<<<(tiles+3)/4,128>>>(data,tiles);
            check(cudaGetLastError());
        }
    }
    check(cudaStreamSynchronize(0));
    p->resident->planes=true;
}
void CudaExpertCache::enable_moe_timing(){
    if(!p->resident||p->layers||p->timing||p->queue)throw std::runtime_error("expected a fresh resident MoE");
    p->timing=std::make_unique<expert_cuda_detail::MoeTiming>();
}
CudaResidentMoeRoute CudaExpertCache::route(unsigned layer,const std::vector<float>& x,float scale,float eps,float* hc){
    using namespace expert_cuda_detail;
    auto& a=*p;
    if(!a.resident||layer>=40||(hc?(!x.empty()||!a.batch_cache):x.size()!=N)||!std::isfinite(scale)||scale<0||!std::isfinite(eps)||eps<0)
        throw std::runtime_error("invalid resident MoE route");
    auto& d=*a.resident;
    if(d.pending!=-1)throw std::runtime_error("unfinished resident route");
    auto start=std::chrono::steady_clock::now();
    const auto& w=d.layers[layer];
    a.hc_input=hc;
    if(!hc)check(cudaMemcpy(a.input.p,x.data(),N*sizeof(float),cudaMemcpyHostToDevice));
    auto* raw=reinterpret_cast<const uint8_t*>(a.activations());
    launch(0,w.router,raw,N,256,N*4,d.logits.p);
    if(d.parallel)select_route_parallel<<<1,256>>>(d.logits.p,d.routing.p,scale,eps);
    else select_route<<<1,1>>>(d.logits.p,d.routing.p,scale,eps);
    check(cudaGetLastError());
    const auto read_start=a.timing?MoeTiming::Clock::now():start;
    check(cudaMemcpy(&d.selected,d.routing.p,sizeof(RouteData),cudaMemcpyDeviceToHost));
    if(a.timing)a.timing->route_read+=MoeTiming::ms(read_start);
    CudaResidentMoeRoute r;
    for(size_t k=0;k<K;++k){
        if(d.selected.ids[k]<0||d.selected.ids[k]>=256||!std::isfinite(d.selected.weights[k]))
            throw std::runtime_error("invalid resident route result");
        r.ids[k]=unsigned(d.selected.ids[k]);
    }
    r.probs.assign(d.selected.probs,d.selected.probs+256);
    for(float v:r.probs)if(!std::isfinite(v))throw std::runtime_error("nonfinite router probability");
    d.pending=int(layer);
    d.route_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return r;
}
std::vector<float> CudaExpertCache::finish(unsigned layer,const std::vector<CudaExpertView>& experts,float clamp,float shared_clamp){
    using namespace expert_cuda_detail;
    auto& a=*p;
    if(!a.resident||layer>=40||experts.size()!=K||!std::isfinite(clamp)||clamp<0||
       !std::isfinite(shared_clamp)||shared_clamp<0)
        throw std::runtime_error("invalid resident MoE finish");
    auto& d=*a.resident;
    if(d.pending!=int(layer))throw std::runtime_error("resident MoE route/finish mismatch");
    for(size_t j=0;j<K;++j)if(experts[j].id!=unsigned(d.selected.ids[j]))
        throw std::runtime_error("resident MoE selected ID mismatch");
    auto start=std::chrono::steady_clock::now();
    bool moved=false;
    if(a.queue)moved=a.run_overlap(layer,experts,clamp,shared_clamp);
    else a.run_routed(layer,experts,clamp);
    if(a.timing)a.timing->begin(MoeTiming::Shared);
    if(!moved)a.run_shared(layer,shared_clamp);
    if(a.timing){a.timing->end();a.timing->begin(MoeTiming::Merge);}
    // Merge is ordered after all activation readers on the compute stream.
    float* result=a.hc_input?a.hc_input:d.result.p;
    merge_output<<<N/256,256>>>(a.output.p,d.shared.p,d.sg.p,d.routing.p,result);check(cudaGetLastError());
    if(a.timing)a.timing->end();
    std::vector<float> out(a.hc_input?N+4:N);
    const auto read_start=a.timing?MoeTiming::Clock::now():start;
    check(cudaMemcpy(out.data(),result,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
    a.hc_input=nullptr;
    if(a.timing)a.timing->result_read+=MoeTiming::ms(read_start);
    for(float v:out)if(!std::isfinite(v))throw std::runtime_error("nonfinite resident MoE output");
    if(a.timing)a.timing->collect();
    d.pending=-1;++d.calls;++a.layers;
    d.finish_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    return out;
}
void CudaExpertCache::report(size_t tokens)const{
    const auto& a=*p;
    auto counters=[&](const auto& i){
        const uint64_t misses=i.misses+a.staging_misses,miss_bytes=i.miss_bytes+a.staging_bytes;
        std::cout<<"CUDA_EXPERT_TOTAL budget_mib="<<a.budget<<" layers="<<a.layers
                 <<" hits="<<i.hits<<" misses="<<misses<<" evictions="<<i.evictions
                 <<" hit_bytes="<<i.hit_bytes<<" upload_bytes="<<miss_bytes
                 <<" used_bytes="<<i.used<<" peak_bytes="<<i.peak
                 <<" upload_mib_per_token="<<double(miss_bytes)/expert_cuda_detail::MIB/tokens
                 <<" batch_seconds=";
    };
    if(a.batch_cache)counters(*a.batch_cache);else counters(a.index);
    if(a.resident)std::cout<<"not_isolated";else std::cout<<a.seconds;
    std::cout<<std::endl;
    if(a.batch_cache)std::cout<<"SHARED_SCHEDULE calls="<<a.shared_calls
        <<" before_wait="<<a.shared_before_wait<<std::endl;
    if(a.queue)std::cout<<"OVERLAP_STATS independent="<<a.queue->independent
        <<" fallback="<<a.queue->fallback<<" async_experts="<<a.queue->async_copies
        <<" serial_experts="<<a.queue->serial_copies<<std::endl;
    if(a.queue&&a.queue->grouped){
        const auto& group=*a.queue->grouped;
        if(a.batch_cache)std::cout<<"EXPERT_UPLOAD single="<<int(a.single_copy)<<" calls="<<a.upload_calls<<std::endl;
        std::cout<<"IQPACK enabled="<<int(group.packed_signs)<<" experts="<<group.packed_experts<<std::endl;
        if(a.single_copy)std::cout<<"MISS_WIDTH="<<a.miss_width<<std::endl;
        std::cout<<"GROUPED_STATS waves="<<group.waves<<" experts="<<group.experts
                 <<" routed_launches="<<3*group.waves+40*a.queue->fallback<<std::endl;
    }
    if(a.timing)a.timing->report();
    if(a.resident)std::cout<<"CUDA_MOE_TOTAL calls="<<a.resident->calls
        <<" route_seconds="<<a.resident->route_seconds<<" finish_seconds="<<a.resident->finish_seconds
        <<" combined_ms_per_token="<<1000*(a.resident->route_seconds+a.resident->finish_seconds)/tokens<<std::endl;
}
} // namespace strata::qwen4


