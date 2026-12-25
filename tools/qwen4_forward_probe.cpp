// Fixed Qwen4 35B text-only CPU correctness runner. No GGML dependency.
// All trunk weights are eagerly copied into anonymous host allocations.
// Short-context, token-at-a-time, F32 activations; not a performance engine.
#include "strata/qwen4/expert_arena.hpp"
#include "strata/qwen4/cache_sweep.hpp"
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/hyper_connection.hpp"
#ifdef STRATA_Q4_LLAMA_HC_GRAPH
#ifndef STRATA_Q4_LLAMA_DOT
#error "STRATA_Q4_LLAMA_HC_GRAPH requires STRATA_Q4_LLAMA_DOT"
#endif
#include "strata/qwen4/hc_graph.hpp"
#endif
#include "strata/qwen4/gated_delta.hpp"
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
#include "strata/qwen4/cuda_gdn_bridge.hpp"
#include "strata/qwen4/hc_handoff.hpp"
#endif
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
#if !defined(STRATA_Q4_LLAMA_MOE_GRAPH) || !defined(STRATA_Q4_CUDA_GDN_CHAIN)
#error "CUDA expert diagnostic requires MoE graph and CUDA GDN builds"
#endif
#include "strata/qwen4/cuda_expert_bridge.hpp"
#include "strata/qwen4/miss_shadow.hpp"
#endif
#ifdef STRATA_Q4_LLAMA_STATE_GRAPH
#ifndef STRATA_Q4_LLAMA_DOT
#error "state graph requires GGML CPU dot diagnostic"
#endif
#include "strata/qwen4/state_graph.hpp"
#endif
#include "strata/qwen4/ple_hash.hpp"
#include "strata/qwen4/ple_forward.hpp"
#include "strata/qwen4/qsa.hpp"
#include "strata/qwen4/moe.hpp"
#if defined(STRATA_Q4_LLAMA_MOE_GRAPH) || defined(STRATA_Q4_LLAMA_QSA_GRAPH)
#ifndef STRATA_Q4_LLAMA_DOT
#error "MoE/QSA graphs require STRATA_Q4_LLAMA_DOT"
#endif
#endif
#ifdef STRATA_Q4_LLAMA_MOE_GRAPH
#include "strata/qwen4/moe_graph.hpp"
#endif
#ifdef STRATA_Q4_LLAMA_QSA_GRAPH
#include "strata/qwen4/qsa_graph.hpp"
#endif
#include <chrono>
#include <fstream>
#include <iostream>
#include <cerrno>
#include <memory>
#include <cstdlib>
#include <future>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include "qwen4_forward_trace.hpp"

using namespace strata;
using namespace strata::qwen4;
static constexpr size_t N=2048, V=248320, C=8192, R=256, F=512, E=256, L=40;
using Vec=std::vector<float>;
static const MetaValue& meta(const GgufFile& g,const char* k) {
    auto* p=g.get(k); if(!p)throw std::runtime_error(std::string("missing metadata ")+k);return *p;
}
static float opt(const GgufFile& g,const char* k,size_t layer=0) {
    auto* p=g.get(k);if(!p)return 0;
    return float(p->type==MetaType::ARRAY?p->items.at(layer).num():p->num());
}
template<class T,size_t S> static void arr(const GgufFile& g,const char* k,std::array<T,S>& a) {
    const auto& m=meta(g,k);if(m.type!=MetaType::ARRAY||m.items.size()!=S)throw std::runtime_error(k);
    for(size_t i=0;i<S;++i){if(m.items[i].u>std::numeric_limits<T>::max())throw std::runtime_error(k);a[i]=T(m.items[i].u);}
}
static PleHashConfig hash_config(const GgufFile& g) {
    PleHashConfig c{}; c.logical_rows=160003086;c.physical_rows=160003584;c.vocab_size=V;
    c.eos=int32_t(meta(g,"qwen4exp.ple.eos_token_id").u);
    arr(g,"qwen4exp.ple.layer_multipliers",c.multipliers);
    arr(g,"qwen4exp.ple.head_offsets",c.offsets);
    arr(g,"qwen4exp.ple.head_vocab_sizes",c.sizes);return c;
}
constexpr size_t routed_bytes=size_t(10452)<<20;
struct Stored {
    TensorInfo info;
    std::unique_ptr<uint8_t[]> owner;
    uint8_t* data;
    size_t bytes;
    size_t expert_stride=0;
};
class Resident {
    ExpertArena arena;
    std::map<std::string,Stored> weights;
    std::map<std::string,Vec> hc_f32;
public:
    void* routed() const { return arena.checked(120); }
    explicit Resident(const GgufFile& g,bool precise_hc=false,bool pin=false,bool single=false):arena(0) {
        std::vector<const TensorInfo*> order;
        uint64_t total=0;
        for(auto& t:g.tensors()) {
            if(t.name.rfind("blk.40.",0)==0)continue;
            auto n=tensor_payload_bytes(t);
            if(!n||t.offset>g.file_size()-g.data_start()||n>g.file_size()-g.data_start()-t.offset||n>SIZE_MAX-total)
                throw std::runtime_error("invalid tensor extent "+t.name);
            total+=n;order.push_back(&t);
        }
        // Optional F32 expansion of the 160 Q8_0 trunk HC matrices only.
        // Keep the original payload intact; the output HC head is BF16.
        uint64_t extra=0;size_t hc_count=0;
        auto is_hc=[](const TensorInfo& t){
            return t.name.rfind("blk.",0)==0 &&
                   (t.name.find(".hc_attn_")!=std::string::npos||t.name.find(".hc_ffn_")!=std::string::npos) &&
                   (t.name.find("_down_inject.weight")!=std::string::npos||t.name.find("_up.weight")!=std::string::npos);
        };
        if(precise_hc)for(auto* t:order)if(is_hc(*t)){
            if(t->type!=8||t->shape.size()!=2||t->elements()>(SIZE_MAX-extra)/sizeof(float))
                throw std::runtime_error("unexpected F32 HC expansion "+t->name);
            extra+=t->elements()*sizeof(float);++hc_count;
        }
        if(precise_hc&&hc_count!=4*L)throw std::runtime_error("unexpected trunk HC matrix count");
        std::cout<<"HC_F32_CACHE_BYTES="<<extra<<std::endl;
        // Exactly the audited trunk, excluding the optional MTP layer.
        if(order.size()!=882)throw std::runtime_error("unexpected trunk tensor count");
        std::ifstream mem("/proc/meminfo");std::string line;uint64_t available=0;
        while(std::getline(mem,line))if(line.rfind("MemAvailable:",0)==0)available=std::stoull(line.substr(13))*1024;
        if(!available||available<total+extra+(uint64_t(1)<<30))throw std::runtime_error("not enough available RAM for resident trunk, HC expansion and 1 GiB margin");
        if(pin)arena=ExpertArena(routed_bytes);
        std::map<std::string,ExpertArena::Slice> slices;
        if(single){
            for(size_t i=0;i<L;++i){
                const auto p="blk."+std::to_string(i)+".ffn_";
                const std::array<std::string,3> names={p+"gate_exps.weight",p+"up_exps.weight",p+"down_exps.weight"};
                std::array<size_t,3> sizes{};
                for(size_t j=0;j<3;++j){
                    auto* t=g.find(names[j]);
                    if(!t||t->shape.size()!=3||t->shape.back()!=E)throw std::runtime_error("missing expert bank");
                    sizes[j]=tensor_payload_bytes(*t);
                }
                auto views=arena.interleave(names,sizes,E);
                for(size_t j=0;j<3;++j)slices.emplace(names[j],views[j]);
            }
            arena.checked(120);
        }
        std::sort(order.begin(),order.end(),[](auto* a,auto* b){return a->offset<b->offset;});
        std::ifstream file(g.path(),std::ios::binary);
        if(!file)throw std::runtime_error("cannot open model");
        uint64_t done=0,next=1ull<<30;
        std::cout<<"RESIDENT_LOAD bytes="<<total<<std::endl;
        for(auto* t:order) {
            size_t n=tensor_payload_bytes(*t);
            // No zero-fill of the entire table before reading.
            auto it=slices.find(t->name);
            const auto* slice=it==slices.end()?nullptr:&it->second;
            Stored s{*t,nullptr,slice?slice->data:arena.take(t->name,n),n,slice?slice->stride:0};
            if(slice&&slice->bytes*E!=n)throw std::runtime_error("expert extent mismatch");
            if(!s.data){s.owner.reset(new uint8_t[n]);s.data=s.owner.get();}
            file.seekg(g.data_start()+t->offset);
            for(size_t off=0;off<n;) {
                size_t step=slice?slice->bytes:std::min(n-off,size_t(8)<<20);
                size_t dest=slice?(off/step)*slice->stride:off;
                if(!file.read(reinterpret_cast<char*>(s.data+dest),step))throw std::runtime_error("short read "+t->name);
                off+=step;done+=step;
                if(done>=next){std::cout<<"LOAD_MIB="<<(done>>20)<<std::endl;next=done+(1ull<<30);}
            }
            weights.emplace(t->name,std::move(s));
        }
        std::cout<<"RESIDENT_LOADED bytes="<<done<<std::endl;
        if(precise_hc){
            for(const auto& item:weights)if(is_hc(item.second.info)){
                const auto& t=item.second;const size_t in=t.info.shape[0],out=t.info.shape[1];
                DenseProjection m{t.info.type,t.data,t.bytes,in,out};
                const size_t stride=m.validate();Vec decoded(in*out);
                for(size_t row=0;row<out;++row)
                    decode_dense_row(m.type,m.data+row*stride,stride,decoded.data()+row*in,in);
                hc_f32.emplace(item.first,std::move(decoded));
            }
            if(hc_f32.size()!=hc_count)throw std::runtime_error("incomplete F32 HC expansion");
            std::cout<<"HC_F32_CACHE_READY tensors="<<hc_f32.size()<<" bytes="<<extra<<std::endl;
        }
    }
    const Stored& get(const std::string& k,const std::vector<uint64_t>& shape) const {
        auto i=weights.find(k);
        if(i==weights.end()||i->second.info.shape!=shape)throw std::runtime_error("unexpected tensor "+k);
        return i->second;
    }
    DenseProjection mat(const std::string& k,size_t in,size_t out)const {
        auto& t=get(k,out==1?std::vector<uint64_t>{in}:std::vector<uint64_t>{in,out});
        DenseProjection m{t.info.type,t.data,t.bytes,in,out};m.validate();return m;
    }
    DenseProjection hc_mat(const std::string& k,size_t in,size_t out)const {
        auto it=hc_f32.find(k);
        if(it==hc_f32.end())return mat(k,in,out);
        get(k,{in,out});
        const auto& v=it->second;
        DenseProjection m{0,reinterpret_cast<const uint8_t*>(v.data()),v.size()*sizeof(float),in,out};
        m.validate();return m;
    }
    Vec small(const std::string& k,const std::vector<uint64_t>& shape)const {
        auto& t=get(k,shape);Vec v(t.info.elements());
        if(t.info.type!=0&&t.info.type!=1&&t.info.type!=30)throw std::runtime_error("unexpected scalar type "+k);
        decode_dense_row(t.info.type,t.data,t.bytes,v.data(),v.size());return v;
    }
    DenseProjection expert(const std::string& k,size_t in,size_t out,size_t id)const {
        auto& t=get(k,{in,out,E});size_t bytes=dense_row_bytes(t.info.type,in)*out;
        if(id>=E||t.bytes!=bytes*E)throw std::runtime_error("invalid bank "+k);
        return {t.info.type,t.data+id*(t.expert_stride?t.expert_stride:bytes),bytes,in,out};
    }
};
static HcMix mix(const Resident& w,const std::string& p,const Vec& x,float eps,bool inject) {
    auto d=w.hc_mat(p+(inject?"_down_inject.weight":"_down.weight"),C,R+(inject?4:0));
    auto u=w.hc_mat(p+"_up.weight",R,C);
    const auto gamma=w.small(p+"_norm.weight",{C});
    const HcMatrix hd{d.type,d.data,d.bytes,d.in,d.out},hu{u.type,u.data,u.bytes,u.in,u.out};
#ifdef STRATA_Q4_LLAMA_HC_GRAPH
    return hc_mix_graph(x,gamma,hd,hu,eps,inject);
#else
    return hc_mix(x,gamma,hd,hu,eps,inject);
#endif
}
static Vec combine(const Vec& x,const Vec& out,const HcMix& m) {
#ifdef STRATA_Q4_LLAMA_HC_GRAPH
    return hc_combine_graph(x,out,m);
#else
    return hc_combine(x,out,m);
#endif
}
#ifdef STRATA_Q4_LLAMA_STATE_GRAPH
using ForwardGdnState=GdnGraphState;
using ForwardPleState=PleGraphState;
#else
using ForwardGdnState=GdnState;
using ForwardPleState=PleState;
#endif
#ifdef STRATA_Q4_LLAMA_QSA_GRAPH
using ForwardQsaState=QsaGraphState;
#else
using ForwardQsaState=QsaState;
#endif
// Row blocks are independent. Retain the original dot and activation pack in
// each worker; only the vocabulary projection is parallelized.
static Vec project_head(const DenseProjection& m,const Vec& x,size_t threads){
    if(threads==1)return m.project(x,1);
    const size_t stride=m.validate();
    if(!threads||threads>m.out)throw std::invalid_argument("invalid head thread count");
    std::vector<std::future<Vec>> jobs;
    for(size_t t=0;t<threads;++t){
        const size_t first=m.out*t/threads,last=m.out*(t+1)/threads;
        DenseProjection part{m.type,m.data+first*stride,(last-first)*stride,m.in,last-first};
        jobs.push_back(std::async(std::launch::async,[part,&x]{return part.project(x,1);}));
    }
    Vec result;result.reserve(m.out);
    for(auto& job:jobs){auto v=job.get();result.insert(result.end(),v.begin(),v.end());}
    if(result.size()!=m.out)throw std::runtime_error("parallel head output size");
    return result;
}
// A single caller dispatches independent row shards to parked workers.
// The original projection and quantized dot path are retained. The graph
// backend runs only after every worker has completed the current matrix.
class TrunkProjectionPool {
    using Job=std::packaged_task<Vec()>;
    std::mutex mutex;
    std::condition_variable cv;
    std::deque<Job> queue;
    std::vector<std::thread> workers;
    bool stopping=false;
    void stop(){
        {std::lock_guard<std::mutex> lock(mutex);stopping=true;}
        cv.notify_all();
        for(auto& t:workers)if(t.joinable())t.join();
    }
    void worker(){
        for(;;){
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock,[&]{return stopping||!queue.empty();});
                if(stopping&&queue.empty())return;
                job=std::move(queue.front());queue.pop_front();
            }
            job();
        }
    }
public:
    uint64_t parallel_calls=0,parallel_bytes=0;
    explicit TrunkProjectionPool(size_t threads){
        if(!threads||threads>32)throw std::invalid_argument("invalid trunk thread count");
        if(threads==1)return;
        try{
            workers.reserve(threads);
            for(size_t t=0;t<threads;++t)workers.emplace_back([this]{worker();});
        }catch(...){stop();throw;}
    }
    ~TrunkProjectionPool(){stop();}
    TrunkProjectionPool(const TrunkProjectionPool&)=delete;
    TrunkProjectionPool& operator=(const TrunkProjectionPool&)=delete;
    Vec project(const DenseProjection& m,const Vec& x){
        const size_t n=workers.size();
        // Keep short beta/alpha and indexer projections serial.
        if(!n||m.bytes<(1u<<20)||m.out<1024||m.out<n)return m.project(x,1);
        const size_t stride=m.validate();
        std::deque<Job> batch;
        std::vector<std::future<Vec>> futures;
        futures.reserve(n);
        Vec result;result.reserve(m.out);
        for(size_t i=0;i<n;++i){
            const size_t first=m.out*i/n,last=m.out*(i+1)/n;
            DenseProjection part{m.type,m.data+first*stride,(last-first)*stride,m.in,last-first};
            batch.emplace_back([part,&x]{return part.project(x,1);});
            futures.push_back(batch.back().get_future());
        }
        // Build every task before publishing. All futures are drained even
        // on error, so the borrowed input cannot outlive this call.
        {
            std::lock_guard<std::mutex> lock(mutex);
            if(!queue.empty())throw std::logic_error("concurrent trunk dispatch");
            queue.swap(batch);
        }
        cv.notify_all();
        std::exception_ptr failure;
        for(auto& future:futures){
            try{auto v=future.get();result.insert(result.end(),v.begin(),v.end());}
            catch(...){if(!failure)failure=std::current_exception();}
        }
        if(failure)std::rethrow_exception(failure);
        if(result.size()!=m.out)throw std::runtime_error("parallel trunk output size");
        ++parallel_calls;parallel_bytes+=m.bytes;
        return result;
    }
};
struct ForwardProfile {
    using Clock=std::chrono::steady_clock;
    enum Stage{EMBED,PLE,HC_ATTN,GDN,QSA,HC_FFN,MOE,RESIDUAL,HC_HEAD,LOGITS,COMBINE_ATTN,COMBINE_FFN,COUNT};
    bool enabled=std::getenv("STRATA_Q4_PROFILE")&&std::string(std::getenv("STRATA_Q4_PROFILE"))=="1";
    bool split_residual=false;
    std::array<double,COUNT> seconds{};
    Clock::time_point last;
    void begin(){if(enabled)last=Clock::now();}
    void mark(Stage stage){if(enabled){auto now=Clock::now();seconds[stage]+=std::chrono::duration<double>(now-last).count();last=now;}}
    void report(size_t tokens)const{
        if(!enabled)return;
        const char* names[]={"embedding","ple","hc_attention","gdn","qsa","hc_ffn","moe","residual","hc_head","logits","combine_attn","combine_ffn"};
        double total=0;for(double v:seconds)total+=v;
        for(size_t i=0;i<(split_residual?COUNT:COMBINE_ATTN);++i)
            std::cout<<"PROFILE stage="<<names[i]<<" seconds="<<seconds[i]<<" ms_per_token="<<1000*seconds[i]/tokens<<" percent="<<(total?100*seconds[i]/total:0)<<'\n';
        std::cout<<"PROFILE_TOTAL tokens="<<tokens<<" seconds="<<total<<" tok_s="<<tokens/total<<std::endl;
    }
};
enum class ResidualMode { Default, Native, Verify };
struct Forward {
    ResidualMode residual_mode=ResidualMode::Default;
    size_t verified=0;
    std::vector<unsigned>* route_log=nullptr;
    Vec residual(const Vec& x,const Vec& block,const HcMix& mix,size_t layer,bool ffn){
        if(residual_mode==ResidualMode::Default)return combine(x,block,mix);
        auto y=hc_combine_exact(x,block,mix);
        if(residual_mode==ResidualMode::Verify){
            auto ref=combine(x,block,mix);
            if(y.size()!=ref.size())throw std::runtime_error("residual size mismatch");
            for(size_t j=0;j<y.size();++j){
                if(!std::isfinite(y[j])||std::memcmp(&y[j],&ref[j],sizeof(float))){
                    std::cerr<<"RESIDUAL_MISMATCH pos="<<pos<<" layer="<<layer<<" side="<<(ffn?"ffn":"attn")
                             <<" index="<<j<<" graph="<<std::hexfloat<<ref[j]<<" native="<<y[j]<<std::endl;
                    throw std::runtime_error("residual parity failed");
                }
            }
            ++verified;
        }
        return y;
    }
    const Resident& w; const GgufFile& g;
    float eps,scale,renorm;
    PleHashConfig cfg;PleHash hash;
    ForwardPleState ple;
    std::array<std::unique_ptr<ForwardGdnState>,L> gdn;
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
    std::array<std::unique_ptr<CudaGdnLayer>,L> gpu_gdn;
    bool gpu_state_only=false,gpu_projections_only=false;
    std::unique_ptr<CudaHeadProjection> gpu_head;
    std::unique_ptr<CudaHcBank> gpu_hc;
    bool register_gdn=false;
    size_t register_calls=0;
    std::unique_ptr<GdnCheck> gdn_check;
    bool direct=false,packed_gdn=false,packed_qsa=false;
    QsaPackStats qsa_stats{};
    std::array<unsigned,3> packed_calls{};
    HcHandoff link;
    std::unique_ptr<CudaQsaBank> gpu_qsa;
#endif
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
    std::unique_ptr<CudaExpertCache> gpu_experts;
    std::unique_ptr<MissShadow> shadow;
    std::vector<unsigned>* masks=nullptr;
    bool record_masks=false;
    std::vector<float> gpu_rows;
    bool resident_moe=false;
#endif
    std::array<ForwardQsaState,L> qsa;
    int32_t prev1=-1,prev2=-1;
    size_t pos=0;
    ForwardProfile profile;
    size_t head_threads;
    TrunkProjectionPool trunk_pool;
    Forward(const Resident& weights,const GgufFile& model,bool force_cpu=false,size_t threads=1,size_t trunk_threads=1,int expert_mib=-1,bool cuda_head=false,bool cuda_hc=false,bool cuda_qsa=false,bool cuda_moe=false,bool parallel_router=false):w(weights),g(model),
        eps(float(meta(g,"qwen4exp.attention.layer_norm_rms_epsilon").f)),
        scale(opt(g,"qwen4exp.expert_weights_scale")),renorm(opt(g,"qwen4exp.expert_weights_norm_eps")),
        cfg(hash_config(g)),hash(cfg),head_threads(threads),trunk_pool(trunk_threads) {
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
        size_t limit=30, used=0;
        const std::string mode=std::getenv("STRATA_Q4_CUDA_GDN_MODE")?std::getenv("STRATA_Q4_CUDA_GDN_MODE"):"FULL";
        if(mode!="FULL"&&mode!="STATE_ONLY"&&mode!="PROJECTIONS_ONLY")throw std::runtime_error("invalid GPU GDN mode");
        gpu_state_only=mode=="STATE_ONLY";
        gpu_projections_only=mode=="PROJECTIONS_ONLY";
        std::cout<<"CUDA_GDN_MODE="<<mode<<std::endl;
        if(const char* v=std::getenv("STRATA_Q4_CUDA_GDN_LAYERS")){
            size_t end=0;limit=std::stoul(v,&end);
            if(end!=std::strlen(v)||limit>30)throw std::runtime_error("invalid GDN GPU layer count");
        }
        if(force_cpu)limit=0;
        if(limit)cuda_gdn_initialize();
        for(size_t i=0;i<L;++i)if(i%4!=3){
            if(used<limit){
                using G=GdnWeights;G a;a.eps=eps;
                const auto p="blk."+std::to_string(i)+".";
                a.conv=w.small(p+"ssm_conv1d.weight",{G::K,G::C});
                a.dt=w.small(p+"ssm_dt.bias",{G::HV});a.a=w.small(p+"ssm_a",{G::HV});
                a.norm=w.small(p+"ssm_norm.weight",{G::D});
                auto view=[&](const char* name,size_t in,size_t out){
                    auto m=w.mat(p+name,in,out);
                    std::cout<<"CUDA_GDN_MATRIX "<<p+name<<" type="<<m.type<<std::endl;
                    return CudaGdnMatrixView{m.type,m.data,m.bytes,m.in,m.out};
                };
                if(gpu_state_only)
                    gpu_gdn[i]=std::make_unique<CudaGdnLayer>(a,CudaGdnMatrixView{},CudaGdnMatrixView{},CudaGdnMatrixView{},true);
                else
                    gpu_gdn[i]=std::make_unique<CudaGdnLayer>(a,
                        view("attn_qkv_gate.weight",N,G::C+G::V),
                        view("ssm_beta_alpha.weight",N,2*G::HV),
                        view("ssm_out.weight",G::V,N),false,gpu_projections_only);
                if(gpu_projections_only)gdn[i]=std::make_unique<ForwardGdnState>();
                ++used;
            }else gdn[i]=std::make_unique<ForwardGdnState>();
        }
        std::cout<<"CUDA_GDN_LAYERS="<<used<<"/30 (diagnostic)"<<std::endl;
        if(limit)cuda_gdn_report_memory();
#else
        (void)force_cpu;
        for(size_t i=0;i<L;++i)if(i%4!=3)gdn[i]=std::make_unique<ForwardGdnState>();
#endif
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
        if(!force_cpu&&expert_mib>=0)gpu_experts=std::make_unique<CudaExpertCache>(size_t(expert_mib));
        std::cout<<"CUDA_EXPERT_MODE="<<(gpu_experts?(expert_mib?"CACHE":"STAGING"):"CPU")<<std::endl;
#else
        if(expert_mib!=-1)throw std::runtime_error("CUDA expert build required");
#endif
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
        if(cuda_head){
            if(force_cpu||!limit)throw std::runtime_error("GPU head requires GPU GDN initialization");
            auto m=w.mat(g.find("output.weight")?"output.weight":"token_embd.weight",N,V);
            gpu_head=std::make_unique<CudaHeadProjection>(CudaGdnMatrixView{m.type,m.data,m.bytes,m.in,m.out});
        }
        std::cout<<"HEAD_DEVICE="<<(gpu_head?"CUDA":"CPU")<<std::endl;
        if(cuda_hc){
            if(!gpu_head)throw std::runtime_error("GPU HC requires GPU output head");
            std::vector<CudaHcWeights> weights;
            auto view=[](const DenseProjection& m){return CudaGdnMatrixView{m.type,m.data,m.bytes,m.in,m.out};};
            for(size_t i=0;i<L;++i)for(const char* role:{"hc_attn","hc_ffn"}){
                const auto p="blk."+std::to_string(i)+"."+role;
                weights.push_back({view(w.hc_mat(p+"_down_inject.weight",C,R+4)),
                                   view(w.hc_mat(p+"_up.weight",R,C)),
                                   w.small(p+"_norm.weight",{C})});
            }
            gpu_hc=std::make_unique<CudaHcBank>(weights,eps);
        }
        std::cout<<"TRUNK_HC_DEVICE="<<(gpu_hc?"CUDA":"CPU")<<std::endl;
        if(cuda_qsa){
            if(!gpu_hc)throw std::runtime_error("GPU QSA requires GPU trunk HC");
            using Q=QsaWeights;
            std::vector<CudaQsaWeights> weights;
            for(size_t i=3;i<L;i+=4){
                const auto p="blk."+std::to_string(i)+".";
                auto view=[&](const char* name,size_t in,size_t out){
                    auto m=w.mat(p+name,in,out);
                    std::cout<<"CUDA_QSA_MATRIX "<<p<<name<<" type="<<m.type<<std::endl;
                    return CudaGdnMatrixView{m.type,m.data,m.bytes,m.in,m.out};
                };
                weights.push_back({view("attn_q.weight",N,2*Q::H*Q::D),
                    view("attn_k.weight",N,Q::HK*Q::D),view("attn_v.weight",N,Q::HK*Q::D),
                    view("attn_output.weight",Q::H*Q::D,N),
                    w.small(p+"attn_q_norm.weight",{Q::D}),w.small(p+"attn_k_norm.weight",{Q::D})});
            }
            float qscale=opt(g,"qwen4exp.attention.scale");
            gpu_qsa=std::make_unique<CudaQsaBank>(weights,eps,float(meta(g,"qwen4exp.rope.freq_base").f),
                                                 qscale!=0?qscale:Q{}.scale);
        }
        std::cout<<"QSA_DEVICE="<<(gpu_qsa?"CUDA_SHORT_DENSE":"CPU")<<std::endl;
#else
        if(cuda_head||cuda_hc||cuda_qsa)throw std::runtime_error("GPU head/HC requires CUDA build");
#endif
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
        if(parallel_router&&!cuda_moe)throw std::runtime_error("parallel router requires resident MoE");
        if(cuda_moe){
            if(!gpu_experts||!cuda_qsa)throw std::runtime_error("resident MoE requires CUDA experts and QSA");
            std::vector<CudaResidentMoeWeights> weights;
            auto view=[](const DenseProjection& m){return CudaExpertMatrix{m.type,m.data,m.bytes,m.in,m.out};};
            for(size_t i=0;i<L;++i){
                const auto p="blk."+std::to_string(i)+".";
                weights.push_back({view(w.mat(p+"ffn_gate_inp.weight",N,E)),
                    view(w.mat(p+"ffn_gate_inp_shexp.weight",N,1)),
                    view(w.mat(p+"ffn_gate_shexp.weight",N,F)),
                    view(w.mat(p+"ffn_up_shexp.weight",N,F)),
                    view(w.mat(p+"ffn_down_shexp.weight",F,N))});
            }
            gpu_experts->enable_resident_moe(weights,parallel_router);
            resident_moe=true;
        }
        std::cout<<"MOE_DEVICE="<<(resident_moe?"CUDA_RESIDENT":"CPU_ROUTER_SHARED")<<std::endl;
#else
        if(cuda_moe||parallel_router)throw std::runtime_error("resident MoE requires CUDA expert build");
#endif
    }
    HcMix trunk_mix(size_t i,bool ffn,const std::string& p,const Vec& x){
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
        if(gpu_hc){
            HcMix r;r.has_inject=true;
            const size_t mixer=2*i+size_t(ffn);
            if(direct){
                if(link.data())throw std::logic_error("HC workspace still borrowed");
                link.begin(mixer,gpu_hc->step_device(mixer,x));
                return r;
            }
            auto v=gpu_hc->step(mixer,x);
            std::copy_n(v.data()+N,4,r.inject.data());
            v.resize(N);r.mixed=std::move(v);
            return r;
        }
#else
        (void)i;(void)ffn;
#endif
        return mix(w,p,x,eps,true);
    }
    Vec step(int32_t id,bool trace,Q4Trace& dump,int* winner=nullptr,bool verify_top=false) {
        if(id<0||id>=int32_t(V)||pos>=128)throw std::runtime_error("invalid token or short-context limit");
        profile.begin();
        auto& t=w.get("token_embd.weight",{N,V});
        if(t.info.type!=8)throw std::runtime_error("unexpected embedding");
        Vec emb(N);size_t stride=N/32*34;
        decode_embedding_row(8,t.data+size_t(id)*stride,stride,emb.data(),N);
        Vec x=hc_init(emb);
        dump.put(pos,"hc_init",x);
        profile.mark(ForwardProfile::EMBED);
        for(size_t i=0;i<L;++i) {
            std::string p="blk."+std::to_string(i)+".";
            auto proj=[&](const char* name,size_t in,size_t out,const Vec& a){return trunk_pool.project(w.mat(p+name,in,out),a);};
            auto small=[&](const char* name,std::vector<uint64_t> shape){return w.small(p+name,shape);};
            if(i==1) {
                using P=PleWeights;P a;a.eps=eps;
                auto& table=w.get("per_layer_token_embd.weight",{128,cfg.physical_rows});
                if(table.info.type!=20||table.bytes!=size_t(cfg.physical_rows)*72)throw std::runtime_error("unexpected PLE storage");
                auto raw=gather_ple(hash.rows(id,prev1,prev2),cfg.logical_rows,[&](uint32_t r,uint8_t* dst,size_t n){std::memcpy(dst,table.data+size_t(r)*72,n);});
                Vec e(raw.begin(),raw.end());
                dump.put(pos,"ple_embd",e);
                a.norm_key=small("ple_norm_key.weight",{C});a.norm_query=small("ple_norm_query.weight",{C});
                a.norm_conv=small("ple_norm_conv.weight",{C});a.conv=small("ple_conv1d.weight",{P::K,C});
                auto pr=ple.step(a,proj("ple_key.weight",N,C,e),proj("ple_value.weight",N,N,e),x);
                dump.put(pos,"ple_gate-1",pr.gate);
                dump.put(pos,"ple_gated_value-1",pr.gated);
                dump.put(pos,"ple_conv_out-1",pr.conv);
                x=std::move(pr.output);
                profile.mark(ForwardProfile::PLE);
            }
            auto att=trunk_mix(i,false,p+"hc_attn",x);Vec out;
            const std::string suffix="-"+std::to_string(i);
            dump.put(pos,"hc_mixed"+suffix,att.mixed);
            profile.mark(ForwardProfile::HC_ATTN);
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
            if(gpu_gdn[i]&&gpu_state_only){
                using G=GdnWeights;
                auto qkvz=proj("attn_qkv_gate.weight",N,G::C+G::V,att.mixed);
                auto ba=proj("ssm_beta_alpha.weight",N,2*G::HV,att.mixed);
                dump.put(pos,"linear_attn_qkvz"+suffix,qkvz);
                dump.put(pos,"beta_alpha"+suffix,ba);
                auto gated=gpu_gdn[i]->step_state(qkvz,ba);
                dump.put(pos,"final_output"+suffix,gated);
                out=proj("ssm_out.weight",G::V,N,gated);
                dump.put(pos,"linear_attn_out"+suffix,out);
            } else if(gpu_gdn[i]&&!gpu_projections_only){
                auto r=gpu_gdn[i]->step(att.mixed,dump.enabled(),link.data(),packed_gdn?&packed_calls:nullptr,register_gdn,gdn_check.get());
                if(register_gdn)++register_calls;
                if(direct)link.finish(2*i,r.output,att.inject);
                dump.put(pos,"linear_attn_qkvz"+suffix,r.qkvz);
                dump.put(pos,"beta_alpha"+suffix,r.ba);
                // GPU raw convolution is not exported by the shared kernels.
                dump.put(pos,"final_output"+suffix,r.gated);
                out=std::move(r.output);
                dump.put(pos,"linear_attn_out"+suffix,out);
            } else
#endif
            if(gdn[i]) {
                using G=GdnWeights;G a;a.eps=eps;
                a.conv=small("ssm_conv1d.weight",{G::K,G::C});a.dt=small("ssm_dt.bias",{G::HV});
                a.a=small("ssm_a",{G::HV});a.norm=small("ssm_norm.weight",{G::D});
                Vec qkvz,ba;
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
                if(gpu_gdn[i]&&gpu_projections_only){
                    auto r=gpu_gdn[i]->project_input(att.mixed);
                    qkvz=std::move(r.qkvz);ba=std::move(r.ba);
                }else
#endif
                {
                    qkvz=proj("attn_qkv_gate.weight",N,G::C+G::V,att.mixed);
                    ba=proj("ssm_beta_alpha.weight",N,2*G::HV,att.mixed);
                }
                dump.put(pos,"linear_attn_qkvz"+suffix,qkvz);
                dump.put(pos,"beta_alpha"+suffix,ba);
                auto r=gdn[i]->step(a,qkvz,ba);
                dump.put(pos,"conv_output_raw"+suffix,r.conv);
                dump.put(pos,"final_output"+suffix,r.gated);
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
                if(gpu_gdn[i]&&gpu_projections_only)out=gpu_gdn[i]->project_output(r.gated);
                else
#endif
                out=proj("ssm_out.weight",G::V,N,r.gated);
                dump.put(pos,"linear_attn_out"+suffix,out);
            }
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
            else if(gpu_qsa){
                auto r=gpu_qsa->step(i/4,pos,att.mixed,dump.enabled(),link.data(),packed_qsa?&qsa_stats:nullptr);
                if(direct)link.finish(2*i,r.output,att.inject);
                dump.put(pos,"Qcur"+suffix,r.q);
                dump.put(pos,"attn_pregate"+suffix,r.pregate);
                dump.put(pos,"attn_gated"+suffix,r.gated);
                out=std::move(r.output);
                dump.put(pos,"attn_output"+suffix,out);
            }
#endif
            else {
                using Q=QsaWeights;Q a;a.eps=eps;a.base=float(meta(g,"qwen4exp.rope.freq_base").f);
                if(float s=opt(g,"qwen4exp.attention.scale");s!=0)a.scale=s;
                a.q_norm=small("attn_q_norm.weight",{Q::D});a.k_norm=small("attn_k_norm.weight",{Q::D});
                a.iq_norm=small("indexer.q_norm.weight",{Q::I});a.ik_norm=small("indexer.k_norm.weight",{Q::I});
                qsa[i].append(a,proj("attn_k.weight",N,Q::HK*Q::D,att.mixed),
                    proj("attn_v.weight",N,Q::HK*Q::D,att.mixed),proj("indexer.k_proj.weight",N,Q::I,att.mixed));
                auto q=proj("attn_q.weight",N,2*Q::H*Q::D,att.mixed);
                auto iq=proj("indexer.q_proj.weight",N,Q::IH*Q::I,att.mixed);
#ifdef STRATA_Q4_LLAMA_QSA_GRAPH
                // Match the reference's padded KV geometry. Padding is masked,
                // not additional logical history. Retain the dense-only limit.
                auto r=qsa[i].query_batched(a,q,iq,256,true);
#else
                auto r=qsa[i].query(a,q,iq);
#endif
                dump.put(pos,"Qcur"+suffix,r.q);
                dump.put(pos,"attn_pregate"+suffix,r.pregate);
                dump.put(pos,"attn_gated"+suffix,r.gated);
                out=proj("attn_output.weight",Q::H*Q::D,N,r.gated);
                dump.put(pos,"attn_output"+suffix,out);
            }
            profile.mark(i%4==3?ForwardProfile::QSA:ForwardProfile::GDN);
            x=residual(x,out,att,i,false);
            if(profile.split_residual)profile.mark(ForwardProfile::COMBINE_ATTN);
            auto f=trunk_mix(i,true,p+"hc_ffn",x);
            dump.put(pos,"hc_mixed"+suffix,f.mixed);
            profile.mark(ForwardProfile::HC_FFN);
            MoeExpert shared{w.mat(p+"ffn_gate_shexp.weight",N,F),w.mat(p+"ffn_up_shexp.weight",N,F),
                w.mat(p+"ffn_down_shexp.weight",F,N)};
            auto lookup=[&](size_t e){return MoeExpert{w.expert(p+"ffn_gate_exps.weight",N,F,e),
                w.expert(p+"ffn_up_exps.weight",N,F,e),w.expert(p+"ffn_down_exps.weight",F,N,e)};};
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
            auto m=[&]{
                if(gpu_experts){
                    const auto router=w.mat(p+"ffn_gate_inp.weight",N,E);
                    const auto shared_gate=w.mat(p+"ffn_gate_inp_shexp.weight",N,1);
                    MoeResult r;
                    if(resident_moe){
                        auto route=gpu_experts->route(unsigned(i),f.mixed,scale,renorm,link.data());
                        if(route_log)route_log->insert(route_log->end(),route.ids.begin(),route.ids.end());
                        r.route.ids.assign(route.ids.begin(),route.ids.end());
                        r.route.probs=std::move(route.probs);
                    }else r.route=moe_route_graph(router,f.mixed,8,scale,renorm);
                    std::vector<CudaExpertView> batch;
                    auto view=[](const DenseProjection& a){return CudaExpertMatrix{a.type,a.data,a.bytes,a.in,a.out};};
                    for(auto id:r.route.ids){
                        auto e=lookup(id);batch.push_back({unsigned(id),view(e.gate),view(e.up),view(e.down)});
                    }
                    if(resident_moe){
                        const float limit=opt(g,"qwen4exp.swiglu_clamp_exp",i);
                        const unsigned expected=masks&&!record_masks?masks->at(pos*L+i):0;
                        if(shadow&&expected)shadow->submit(expected,batch,f.mixed,limit);
                        r.output=gpu_experts->finish(unsigned(i),batch,limit,opt(g,"qwen4exp.swiglu_clamp_shexp",i));
                        if(direct)link.finish(2*i+1,r.output,f.inject);
                        if(shadow&&expected)shadow->join();
                        if(masks){
                            const unsigned actual=gpu_experts->last_miss_mask();
                            if(record_masks)masks->push_back(actual);
                            else if(expected!=actual)throw std::runtime_error("shadow cache decision changed");
                        }
                        if(shadow&&expected){
                            auto t=std::chrono::steady_clock::now();
                            gpu_experts->read_routed(gpu_rows);
                            shadow->read_ms+=MissShadow::ms(t);
                            shadow->compare(gpu_rows,pos,unsigned(i));
                            t=std::chrono::steady_clock::now();
                            gpu_experts->upload_shadow(shadow->rows);
                            shadow->copy_ms+=MissShadow::ms(t);
                        }
                        return r;
                    }
                    auto outputs=gpu_experts->step(unsigned(i),batch,f.mixed,opt(g,"qwen4exp.swiglu_clamp_exp",i));
                    for(auto& output:outputs){MoeExpertResult e;e.output=std::move(output);r.experts.push_back(std::move(e));}
                    r.shared=moe_expert_graph(shared,f.mixed,opt(g,"qwen4exp.swiglu_clamp_shexp",i));
                    return moe_finish_graph(std::move(r),shared_gate,f.mixed,8);
                }
                return moe_forward_graph(w.mat(p+"ffn_gate_inp.weight",N,E),w.mat(p+"ffn_gate_inp_shexp.weight",N,1),
                    shared,lookup,f.mixed,8,scale,renorm,opt(g,"qwen4exp.swiglu_clamp_exp",i),opt(g,"qwen4exp.swiglu_clamp_shexp",i));
            }();
#else
#ifdef STRATA_Q4_LLAMA_MOE_GRAPH
            auto m=moe_forward_graph(w.mat(p+"ffn_gate_inp.weight",N,E),w.mat(p+"ffn_gate_inp_shexp.weight",N,1),
#else
            auto m=moe_forward(w.mat(p+"ffn_gate_inp.weight",N,E),w.mat(p+"ffn_gate_inp_shexp.weight",N,1),
#endif
                shared,lookup,f.mixed,8,scale,renorm,opt(g,"qwen4exp.swiglu_clamp_exp",i),opt(g,"qwen4exp.swiglu_clamp_shexp",i));
#endif
            dump.put(pos,"ffn_moe_probs"+suffix,m.route.probs);
            dump.put(pos,"ffn_moe_topk"+suffix,Vec(m.route.ids.begin(),m.route.ids.end()));
            dump.put(pos,"ffn_out"+suffix,m.output);
            profile.mark(ForwardProfile::MOE);
            x=residual(x,m.output,f,i,true);
            if(profile.split_residual)profile.mark(ForwardProfile::COMBINE_FFN);
            dump.put(pos,"l_last"+suffix,x);
            double ss=0;for(float v:x){if(!std::isfinite(v))throw std::runtime_error("nonfinite residual "+p);ss+=double(v)*v;}
            if(trace)std::cout<<"LAYER "<<i<<" rms="<<std::sqrt(ss/x.size())<<std::endl;
            profile.mark(ForwardProfile::RESIDUAL);
        }
        auto f=mix(w,"output_hc",x,eps,false);
        dump.put(pos,"result_norm",f.mixed);
        profile.mark(ForwardProfile::HC_HEAD);
        Vec logits;
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
        if(gpu_head)logits=gpu_head->step(f.mixed,winner,verify_top);
        else
#endif
        logits=project_head(w.mat(g.find("output.weight")?"output.weight":"token_embd.weight",N,V),f.mixed,head_threads);
        profile.mark(ForwardProfile::LOGITS);
        prev2=prev1;prev1=id;++pos;return logits;
    }
};
int main(int argc,char** argv) {
    try {
        if(argc<4||argc>131)throw std::runtime_error("usage: q4-forward MODEL OUTPUT.f32 TOKEN [TOKEN ...]");
        std::vector<int32_t> ids;for(int i=3;i<argc;++i){size_t end=0;long v=std::stol(argv[i],&end);if(end!=std::strlen(argv[i])||v<0||v>=long(V))throw std::runtime_error("bad token");ids.push_back(int32_t(v));}
        if(std::ifstream(argv[2],std::ios::binary).good())throw std::runtime_error("output already exists; choose a fresh path");
        GgufFile g(argv[1]);
        if(meta(g,"general.architecture").s!="qwen4exp"||meta(g,"qwen4exp.embedding_length").u!=N||
           meta(g,"qwen4exp.block_count").u!=41||meta(g,"qwen4exp.expert_count").u!=E||
           meta(g,"qwen4exp.expert_used_count").u!=8||opt(g,"qwen4exp.expert_group_count")>1||
           meta(g,"qwen4exp.rope.dimension_count").u!=64||meta(g,"qwen4exp.attention.indexer.top_k").u!=2048||
           meta(g,"qwen4exp.ple.ngram_size").u!=3||meta(g,"qwen4exp.ple.heads_per_ngram").u!=8||
           meta(g,"qwen4exp.ple.conv_kernel").u!=4||g.find("per_layer_token_embd.scale"))
            throw std::runtime_error("unsupported model contract");
        // Opt-in free-running continuation. Keep the existing fixed-token
        // path unchanged and never bypass the short-context diagnostic limit.
        size_t greedy_tokens=0;
        std::vector<int32_t> stop_ids;
        if(const char* v=std::getenv("STRATA_Q4_GREEDY_TOKENS")){
            size_t end=0;greedy_tokens=std::stoul(v,&end);
            if(end!=std::strlen(v)||greedy_tokens<1||greedy_tokens>128-ids.size())
                throw std::runtime_error("greedy budget must be positive and prompt+budget <= 128");
            for(const char* k:{"tokenizer.ggml.eos_token_id","tokenizer.ggml.eot_token_id","tokenizer.ggml.eom_token_id"}){
                if(auto* m=g.get(k);m&&(m->type==MetaType::U32||m->type==MetaType::I32)&&m->u<V)stop_ids.push_back(int32_t(m->u));
            }
            if(stop_ids.empty())throw std::runtime_error("missing generation stop metadata");
            std::cout<<"GREEDY_BUDGET="<<greedy_tokens<<" prompt_tokens="<<ids.size()<<" stop_ids=";
            for(auto id:stop_ids)std::cout<<id<<",";
            std::cout<<std::endl;
        }
        std::array<uint32_t,4> sections{};arr(g,"qwen4exp.rope.dimension_sections",sections);
        if(sections!=std::array<uint32_t,4>{11,11,10,0})throw std::runtime_error("unexpected rotary sections");
        const auto& recurrent=meta(g,"qwen4exp.attention.recurrent_layers");
        const auto& ratios=meta(g,"qwen4exp.attention.compress_ratios");
        if(recurrent.items.size()!=41||ratios.items.size()!=41)throw std::runtime_error("invalid layer metadata");
        for(size_t i=0;i<41;++i) {
            const bool rec=i<L&&i%4!=3;
            if(recurrent.items[i].u!=uint64_t(rec)||ratios.items[i].u!=(rec?0u:4u))
                throw std::runtime_error("unexpected layer schedule");
        }
        const auto& ple_layers=meta(g,"qwen4exp.ple.layers");
        if(ple_layers.items.size()!=1||ple_layers.items[0].u!=1)throw std::runtime_error("unexpected PLE layer");
        #ifdef STRATA_Q4_LLAMA_DOT
        ggml_cpu_init();
        std::cout<<"PROJECTION_MODE=GGML_CPU_DOT_DIAGNOSTIC"<<std::endl;
#else
        std::cout<<"PROJECTION_MODE=NATIVE_F32"<<std::endl;
#endif
#ifdef STRATA_Q4_LLAMA_HC_GRAPH
        std::cout<<"HC_MODE=GGML_GRAPH_DIAGNOSTIC"<<std::endl;
#else
        std::cout<<"HC_MODE=NATIVE_SCALAR"<<std::endl;
#endif
#ifdef STRATA_Q4_LLAMA_STATE_GRAPH
        std::cout<<"STATE_MODE=GGML_GRAPH_DIAGNOSTIC"<<std::endl;
#else
        std::cout<<"STATE_MODE=NATIVE_SCALAR"<<std::endl;
#endif
#ifdef STRATA_Q4_LLAMA_MOE_GRAPH
        std::cout<<"MOE_MODE=GGML_GRAPH_DIAGNOSTIC"<<std::endl;
#else
        std::cout<<"MOE_MODE=NATIVE_SCALAR"<<std::endl;
#endif
#ifdef STRATA_Q4_LLAMA_QSA_GRAPH
        std::cout<<"QSA_MODE=GGML_GRAPH_SHORT_DENSE_PAD256_FUSED_DIAGNOSTIC"<<std::endl;
#else
        std::cout<<"QSA_MODE=NATIVE_SCALAR"<<std::endl;
#endif
        const std::string policy=std::getenv("STRATA_Q4_HC_PRECISION")?std::getenv("STRATA_Q4_HC_PRECISION"):"Q8";
        if(policy!="Q8"&&policy!="BOTH_F32")throw std::runtime_error("unknown HC precision policy");
#ifndef STRATA_Q4_LLAMA_HC_GRAPH
        if(policy!="Q8")throw std::runtime_error("F32 HC requires the HC graph diagnostic");
#endif
        const char* paired=std::getenv("STRATA_Q4_PAIRED_CPU_OUTPUT");
#ifndef STRATA_Q4_CUDA_GDN_CHAIN
        if(paired)throw std::runtime_error("paired run requires CUDA GDN build");
#endif
        if(paired&&(!*paired||std::string(paired)==argv[2]||std::ifstream(paired,std::ios::binary).good()))
            throw std::runtime_error("invalid or existing paired CPU output");
        size_t head_threads=1;
        if(const char* v=std::getenv("STRATA_Q4_HEAD_THREADS")){
            size_t end=0;head_threads=std::stoul(v,&end);
            if(end!=std::strlen(v)||head_threads<1||head_threads>32)throw std::runtime_error("head threads must be 1..32");
        }
        const char* serial=std::getenv("STRATA_Q4_SERIAL_HEAD_OUTPUT");
        if(serial&&(!*serial||paired||head_threads==1||std::string(serial)==argv[2]||std::ifstream(serial,std::ios::binary).good()))
            throw std::runtime_error("invalid or existing serial head output");
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
        if(serial)throw std::runtime_error("serial head comparison requires CPU-only build");
#endif
        const std::string access=std::getenv("STRATA_Q4_WEIGHT_ACCESS")?std::getenv("STRATA_Q4_WEIGHT_ACCESS"):"COPY";
        if(access!="COPY"&&access!="BORROW")throw std::runtime_error("invalid weight access mode");
        const char* copy=std::getenv("STRATA_Q4_COPY_WEIGHTS_OUTPUT");
        if(copy&&(!*copy||access!="BORROW"||serial||paired||std::string(copy)==argv[2]||std::ifstream(copy,std::ios::binary).good()))
            throw std::runtime_error("invalid or existing copy weights output");
#if !defined(STRATA_Q4_LLAMA_HC_GRAPH) || !defined(STRATA_Q4_LLAMA_MOE_GRAPH)
        if(copy||access!="COPY")throw std::runtime_error("borrow weights require HC/MoE CPU graph build");
#endif
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
        if(copy)throw std::runtime_error("copy/borrow comparison requires CPU-only build");
#endif
        size_t trunk_threads=1;
        if(const char* v=std::getenv("STRATA_Q4_TRUNK_THREADS")){
            size_t end=0;trunk_threads=std::stoul(v,&end);
            if(end!=std::strlen(v)||trunk_threads<1||trunk_threads>32)throw std::runtime_error("trunk threads must be 1..32");
        }
        const char* trunk_serial=std::getenv("STRATA_Q4_SERIAL_TRUNK_OUTPUT");
        if(trunk_serial&&(!*trunk_serial||trunk_threads==1||serial||paired||copy||std::string(trunk_serial)==argv[2]||std::ifstream(trunk_serial,std::ios::binary).good()))
            throw std::runtime_error("invalid or existing serial trunk output");
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
        if(trunk_serial)throw std::runtime_error("serial/parallel trunk comparison requires CPU-only build");
#endif
        const std::string graph_mode=std::getenv("STRATA_Q4_GRAPH_POOL")?std::getenv("STRATA_Q4_GRAPH_POOL"):"0";
        if(graph_mode!="0"&&graph_mode!="1")throw std::runtime_error("graph pool must be 0 or 1");
        const char* ephemeral=std::getenv("STRATA_Q4_EPHEMERAL_GRAPH_OUTPUT");
        if(ephemeral&&(!*ephemeral||graph_mode!="1"||serial||paired||copy||trunk_serial||std::string(ephemeral)==argv[2]||std::ifstream(ephemeral,std::ios::binary).good()))
            throw std::runtime_error("invalid or existing ephemeral graph output");
#if !defined(STRATA_Q4_PERSISTENT_GRAPH_POOL) || !defined(STRATA_Q4_LLAMA_HC_GRAPH) || defined(STRATA_Q4_CUDA_GDN_CHAIN)
        if(ephemeral||graph_mode!="0")throw std::runtime_error("persistent graph comparison requires CPU graph pool build");
#endif
        int expert_mib=-1;
        const char* gdn_control=nullptr;
        const char* staging_control=nullptr;
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
        if(const char* v=std::getenv("STRATA_Q4_EXPERT_CACHE_MIB")){
            size_t end=0;long n=std::stol(v,&end);
            if(end!=std::strlen(v)||n<0||n>2048)throw std::runtime_error("invalid expert budget");
            expert_mib=int(n);
        }
        gdn_control=std::getenv("STRATA_Q4_PAIRED_GDN_OUTPUT");
        staging_control=std::getenv("STRATA_Q4_PAIRED_STAGING_OUTPUT");
        for(auto path:{gdn_control,staging_control})if(path&&(!*path||expert_mib<=0||serial||copy||trunk_serial||ephemeral||
                 (paired&&std::string(path)==paired)||std::string(path)==argv[2]||std::ifstream(path,std::ios::binary).good()))throw std::runtime_error("invalid expert control output");
        if(gdn_control&&staging_control&&std::string(gdn_control)==staging_control)throw std::runtime_error("duplicate control output");
#endif
        const char* head_control=std::getenv("STRATA_Q4_PAIRED_HEAD_OUTPUT");
        if(head_control&&(!*head_control||expert_mib<=0||greedy_tokens||paired||serial||copy||trunk_serial||ephemeral||
                          gdn_control||staging_control||std::string(head_control)==argv[2]||
                          std::ifstream(head_control,std::ios::binary).good()))
            throw std::runtime_error("GPU head comparison requires a fresh fixed-token paired cache run");
#if !defined(STRATA_Q4_CUDA_GDN_CHAIN) || !defined(STRATA_Q4_CUDA_EXPERT_CACHE)
        if(head_control)throw std::runtime_error("GPU head comparison requires CUDA GDN/expert build");
#endif
        const char* hc_control=std::getenv("STRATA_Q4_PAIRED_HC_OUTPUT");
        if(hc_control&&(!*hc_control||expert_mib<=0||greedy_tokens||policy!="Q8"||paired||serial||copy||trunk_serial||
                        ephemeral||gdn_control||staging_control||head_control||std::string(hc_control)==argv[2]||
                        std::ifstream(hc_control,std::ios::binary).good()))
            throw std::runtime_error("GPU HC comparison requires fresh fixed-token paired cache run with Q8 HC");
#if !defined(STRATA_Q4_CUDA_GDN_CHAIN) || !defined(STRATA_Q4_CUDA_EXPERT_CACHE)
        if(hc_control)throw std::runtime_error("GPU HC comparison requires CUDA GDN/expert build");
#endif
        const char* qsa_control=std::getenv("STRATA_Q4_PAIRED_QSA_OUTPUT");
        if(qsa_control&&(!*qsa_control||expert_mib<=0||greedy_tokens||policy!="Q8"||paired||serial||copy||trunk_serial||
                         ephemeral||gdn_control||staging_control||head_control||hc_control||std::string(qsa_control)==argv[2]||
                         std::ifstream(qsa_control,std::ios::binary).good()))
            throw std::runtime_error("GPU QSA comparison requires fresh fixed-token paired cache run with Q8 HC");
#if !defined(STRATA_Q4_CUDA_GDN_CHAIN) || !defined(STRATA_Q4_CUDA_EXPERT_CACHE)
        if(qsa_control)throw std::runtime_error("GPU QSA comparison requires CUDA GDN/expert build");
#endif
        const char* moe_control=std::getenv("STRATA_Q4_PAIRED_MOE_OUTPUT");
        if(moe_control&&(!*moe_control||expert_mib<=0||greedy_tokens||policy!="Q8"||paired||serial||copy||trunk_serial||
                         ephemeral||gdn_control||staging_control||head_control||hc_control||qsa_control||std::string(moe_control)==argv[2]||
                         std::ifstream(moe_control,std::ios::binary).good()))
            throw std::runtime_error("resident MoE comparison requires fresh fixed-token paired cache run");
#if !defined(STRATA_Q4_CUDA_GDN_CHAIN) || !defined(STRATA_Q4_CUDA_EXPERT_CACHE)
        if(moe_control)throw std::runtime_error("resident MoE requires CUDA GDN/expert build");
#endif
        const char* mode=std::getenv("STRATA_Q4_RESIDUAL");
        const bool sweep=mode&&std::string(mode)=="SWEEP";
        const bool wave3=mode&&std::string(mode)=="WAVE3";
        const bool gdnreg=mode&&std::string(mode)=="GDNREG";
        const bool top1=gdnreg||(mode&&std::string(mode)=="TOP1");
        const bool single=top1||wave3||sweep||(mode&&std::string(mode)=="SINGLECOPY");
        const bool decode=single||(mode&&std::string(mode)=="DECODE");
        if(decode&&(ids.size()!=32||greedy_tokens!=96))
            throw std::runtime_error("DECODE requires 32 prompt IDs and 96 greedy tokens");
        const char* router_control=std::getenv("STRATA_Q4_PAIRED_ROUTER_OUTPUT");
        if(router_control&&(!*router_control||expert_mib<=0||(greedy_tokens&&!decode)||policy!="Q8"||paired||serial||copy||trunk_serial||
                         ephemeral||gdn_control||staging_control||head_control||hc_control||qsa_control||moe_control||
                         std::string(router_control)==argv[2]||std::ifstream(router_control,std::ios::binary).good()))
            throw std::runtime_error("parallel router comparison requires fresh fixed-token paired cache run");
#if !defined(STRATA_Q4_CUDA_GDN_CHAIN) || !defined(STRATA_Q4_CUDA_EXPERT_CACHE)
        if(router_control)throw std::runtime_error("parallel router requires CUDA GDN/expert build");
#endif
        const bool shadow_mode=mode&&std::string(mode)=="SHADOW";
        const bool iqpack=decode||(mode&&std::string(mode)=="IQPACK");
        const bool qsapack=iqpack||(mode&&std::string(mode)=="QSAPACK");
        const bool kpack_mode=qsapack||(mode&&std::string(mode)=="KPACK");
        const bool sharedplanes=kpack_mode||(mode&&std::string(mode)=="SHAREDPLANES");
        const bool hcplanes=sharedplanes||(mode&&std::string(mode)=="HCPLANES");
        const bool planes_mode=hcplanes||(mode&&std::string(mode)=="PLANES");
        const bool decay_mode=planes_mode||(mode&&std::string(mode)=="DECAY");
        const bool direct_mode=decay_mode||(mode&&std::string(mode)=="DIRECT");
        const bool shared_first=direct_mode||(mode&&std::string(mode)=="SHARED");
        const bool batch=shared_first||(mode&&std::string(mode)=="BATCH");
        const bool grouped=batch||(mode&&std::string(mode)=="GROUPED");
        const bool overlap=grouped||(mode&&std::string(mode)=="OVERLAP");
        const bool pin_mode=overlap||(mode&&std::string(mode)=="PIN");
        const bool breakdown=pin_mode||shadow_mode||(mode&&std::string(mode)=="MOE");
        std::vector<unsigned> miss_masks;
        unsigned workers=5;
        if(shadow_mode){
            if(const auto* v=std::getenv("STRATA_Q4_SHADOW_WORKERS")){
                if(std::strlen(v)!=1||*v<'1'||*v>'8')throw std::runtime_error("shadow workers must be 1..8");
                workers=unsigned(*v-'0');
            }
        }
        (void)workers;
        const bool ab=breakdown||(mode&&std::string(mode)=="ABBA");
        std::vector<unsigned> reference_routes;
        if(mode&&!ab&&std::string(mode)!="NATIVE")throw std::runtime_error("expected STRATA_Q4_RESIDUAL=NATIVE, ABBA, MOE, PIN, OVERLAP, GROUPED, BATCH, SHARED, DIRECT, DECAY, PLANES, HCPLANES, SHAREDPLANES, KPACK, QSAPACK, IQPACK, DECODE, SINGLECOPY, SWEEP or SHADOW");
        if(ab&&!router_control)throw std::runtime_error("ABBA requires a paired router output");
#ifndef STRATA_Q4_LLAMA_HC_GRAPH
        if(ab)throw std::runtime_error("ABBA requires the GGML HC reference");
#endif
        std::cout<<"HC_PRECISION="<<policy<<std::endl;
        Resident r(g,policy=="BOTH_F32",pin_mode,single);
        std::array<size_t,L> payloads{};
        if(grouped&&(batch||std::getenv("STRATA_Q4_EXPORT_ROUTES"))){
            for(size_t layer=0;layer<L;++layer){
                const auto p="blk."+std::to_string(layer)+".";
                payloads[layer]=r.expert(p+"ffn_gate_exps.weight",N,F,0).bytes+
                    r.expert(p+"ffn_up_exps.weight",N,F,0).bytes+
                    r.expert(p+"ffn_down_exps.weight",F,N,0).bytes;
            }
        }
        CacheSweep budgets{expert_mib,expert_mib};
        auto run=[&](const char* path,bool force_cpu,size_t threads,bool borrow=false,size_t trunk=1,bool graph_pool=false,int cache_mib=-1,bool cuda_head=false,bool cuda_hc=false,bool cuda_qsa=false,bool cuda_moe=false,bool parallel_router=false,ResidualMode residual=ResidualMode::Default,bool timed=false){
            std::cout<<"FORWARD_RUN_BEGIN output="<<path<<" force_cpu="<<force_cpu<<std::endl;
            std::cout<<"HEAD_THREADS="<<threads<<std::endl;
            std::cout<<"TRUNK_THREADS="<<trunk<<std::endl;
            std::cout<<"GRAPH_POOL="<<(graph_pool?"PERSISTENT":"EPHEMERAL")<<std::endl;
#ifdef STRATA_Q4_PERSISTENT_GRAPH_POOL
            hc_graph_detail::GraphExecutor graph_executor(graph_pool);
#endif
#if defined(STRATA_Q4_LLAMA_HC_GRAPH) || defined(STRATA_Q4_LLAMA_MOE_GRAPH)
            hc_graph_detail::weight_access={};
            hc_graph_detail::weight_access.borrow=borrow;
#else
            (void)borrow;
#endif
            std::cout<<"WEIGHT_ACCESS="<<(borrow?"BORROW":"COPY")<<std::endl;
            Q4Trace dump(path);Forward f(r,g,force_cpu,threads,trunk,cache_mib,cuda_head,cuda_hc,cuda_qsa,cuda_moe,parallel_router);
            std::vector<unsigned> routes;
            if(breakdown){
                if(pin_mode){
                    const bool pinned=overlap||timed;
                    if(overlap)std::cout<<"OVERLAP_ENABLED="<<int(grouped||timed)<<std::endl;
                    if(grouped)std::cout<<"GROUPED_ENABLED="<<int(batch||timed)<<std::endl;
                    if(batch)std::cout<<"BATCH_CACHE_ENABLED="<<int(shared_first||timed)<<std::endl;
                    if(shared_first)std::cout<<"EARLY_SHARED_ENABLED="<<int(direct_mode||timed)<<std::endl;
                    std::cout<<"PINNED_EXPERTS tensors="<<(pinned?120:0)
                             <<" bytes="<<(pinned?routed_bytes:0)<<std::endl;
                    std::ifstream mem("/proc/meminfo");
                    std::string line;
                    while(std::getline(mem,line))
                        if(line.rfind("MemAvailable:",0)==0||line.rfind("SwapFree:",0)==0)
                            std::cout<<"PIN_RAM "<<line<<std::endl;
                }
                routes.reserve(ids.size()*40*8);
                f.route_log=&routes;
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
                if(overlap&&(grouped||timed))f.gpu_experts->enable_overlap(grouped&&(batch||timed));
                if(batch&&(shared_first||timed))f.gpu_experts->enable_batch_cache(payloads,shared_first&&(direct_mode||timed),decay_mode&&(planes_mode||timed));
                if(direct_mode){
                    if(dump.enabled()||!f.gpu_hc||!f.gpu_qsa||!f.resident_moe||f.gpu_state_only||f.gpu_projections_only)
                        throw std::runtime_error("DIRECT requires full untraced CUDA trunk");
                    for(size_t i=0;i<L;++i)if(i%4!=3&&!f.gpu_gdn[i])
                        throw std::runtime_error("DIRECT requires all GDN layers");
                    f.direct=decay_mode||timed;
                    if(decay_mode)std::cout<<"CACHE_DECAY4="<<int(planes_mode||timed)<<std::endl;
                    if(planes_mode){
                        if(!f.gpu_head)throw std::runtime_error("PLANES requires CUDA head");
                        auto start=std::chrono::steady_clock::now();
                        if(hcplanes||timed)f.gpu_head->enable_planes();
                        double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                        std::cout<<"HEAD_PLANES enabled="<<int(hcplanes||timed)<<" setup_ms="<<((hcplanes||timed)?ms:0)<<std::endl;
                        if(hcplanes){
                            start=std::chrono::steady_clock::now();
                            if(sharedplanes||timed)f.gpu_hc->enable_planes();
                            ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                            std::cout<<"HC_PLANES matrices="<<((sharedplanes||timed)?160:0)<<" setup_ms="<<((sharedplanes||timed)?ms:0)<<std::endl;
                            if(sharedplanes){
                                start=std::chrono::steady_clock::now();
                                if(kpack_mode||timed)f.gpu_experts->enable_shared_planes();
                                ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
                                std::cout<<"SHARED_PLANES matrices="<<((kpack_mode||timed)?120:0)<<" setup_ms="<<((kpack_mode||timed)?ms:0)<<std::endl;
                                f.packed_gdn=kpack_mode&&(qsapack||timed);
                                f.packed_qsa=qsapack&&(iqpack||timed);
                                if(iqpack&&(single||timed))f.gpu_experts->enable_iqpack();
                                if(single&&(top1||wave3||sweep||timed))f.gpu_experts->enable_single_copy(wave3&&timed);
                            }
                        }
                    }
                }
                if(shadow_mode){
                    f.masks=&miss_masks;
                    f.record_masks=residual==ResidualMode::Verify;
                    if(timed){
                        f.shadow=std::make_unique<MissShadow>(workers);
                        f.gpu_experts->prepare_shadow_upload();
                    }
                }else if(timed&&!pin_mode)f.gpu_experts->enable_moe_timing();
#endif
                std::cout<<"MOE_EVENTS="<<int(timed&&!shadow_mode&&!pin_mode)<<std::endl;
            }
            f.profile.split_residual=mode!=nullptr;
            f.residual_mode=ab?residual:(mode?ResidualMode::Native:ResidualMode::Default);
            if(mode)std::cout<<"RESIDUAL_MODE="<<(f.residual_mode==ResidualMode::Verify?"VERIFY":
                f.residual_mode==ResidualMode::Native?"NATIVE":"GRAPH")<<std::endl;
            double step_time=0,write_time=0,argmax_time=0;
            std::ofstream out;
            if(!decode){
                out.open(path,std::ios::binary|std::ios::trunc);
                if(!out)throw std::runtime_error("cannot open logits file");
            }else std::cout<<"DECODE_LOGITS_OUTPUT=OFF"<<std::endl;
            const bool verify_top=top1&&residual==ResidualMode::Verify;
            const bool compact=top1&&(gdnreg||timed||verify_top);
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
            if(gdnreg){
                f.register_gdn=timed||verify_top;
                if(verify_top)f.gdn_check=std::make_unique<GdnCheck>();
            }
#endif
            size_t evaluated=0;
            auto evaluate=[&](int32_t id){
                const size_t i=evaluated++;
                auto start=std::chrono::steady_clock::now();
                int winner=-1;
                auto logits=f.step(id,i==0,dump,compact?&winner:nullptr,verify_top);
                if(compact&&(winner<0||winner>=int(V)||logits.size()!=1))
                    throw std::runtime_error("missing CUDA top1");
                if(greedy_tokens)for(float v:logits)if(!std::isfinite(v))throw std::runtime_error("nonfinite greedy logit");
                const auto returned=mode?ForwardProfile::Clock::now():start;
                if(!decode){
                    out.write(reinterpret_cast<const char*>(logits.data()),logits.size()*sizeof(float));
                    if(!out)throw std::runtime_error("cannot write logits");
                }
                const auto written=mode?ForwardProfile::Clock::now():start;
                size_t best=compact?size_t(winner):std::max_element(logits.begin(),logits.end())-logits.begin();
                if(mode){
                    step_time+=std::chrono::duration<double>(returned-start).count();
                    if(!decode)write_time+=std::chrono::duration<double>(written-returned).count();
                    argmax_time+=std::chrono::duration<double>(ForwardProfile::Clock::now()-written).count();
                }
                std::cout<<"TOKEN pos="<<i<<" id="<<id<<" argmax="<<best<<" logit="<<logits[compact?0:best]
                  <<" seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<std::endl;
                return int32_t(best);
            };
            using Clock=std::chrono::steady_clock;
            const auto prefill_start=Clock::now();
            int32_t best=-1;
            for(auto id:ids)best=evaluate(id);
            const auto prefill_end=Clock::now();
            if(greedy_tokens){
                std::string generated_path=std::string(path)+".generated.ids";
                if(std::ifstream(generated_path).good())throw std::runtime_error("generated IDs already exist");
                std::ofstream generated(generated_path);
                if(!generated)throw std::runtime_error("cannot open generated IDs");
                size_t emitted=0;
                bool stopped=false;
                const auto decode_start=Clock::now();
                while(emitted<greedy_tokens){
                    generated<<best<<'\n';
                    if(!generated)throw std::runtime_error("cannot write generated IDs");
                    std::cout<<"GREEDY_TOKEN index="<<emitted<<" id="<<best<<std::endl;
                    ++emitted;
                    stopped=std::find(stop_ids.begin(),stop_ids.end(),best)!=stop_ids.end();
                    if(stopped||emitted==greedy_tokens)break;
                    best=evaluate(best);
                }
                const double decode_s=std::chrono::duration<double>(Clock::now()-decode_start).count();
                const size_t decode_steps=evaluated-ids.size();
                generated.close();if(!generated)throw std::runtime_error("generated IDs close failed");
                std::cout<<"GREEDY_TOTAL prompt_tokens="<<ids.size()<<" generated="<<emitted
                         <<" decode_steps="<<decode_steps<<" prefill_seconds="<<std::chrono::duration<double>(prefill_end-prefill_start).count()
                         <<" decode_seconds="<<decode_s<<" decode_tok_s="<<(decode_steps&&decode_s>0?decode_steps/decode_s:0)
                         <<" finish="<<(stopped?"eos":"budget")<<std::endl;
            }
            if(breakdown){
                if(routes.size()!=evaluated*40*8)throw std::runtime_error("incomplete MoE routes");
                if(reference_routes.empty())reference_routes=routes;
                if(routes!=reference_routes)throw std::runtime_error("ordered MoE routes differ");
                std::cout<<"MOE_ORDERED_IDS="<<routes.size()<<std::endl;
            }
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
            if(direct_mode){
                const auto n=f.direct?evaluated:0;
                if(f.link.data()||f.link.gdn!=30*n||f.link.qsa!=10*n||f.link.moe!=40*n)
                    throw std::runtime_error("incomplete HC handoffs");
                if(qsapack)std::cout<<"QSA_KPACK enabled="<<int(f.packed_qsa)
                    <<" q4="<<f.qsa_stats.calls[0]<<" q5="<<f.qsa_stats.calls[1]
                    <<" q6="<<f.qsa_stats.calls[2]<<" reused="<<f.qsa_stats.reused<<std::endl;
                if(kpack_mode)std::cout<<"GDN_KPACK enabled="<<int(f.packed_gdn)
                    <<" q4="<<f.packed_calls[0]<<" q5="<<f.packed_calls[1]<<" q6="<<f.packed_calls[2]<<std::endl;
                std::cout<<"HC_DIRECT enabled="<<int(f.direct)<<" gdn="<<f.link.gdn
                         <<" qsa="<<f.link.qsa<<" moe="<<f.link.moe<<std::endl;
            }
#endif
            f.profile.report(evaluated);
            if(mode)std::cout<<"RESIDUAL_TIMING step_s="<<step_time<<" write_s="<<write_time<<" argmax_s="<<argmax_time
                             <<" verified="<<f.verified<<std::endl;
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
            if(shadow_mode){
                if(miss_masks.size()!=evaluated*40)throw std::runtime_error("incomplete shadow masks");
                std::cout<<"SHADOW_MASKS="<<miss_masks.size()<<" enabled="<<int(timed)<<std::endl;
                if(f.shadow){
                    const auto& s=*f.shadow;
                    if(!s.values)throw std::runtime_error("no shadow rows");
                    std::cout<<"SHADOW_ROWS workers="<<s.workers()<<" batches="<<s.batches<<" late="<<s.late
                        <<" misses="<<s.misses<<" exact="<<s.exact<<" values="<<s.values
                        <<" max_abs="<<s.max_abs<<" rmse="<<std::sqrt(s.squared/s.values)
                        <<" worst_pos="<<s.worst_pos<<" layer="<<s.worst_layer<<" expert="<<s.worst_id
                        <<" lane="<<s.worst_lane<<std::endl;
                    std::cout<<"SHADOW_MS_POS cpu="<<s.cpu_ms/evaluated<<" dispatch="<<s.dispatch_ms/evaluated
                        <<" tail="<<s.tail_ms/evaluated<<" join="<<s.wait_ms/evaluated
                        <<" read="<<s.read_ms/evaluated<<" upload="<<s.copy_ms/evaluated<<std::endl;
                }
            }
            if(f.gpu_experts)f.gpu_experts->report(evaluated);
            if(gdnreg)std::cout<<"GDN_REG calls="<<f.register_calls<<" checked="<<(f.gdn_check?f.register_calls:0)<<std::endl;
            if(top1)std::cout<<"HEAD_TOP1 compact="<<int(compact)<<" verified="<<(verify_top?evaluated:0)<<std::endl;
            if(sweep){
                // Query after inference, before the resident allocations are freed.
                const int available=CudaExpertCache::free_mib();
                if(residual==ResidualMode::Verify)
                    budgets=CacheSweep::select(expert_mib,available);
                std::cout<<"CACHE_SWEEP a="<<budgets.a<<" b="<<budgets.b
                         <<" free_mib="<<available<<std::endl;
            }
#endif
#ifdef STRATA_Q4_PERSISTENT_GRAPH_POOL
            std::cout<<"GRAPH_POOL_TOTAL calls="<<graph_executor.calls<<" workspace_grows="<<graph_executor.grows
                     <<" workspace_bytes="<<graph_executor.workspace.size()*sizeof(std::max_align_t)<<std::endl;
#endif
            std::cout<<"TRUNK_POOL_TOTAL parallel_calls="<<f.trunk_pool.parallel_calls<<" parallel_bytes="<<f.trunk_pool.parallel_bytes<<std::endl;
#if defined(STRATA_Q4_LLAMA_HC_GRAPH) || defined(STRATA_Q4_LLAMA_MOE_GRAPH)
            const auto& wa=hc_graph_detail::weight_access;
            std::cout<<"WEIGHT_ACCESS_TOTAL borrowed_tensors="<<wa.borrowed_tensors<<" borrowed_bytes="<<wa.borrowed_bytes
                     <<" copied_tensors="<<wa.copied_tensors<<" copied_bytes="<<wa.copied_bytes<<std::endl;
#endif
            dump.finish();
            if(!decode){out.close();if(!out)throw std::runtime_error("logits close failed");}
            std::cout<<"FORWARD_RUN_END output="<<path<<std::endl;
        };
        // Recreate every recurrent, PLE and QSA state for each run. Shared
        // host weights are immutable; the CPU run creates no GPU GDN state.
        if(paired)run(paired,true,head_threads,access=="BORROW",trunk_threads,graph_mode=="1");
        if(serial)run(serial,true,1);
        if(copy)run(copy,true,head_threads,false);
        if(trunk_serial)run(trunk_serial,true,head_threads,access=="BORROW",1);
        if(ephemeral)run(ephemeral,true,head_threads,access=="BORROW",trunk_threads,false);
        if(gdn_control)run(gdn_control,false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",-1);
        if(staging_control)run(staging_control,false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",0);
        if(head_control)run(head_control,false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",expert_mib,false);
        if(hc_control)run(hc_control,false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",expert_mib,true,false);
        if(qsa_control)run(qsa_control,false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",expert_mib,true,true,false);
        if(moe_control)run(moe_control,false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",expert_mib,true,true,true,false);
        if(ab){
            // One resident load, fresh model state and expert cache on every pass.
            const std::string base=argv[2];
            const std::string paths[]={base+".verify",router_control,base,base+".b2",base+".a2"};
            for(const auto& path:paths)
                if(std::ifstream(path).good()||std::count(std::begin(paths),std::end(paths),path)>1)
                    throw std::runtime_error("ABBA needs five fresh distinct output paths");
            const ResidualMode modes[]={ResidualMode::Verify,ResidualMode::Default,ResidualMode::Native,
                                        ResidualMode::Native,ResidualMode::Default};
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
            ExpertRegistration registration;
            if(pin_mode)r.routed(); // Validate the entire arena before VERIFY.
#endif
            for(size_t i=0;i<5;++i){
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
                if(pin_mode&&i==(overlap?0:2))registration.pin(r.routed(),routed_bytes);
                if(pin_mode&&!overlap&&i==4)registration.release();
#endif
                run(paths[i].c_str(),false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",
                    i==0?expert_mib:((i==2||i==3)?budgets.b:budgets.a),true,true,true,true,true,
                    breakdown&&i>0?ResidualMode::Native:modes[i],breakdown&&(i==2||i==3));
            }
#ifdef STRATA_Q4_CUDA_EXPERT_CACHE
            if(overlap)registration.release();
            // The five ordered sequences have already been compared in memory.
            // Export outside timing, without tokens, logits or model weights.
            if(batch||(grouped&&std::getenv("STRATA_Q4_EXPORT_ROUTES"))){
                const auto file=base+".routes";
                if(std::ifstream(file).good())throw std::runtime_error("route file exists");
                std::ofstream out(file,std::ios::binary);
                out.write("Q4ROUTE1",8);
                for(const size_t size:payloads){
                    for(unsigned shift=0;shift<32;shift+=8)out.put(char((size>>shift)&255));
                }
                for(unsigned id:reference_routes){
                    if(id>=E)throw std::runtime_error("invalid route export");
                    out.put(char(id));
                }
                out.close();
                if(!out)throw std::runtime_error("cannot save routes");
                std::cout<<"ROUTE_FILE="<<file<<std::endl;
            }
#endif
        }else{
            if(router_control)run(router_control,false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",expert_mib,true,true,true,true,false);
            run(argv[2],false,head_threads,access=="BORROW",trunk_threads,graph_mode=="1",expert_mib,
                head_control||hc_control||qsa_control||moe_control||router_control,hc_control||qsa_control||moe_control||router_control,
                qsa_control||moe_control||router_control,moe_control||router_control,router_control!=nullptr);
        }
#ifdef STRATA_Q4_CUDA_GDN_CHAIN
        std::cout<<"QWEN4 HYBRID GDN FORWARD: COMPLETE (diagnostic)"<<std::endl;
#else
        std::cout<<"QWEN4 NATIVE CPU FORWARD: COMPLETE (parity not yet established)"<<std::endl;
#endif
    } catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}



