// Native GDN chain integrated into the CPU reference runner.
// No reference activations are injected. Each layer owns recurrent history.
#include "strata/qwen4/cuda_gdn_bridge.hpp"
#include "strata/qwen4/cuda_probe_kernels.cuh"
#include <algorithm>
#include <cmath>
#include "strata/qwen4/cuda_planes.cuh"
#include <iostream>
namespace strata::qwen4 {
using namespace cuda_probe;
namespace {
constexpr int N=2048;
constexpr size_t H=(W::K-1)*W::C;
size_t row_bytes(uint32_t type,size_t in){
    if(type==0)return 4*in;
    if(type==8&&in%32==0)return 34*(in/32);
    if(in%256==0){
        if(type==12)return 144*(in/256);
        if(type==13)return 176*(in/256);
        if(type==14)return 210*(in/256);
    }
    throw std::runtime_error("unsupported GPU GDN matrix type "+std::to_string(type));
}
struct Matrix {
    int in,out; uint32_t type,at; size_t stride,pack_bytes;
    std::unique_ptr<Device<uint8_t>> owned;
    uint8_t* data;
    static size_t checked_bytes(CudaGdnMatrixView m,int i,int o){
        if(m.in!=size_t(i)||m.out!=size_t(o)||!m.data||
           m.bytes!=row_bytes(m.type,m.in)*m.out)
            throw std::runtime_error("invalid GPU GDN matrix");
        return m.bytes;
    }
    Matrix(CudaGdnMatrixView m,int i,int o,uint8_t* arena=nullptr)
        :in(i),out(o),type(m.type),at(type==0?0:type==8?8:15),
        stride(row_bytes(type,i)),
        pack_bytes(at==0?size_t(i)*4:at==8?size_t(i/32)*34:size_t(i/256)*292),
        owned(arena?nullptr:std::make_unique<Device<uint8_t>>(checked_bytes(m,i,o))),
        data(arena?arena:owned->p){
        checked_bytes(m,i,o);
        check(cudaMemcpy(data,m.data,m.bytes,cudaMemcpyHostToDevice));
    }
    void run(const float* x,uint8_t* scratch,float* y,std::array<unsigned,3>* calls=nullptr)const{
        const uint8_t* a=reinterpret_cast<const uint8_t*>(x);
        if(at){launch_pack(at,x,in,scratch);a=scratch;}
        project(a,y,calls);
    }
    void project(const uint8_t* a,float* y,std::array<unsigned,3>* calls)const{
        if(calls&&type>=12&&type<=14){
            int blocks=(out+3)/4;
            switch(type){
                case 12:dense_dot<12,true><<<blocks,128>>>(data,a,in,out,stride,y);break;
                case 13:dense_dot<13,true><<<blocks,128>>>(data,a,in,out,stride,y);break;
                case 14:dense_dot<14,true><<<blocks,128>>>(data,a,in,out,stride,y);break;
            }
            check(cudaGetLastError());
            ++(*calls)[type-12];
        }else launch(type,data,a,in,out,stride,y);
    }
};
void upload(Device<float>& d,const std::vector<float>& v){
    check(cudaMemcpy(d.p,v.data(),v.size()*sizeof(float),cudaMemcpyHostToDevice));
}
std::vector<float> read(const float* p,size_t n){
    std::vector<float> v(n);
    check(cudaMemcpy(v.data(),p,n*sizeof(float),cudaMemcpyDeviceToHost));
    for(float x:v)if(!std::isfinite(x))throw std::runtime_error("nonfinite GPU GDN output");
    return v;
}
}
// Shared by all layers of the verification pass only.
struct GdnCheck::Impl {
    Device<float> before{S},output{OUT};
    Device<int> mismatch{1};
};
GdnCheck::GdnCheck():p(std::make_unique<Impl>()){}
GdnCheck::~GdnCheck()=default;
__global__ void check_recurrence(const float* a,const float* b,const float* x,const float* y,int* mismatch){
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if((i<S&&__float_as_uint(a[i])!=__float_as_uint(b[i]))||
       (i<OUT&&__float_as_uint(x[i])!=__float_as_uint(y[i])))atomicExch(mismatch,1);
}
void GdnCheck::compare(float* state,const float* input,const float* norm,float eps,float* out){
    check(cudaMemcpyAsync(p->before.p,state,S*sizeof(float),cudaMemcpyDeviceToDevice,0));
    check(cudaMemsetAsync(p->mismatch.p,0,sizeof(int),0));
    gdn_step<false><<<W::HV,W::D>>>(p->before.p,input,norm,eps,p->output.p);
    check(cudaGetLastError());
    gdn_step<true><<<W::HV,W::D>>>(state,input,norm,eps,out);
    check(cudaGetLastError());
    static_assert(S>=OUT);
    check_recurrence<<<(S+255)/256,256>>>(state,p->before.p,out,p->output.p,p->mismatch.p);
    check(cudaGetLastError());
    int mismatch=0;
    check(cudaMemcpy(&mismatch,p->mismatch.p,sizeof(int),cudaMemcpyDeviceToHost));
    if(mismatch)throw std::runtime_error("GDN state or output differs bitwise");
}
struct CudaGdnLayer::Impl {
    std::unique_ptr<Matrix> qkvz,ba,out;
    float eps;
    bool projections_only;
    Device<float> dx,projected,packed,state,history,recurrent,dy,conv,dt,aa,norm;
    Device<uint8_t> scratch;
    Impl(const W& w,CudaGdnMatrixView q,CudaGdnMatrixView b,CudaGdnMatrixView o,bool state_only,bool proj_only)
        :qkvz(state_only?nullptr:std::make_unique<Matrix>(q,N,W::C+W::V)),
        ba(state_only?nullptr:std::make_unique<Matrix>(b,N,2*W::HV)),
        out(state_only?nullptr:std::make_unique<Matrix>(o,W::V,N)),eps(w.eps),
        projections_only(proj_only),
        dx(N),projected(IN),packed(proj_only?1:IN),state(proj_only?1:S),
        history(proj_only?1:H),recurrent(proj_only?W::V:OUT),dy(N),
        conv(proj_only?1:W::K*W::C),dt(proj_only?1:W::HV),
        aa(proj_only?1:W::HV),norm(proj_only?1:W::D),
        scratch(state_only?1:std::max({qkvz->pack_bytes,ba->pack_bytes,out->pack_bytes})){
        if(state_only&&proj_only)throw std::runtime_error("conflicting GPU GDN modes");
        w.validate();
        if(!projections_only){
            upload(conv,w.conv);upload(dt,w.dt);upload(aa,w.a);upload(norm,w.norm);
            check(cudaMemset(state.p,0,S*sizeof(float)));
            check(cudaMemset(history.p,0,H*sizeof(float)));
        }
    }
    void run_state(bool keep=false,GdnCheck* audit=nullptr){
        if(projections_only)throw std::runtime_error("GPU state disabled in projections-only mode");
        gdn_prepare_conv<<<(W::C+255)/256,256>>>(history.p,projected.p,conv.p,packed.p);
        check(cudaGetLastError());
        gdn_prepare_heads<<<2*W::HK,W::D>>>(packed.p,projected.p,dt.p,aa.p,eps);
        check(cudaGetLastError());
        if(audit){
            audit->compare(state.p,packed.p,norm.p,eps,recurrent.p);
            return;
        }
        if(keep)gdn_step<true><<<W::HV,W::D>>>(state.p,packed.p,norm.p,eps,recurrent.p);
        else gdn_step<false><<<W::HV,W::D>>>(state.p,packed.p,norm.p,eps,recurrent.p);
        check(cudaGetLastError());
    }
};
CudaGdnLayer::CudaGdnLayer(const W& w,CudaGdnMatrixView q,CudaGdnMatrixView b,CudaGdnMatrixView o,bool state_only,bool projections_only)
    :p(std::make_unique<Impl>(w,q,b,o,state_only,projections_only)){}
CudaGdnLayer::~CudaGdnLayer()=default;
CudaGdnResult CudaGdnLayer::step(const std::vector<float>& x,bool trace,float* hc,std::array<unsigned,3>* calls,bool keep,GdnCheck* audit){
    if(hc?(!x.empty()||trace):x.size()!=N)throw std::runtime_error("invalid GPU GDN input");
    auto& d=*p;
    if(d.projections_only||!d.qkvz||!d.ba||!d.out)throw std::runtime_error("full GPU GDN invoked in split mode");
    if(!hc)upload(d.dx,x);
    const float* input=hc?hc:d.dx.p;
    float* output=hc?hc:d.dy.p;
    d.qkvz->run(input,d.scratch.p,d.projected.p,calls);
    d.ba->run(input,d.scratch.p,d.projected.p+W::C+W::V);
    d.run_state(keep,audit);
    d.out->run(d.recurrent.p+W::V,d.scratch.p,output,calls);
    CudaGdnResult r;
    r.output=read(output,hc?N+4:N);
    if(trace){
        r.qkvz=read(d.projected.p,W::C+W::V);
        r.ba=read(d.projected.p+W::C+W::V,2*W::HV);
        r.gated=read(d.recurrent.p+W::V,W::V);
    }
    return r;
}
CudaGdnResult CudaGdnLayer::project_input(const std::vector<float>& x){
    auto& d=*p;
    if(!d.projections_only||x.size()!=N)
        throw std::runtime_error("invalid GPU GDN projection input or mode");
    upload(d.dx,x);
    d.qkvz->run(d.dx.p,d.scratch.p,d.projected.p);
    d.ba->run(d.dx.p,d.scratch.p,d.projected.p+W::C+W::V);
    CudaGdnResult r;
    r.qkvz=read(d.projected.p,W::C+W::V);
    r.ba=read(d.projected.p+W::C+W::V,2*W::HV);
    return r;
}
std::vector<float> CudaGdnLayer::project_output(const std::vector<float>& gated){
    auto& d=*p;
    if(!d.projections_only||gated.size()!=W::V)
        throw std::runtime_error("invalid GPU GDN projection output or mode");
    upload(d.recurrent,gated);
    d.out->run(d.recurrent.p,d.scratch.p,d.dy.p);
    return read(d.dy.p,N);
}
std::vector<float> CudaGdnLayer::step_state(const std::vector<float>& q,const std::vector<float>& b){
    if(q.size()!=W::C+W::V||b.size()!=2*W::HV)
        throw std::runtime_error("invalid GPU GDN state-only input");
    auto& d=*p;
    if(d.qkvz||d.ba||d.out)throw std::runtime_error("state-only GDN invoked in full mode");
    upload(d.projected,q);
    check(cudaMemcpy(d.projected.p+W::C+W::V,b.data(),b.size()*sizeof(float),cudaMemcpyHostToDevice));
    d.run_state();
    return read(d.recurrent.p+W::V,W::V);
}
struct CudaHeadProjection::Impl {
    bool planes=false;
    static_assert(N==2048);
    static constexpr int V=248320;
    static CudaGdnMatrixView checked(CudaGdnMatrixView m){
        if(m.type!=8||m.in!=N||m.out!=V||m.bytes!=size_t(V)*N/32*34)
            throw std::runtime_error("expected original Q8_0 output head");
        size_t free=0,total=0;
        check(cudaMemGetInfo(&free,&total));
        constexpr size_t scratch=N*sizeof(float)+N/32*34+size_t(V)*sizeof(float);
        if(free<m.bytes+scratch+(size_t(256)<<20))
            throw std::runtime_error("GPU output head leaves less than 256 MiB CUDA reserve");
        return m;
    }
    Matrix matrix;
    Device<float> dx,dy;
    Device<uint8_t> scratch;
    explicit Impl(CudaGdnMatrixView m):matrix(checked(m),N,V),
        dx(N),dy(V),scratch(matrix.pack_bytes){
        std::cout<<"CUDA_HEAD_RESIDENT bytes="<<m.bytes<<" type="<<m.type<<std::endl;
        cuda_gdn_report_memory();
    }
};
CudaHeadProjection::CudaHeadProjection(CudaGdnMatrixView m):p(std::make_unique<Impl>(m)){}
CudaHeadProjection::~CudaHeadProjection()=default;
void CudaHeadProjection::enable_planes(){
    if(p->planes)throw std::logic_error("head already packed");
    constexpr int tiles=2*Impl::V;
    head_planes::transpose<<<(tiles+3)/4,128>>>(p->matrix.data,tiles);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(0));
    p->planes=true;
}
namespace {
// -1 propagates invalid logits. Equal values select the first vocabulary ID.
__device__ int better_logit(const float* x,int a,int b){
    if(a<0||b<0)return -1;
    return x[a]>x[b]||(x[a]==x[b]&&a<b)?a:b;
}
template<bool Final>
__global__ void head_top1(const float* x,int n,int* partial,float* result){
    __shared__ int ids[256];
    const int t=threadIdx.x;
    int best;
    if constexpr(Final)best=partial[t];
    else{
        // All 256 * 256 initial lanes are valid for this vocabulary.
        int i=blockIdx.x*256+t;
        best=isfinite(x[i])?i:-1;
        for(i+=256*256;i<n;i+=256*256)
            best=better_logit(x,best,isfinite(x[i])?i:-1);
    }
    ids[t]=best;
    for(int stride=128;stride;stride/=2){
        __syncthreads();
        if(t<stride)ids[t]=better_logit(x,ids[t],ids[t+stride]);
    }
    if(t==0){
        if constexpr(Final){
            result[0]=float(ids[0]);
            result[1]=ids[0]<0?0.f:x[ids[0]];
        }else partial[blockIdx.x]=ids[0];
    }
}
}
std::vector<float> CudaHeadProjection::step(const std::vector<float>& input,int* winner,bool verify){
    if(input.size()!=N)throw std::runtime_error("invalid GPU head input");
    upload(p->dx,input);
    if(p->planes){
        launch_pack(8,p->dx.p,N,p->scratch.p);
        head_planes::transpose<<<1,64>>>(p->scratch.p,2);
        check(cudaGetLastError());
        head_planes::project<2><<<(Impl::V+3)/4,128>>>(p->matrix.data,p->scratch.p,p->dy.p,Impl::V);
        check(cudaGetLastError());
    }else p->matrix.run(p->dx.p,p->scratch.p,p->dy.p);
    if(!winner)return read(p->dy.p,Impl::V);
    static_assert(Impl::V>=256*256&&Impl::V<(1<<24));
    // Both input buffers are dead after projection on this stream.
    static_assert(N/32*34>=256*sizeof(int));
    auto* partial=reinterpret_cast<int*>(p->scratch.p);
    head_top1<false><<<256,256>>>(p->dy.p,Impl::V,partial,p->dx.p);
    check(cudaGetLastError());
    head_top1<true><<<1,256>>>(p->dy.p,Impl::V,partial,p->dx.p);
    check(cudaGetLastError());
    auto pair=read(p->dx.p,2);
    if(!(pair[0]>=0&&pair[0]<Impl::V)||!std::isfinite(pair[1]))
        throw std::runtime_error("invalid GPU greedy result");
    *winner=int(pair[0]);
    if(verify){
        auto all=read(p->dy.p,Impl::V);
        for(float v:all)if(!std::isfinite(v))throw std::runtime_error("nonfinite greedy logit");
        if(std::max_element(all.begin(),all.end())-all.begin()!=*winner||all[*winner]!=pair[1])
            throw std::runtime_error("GPU greedy mismatch");
    }
    return {pair[1]};
}
namespace {
size_t aligned(size_t n){return (n+255)&~size_t(255);}
struct ArenaCursor {
    uint8_t* base;size_t cap,used=0;
    uint8_t* take(size_t n){
        if(aligned(n)>cap-used)throw std::runtime_error("CUDA arena overflow");
        auto* p=base+used;used+=aligned(n);return p;
    }
};
}
namespace hc_cuda_detail {
constexpr int HC_N=2048,HC_C=8192,HC_R=256,HC_D=260,HC_COUNT=80;
__global__ void norm(const float* x,const float* gamma,float eps,float* y){
    __shared__ double sums[256];
    const int s=blockIdx.x,j=threadIdx.x;
    double v=0;
    for(int k=j;k<HC_N;k+=256){const float a=x[s*HC_N+k];v+=double(a)*a;}
    sums[j]=v;__syncthreads();
    for(int n=128;n;n>>=1){if(j<n)sums[j]+=sums[j+n];__syncthreads();}
    const float inv=1.f/sqrtf(float(sums[0]/HC_N)+eps);
    for(int k=j;k<HC_N;k+=256){const int i=s*HC_N+k;y[i]=__fmul_rn(__fmul_rn(x[i],inv),gamma[i]);}
}
__global__ void prepare(const float* projected,float* low,float* result){
    const int j=threadIdx.x;
    const float a=projected[j]*0.25f;
    low[j]=a*sigmoid_device(a);
    if(j<4)result[HC_N+j]=projected[HC_R+j]*0.25f;
}
__global__ void reduce(const float* normed,const float* gate,float* result){
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=HC_N)return;
    float sum=__fmul_rn(normed[j],sigmoid_device(gate[j]));
    for(int s=1;s<4;++s){
        const int i=s*HC_N+j;
        sum=__fadd_rn(sum,__fmul_rn(normed[i],sigmoid_device(gate[i])));
    }
    result[j]=sum*0.25f;
    // Preserve the host finite check even when the mixed vector stays on
    // device. prepare has completed. Poison the returned tail on error.
    if(!isfinite(sum))atomicExch(result+HC_N,__int_as_float(0x7fc00000));
}
struct Mixer {
    Matrix down,up;
    float* gamma;
    explicit Mixer(const CudaHcWeights& w,ArenaCursor& a)
        :down(w.down,HC_C,HC_D,a.take(w.down.bytes)),up(w.up,HC_R,HC_C,a.take(w.up.bytes)),
        gamma(reinterpret_cast<float*>(a.take(HC_C*sizeof(float)))){
        check(cudaMemcpy(gamma,w.gamma.data(),HC_C*sizeof(float),cudaMemcpyHostToDevice));
    }
};
}
struct CudaHcBank::Impl {
    bool planes=false;
    using M=hc_cuda_detail::Mixer;
    Device<uint8_t> arena;
    std::vector<std::unique_ptr<M>> mixers;
    float eps;
    Device<float> dx,normed,projected,low,gate,result;
    Device<uint8_t> scratch;
    static size_t checked(const std::vector<CudaHcWeights>& weights,float eps){
        using namespace hc_cuda_detail;
        if(weights.size()!=HC_COUNT||!std::isfinite(eps)||eps<=0)
            throw std::runtime_error("invalid GPU HC bank");
        size_t bytes=0;
        for(const auto& w:weights){
            if(w.down.type!=8||w.down.in!=HC_C||w.down.out!=HC_D||w.down.bytes!=size_t(HC_C/32)*34*HC_D||
               w.up.type!=8||w.up.in!=HC_R||w.up.out!=HC_C||w.up.bytes!=size_t(HC_R/32)*34*HC_C||
               !w.down.data||!w.up.data||w.gamma.size()!=HC_C)
                throw std::runtime_error("invalid GPU HC matrix geometry");
            bytes+=aligned(w.down.bytes)+aligned(w.up.bytes)+aligned(HC_C*sizeof(float));
        }
        size_t free=0,total=0;
        check(cudaMemGetInfo(&free,&total));
        constexpr size_t workspace=(3*HC_C+HC_D+HC_R+HC_N+4)*sizeof(float)+HC_C/32*34;
        if(free<bytes+workspace+(size_t(256)<<20))
            throw std::runtime_error("GPU HC bank leaves less than 256 MiB CUDA reserve");
        std::cout<<"CUDA_HC_RESIDENT mixers="<<weights.size()<<" bytes="<<bytes<<" scratch_bytes="<<workspace<<std::endl;
        return bytes;
    }
    explicit Impl(const std::vector<CudaHcWeights>& w,float e)
        :arena(checked(w,e)),eps(e),dx(hc_cuda_detail::HC_C),normed(hc_cuda_detail::HC_C),projected(hc_cuda_detail::HC_D),
        low(hc_cuda_detail::HC_R),gate(hc_cuda_detail::HC_C),result(hc_cuda_detail::HC_N+4),
        scratch(hc_cuda_detail::HC_C/32*34){
        size_t bytes=0;
        for(const auto& m:w)bytes+=aligned(m.down.bytes)+aligned(m.up.bytes)+aligned(hc_cuda_detail::HC_C*sizeof(float));
        ArenaCursor cursor{arena.p,bytes};
        for(const auto& m:w)mixers.push_back(std::make_unique<M>(m,cursor));
        std::cout<<"CUDA_HC_ARENA bytes="<<cursor.used<<std::endl;
        cuda_gdn_report_memory();
    }
};
CudaHcBank::CudaHcBank(const std::vector<CudaHcWeights>& w,float eps):p(std::make_unique<Impl>(w,eps)){}
CudaHcBank::~CudaHcBank()=default;
void CudaHcBank::enable_planes(){
    using namespace hc_cuda_detail;
    static_assert(HC_C==8192&&HC_R==256&&HC_D==260);
    if(p->planes)throw std::logic_error("HC already packed");
    for(auto& m:p->mixers){
        for(auto* mat:{&m->down,&m->up}){
            const int tiles=int(mat->stride*mat->out/head_planes::tile);
            head_planes::transpose<<<(tiles+3)/4,128>>>(mat->data,tiles);
            check(cudaGetLastError());
        }
    }
    check(cudaStreamSynchronize(0));
    p->planes=true;
}
std::vector<float> CudaHcBank::step(size_t mixer,const std::vector<float>& residual){
    return read(step_device(mixer,residual),hc_cuda_detail::HC_N+4);
}
float* CudaHcBank::step_device(size_t mixer,const std::vector<float>& residual){
    using namespace hc_cuda_detail;
    if(mixer>=p->mixers.size()||residual.size()!=HC_C)throw std::runtime_error("invalid GPU HC input");
    auto& d=*p;const auto& m=*d.mixers[mixer];
    upload(d.dx,residual);
    norm<<<4,256>>>(d.dx.p,m.gamma,d.eps,d.normed.p);
    check(cudaGetLastError());
    if(d.planes){
        pack_q8<32,true><<<HC_C/32,32>>>(d.normed.p,d.scratch.p);
        check(cudaGetLastError());
        head_planes::project<8><<<HC_D/4,128>>>(m.down.data,d.scratch.p,d.projected.p,HC_D);
        check(cudaGetLastError());
    }else m.down.run(d.normed.p,d.scratch.p,d.projected.p);
    prepare<<<1,HC_R>>>(d.projected.p,d.low.p,d.result.p);
    check(cudaGetLastError());
    if(d.planes){
        pack_q8<32,true><<<HC_R/32,32>>>(d.low.p,d.scratch.p);
        check(cudaGetLastError());
        head_planes::project_short<8><<<HC_C/16,128>>>(m.up.data,d.scratch.p,d.gate.p);
        check(cudaGetLastError());
    }else m.up.run(d.low.p,d.scratch.p,d.gate.p);
    reduce<<<HC_N/256,256>>>(d.normed.p,d.gate.p,d.result.p);
    check(cudaGetLastError());
    return d.result.p;
}
namespace qsa_cuda_detail {
constexpr int NQ=2048,D=256,HQ=16,HK=2,CAP=128,LAYERS=10;
constexpr int Q=HQ*D,KV=HK*D;
// A single block per head. The four-stream text positions coincide in IMRoPE.
__global__ void norm_rope(const float* raw,const float* gamma,float* dst,
                          int stride,int pos,float eps,float base){
    int h=blockIdx.x,j=threadIdx.x;
    __shared__ double sums[D];
    __shared__ float normalized[D];
    float x=raw[h*stride+j];
    sums[j]=double(x)*x;__syncthreads();
    for(int n=D/2;n;n>>=1){if(j<n)sums[j]+=sums[j+n];__syncthreads();}
    normalized[j]=(x*(1.f/sqrtf(float(sums[0]/D)+eps)))*gamma[j];
    __syncthreads();
    float y=normalized[j];
    if(j<64){
        float theta=float(pos)*powf(base,-float(j%32)/32.f);
        float c=cosf(theta),s=sinf(theta);
        y=j<32?y*c-normalized[j+32]*s:normalized[j-32]*s+y*c;
    }
    dst[h*D+j]=y;
}
// All visible cells fit in the index budget, no sparse selection yet.
// One block per query head; compute each score with warp-cooperative dot,
// then softmax in a fixed order and gather over token-major F32 values.
__global__ void attention(const float* q,const float* qgate,const float* keys,
                          const float* values,int used,float scale,float* pre,float* gated){
    int h=blockIdx.x,j=threadIdx.x,lane=j%32,warp=j/32,kh=h/(HQ/HK);
    __shared__ float scores[CAP];
    for(int t=warp;t<used;t+=8){
        float d=0;
        for(int k=lane;k<D;k+=32)d+=q[h*D+k]*keys[t*KV+kh*D+k];
        for(int n=16;n;n>>=1)d+=__shfl_down_sync(0xffffffffu,d,n);
        if(lane==0)scores[t]=d*scale;
    }
    __syncthreads();
    if(j==0){
        float m=scores[0];for(int t=1;t<used;++t)m=fmaxf(m,scores[t]);
        double sum=0;for(int t=0;t<used;++t){scores[t]=expf(scores[t]-m);sum+=scores[t];}
        for(int t=0;t<used;++t)scores[t]/=float(sum);
    }
    __syncthreads();
    float y=0;for(int t=0;t<used;++t)y+=scores[t]*values[t*KV+kh*D+j];
    pre[h*D+j]=y;gated[h*D+j]=y*sigmoid_device(qgate[(2*h+1)*D+j]);
}
struct Layer {
    Matrix q,k,v,out;
    float *qn,*kn;
    size_t used=0;
    Layer(const CudaQsaWeights& w,ArenaCursor& a)
        :q(w.q,NQ,2*Q,a.take(w.q.bytes)),k(w.k,NQ,KV,a.take(w.k.bytes)),
         v(w.v,NQ,KV,a.take(w.v.bytes)),out(w.out,Q,NQ,a.take(w.out.bytes)),
         qn(reinterpret_cast<float*>(a.take(D*sizeof(float)))),
         kn(reinterpret_cast<float*>(a.take(D*sizeof(float)))){
        check(cudaMemcpy(qn,w.q_norm.data(),D*sizeof(float),cudaMemcpyHostToDevice));
        check(cudaMemcpy(kn,w.k_norm.data(),D*sizeof(float),cudaMemcpyHostToDevice));
    }
};
}
struct CudaQsaBank::Impl {
    using Layer=qsa_cuda_detail::Layer;
    Device<uint8_t> arena;
    std::vector<std::unique_ptr<Layer>> layers;
    float eps,base,scale;
    Device<float> keys,values,dx,qgate,rawk,q,pre,gated,dy;
    Device<uint8_t> scratch;
    static size_t bytes(const std::vector<CudaQsaWeights>& ws){
        using namespace qsa_cuda_detail;
        if(ws.size()!=LAYERS)throw std::runtime_error("QSA requires 10 layers");
        size_t n=0;
        for(const auto& w:ws){
            Matrix::checked_bytes(w.q,NQ,2*Q);Matrix::checked_bytes(w.k,NQ,KV);
            Matrix::checked_bytes(w.v,NQ,KV);Matrix::checked_bytes(w.out,Q,NQ);
            if(w.q_norm.size()!=D||w.k_norm.size()!=D)throw std::runtime_error("invalid QSA norm");
            n+=aligned(w.q.bytes)+aligned(w.k.bytes)+aligned(w.v.bytes)+aligned(w.out.bytes)+2*aligned(D*sizeof(float));
        }
        return n;
    }
    static size_t checked(const std::vector<CudaQsaWeights>& w,float e,float b,float s){
        using namespace qsa_cuda_detail;
        if(!std::isfinite(e)||e<=0||!std::isfinite(b)||b<=0||!std::isfinite(s)||s<=0)
            throw std::runtime_error("invalid QSA parameters");
        size_t n=bytes(w),free=0,total=0;check(cudaMemGetInfo(&free,&total));
        constexpr size_t workspace=(2*LAYERS*CAP*KV+2*NQ+5*Q+KV)*sizeof(float)+Q/256*292;
        if(free<n+workspace+(size_t(256)<<20))throw std::runtime_error("QSA bank leaves less than 256 MiB CUDA reserve; lower expert cache");
        return n;
    }
    Impl(const std::vector<CudaQsaWeights>& w,float e,float b,float s)
        :arena(checked(w,e,b,s)),eps(e),base(b),scale(s),
         keys(qsa_cuda_detail::LAYERS*qsa_cuda_detail::CAP*qsa_cuda_detail::KV),
         values(qsa_cuda_detail::LAYERS*qsa_cuda_detail::CAP*qsa_cuda_detail::KV),
         dx(qsa_cuda_detail::NQ),qgate(2*qsa_cuda_detail::Q),rawk(qsa_cuda_detail::KV),
         q(qsa_cuda_detail::Q),pre(qsa_cuda_detail::Q),gated(qsa_cuda_detail::Q),
         dy(qsa_cuda_detail::NQ),scratch(qsa_cuda_detail::Q/256*292){
        ArenaCursor a{arena.p,bytes(w)};
        for(const auto& layer:w)layers.push_back(std::make_unique<Layer>(layer,a));
        std::cout<<"CUDA_QSA_RESIDENT layers="<<layers.size()<<" matrix_bytes="<<a.used
                 <<" kv_bytes="<<2*qsa_cuda_detail::LAYERS*qsa_cuda_detail::CAP*qsa_cuda_detail::KV*sizeof(float)<<std::endl;
        size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
        if(free<(size_t(128)<<20))throw std::runtime_error("QSA actual free memory below 128 MiB; lower expert cache");
        cuda_gdn_report_memory();
    }
};
CudaQsaBank::CudaQsaBank(const std::vector<CudaQsaWeights>& w,float eps,float base,float scale)
    :p(std::make_unique<Impl>(w,eps,base,scale)){}
CudaQsaBank::~CudaQsaBank()=default;
CudaQsaResult CudaQsaBank::step(size_t l,size_t pos,const std::vector<float>& x,bool trace,float* hc,QsaPackStats* stats){
    using namespace qsa_cuda_detail;
    auto& d=*p;
    if(l>=d.layers.size()||pos>=CAP||(hc?(!x.empty()||trace):x.size()!=NQ)||d.layers[l]->used!=pos)
        throw std::runtime_error("invalid CUDA QSA position or input");
    auto& m=*d.layers[l];float* k=d.keys.p+l*CAP*KV;float* v=d.values.p+l*CAP*KV;
    if(!hc)upload(d.dx,x);
    const float* input=hc?hc:d.dx.p;
    float* output=hc?hc:d.dy.p;
    if(stats){
        // All three projections read this layer's same 2048 floats on
        // one stream. F32 reads input directly and leaves scratch intact.
        uint32_t cached=0;
        auto project_input=[&](const Matrix& mat,float* dst){
            if(mat.at){
                if(cached==mat.at)++stats->reused;
                else{
                    launch_pack(mat.at,input,NQ,d.scratch.p);
                    cached=mat.at;
                }
            }
            mat.project(mat.at?d.scratch.p:reinterpret_cast<const uint8_t*>(input),dst,&stats->calls);
        };
        project_input(m.q,d.qgate.p);
        project_input(m.k,d.rawk.p);
        project_input(m.v,v+pos*KV);
    }else{
        m.q.run(input,d.scratch.p,d.qgate.p);
        m.k.run(input,d.scratch.p,d.rawk.p);
        m.v.run(input,d.scratch.p,v+pos*KV);
    }
    norm_rope<<<HK,D>>>(d.rawk.p,m.kn,k+pos*KV,D,pos,d.eps,d.base);check(cudaGetLastError());
    norm_rope<<<HQ,D>>>(d.qgate.p,m.qn,d.q.p,2*D,pos,d.eps,d.base);check(cudaGetLastError());
    attention<<<HQ,D>>>(d.q.p,d.qgate.p,k,v,pos+1,d.scale,d.pre.p,d.gated.p);check(cudaGetLastError());
    m.out.run(d.gated.p,d.scratch.p,output,stats?&stats->calls:nullptr);
    CudaQsaResult r;r.output=read(output,hc?NQ+4:NQ);
    if(trace){r.q=read(d.q.p,Q);r.pregate=read(d.pre.p,Q);r.gated=read(d.gated.p,Q);}
    ++m.used;return r;
}
void cuda_gdn_report_memory(){
    size_t free=0,total=0;check(cudaMemGetInfo(&free,&total));
    std::cout<<"CUDA_MEMORY free_mib="<<(free>>20)<<" total_mib="<<(total>>20)<<std::endl;
}
void cuda_gdn_initialize(){
    check(cudaSetDevice(0));
    cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
    if(prop.major!=7||prop.minor!=5)throw std::runtime_error("SM75 required for this probe");
    std::cout<<"CUDA_GDN_DEVICE "<<prop.name<<" sm_75"<<std::endl;
    check_scale_conversion();
    cuda_gdn_report_memory();
}
}

