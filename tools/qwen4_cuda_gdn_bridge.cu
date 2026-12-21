// Native GDN chain integrated into the CPU reference runner.
// No reference activations are injected. Each layer owns recurrent history.
#include "strata/qwen4/cuda_gdn_bridge.hpp"
#include "strata/qwen4/cuda_probe_kernels.cuh"
#include <algorithm>
#include <cmath>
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
    Device<uint8_t> data;
    static size_t checked_bytes(CudaGdnMatrixView m,int i,int o){
        if(m.in!=size_t(i)||m.out!=size_t(o)||!m.data||
           m.bytes!=row_bytes(m.type,m.in)*m.out)
            throw std::runtime_error("invalid GPU GDN matrix");
        return m.bytes;
    }
    Matrix(CudaGdnMatrixView m,int i,int o)
        :in(i),out(o),type(m.type),at(type==0?0:type==8?8:15),
        stride(row_bytes(type,i)),
        pack_bytes(at==0?size_t(i)*4:at==8?size_t(i/32)*34:size_t(i/256)*292),
        data(checked_bytes(m,i,o)){
        check(cudaMemcpy(data.p,m.data,m.bytes,cudaMemcpyHostToDevice));
    }
    void run(const float* x,uint8_t* scratch,float* y)const{
        const uint8_t* a=reinterpret_cast<const uint8_t*>(x);
        if(at){launch_pack(at,x,in,scratch);a=scratch;}
        launch(type,data.p,a,in,out,stride,y);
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
    void run_state(){
        if(projections_only)throw std::runtime_error("GPU state disabled in projections-only mode");
        gdn_prepare_conv<<<(W::C+255)/256,256>>>(history.p,projected.p,conv.p,packed.p);
        check(cudaGetLastError());
        gdn_prepare_heads<<<2*W::HK,W::D>>>(packed.p,projected.p,dt.p,aa.p,eps);
        check(cudaGetLastError());
        gdn_step<<<W::HV,W::D>>>(state.p,packed.p,norm.p,eps,recurrent.p);
        check(cudaGetLastError());
    }
};
CudaGdnLayer::CudaGdnLayer(const W& w,CudaGdnMatrixView q,CudaGdnMatrixView b,CudaGdnMatrixView o,bool state_only,bool projections_only)
    :p(std::make_unique<Impl>(w,q,b,o,state_only,projections_only)){}
CudaGdnLayer::~CudaGdnLayer()=default;
CudaGdnResult CudaGdnLayer::step(const std::vector<float>& x,bool trace){
    if(x.size()!=N)throw std::runtime_error("invalid GPU GDN input");
    auto& d=*p;
    if(d.projections_only||!d.qkvz||!d.ba||!d.out)throw std::runtime_error("full GPU GDN invoked in split mode");
    upload(d.dx,x);
    d.qkvz->run(d.dx.p,d.scratch.p,d.projected.p);
    d.ba->run(d.dx.p,d.scratch.p,d.projected.p+W::C+W::V);
    d.run_state();
    d.out->run(d.recurrent.p+W::V,d.scratch.p,d.dy.p);
    CudaGdnResult r;
    r.output=read(d.dy.p,N);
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
std::vector<float> CudaHeadProjection::step(const std::vector<float>& input){
    if(input.size()!=N)throw std::runtime_error("invalid GPU head input");
    upload(p->dx,input);
    p->matrix.run(p->dx.p,p->scratch.p,p->dy.p);
    return read(p->dy.p,Impl::V);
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
}
struct Mixer {
    Matrix down,up;
    Device<float> gamma{HC_C};
    explicit Mixer(const CudaHcWeights& w):down(w.down,HC_C,HC_D),up(w.up,HC_R,HC_C){
        upload(gamma,w.gamma);
    }
};
}
struct CudaHcBank::Impl {
    using M=hc_cuda_detail::Mixer;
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
            bytes+=w.down.bytes+w.up.bytes+HC_C*sizeof(float);
        }
        size_t free=0,total=0;
        check(cudaMemGetInfo(&free,&total));
        constexpr size_t workspace=(3*HC_C+HC_D+HC_R+HC_N+4)*sizeof(float)+HC_C/32*34;
        if(free<bytes+workspace+(size_t(256)<<20))
            throw std::runtime_error("GPU HC bank leaves less than 256 MiB CUDA reserve");
        std::cout<<"CUDA_HC_RESIDENT mixers="<<weights.size()<<" bytes="<<bytes<<" scratch_bytes="<<workspace<<std::endl;
        return HC_C;
    }
    explicit Impl(const std::vector<CudaHcWeights>& w,float e)
        :eps(e),dx(checked(w,e)),normed(hc_cuda_detail::HC_C),projected(hc_cuda_detail::HC_D),
        low(hc_cuda_detail::HC_R),gate(hc_cuda_detail::HC_C),result(hc_cuda_detail::HC_N+4),
        scratch(hc_cuda_detail::HC_C/32*34){
        for(const auto& m:w)mixers.push_back(std::make_unique<M>(m));
        cuda_gdn_report_memory();
    }
};
CudaHcBank::CudaHcBank(const std::vector<CudaHcWeights>& w,float eps):p(std::make_unique<Impl>(w,eps)){}
CudaHcBank::~CudaHcBank()=default;
std::vector<float> CudaHcBank::step(size_t mixer,const std::vector<float>& residual){
    using namespace hc_cuda_detail;
    if(mixer>=p->mixers.size()||residual.size()!=HC_C)throw std::runtime_error("invalid GPU HC input");
    auto& d=*p;const auto& m=*d.mixers[mixer];
    upload(d.dx,residual);
    norm<<<4,256>>>(d.dx.p,m.gamma.p,d.eps,d.normed.p);
    check(cudaGetLastError());
    m.down.run(d.normed.p,d.scratch.p,d.projected.p);
    prepare<<<1,HC_R>>>(d.projected.p,d.low.p,d.result.p);
    check(cudaGetLastError());
    m.up.run(d.low.p,d.scratch.p,d.gate.p);
    reduce<<<HC_N/256,256>>>(d.normed.p,d.gate.p,d.result.p);
    check(cudaGetLastError());
    return read(d.result.p,HC_N+4);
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
