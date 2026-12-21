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
    Matrix qkvz,ba,out;
    float eps;
    Device<float> dx,projected,packed,state,history,recurrent,dy,conv,dt,aa,norm;
    Device<uint8_t> scratch;
    Impl(const W& w,CudaGdnMatrixView q,CudaGdnMatrixView b,CudaGdnMatrixView o)
        :qkvz(q,N,W::C+W::V),ba(b,N,2*W::HV),out(o,W::V,N),eps(w.eps),
        dx(N),projected(IN),packed(IN),state(S),history(H),recurrent(OUT),dy(N),
        conv(W::K*W::C),dt(W::HV),aa(W::HV),norm(W::D),
        scratch(std::max({qkvz.pack_bytes,ba.pack_bytes,out.pack_bytes})){
        w.validate();
        upload(conv,w.conv);upload(dt,w.dt);upload(aa,w.a);upload(norm,w.norm);
        check(cudaMemset(state.p,0,S*sizeof(float)));
        check(cudaMemset(history.p,0,H*sizeof(float)));
    }
};
CudaGdnLayer::CudaGdnLayer(const W& w,CudaGdnMatrixView q,CudaGdnMatrixView b,CudaGdnMatrixView o)
    :p(std::make_unique<Impl>(w,q,b,o)){}
CudaGdnLayer::~CudaGdnLayer()=default;
CudaGdnResult CudaGdnLayer::step(const std::vector<float>& x,bool trace){
    if(x.size()!=N)throw std::runtime_error("invalid GPU GDN input");
    auto& d=*p;
    upload(d.dx,x);
    d.qkvz.run(d.dx.p,d.scratch.p,d.projected.p);
    d.ba.run(d.dx.p,d.scratch.p,d.projected.p+W::C+W::V);
    gdn_prepare_conv<<<(W::C+255)/256,256>>>(d.history.p,d.projected.p,d.conv.p,d.packed.p);
    check(cudaGetLastError());
    gdn_prepare_heads<<<2*W::HK,W::D>>>(d.packed.p,d.projected.p,d.dt.p,d.aa.p,d.eps);
    check(cudaGetLastError());
    gdn_step<<<W::HV,W::D>>>(d.state.p,d.packed.p,d.norm.p,d.eps,d.recurrent.p);
    check(cudaGetLastError());
    d.out.run(d.recurrent.p+W::V,d.scratch.p,d.dy.p);
    CudaGdnResult r;
    r.output=read(d.dy.p,N);
    if(trace){
        r.qkvz=read(d.projected.p,W::C+W::V);
        r.ba=read(d.projected.p+W::C+W::V,2*W::HV);
        r.gated=read(d.recurrent.p+W::V,W::V);
    }
    return r;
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
