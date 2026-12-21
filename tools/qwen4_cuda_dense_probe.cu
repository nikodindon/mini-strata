// SM75 dense projection diagnostic: GGML CPU activation packing, native
// CUDA DP4A dot products on original GGUF blocks. No weight expansion.
// Reference activations isolate the matvec from earlier-layer errors.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/dense_projection.hpp"
#include "ggml-cpu.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

using namespace strata;
using namespace strata::qwen4;
using Vec=std::vector<float>;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}
template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n){check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};
__device__ unsigned u32(const uint8_t* p) {
    return unsigned(p[0])|(unsigned(p[1])<<8)|(unsigned(p[2])<<16)|(unsigned(p[3])<<24);
}
__device__ float f32(const uint8_t* p){return __uint_as_float(u32(p));}
__device__ float f16(const uint8_t* p){
    return __half2float(__ushort_as_half(static_cast<unsigned short>(unsigned(p[0])|(unsigned(p[1])<<8))));
}
__device__ int signed_byte(unsigned x){return x<128?int(x):int(x)-256;}

// One warp per output row. Each lane handles eight K-block elements
// with constant sub-block scale, or a full Q8_0 block. DP4A uses signed
// bytes for both operands (Q4/Q5 codes are nonnegative and fit in int8).
template<int TYPE>
__global__ void dense_dot(const uint8_t* weights,const uint8_t* activation,
                          int width,int rows,size_t stride,float* out) {
    const int lane=threadIdx.x&31;
    const int row=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    if(row>=rows)return; // whole warp is inactive
    const uint8_t* w=weights+size_t(row)*stride;
    float sum=0;
    if constexpr(TYPE==0){
        for(int j=lane;j<width;j+=32)
            sum+=f32(w+4*j)*f32(activation+4*j);
    }else if constexpr(TYPE==8){
        for(int b=lane;b<width/32;b+=32){
            const auto* p=w+34*b;const auto* a=activation+34*b;
            int dot=0;
            for(int j=0;j<32;j+=4)
                dot=__dp4a(int(u32(p+2+j)),int(u32(a+2+j)),dot);
            sum+=(f16(p)*f16(a))*dot;
        }
    }else{
        constexpr int B=TYPE==12?144:TYPE==13?176:210;
        for(int b=0;b<width/256;++b){
            const auto* p=w+B*b;const auto* a=activation+292*b;
            const int i=lane*8;
            int dot=0,asum=0;
            for(int k=0;k<8;k+=4){
                unsigned qpack=0;
                for(int j=0;j<4;++j){
                    int t=i+k+j,v;
                    if constexpr(TYPE==14){
                        const int h=t/128,q=(t%128)/32,l=t%32;
                        unsigned lo=p[h*64+(q%2)*32+l];
                        lo=(lo>>(q>=2?4:0))&15;
                        unsigned hi=(p[128+h*32+l]>>(2*q))&3;
                        v=int(lo|(hi<<4))-32;
                    }else{
                        const int g=t/32,l=t%32;
                        const auto* q=p+(TYPE==12?16:48);
                        v=(q[(g/2)*32+l]>>(g%2?4:0))&15;
                        if constexpr(TYPE==13) if(p[16+l]&(1u<<g))v+=16;
                    }
                    qpack|=(unsigned(v)&255u)<<(8*j);
                }
                const int ap=int(u32(a+4+i+k));
                dot=__dp4a(int(qpack),ap,dot);
                if constexpr(TYPE!=14)asum=__dp4a(0x01010101,ap,asum);
            }
            if constexpr(TYPE==14){
                sum+=(f16(p+208)*f32(a))*float(signed_byte(p[192+i/16])*dot);
            }else{
                const int g=i/32;
                const auto* s=p+4;
                const int scale=g<4?s[g]&63:(s[g+4]&15)|((s[g-4]>>6)<<4);
                const int mn=g<4?s[g+4]&63:(s[g+4]>>4)|((s[g]>>6)<<4);
                sum+=(f16(p)*f32(a))*float(scale*dot)-(f16(p+2)*f32(a))*float(mn*asum);
            }
        }
    }
    for(int delta=16;delta;delta/=2)sum+=__shfl_down_sync(0xffffffffu,sum,delta);
    if(lane==0)out[row]=sum;
}
static void launch(uint32_t type,const uint8_t* w,const uint8_t* a,int in,int out,size_t stride,float* y){
    const int blocks=(out+3)/4;
    switch(type){
        case 0:dense_dot<0><<<blocks,128>>>(w,a,in,out,stride,y);break;
        case 8:dense_dot<8><<<blocks,128>>>(w,a,in,out,stride,y);break;
        case 12:dense_dot<12><<<blocks,128>>>(w,a,in,out,stride,y);break;
        case 13:dense_dot<13><<<blocks,128>>>(w,a,in,out,stride,y);break;
        case 14:dense_dot<14><<<blocks,128>>>(w,a,in,out,stride,y);break;
        default:throw std::runtime_error("unsupported GPU projection type");
    }
    check(cudaGetLastError());
}
static const std::vector<unsigned> positions={0,1,2,7,15,23,31,39,47,55,63,79,95,111,119,127};
struct Trace {
    std::map<std::pair<unsigned,std::string>,std::vector<Vec>> records;
    explicit Trace(const char* path){
        std::ifstream f(path,std::ios::binary);
        char magic[8];if(!f.read(magic,8)||std::memcmp(magic,"Q4TRACE1",8))throw std::runtime_error("bad trace");
        uint32_t h[3];
        while(f.read(reinterpret_cast<char*>(h),sizeof h)){
            if(h[0]>=128||!h[1]||h[1]>128||!h[2]||h[2]>1000000)throw std::runtime_error("bad trace geometry");
            std::string name(h[1],' ');
            if(!f.read(name.data(),h[1]))throw std::runtime_error("short trace name");
            bool keep=false;
            if(std::find(positions.begin(),positions.end(),h[0])!=positions.end())
                for(unsigned l:{0u,1u,10u})
                    for(const char* n:{"hc_mixed","linear_attn_qkvz","beta_alpha","final_output","linear_attn_out"})
                        if(name==std::string(n)+"-"+std::to_string(l))keep=true;
            if(keep){
                Vec v(h[2]);
                if(!f.read(reinterpret_cast<char*>(v.data()),v.size()*4))throw std::runtime_error("short trace vector");
                for(float x:v)if(!std::isfinite(x))throw std::runtime_error("nonfinite trace");
                records[{h[0],name}].push_back(std::move(v));
            }else{
                f.seekg(std::streamoff(h[2])*4,std::ios::cur);
                if(!f)throw std::runtime_error("trace seek failed");
            }
        }
        if(!f.eof()||f.gcount()!=0)throw std::runtime_error("short trace header");
    }
    const Vec& get(unsigned p,const std::string& n,size_t width,size_t copies=1)const{
        const auto& v=records.at({p,n});
        if(v.size()!=copies||v[0].size()!=width)throw std::runtime_error("bad trace tensor "+n);
        return v[0]; // attention HC is first of the two mixes
    }
};
struct Metric {
    double ss=0,refss=0,maxabs=0;
    size_t count=0,outside=0;
    void add(float a,float b){
        if(!std::isfinite(a)||!std::isfinite(b))throw std::runtime_error("nonfinite dot");
        const double d=double(a)-b;ss+=d*d;refss+=double(b)*b;
        maxabs=std::max(maxabs,std::abs(d));++count;
        outside+=std::abs(d)>2e-5+2e-4*std::abs(double(b));
    }
    bool report(const char* name)const{
        double nrmse=std::sqrt(ss/std::max(refss,1e-30));
        bool ok=count&&outside==0&&nrmse<=2e-5;
        std::cout<<"  "<<name<<" values="<<count<<" max_abs="<<maxabs<<" nrmse="<<nrmse
                 <<" outside="<<outside<<" "<<(ok?"PASS":"FAIL")<<'\n';
        return ok;
    }
};
static bool test(const GgufFile& g,const Trace& t,unsigned layer,const char* name,
                 int in,int out,const char* input_name,const char* output_name,size_t copies){
    std::string suffix="-"+std::to_string(layer),key="blk."+std::to_string(layer)+"."+name;
    auto* p=g.find(key);
    if(!p||p->shape!=std::vector<uint64_t>{uint64_t(in),uint64_t(out)})throw std::runtime_error("unexpected matrix "+key);
    size_t row=dense_row_bytes(p->type,in),bytes=tensor_payload_bytes(*p);
    auto limit=g.file_size()-g.data_start();
    if(bytes!=row*out||p->offset>limit||bytes>limit-p->offset)throw std::runtime_error("bad matrix extent");
    const auto* w=g.tensor_data(*p);
    const auto wt=static_cast<ggml_type>(p->type);
    if(p->type!=0&&p->type!=8&&p->type!=12&&p->type!=13&&p->type!=14)throw std::runtime_error("unsupported probe type");
    const auto* tr=ggml_get_type_traits_cpu(wt);
    if(!tr||!tr->vec_dot||ggml_row_size(wt,in)!=row)throw std::runtime_error("bad GGML weight traits");
    auto at=tr->vec_dot_type;
    auto expected_at=p->type==0?GGML_TYPE_F32:p->type==8?GGML_TYPE_Q8_0:GGML_TYPE_Q8_K;
    size_t abytes=ggml_row_size(at,in);
    size_t expected_bytes=p->type==0?size_t(in)*4:p->type==8?size_t(in/32)*34:size_t(in/256)*292;
    if(at!=expected_at||abytes!=expected_bytes)throw std::runtime_error("unexpected activation format");
    auto* pack=ggml_get_type_traits_cpu(at);
    Device<uint8_t> dw(bytes),da(abytes);Device<float> dy(out);
    check(cudaMemcpy(dw.p,w,bytes,cudaMemcpyHostToDevice));
    std::vector<uint64_t> scratch((abytes+7)/8);
    Vec actual(out);Metric gpu_cpu,cpu_trace,gpu_trace;
    cudaEvent_t begin{},end{};check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
    double ms_sum=0;
    constexpr int repetitions=10;
    for(unsigned pos:positions){
        const auto& x=t.get(pos,std::string(input_name)+suffix,in,copies);
        const auto& y=t.get(pos,std::string(output_name)+suffix,out);
        const void* packed=x.data();
        if(at!=GGML_TYPE_F32){
            if(!pack||!pack->from_float)throw std::runtime_error("missing activation packer");
            pack->from_float(x.data(),scratch.data(),in);packed=scratch.data();
        }
        check(cudaMemcpy(da.p,packed,abytes,cudaMemcpyHostToDevice));
        launch(p->type,dw.p,da.p,in,out,row,dy.p);
        check(cudaEventRecord(begin));
        for(int i=0;i<repetitions;++i)launch(p->type,dw.p,da.p,in,out,row,dy.p);
        check(cudaEventRecord(end));check(cudaEventSynchronize(end));
        float ms=0;check(cudaEventElapsedTime(&ms,begin,end));ms_sum+=ms/repetitions;
        check(cudaMemcpy(actual.data(),dy.p,size_t(out)*4,cudaMemcpyDeviceToHost));
        for(int r=0;r<out;++r){
            float cpu=0;
            tr->vec_dot(in,&cpu,0,w+size_t(r)*row,0,packed,0,1);
            gpu_cpu.add(actual[r],cpu);cpu_trace.add(cpu,y[r]);gpu_trace.add(actual[r],y[r]);
        }
    }
    check(cudaEventDestroy(begin));check(cudaEventDestroy(end));
    std::cout<<key<<" type="<<p->type<<" act_type="<<at<<" in="<<in<<" out="<<out
             <<" samples="<<positions.size()<<" weight_bytes="<<bytes
             <<" kernel_ms_avg="<<ms_sum/positions.size()<<'\n';
    bool ok=gpu_cpu.report("GPU vs CPU dot");
    ok=cpu_trace.report("CPU dot vs llama trace")&&ok;
    ok=gpu_trace.report("GPU vs llama trace")&&ok;
    return ok;
}
int main(int argc,char** argv){
    try{
        if(argc!=3)throw std::runtime_error("usage: q4-cuda-dense MODEL llama.f32.trace");
        check(cudaSetDevice(0));cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
        if(prop.major<6||(prop.major==6&&prop.minor<1))throw std::runtime_error("DP4A requires sm_61 or newer");
        std::cout<<"DEVICE "<<prop.name<<" sm_"<<prop.major<<prop.minor<<"\nMODE CUDA_DP4A_CPU_PACK_DIAGNOSTIC\n";
        GgufFile g(argv[1]);auto* arch=g.get("general.architecture");
        if(!arch||arch->s!="qwen4exp")throw std::runtime_error("wrong architecture");
        ggml_cpu_init();Trace trace(argv[2]);bool ok=true;
        for(unsigned l:{0u,1u,10u}){
            ok=test(g,trace,l,"attn_qkv_gate.weight",2048,12288,"hc_mixed","linear_attn_qkvz",2)&&ok;
            ok=test(g,trace,l,"ssm_beta_alpha.weight",2048,64,"hc_mixed","beta_alpha",2)&&ok;
            ok=test(g,trace,l,"ssm_out.weight",4096,2048,"final_output","linear_attn_out",1)&&ok;
        }
        std::cout<<"QWEN4 CUDA DENSE DP4A PROJECTIONS: "<<(ok?"PASS":"FAIL")<<'\n';return ok?0:1;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
