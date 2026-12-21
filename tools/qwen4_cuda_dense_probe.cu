// SM75 dense projection diagnostic: GGML CPU activation packing, native
// CUDA DP4A dot products on original GGUF blocks. No weight expansion.
// --gpu-pack additionally exercises native Q8 activation packing.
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

__device__ void put16(uint8_t* p,unsigned v){p[0]=uint8_t(v);p[1]=uint8_t(v>>8);}
__device__ void put32(uint8_t* p,unsigned v){for(int i=0;i<4;++i)p[i]=uint8_t(v>>(8*i));}

// Explicit IEEE binary16 round-to-nearest-even conversion for a nonnegative
// float scale. Avoid dependence on the CUDA half intrinsics / byte-store
// lowering in this compatibility path. Covers zero, subnormals and overflow.
__device__ uint16_t scale_fp16_rne(float x){
    const unsigned bits=__float_as_uint(x);
    const unsigned exp=(bits>>23)&255u,frac=bits&0x7fffffu;
    if(exp==255u)return frac?0x7e00u:0x7c00u;
    if(exp==0u)return 0;
    const int e=int(exp)-127;
    if(e>15)return 0x7c00u;
    if(e<-25)return 0;
    if(e<-14){
        const unsigned m=frac|0x800000u;
        const int shift=-e-1;
        const unsigned base=m>>shift,rem=m&((1u<<shift)-1u),half=1u<<(shift-1);
        return uint16_t(base+(rem>half||(rem==half&&(base&1u))));
    }
    const unsigned base=(unsigned(e+15)<<10)|(frac>>13);
    const unsigned rem=frac&8191u;
    return uint16_t(base+(rem>4096u||(rem==4096u&&(base&1u))));
}
__global__ void test_scale_conversion(const float* x,uint16_t* out,int n){
    int i=threadIdx.x;
    if(i<n)out[i]=scale_fp16_rne(x[i]);
}
static void check_scale_conversion(){
    const float x[]={0.f,1.f,1.f+0x1p-11f,1.f+0x3p-11f,
                     0x1p-24f,0x1p-25f,0x3p-25f,65504.f,65520.f,
                     0x1.8e8p-9f};
    const uint16_t expected[]={0,0x3c00,0x3c00,0x3c02,1,0,2,0x7bff,0x7c00,0x1a3a};
    constexpr int n=sizeof(x)/sizeof(x[0]);
    Device<float> dx(n);Device<uint16_t> dy(n);
    uint16_t got[n]{};
    check(cudaMemcpy(dx.p,x,sizeof(x),cudaMemcpyHostToDevice));
    test_scale_conversion<<<1,32>>>(dx.p,dy.p,n);check(cudaGetLastError());
    check(cudaMemcpy(got,dy.p,sizeof(got),cudaMemcpyDeviceToHost));
    for(int i=0;i<n;++i)if(got[i]!=expected[i]){
        std::cerr<<"FP16 case="<<i<<" got="<<got[i]<<" expected="<<expected[i]<<'\n';
        throw std::runtime_error("FP16 scale conversion self-test failed");
    }
    std::cout<<"FP16 SCALE CONVERSION SELF-TEST: PASS "<<n<<"/"<<n<<'\n';
}

// Q8_0: unsigned scale and signed code. Q8_K: scale sign follows
// the signed extremum, with first-index tie breaking, and 16 block sums.
// Exact CPU compatibility is measured, not assumed.
template<int N>
__global__ void pack_q8(const float* x,uint8_t* dst){
    const int j=threadIdx.x;
    const float v=x[blockIdx.x*N+j];
    __shared__ float vals[N];
    __shared__ int index[N],codes[N];
    __shared__ float inv;
    vals[j]=v;index[j]=j;
    __syncthreads();
    for(int off=N/2;off;off/=2){
        if(j<off){
            const float a=fabsf(vals[j]),b=fabsf(vals[j+off]);
            if(b>a||(b==a&&index[j+off]<index[j])){
                vals[j]=vals[j+off];index[j]=index[j+off];
            }
        }
        __syncthreads();
    }
    uint8_t* p=dst+size_t(blockIdx.x)*(N==32?34:292);
    if(j==0){
        const float m=vals[0];
        float d=0;
        if constexpr(N==32){
            d=__fdiv_rn(fabsf(m),127.f);
            inv=m==0?0:__fdiv_rn(127.f,fabsf(m));
            // Q8_0 stride 34 and cudaMalloc base are both 2-byte aligned.
            *reinterpret_cast<uint16_t*>(p)=scale_fp16_rne(d);
        }else{
            inv=m==0?0:__fdiv_rn(-127.f,m);
            d=m==0?0:__fdiv_rn(1.f,inv);
            put32(p,__float_as_uint(d));
        }
    }
    __syncthreads();
    const int r=__float2int_rn(__fmul_rn(v,inv));
    const int q=r<-128?-128:r>127?127:r;
    codes[j]=q;
    p[(N==32?2:4)+j]=uint8_t(q);
    if constexpr(N==256){
        __syncthreads();
        if(j<16){
            int sum=0;for(int k=0;k<16;++k)sum+=codes[j*16+k];
            put16(p+260+j*2,unsigned(sum));
        }
    }
}
static void launch_pack(ggml_type at,const float* x,int in,uint8_t* p){
    if(at==GGML_TYPE_Q8_0)pack_q8<32><<<in/32,32>>>(x,p);
    else if(at==GGML_TYPE_Q8_K)pack_q8<256><<<in/256,256>>>(x,p);
    else throw std::runtime_error("unsupported GPU pack type");
    check(cudaGetLastError());
}
struct PackMetric{
    size_t blocks=0,scales=0,codes=0,sums=0,exact=0;
    int max_code_delta=0;
    bool first=true;
    void add(ggml_type at,const uint8_t* a,const uint8_t* b,int width){
        const int n=at==GGML_TYPE_Q8_0?32:256,head=n==32?2:4,stride=n==32?34:292;
        for(int i=0;i<width/n;++i,a+=stride,b+=stride){
            ++blocks;
            const bool sc=std::memcmp(a,b,head)!=0;scales+=sc;
            bool cd=false,sd=false;
            for(int j=0;j<n;++j){
                int aa=int(a[head+j]),bb=int(b[head+j]);
                if(aa>=128)aa-=256;if(bb>=128)bb-=256;
                int diff=std::abs(aa-bb);
                codes+=diff!=0;cd|=diff!=0;max_code_delta=std::max(max_code_delta,diff);
            }
            if(n==256)for(int j=0;j<16;++j){
                bool diff=std::memcmp(a+260+2*j,b+260+2*j,2)!=0;
                sums+=diff;sd|=diff;
            }
            exact+=!(sc||cd||sd);
            if(first&&(sc||cd||sd)){
                first=false;
                std::cout<<"  FIRST_PACK_DIFFERENCE block="<<i<<" scale_gpu_bytes=";
                for(int j=0;j<head;++j)std::cout<<unsigned(a[j])<<",";
                std::cout<<" cpu_bytes=";
                for(int j=0;j<head;++j)std::cout<<unsigned(b[j])<<",";
                std::cout<<" codes_changed="<<cd<<" sums_changed="<<sd<<'\n';
            }
        }
    }
    bool report()const{
        bool ok=blocks&&exact==blocks;
        std::cout<<"  PACK BIT EXACT blocks="<<exact<<"/"<<blocks
                 <<" scale_blocks_changed="<<scales<<" codes_changed="<<codes
                 <<" sums_changed="<<sums<<" max_code_delta="<<max_code_delta
                 <<" "<<(ok?"PASS":"FAIL")<<'\n';
        return ok;
    }
};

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
                 int in,int out,const char* input_name,const char* output_name,size_t copies,bool gpu_pack){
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
    Device<uint8_t> dw(bytes),da(abytes);Device<float> dy(out),dx(in);
    check(cudaMemcpy(dw.p,w,bytes,cudaMemcpyHostToDevice));
    std::vector<uint64_t> scratch((abytes+7)/8);
    Vec actual(out);Metric gpu_cpu,cpu_trace,gpu_trace;
    std::vector<uint8_t> gpu_bytes(abytes);PackMetric packing;
    const bool native_pack=gpu_pack&&at!=GGML_TYPE_F32;
    double pack_ms=0;
    cudaEvent_t begin{},end{};check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
    double ms_sum=0;
    constexpr int repetitions=10;
    for(unsigned pos:positions){
        const auto& x=t.get(pos,std::string(input_name)+suffix,in,copies);
        const auto& y=t.get(pos,std::string(output_name)+suffix,out);
        const void* packed=x.data();
        if(at!=GGML_TYPE_F32){
            if(!pack||!pack->from_float)throw std::runtime_error("missing activation packer");
            std::fill(scratch.begin(),scratch.end(),0);
            pack->from_float(x.data(),scratch.data(),in);packed=scratch.data();
        }
        if(native_pack){
            check(cudaMemcpy(dx.p,x.data(),size_t(in)*4,cudaMemcpyHostToDevice));
            launch_pack(at,dx.p,in,da.p);
            check(cudaEventRecord(begin));
            for(int i=0;i<repetitions;++i)launch_pack(at,dx.p,in,da.p);
            check(cudaEventRecord(end));check(cudaEventSynchronize(end));
            float pm=0;check(cudaEventElapsedTime(&pm,begin,end));pack_ms+=pm/repetitions;
            check(cudaMemcpy(gpu_bytes.data(),da.p,abytes,cudaMemcpyDeviceToHost));
            packing.add(at,gpu_bytes.data(),static_cast<const uint8_t*>(packed),in);
        }else check(cudaMemcpy(da.p,packed,abytes,cudaMemcpyHostToDevice));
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
    bool ok=true;
    if(native_pack){
        std::cout<<"  pack_kernel_ms_avg="<<pack_ms/positions.size()<<'\n';
        ok=packing.report();
    }
    ok=gpu_cpu.report("GPU vs CPU dot")&&ok;
    ok=cpu_trace.report("CPU dot vs llama trace")&&ok;
    ok=gpu_trace.report("GPU vs llama trace")&&ok;
    return ok;
}
int main(int argc,char** argv){
    try{
        bool gpu_pack=argc==4&&std::string(argv[3])=="--gpu-pack";
        if(argc!=3&&!gpu_pack)throw std::runtime_error("usage: q4-cuda-dense MODEL llama.f32.trace [--gpu-pack]");
        check(cudaSetDevice(0));cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
        if(prop.major<6||(prop.major==6&&prop.minor<1))throw std::runtime_error("DP4A requires sm_61 or newer");
        std::cout<<"DEVICE "<<prop.name<<" sm_"<<prop.major<<prop.minor<<"\nMODE "<<(gpu_pack?"CUDA_DP4A_GPU_PACK":"CUDA_DP4A_CPU_PACK_DIAGNOSTIC")<<'\n';
        GgufFile g(argv[1]);auto* arch=g.get("general.architecture");
        if(!arch||arch->s!="qwen4exp")throw std::runtime_error("wrong architecture");
        if(gpu_pack)check_scale_conversion();
        ggml_cpu_init();Trace trace(argv[2]);bool ok=true;
        for(unsigned l:{0u,1u,10u}){
            ok=test(g,trace,l,"attn_qkv_gate.weight",2048,12288,"hc_mixed","linear_attn_qkvz",2,gpu_pack)&&ok;
            ok=test(g,trace,l,"ssm_beta_alpha.weight",2048,64,"hc_mixed","beta_alpha",2,gpu_pack)&&ok;
            ok=test(g,trace,l,"ssm_out.weight",4096,2048,"final_output","linear_attn_out",1,gpu_pack)&&ok;
        }
        std::cout<<(gpu_pack?"QWEN4 CUDA NATIVE Q8 PACK + DP4A: ":"QWEN4 CUDA DENSE DP4A PROJECTIONS: ")<<(ok?"PASS":"FAIL")<<'\n';return ok?0:1;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
