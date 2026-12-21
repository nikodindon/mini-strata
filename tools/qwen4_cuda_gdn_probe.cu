// SM75 native GDN state probe. Default: CPU preparation and CUDA recurrence.
// --full: CUDA preparation, convolution history, recurrence and gated output.
// Both modes consume reference projections; neither is a complete layer.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/gated_delta.hpp"
#include "strata/qwen4/dense_projection.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

using namespace strata;
using namespace strata::qwen4;
using W=GdnWeights;
using Vec=std::vector<float>;
static constexpr size_t S=W::HV*W::D*W::D;
static constexpr size_t IN=2*W::Q+2*W::V+2*W::HV;
static constexpr size_t OUT=2*W::V;
static void check(cudaError_t e){if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}

template<class T> struct Device {
    T* p=nullptr;
    explicit Device(size_t n){check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T)));}
    ~Device(){if(p)cudaFree(p);}
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};

__device__ float sigmoid_device(float x) {
    if(x>=0) return 1.f/(1.f+expf(-x));
    const float e=expf(x); return e/(1.f+e);
}

// Projected input: [QKV,Z,beta raw,alpha raw]. Packed recurrent input:
// [Q,K,V,beta,gate,Z]. History is token-major, oldest first.
__global__ void gdn_prepare_conv(float* history,const float* projected,
                                 const float* conv,float* packed) {
    const int c=blockIdx.x*blockDim.x+threadIdx.x;
    if(c>=W::C)return;
    float sum=0;
    for(int t=0;t<W::K-1;++t)
        sum=__fadd_rn(sum,__fmul_rn(history[t*W::C+c],conv[c*W::K+t]));
    sum=__fadd_rn(sum,__fmul_rn(projected[c],conv[c*W::K+W::K-1]));
    packed[c]=sum*sigmoid_device(sum);
    for(int t=0;t<W::K-2;++t)history[t*W::C+c]=history[(t+1)*W::C+c];
    history[(W::K-2)*W::C+c]=projected[c];
    if(c<W::V)packed[W::C+2*W::HV+c]=projected[W::C+c];
}
__global__ void gdn_prepare_heads(float* packed,const float* projected,
                                  const float* dt,const float* aa,float eps) {
    const int h=blockIdx.x,j=threadIdx.x;
    float* p=packed+h*W::D;
    __shared__ float inv;
    if(j==0){
        double ss=0;
        for(int i=0;i<W::D;++i)ss+=double(p[i])*double(p[i]);
        inv=1.f/sqrtf(float(ss)+eps);
        const float* ba=projected+W::C+W::V;
        const float x=ba[W::HV+h]+dt[h];
        packed[W::C+h]=sigmoid_device(ba[h]);
        packed[W::C+W::HV+h]=aa[h]*(fmaxf(x,0.f)+log1pf(expf(-fabsf(x))));
    }
    __syncthreads();
    p[j]*=inv;
}

// State layout on device: [head][key][value], transposed vs CPU [head][value][key].
// One CTA per value head, each lane owns one value coordinate; accesses across
// lanes are coalesced. Double sums are intentional correctness-first baselines.
__global__ void gdn_step(float* state,const float* in,const float* norm,float eps,float* out) {
    constexpr int D=W::D,HK=W::HK,HV=W::HV,Q=W::Q,V=W::V;
    const int h=blockIdx.x,j=threadIdx.x;
    const float* q=in+(h%HK)*D;
    const float* k=in+Q+(h%HK)*D;
    const float* v=in+2*Q;
    const float* beta=v+V;
    const float* gate=beta+HV;
    const float* z=gate+HV;
    const float decay=expf(gate[h]);
    double pred=0;
    for(int i=0;i<D;++i){
        float& m=state[(h*D+i)*D+j];
        m=__fmul_rn(m,decay);
        pred+=double(m)*double(k[i]);
    }
    const int p=h*D+j;
    const float delta=__fmul_rn(__fsub_rn(v[p],float(pred)),beta[h]);
    double sum=0;
    for(int i=0;i<D;++i){
        float& m=state[(h*D+i)*D+j];
        m=__fadd_rn(m,__fmul_rn(delta,k[i]));
        sum+=double(m)*double(q[i]);
    }
    const float y=float(sum)/sqrtf(float(D));
    out[p]=y;
    __shared__ float values[D];
    __shared__ float inv;
    values[j]=y;
    __syncthreads();
    if(j==0){
        double ss=0;
        for(int i=0;i<D;++i)ss+=double(values[i])*double(values[i]);
        inv=1.f/sqrtf(float(ss/D)+eps);
    }
    __syncthreads();
    const float zz=z[p];
    const float sig=zz>=0?1.f/(1.f+expf(-zz)):expf(zz)/(1.f+expf(zz));
    out[V+p]=((y*inv)*norm[j])*sig;
}

struct Inputs { Vec qkvz,ba,gated; };
using Records=std::map<std::pair<unsigned,unsigned>,Inputs>;
static Records trace(const char* path) {
    std::ifstream f(path,std::ios::binary);
    char magic[8]; if(!f.read(magic,8)||std::memcmp(magic,"Q4TRACE1",8))throw std::runtime_error("invalid trace");
    Records records;uint32_t h[3];unsigned steps=0;
    while(f.read(reinterpret_cast<char*>(h),sizeof h)){
        if(h[0]>=128||!h[1]||h[1]>128||!h[2]||h[2]>1000000)throw std::runtime_error("invalid trace geometry");
        steps=std::max(steps,h[0]+1);
        std::string name(h[1],' ');
        if(!f.read(name.data(),h[1]))throw std::runtime_error("short trace name");
        Vec* dst=nullptr;size_t expected=0;
        for(unsigned l:{0u,1u,10u}){
            std::string suffix="-"+std::to_string(l);
            if(name=="linear_attn_qkvz"+suffix){dst=&records[{h[0],l}].qkvz;expected=W::C+W::V;}
            else if(name=="beta_alpha"+suffix){dst=&records[{h[0],l}].ba;expected=2*W::HV;}
            else if(name=="final_output"+suffix){dst=&records[{h[0],l}].gated;expected=W::V;}
        }
        if(dst){
            if(!dst->empty()||h[2]!=expected)throw std::runtime_error("duplicate/bad selected trace tensor");
            dst->resize(h[2]);
            if(!f.read(reinterpret_cast<char*>(dst->data()),h[2]*sizeof(float)))throw std::runtime_error("short trace values");
            for(float x:*dst)if(!std::isfinite(x))throw std::runtime_error("nonfinite trace");
        }else{
            f.seekg(std::streamoff(h[2])*4,std::ios::cur);
            if(!f)throw std::runtime_error("trace seek failed");
        }
    }
    if(!f.eof()||f.gcount()!=0||!steps||records.size()!=steps*3)throw std::runtime_error("incomplete trace");
    for(unsigned p=0;p<steps;++p)for(unsigned l:{0u,1u,10u}){
        auto& r=records.at({p,l});
        if(r.qkvz.size()!=W::C+W::V||r.ba.size()!=2*W::HV||r.gated.size()!=W::V)
            throw std::runtime_error("missing selected trace tensor");
    }
    return records;
}
static Vec weight(const GgufFile& g,const std::string& n,const std::vector<uint64_t>& shape){
    auto* p=g.find(n);
    if(!p||p->shape!=shape||(p->type!=0&&p->type!=1&&p->type!=30))throw std::runtime_error("unexpected tensor "+n);
    auto bytes=tensor_payload_bytes(*p),limit=g.file_size()-g.data_start();
    if(!bytes||p->offset>limit||bytes>limit-p->offset)throw std::runtime_error("invalid tensor extent");
    Vec v(p->elements());decode_dense_row(p->type,g.tensor_data(*p),bytes,v.data(),v.size());return v;
}
struct Metric{
    double ss=0,refss=0,maxabs=0;
    size_t count=0,outside=0;
    void add(float a,float b){
        if(!std::isfinite(a)||!std::isfinite(b))throw std::runtime_error("nonfinite comparison");
        const double d=double(a)-b;ss+=d*d;refss+=double(b)*b;
        maxabs=std::max(maxabs,std::abs(d));++count;
        outside+=std::abs(d)>2e-5+2e-4*std::abs(double(b));
    }
    bool report(const char* name)const{
        const double nrmse=std::sqrt(ss/std::max(refss,1e-30));
        const bool ok=count&&outside==0&&nrmse<=2e-4;
        std::cout<<name<<" values="<<count<<" max_abs="<<maxabs<<" nrmse="<<nrmse
                 <<" outside="<<outside<<" "<<(ok?"PASS":"FAIL")<<'\n';
        return ok;
    }
};
static Vec pack(const GdnResult& r,const Vec& qkvz){
    Vec x;x.reserve(IN);
    for(const Vec* v:{&r.q,&r.k,&r.v,&r.beta,&r.gate})x.insert(x.end(),v->begin(),v->end());
    x.insert(x.end(),qkvz.begin()+W::C,qkvz.end());
    if(x.size()!=IN)throw std::runtime_error("packed geometry");
    return x;
}
int main(int argc,char** argv){
    try{
        const bool full=argc==4&&std::string(argv[3])=="--full";
        if(argc!=3&&!full)throw std::runtime_error("usage: q4-cuda-gdn MODEL llama.f32.trace [--full]");
        std::cout<<"MODE "<<(full?"CUDA_FULL_STATE":"CUDA_RECURRENT_CORE")<<'\n';
        cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
        check(cudaSetDevice(0));
        std::cout<<"DEVICE "<<prop.name<<" sm_"<<prop.major<<prop.minor<<'\n';
        auto refs=trace(argv[2]);unsigned steps=refs.size()/3;
        GgufFile g(argv[1]);
        auto* arch=g.get("general.architecture");auto* eps=g.get("qwen4exp.attention.layer_norm_rms_epsilon");
        if(!arch||arch->s!="qwen4exp"||!eps)throw std::runtime_error("wrong model");
        Device<float> state(S),input(IN),norm(W::D),output(OUT);
        Device<float> projected(IN),history((W::K-1)*W::C),conv(W::K*W::C),dt(W::HV),aa(W::HV);
        cudaEvent_t begin{},end{};check(cudaEventCreate(&begin));check(cudaEventCreate(&end));
        bool ok=true;
        for(unsigned layer:{0u,1u,10u}){
            std::string p="blk."+std::to_string(layer)+".";
            W w;w.eps=float(eps->f);
            w.conv=weight(g,p+"ssm_conv1d.weight",{W::K,W::C});
            w.dt=weight(g,p+"ssm_dt.bias",{W::HV});
            w.a=weight(g,p+"ssm_a",{W::HV});
            w.norm=weight(g,p+"ssm_norm.weight",{W::D});w.validate();
            check(cudaMemcpy(norm.p,w.norm.data(),W::D*4,cudaMemcpyHostToDevice));
            if(full){
                check(cudaMemcpy(conv.p,w.conv.data(),W::K*W::C*4,cudaMemcpyHostToDevice));
                check(cudaMemcpy(dt.p,w.dt.data(),W::HV*4,cudaMemcpyHostToDevice));
                check(cudaMemcpy(aa.p,w.a.data(),W::HV*4,cudaMemcpyHostToDevice));
            }
            auto reset=[&](){
                check(cudaMemset(state.p,0,S*4));
                if(full)check(cudaMemset(history.p,0,(W::K-1)*W::C*4));
            };
            reset();GdnState cpu;
            Metric raw,post,ref,state_metric,qk_metric,v_metric,ba_metric,z_metric;double elapsed=0;
            std::vector<Vec> prefix_inputs,prefix_outputs;
            Vec actual(OUT),matrix(S),prepared(IN),hist((W::K-1)*W::C);
            auto run=[&](const Vec& x,bool time){
                check(cudaMemcpy(full?projected.p:input.p,x.data(),IN*4,cudaMemcpyHostToDevice));
                if(time)check(cudaEventRecord(begin));
                if(full){
                    gdn_prepare_conv<<<(W::C+255)/256,256>>>(history.p,projected.p,conv.p,input.p);
                    check(cudaGetLastError());
                    gdn_prepare_heads<<<2*W::HK,W::D>>>(input.p,projected.p,dt.p,aa.p,w.eps);
                    check(cudaGetLastError());
                }
                gdn_step<<<W::HV,W::D>>>(state.p,input.p,norm.p,w.eps,output.p);
                check(cudaGetLastError());
                if(time){check(cudaEventRecord(end));check(cudaEventSynchronize(end));float ms=0;check(cudaEventElapsedTime(&ms,begin,end));elapsed+=ms;}
                check(cudaMemcpy(actual.data(),output.p,OUT*4,cudaMemcpyDeviceToHost));
                return actual;
            };
            for(unsigned pos=0;pos<steps;++pos){
                auto& r=refs.at({pos,layer});auto expected=cpu.step(w,r.qkvz,r.ba);
                auto packed=pack(expected,r.qkvz);
                Vec x=full?r.qkvz:packed;
                if(full)x.insert(x.end(),r.ba.begin(),r.ba.end());
                if(x.size()!=IN)throw std::runtime_error("input geometry");
                run(x,true);
                if(full){
                    check(cudaMemcpy(prepared.data(),input.p,IN*4,cudaMemcpyDeviceToHost));
                    for(size_t j=0;j<IN;++j){
                        auto& m=j<2*W::Q?qk_metric:j<W::C?v_metric:j<W::C+2*W::HV?ba_metric:z_metric;
                        m.add(prepared[j],packed[j]);
                    }
                }
                for(size_t j=0;j<W::V;++j){
                    raw.add(actual[j],expected.output[j]);
                    post.add(actual[W::V+j],expected.gated[j]);
                    ref.add(actual[W::V+j],r.gated[j]);
                }
                if(pos<8){prefix_inputs.push_back(std::move(x));prefix_outputs.push_back(actual);}
            }
            check(cudaMemcpy(matrix.data(),state.p,S*4,cudaMemcpyDeviceToHost));
            for(size_t h=0;h<W::HV;++h)for(size_t j=0;j<W::D;++j)for(size_t i=0;i<W::D;++i)
                state_metric.add(matrix[(h*W::D+i)*W::D+j],cpu.matrix[(h*W::D+j)*W::D+i]);
            std::cout<<"LAYER "<<layer<<" tokens="<<steps<<" kernel_ms_avg="<<elapsed/steps<<'\n';
            ok=raw.report("raw vs scalar")&&ok;
            ok=post.report("gated vs scalar")&&ok;
            ok=ref.report("gated vs llama trace")&&ok;
            ok=state_metric.report("final state vs scalar")&&ok;
            if(full){
                ok=qk_metric.report("prepared QK vs scalar")&&ok;
                ok=v_metric.report("prepared V vs scalar")&&ok;
                ok=ba_metric.report("prepared beta/gate vs scalar")&&ok;
                ok=z_metric.report("bypass Z vs scalar")&&ok;
                check(cudaMemcpy(hist.data(),history.p,hist.size()*4,cudaMemcpyDeviceToHost));
                const bool history_ok=std::memcmp(hist.data(),cpu.history.data(),hist.size()*4)==0;
                std::cout<<"CONV HISTORY BIT EXACT "<<(history_ok?"PASS":"FAIL")<<'\n';
                ok=ok&&history_ok;
            }
            reset();bool replay=true;
            for(size_t i=0;i<prefix_inputs.size();++i){
                run(prefix_inputs[i],false);
                replay=replay&&std::memcmp(actual.data(),prefix_outputs[i].data(),OUT*4)==0;
            }
            std::cout<<"GPU RESET REPLAY "<<(replay?"PASS":"FAIL")<<'\n';ok=ok&&replay;
        }
        check(cudaEventDestroy(begin));check(cudaEventDestroy(end));
        std::cout<<(full?"QWEN4 CUDA GDN FULL STATE PATH: ":"QWEN4 CUDA GDN RECURRENT CORE: ")<<(ok?"PASS":"FAIL")<<'\n';
        return ok?0:1;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
