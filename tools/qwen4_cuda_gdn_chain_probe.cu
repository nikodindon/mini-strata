// Whole GDN operator (excluding HC/FFN) driven by reference HC mixed input.
// Quantized weights, activation pack, convolution, recurrent state and all
// projections stay on GPU. Reference trace is only used for inputs/checks.
// No GGML library needed. Each sampled layer has its own independent run.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/dense_projection.hpp"
#include "strata/qwen4/cuda_probe_kernels.cuh"
#include <algorithm>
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
using namespace strata::qwen4::cuda_probe;
using Vec=std::vector<float>;
static constexpr unsigned N=2048,STEPS=128;
struct Record { Vec hc,qkvz,ba,gated,out; unsigned hc_copies=0; };
using Records=std::map<std::pair<unsigned,unsigned>,Record>;
static Records trace(const char* path){
    std::ifstream f(path,std::ios::binary);
    char magic[8];if(!f.read(magic,8)||std::memcmp(magic,"Q4TRACE1",8))throw std::runtime_error("bad trace");
    Records records;uint32_t h[3];
    while(f.read(reinterpret_cast<char*>(h),sizeof h)){
        if(h[0]>=STEPS||!h[1]||h[1]>128||!h[2]||h[2]>1000000)throw std::runtime_error("bad trace geometry");
        std::string name(h[1],' ');
        if(!f.read(name.data(),h[1]))throw std::runtime_error("short trace name");
        Vec* dst=nullptr;size_t expected=0;
        for(unsigned l:{0u,1u,10u}){
            const auto suffix="-"+std::to_string(l);
            if(name=="hc_mixed"+suffix){
                auto& r=records[{h[0],l}];
                if(++r.hc_copies==1){dst=&r.hc;expected=N;}
                else if(r.hc_copies!=2||h[2]!=N)throw std::runtime_error("bad HC occurrence");
            }else if(name=="linear_attn_qkvz"+suffix){dst=&records[{h[0],l}].qkvz;expected=W::C+W::V;}
            else if(name=="beta_alpha"+suffix){dst=&records[{h[0],l}].ba;expected=2*W::HV;}
            else if(name=="final_output"+suffix){dst=&records[{h[0],l}].gated;expected=W::V;}
            else if(name=="linear_attn_out"+suffix){dst=&records[{h[0],l}].out;expected=N;}
        }
        if(dst){
            if(!dst->empty()||h[2]!=expected)throw std::runtime_error("bad selected trace tensor");
            dst->resize(h[2]);
            if(!f.read(reinterpret_cast<char*>(dst->data()),dst->size()*4))throw std::runtime_error("short trace");
            for(float x:*dst)if(!std::isfinite(x))throw std::runtime_error("nonfinite reference");
        }else{
            f.seekg(std::streamoff(h[2])*4,std::ios::cur);
            if(!f)throw std::runtime_error("trace seek failed");
        }
    }
    if(!f.eof()||f.gcount()!=0||records.size()!=STEPS*3)throw std::runtime_error("incomplete trace");
    for(unsigned p=0;p<STEPS;++p)for(unsigned l:{0u,1u,10u}){
        auto& r=records.at({p,l});
        if(r.hc_copies!=2||r.hc.size()!=N||r.qkvz.size()!=W::C+W::V||r.ba.size()!=2*W::HV||r.gated.size()!=W::V||r.out.size()!=N)
            throw std::runtime_error("missing selected tensor");
    }
    return records;
}
static const TensorInfo& tensor(const GgufFile& g,const std::string& n,const std::vector<uint64_t>& shape){
    auto* p=g.find(n);
    if(!p||p->shape!=shape)throw std::runtime_error("bad tensor "+n);
    const auto bytes=tensor_payload_bytes(*p),limit=g.file_size()-g.data_start();
    if(!bytes||p->offset>limit||bytes>limit-p->offset)throw std::runtime_error("bad extent "+n);
    return *p;
}
static Vec weight(const GgufFile& g,const std::string& n,const std::vector<uint64_t>& shape){
    const auto& t=tensor(g,n,shape);
    if(t.type!=0&&t.type!=1&&t.type!=30)throw std::runtime_error("unexpected small weight type");
    Vec v(t.elements());decode_dense_row(t.type,g.tensor_data(t),tensor_payload_bytes(t),v.data(),v.size());
    return v;
}
template<class T> static void upload(Device<T>& d,const std::vector<T>& v){
    check(cudaMemcpy(d.p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
}
template<class T> static void download(std::vector<T>& v,const T* d){
    check(cudaMemcpy(v.data(),d,v.size()*sizeof(T),cudaMemcpyDeviceToHost));
}
struct Matrix {
    int in,out;uint32_t type,at;size_t stride,bytes,pack_bytes;Device<uint8_t> data;
    Matrix(const GgufFile& g,const std::string& n,int i,int o)
        :in(i),out(o),type(tensor(g,n,{uint64_t(i),uint64_t(o)}).type),
         at(type==0?0:type==8?8:15),stride(dense_row_bytes(type,in)),
         bytes(stride*out),pack_bytes(at==0?size_t(in)*4:at==8?size_t(in/32)*34:size_t(in/256)*292),data(bytes){
        const auto& t=tensor(g,n,{uint64_t(i),uint64_t(o)});
        if((type!=0&&type!=8&&type!=12&&type!=13&&type!=14)||tensor_payload_bytes(t)!=bytes)
            throw std::runtime_error("unsupported GDN matrix "+n);
        check(cudaMemcpy(data.p,g.tensor_data(t),bytes,cudaMemcpyHostToDevice));
    }
    void run(const float* x,uint8_t* scratch,float* y)const{
        const uint8_t* a=reinterpret_cast<const uint8_t*>(x);
        if(at){launch_pack(at,x,in,scratch);a=scratch;}
        launch(type,data.p,a,in,out,stride,y);
    }
};
struct Metric{
    double ss=0,refss=0,maxabs=0;
    size_t count=0,outside=0;int first=-1;
    void add(float a,float b,int pos){
        if(!std::isfinite(a)||!std::isfinite(b))throw std::runtime_error("nonfinite comparison");
        double d=double(a)-b;ss+=d*d;refss+=double(b)*b;
        maxabs=std::max(maxabs,std::abs(d));++count;
        if(std::abs(d)>2e-5+2e-4*std::abs(double(b))){++outside;if(first<0)first=pos;}
    }
    void add(const Vec& a,const Vec& b,int pos){
        if(a.size()!=b.size())throw std::runtime_error("metric geometry");
        for(size_t i=0;i<a.size();++i)add(a[i],b[i],pos);
    }
    bool report(const char* name,double limit=2e-5)const{
        double nrmse=std::sqrt(ss/std::max(refss,1e-30));
        bool ok=count&&outside==0&&nrmse<=limit;
        std::cout<<"  "<<name<<" values="<<count<<" max_abs="<<maxabs<<" nrmse="<<nrmse<<" outside="<<outside
                 <<" first_outside_pos="<<first<<" "<<(ok?"PASS":"FAIL")<<'\n';
        return ok;
    }
};
// Make two counterfactual packed activations. Codes (and K block sums)
// are copied together; scales are copied separately. All four combinations
// use the identical native GPU dot. No counterfactual affects the real chain.
static void counterfactual(uint32_t at,const std::vector<uint8_t>& actual,
                           const std::vector<uint8_t>& ref,
                           std::vector<uint8_t>& actual_codes,
                           std::vector<uint8_t>& actual_scales,
                           size_t& changed_codes,size_t& changed_scales){
    const size_t n=at==8?32:256,head=at==8?2:4,stride=at==8?34:292;
    if(actual.size()!=ref.size()||actual.size()%stride)throw std::runtime_error("counterfactual geometry");
    actual_codes=actual;actual_scales=ref;
    changed_codes=changed_scales=0;
    for(size_t off=0;off<actual.size();off+=stride){
        std::copy_n(ref.data()+off,head,actual_codes.data()+off);
        std::copy_n(actual.data()+off,head,actual_scales.data()+off);
        changed_scales+=std::memcmp(actual.data()+off,ref.data()+off,head)!=0;
        for(size_t j=0;j<n;++j)changed_codes+=actual[off+head+j]!=ref[off+head+j];
    }
}
struct PackDiff{
    size_t blocks=0,scales=0,codes=0,sums=0;int max_delta=0,first=-1;
    void add(uint32_t at,const std::vector<uint8_t>& a,const std::vector<uint8_t>& b,int pos){
        if(a.size()!=b.size())throw std::runtime_error("pack geometry");
        int n=at==8?32:256,head=at==8?2:4,stride=at==8?34:292;
        if(a.size()%stride)throw std::runtime_error("pack stride");
        for(size_t off=0;off<a.size();off+=stride){
            ++blocks;scales+=std::memcmp(a.data()+off,b.data()+off,head)!=0;
            for(int j=0;j<n;++j){
                int aa=a[off+head+j],bb=b[off+head+j];
                if(aa>=128)aa-=256;if(bb>=128)bb-=256;
                int delta=std::abs(aa-bb);
                if(delta){++codes;if(first<0)first=pos;}
                max_delta=std::max(max_delta,delta);
            }
            if(at==15)for(int j=0;j<16;++j)
                sums+=std::memcmp(a.data()+off+260+2*j,b.data()+off+260+2*j,2)!=0;
        }
    }
    void report()const {
        std::cout<<"  OUTPUT PACK PROPAGATION blocks="<<blocks<<" scales_changed="<<scales
                 <<" codes_changed="<<codes<<" sums_changed="<<sums<<" max_code_delta="<<max_delta
                 <<" first_code_change_pos="<<first<<" (diagnostic)\n";
    }
};
static bool run_layer(const GgufFile& g,const Records& refs,unsigned l,float eps){
    std::string p="blk."+std::to_string(l)+".";
    Matrix qkvz(g,p+"attn_qkv_gate.weight",N,W::C+W::V),
           ba(g,p+"ssm_beta_alpha.weight",N,2*W::HV),
           out(g,p+"ssm_out.weight",W::V,N);
    W w;w.eps=eps;
    w.conv=weight(g,p+"ssm_conv1d.weight",{W::K,W::C});
    w.dt=weight(g,p+"ssm_dt.bias",{W::HV});w.a=weight(g,p+"ssm_a",{W::HV});
    w.norm=weight(g,p+"ssm_norm.weight",{W::D});w.validate();
    const size_t hsize=(W::K-1)*W::C;
    Device<float> dx(N),projected(IN),packed(IN),state(S),history(hsize),recurrent(OUT),dy(N),diag_y(N);
    Device<float> conv(w.conv.size()),dt(w.dt.size()),aa(w.a.size()),norm(w.norm.size()),ref_gated(W::V);
    Device<uint8_t> scratch(std::max({qkvz.pack_bytes,ba.pack_bytes,out.pack_bytes})),ref_pack(out.pack_bytes);
    upload(conv,w.conv);upload(dt,w.dt);upload(aa,w.a);upload(norm,w.norm);
    auto reset=[&](){check(cudaMemset(state.p,0,S*4));check(cudaMemset(history.p,0,hsize*4));};
    auto step=[&](){
        qkvz.run(dx.p,scratch.p,projected.p);
        ba.run(dx.p,scratch.p,projected.p+W::C+W::V);
        gdn_prepare_conv<<<(W::C+255)/256,256>>>(history.p,projected.p,conv.p,packed.p);check(cudaGetLastError());
        gdn_prepare_heads<<<2*W::HK,W::D>>>(packed.p,projected.p,dt.p,aa.p,w.eps);check(cudaGetLastError());
        gdn_step<<<W::HV,W::D>>>(state.p,packed.p,norm.p,w.eps,recurrent.p);check(cudaGetLastError());
        out.run(recurrent.p+W::V,scratch.p,dy.p);
    };
    reset();GdnState cpu;
    Metric mq,mb,mg,my,ms,mh,m_ref_dot,m_codes,m_scales,m_interaction;
    PackDiff packdiff;size_t changed_pos=0,failed_pos=0,failed_same_pack=0;
    Vec actual_q(W::C+W::V),actual_b(2*W::HV),actual_g(W::V),actual_y(N),matrix(S),hist(hsize);
    std::vector<uint8_t> a(out.pack_bytes),b(out.pack_bytes),codes_only,scales_only;
    Vec ref_dot(N),code_dot(N),scale_dot(N);
    std::vector<Vec> outputs;
    cudaEvent_t begin{},end{};check(cudaEventCreate(&begin));check(cudaEventCreate(&end));double elapsed=0;
    for(unsigned pos=0;pos<STEPS;++pos){
        const auto& r=refs.at({pos,l});
        upload(dx,r.hc);
        check(cudaEventRecord(begin));step();check(cudaEventRecord(end));check(cudaEventSynchronize(end));
        float ms_time=0;check(cudaEventElapsedTime(&ms_time,begin,end));elapsed+=ms_time;
        // Downloads occur only after the complete GPU chain.
        download(actual_q,projected.p);download(actual_b,projected.p+W::C+W::V);
        download(actual_g,recurrent.p+W::V);download(actual_y,dy.p);
        mq.add(actual_q,r.qkvz,pos);mb.add(actual_b,r.ba,pos);
        mg.add(actual_g,r.gated,pos);
        const size_t before=my.outside;my.add(actual_y,r.out,pos);
        const size_t failed=my.outside-before;failed_pos+=failed!=0;
        if(out.at){
            download(a,scratch.p);
            upload(ref_gated,r.gated);launch_pack(out.at,ref_gated.p,out.in,ref_pack.p);
            download(b,ref_pack.p);packdiff.add(out.at,a,b,pos);
            size_t cc=0,sc=0;
            counterfactual(out.at,a,b,codes_only,scales_only,cc,sc);
            changed_pos+=(cc||sc);failed_same_pack+=failed&&a==b;
            // Pure reference gated activation, packed by the native GPU path.
            launch(out.type,out.data.p,ref_pack.p,out.in,out.out,out.stride,diag_y.p);
            download(ref_dot,diag_y.p);m_ref_dot.add(ref_dot,r.out,pos);
            // Actual codes + reference scales, then reference codes + actual scales.
            upload(ref_pack,codes_only);
            launch(out.type,out.data.p,ref_pack.p,out.in,out.out,out.stride,diag_y.p);
            download(code_dot,diag_y.p);m_codes.add(code_dot,ref_dot,pos);
            upload(ref_pack,scales_only);
            launch(out.type,out.data.p,ref_pack.p,out.in,out.out,out.stride,diag_y.p);
            download(scale_dot,diag_y.p);m_scales.add(scale_dot,ref_dot,pos);
            for(size_t j=0;j<N;++j)
                m_interaction.add(actual_y[j],float(double(code_dot[j])+scale_dot[j]-ref_dot[j]),pos);
            if(failed||cc){
                std::cout<<"  OUTPUT EVENT pos="<<pos<<" outside="<<failed
                         <<" scale_blocks_changed="<<sc<<" codes_changed="<<cc<<'\n';
            }
        }
        cpu.step(w,r.qkvz,r.ba);outputs.push_back(actual_y);
    }
    download(matrix,state.p);download(hist,history.p);
    for(size_t h=0;h<W::HV;++h)for(size_t j=0;j<W::D;++j)for(size_t i=0;i<W::D;++i)
        ms.add(matrix[(h*W::D+i)*W::D+j],cpu.matrix[(h*W::D+j)*W::D+i],STEPS-1);
    mh.add(hist,cpu.history,STEPS-1);
    std::cout<<"LAYER "<<l<<" tokens="<<STEPS<<" chain_ms_avg="<<elapsed/STEPS
             <<" matrix_bytes="<<qkvz.bytes+ba.bytes+out.bytes<<'\n';
    bool ok=mq.report("QKVZ vs llama trace");
    ok=mb.report("beta/alpha vs llama trace")&&ok;
    ok=mg.report("gated vs llama trace",2e-4)&&ok;
    ok=my.report("projected output vs llama trace")&&ok;
    ok=ms.report("final matrix vs teacher-forced scalar",2e-4)&&ok;
    ok=mh.report("final history vs teacher-forced scalar",2e-4)&&ok;
    if(out.at){
        packdiff.report();
        std::cout<<"  OUTPUT POSITIONS changed_pack="<<changed_pos<<" failed="<<failed_pos
                 <<" failed_with_identical_pack="<<failed_same_pack<<'\n';
        const bool ref_ok=m_ref_dot.report("reference gated -> native pack/dot vs llama trace");
        ok=ref_ok&&ok;
        // The following deliberately measure perturbations, not pass/fail gates.
        m_codes.report("diagnostic actual codes only vs reference dot");
        m_scales.report("diagnostic actual scales only vs reference dot");
        m_interaction.report("diagnostic combined effect reconstruction");
        std::cout<<"  REFERENCE ISOLATION "<<(ref_ok&&failed_same_pack==0?"PASS":"FAIL")
                 <<" (does not override strict chain result)\n";
    }
    reset();bool replay=true;
    for(unsigned pos=0;pos<STEPS;++pos){
        upload(dx,refs.at({pos,l}).hc);step();download(actual_y,dy.p);
        replay=(std::memcmp(actual_y.data(),outputs[pos].data(),N*4)==0)&&replay;
    }
    Vec matrix2(S),hist2(hsize);download(matrix2,state.p);download(hist2,history.p);
    replay=(std::memcmp(matrix.data(),matrix2.data(),S*4)==0)&&replay;
    replay=(std::memcmp(hist.data(),hist2.data(),hsize*4)==0)&&replay;
    std::cout<<"  FULL RESET REPLAY "<<(replay?"PASS":"FAIL")<<'\n';
    check(cudaEventDestroy(begin));check(cudaEventDestroy(end));
    return ok&&replay;
}
int main(int argc,char** argv){
    try{
        if(argc!=3)throw std::runtime_error("usage: q4-cuda-gdn-chain MODEL llama.f32.trace");
        check(cudaSetDevice(0));cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
        if(prop.major<6||(prop.major==6&&prop.minor<1))throw std::runtime_error("DP4A requires sm_61 or newer");
        std::cout<<"DEVICE "<<prop.name<<" sm_"<<prop.major<<prop.minor<<"\nMODE CUDA_GDN_CHAIN_TEACHER_FORCED_HC\n";
        check_scale_conversion();GgufFile g(argv[1]);
        auto* arch=g.get("general.architecture");auto* eps=g.get("qwen4exp.attention.layer_norm_rms_epsilon");
        if(!arch||arch->s!="qwen4exp"||!eps)throw std::runtime_error("wrong model");
        const auto refs=trace(argv[2]);bool ok=true;
        for(unsigned l:{0u,1u,10u})ok=run_layer(g,refs,l,float(eps->f))&&ok;
        std::cout<<"QWEN4 CUDA GDN CHAIN: "<<(ok?"PASS":"FAIL")<<'\n';return ok?0:1;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
