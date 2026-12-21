// Isolated expert matvec qualification, not an end-to-end CUDA MoE test.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/qwen4/dense_projection.hpp"
#include "strata/qwen4/cuda_expert_kernels.cuh"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <vector>

using namespace strata;
using namespace strata::qwen4;
using namespace strata::qwen4::cuda_probe;
using Vec=std::vector<float>;
static const std::set<unsigned> positions={0,7,31,63,95,127}, layers={0,10,39};

struct Trace {
    std::map<std::pair<unsigned,std::string>,std::vector<Vec>> records;
    explicit Trace(const char* path){
        std::ifstream f(path,std::ios::binary);
        if(!f)throw std::runtime_error("cannot open trace");
        f.seekg(0,std::ios::end);const auto size=f.tellg();f.seekg(0);
        char magic[8];if(!f.read(magic,8)||std::memcmp(magic,"Q4TRACE1",8))throw std::runtime_error("bad trace");
        while(f.tellg()<size){
            uint32_t h[3];if(!f.read(reinterpret_cast<char*>(h),sizeof h)||
                h[0]>=128||!h[1]||h[1]>128||!h[2]||h[2]>1000000)throw std::runtime_error("bad trace header");
            std::string name(h[1],' ');
            if(!f.read(name.data(),h[1])||size-f.tellg()<std::streamoff(h[2])*4)
                throw std::runtime_error("short trace record");
            bool keep=false;
            if(positions.count(h[0]))for(unsigned l:layers)
                for(const char* n:{"hc_mixed","ffn_moe_argsort","ffn_moe_topk"})
                    if(name==std::string(n)+"-"+std::to_string(l))keep=true;
            if(keep){
                Vec v(h[2]);
                if(!f.read(reinterpret_cast<char*>(v.data()),v.size()*4))throw std::runtime_error("short trace values");
                for(float x:v)if(!std::isfinite(x))throw std::runtime_error("nonfinite trace");
                records[{h[0],name}].push_back(std::move(v));
            }else f.seekg(std::streamoff(h[2])*4,std::ios::cur);
        }
    }
    const Vec& input(unsigned pos,unsigned layer)const{
        auto& v=records.at({pos,"hc_mixed-"+std::to_string(layer)});
        if(v.size()!=2||v[0].size()!=2048||v[1].size()!=2048)throw std::runtime_error("bad HC trace");
        return v[1];
    }
    std::vector<unsigned> selected(unsigned pos,unsigned layer)const{
        const auto suffix="-"+std::to_string(layer);
        auto it=records.find({pos,"ffn_moe_topk"+suffix});
        size_t width=8;
        if(it==records.end()){it=records.find({pos,"ffn_moe_argsort"+suffix});width=256;}
        if(it==records.end()||it->second.size()!=1||it->second[0].size()!=width)throw std::runtime_error("bad router trace");
        std::vector<unsigned> ids;
        for(size_t j=0;j<8;++j){
            float x=it->second[0][j];
            if(x<0||x>=256||std::floor(x)!=x||std::find(ids.begin(),ids.end(),unsigned(x))!=ids.end())
                throw std::runtime_error("bad expert ID");
            ids.push_back(unsigned(x));
        }
        return ids;
    }
};
struct Metric {
    double ss=0,refss=0,maxabs=0,ms=0;
    size_t count=0,outside=0,calls=0,pack_exact=0,pack_total=0;
    void add(float a,float b){
        if(!std::isfinite(a)||!std::isfinite(b))throw std::runtime_error("nonfinite dot");
        const double d=double(a)-b;ss+=d*d;refss+=double(b)*b;
        maxabs=std::max(maxabs,std::abs(d));++count;
        outside+=std::abs(d)>2e-5+2e-4*std::abs(double(b));
    }
    bool report(unsigned type,const std::string& kind)const{
        const double nrmse=std::sqrt(ss/std::max(refss,1e-30));
        const bool ok=count&&calls&&!outside&&nrmse<=2e-5&&pack_exact==pack_total;
        std::cout<<"type="<<type<<" matrix="<<kind<<" calls="<<calls<<" values="<<count
                 <<" max_abs="<<maxabs<<" nrmse="<<nrmse<<" outside="<<outside
                 <<" pack_exact="<<pack_exact<<"/"<<pack_total
                 <<" kernel_ms_avg="<<(calls?ms/calls:0)<<" "<<(ok?"PASS":"FAIL")<<'\n';
        return ok;
    }
};
struct Matrix{
    uint32_t type;
    size_t in,out,row;
    std::vector<uint8_t> data;
};
static Matrix read_matrix(const GgufFile& g,std::ifstream& f,unsigned l,unsigned id,const std::string& kind){
    const size_t in=kind=="down"?512:2048,out=kind=="down"?2048:512;
    const auto name="blk."+std::to_string(l)+".ffn_"+kind+"_exps.weight";
    auto* p=g.find(name);
    if(!p||id>=256||p->shape!=std::vector<uint64_t>{in,out,256}||
       (p->type!=22&&p->type!=21&&p->type!=23))throw std::runtime_error("bad matrix "+name);
    const size_t row=dense_row_bytes(p->type,in),bytes=row*out;
    const auto limit=g.file_size()-g.data_start();
    if(tensor_payload_bytes(*p)!=bytes*256||p->offset>limit||bytes*256>limit-p->offset)
        throw std::runtime_error("invalid matrix extent "+name);
    Matrix m{p->type,in,out,row,std::vector<uint8_t>(bytes)};
    f.seekg(g.data_start()+p->offset+id*bytes);
    if(!f.read(reinterpret_cast<char*>(m.data.data()),bytes))throw std::runtime_error("short expert read");
    return m;
}
struct Timer{
    cudaEvent_t a{},b{};
    Timer(){check(cudaEventCreate(&a));check(cudaEventCreate(&b));}
    ~Timer(){cudaEventDestroy(a);cudaEventDestroy(b);}
};
static Vec test(const Matrix& m,const Vec& x,const ExpertCodebooks& books,Metric& stat){
    const auto wt=static_cast<ggml_type>(m.type);
    const auto* tr=ggml_get_type_traits_cpu(wt);
    const auto* pack=ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    if(x.size()!=m.in||!tr||!tr->vec_dot||tr->vec_dot_type!=GGML_TYPE_Q8_K||
       !pack||!pack->from_float||ggml_row_size(wt,m.in)!=m.row||
       ggml_row_size(GGML_TYPE_Q8_K,m.in)!=m.in/256*292)throw std::runtime_error("bad GGML traits");
    const size_t ab=m.in/256*292;
    std::vector<uint64_t> packed((ab+7)/8,0);
    pack->from_float(x.data(),packed.data(),m.in);
    Vec cpu(m.out),actual(m.out);
    for(size_t r=0;r<m.out;++r)
        tr->vec_dot(m.in,&cpu[r],0,m.data.data()+r*m.row,0,packed.data(),0,1);
    Device<uint8_t> dw(m.data.size()),da(ab);
    Device<float> dx(m.in),dy(m.out);
    check(cudaMemcpy(dw.p,m.data.data(),m.data.size(),cudaMemcpyHostToDevice));
    check(cudaMemcpy(dx.p,x.data(),m.in*4,cudaMemcpyHostToDevice));
    launch_pack(15,dx.p,m.in,da.p);
    std::vector<uint8_t> actual_pack(ab);
    check(cudaMemcpy(actual_pack.data(),da.p,ab,cudaMemcpyDeviceToHost));
    auto* ref=reinterpret_cast<const uint8_t*>(packed.data());
    for(size_t off=0;off<ab;off+=292){
        ++stat.pack_total;
        stat.pack_exact+=std::memcmp(ref+off,actual_pack.data()+off,292)==0;
    }
    // Always use reference packing to isolate the dot, even if packing failed.
    check(cudaMemcpy(da.p,packed.data(),ab,cudaMemcpyHostToDevice));
    auto launch_dot=[&]{launch_expert(m.type,dw.p,da.p,m.in,m.out,m.row,dy.p,books);};
    launch_dot();
    Timer timer;check(cudaEventRecord(timer.a));
    constexpr int repeats=20;
    for(int i=0;i<repeats;++i)launch_dot();
    check(cudaEventRecord(timer.b));check(cudaEventSynchronize(timer.b));
    float ms=0;check(cudaEventElapsedTime(&ms,timer.a,timer.b));
    stat.ms+=ms/repeats;++stat.calls;
    check(cudaMemcpy(actual.data(),dy.p,m.out*4,cudaMemcpyDeviceToHost));
    for(size_t r=0;r<m.out;++r)stat.add(actual[r],cpu[r]);
    return cpu;
}
int main(int argc,char** argv){
    try{
        if(argc!=3)throw std::runtime_error("usage: q4-cuda-expert MODEL llama.f32.trace");
        check(cudaSetDevice(0));cudaDeviceProp prop{};check(cudaGetDeviceProperties(&prop,0));
        if(prop.major<6||(prop.major==6&&prop.minor<1))throw std::runtime_error("DP4A requires sm61+");
        std::cout<<"DEVICE "<<prop.name<<" sm_"<<prop.major<<prop.minor
                 <<"\nMODE CUDA_IQ_ROUTED_EXPERT_ISOLATION\n";
        GgufFile g(argv[1]);auto* arch=g.get("general.architecture");
        if(!arch||arch->s!="qwen4exp")throw std::runtime_error("wrong architecture");
        std::ifstream file(g.path(),std::ios::binary);if(!file)throw std::runtime_error("model open failed");
        Trace trace(argv[2]);ggml_cpu_init();ExpertCodebooks books;
        std::map<std::pair<unsigned,std::string>,Metric> metrics;
        for(unsigned l:layers){
            float clamp=0;
            if(auto* meta=g.get("qwen4exp.swiglu_clamp_exp"))
                clamp=float(meta->type==MetaType::ARRAY?meta->items.at(l).num():meta->num());
            for(unsigned pos:positions){
                const auto& x=trace.input(pos,l);auto ids=trace.selected(pos,l);
                // Test highest- and lowest-ranked selected experts.
                for(unsigned id:{ids.front(),ids.back()}){
                    auto gate=read_matrix(g,file,l,id,"gate");
                    auto up=read_matrix(g,file,l,id,"up");
                    auto down=read_matrix(g,file,l,id,"down");
                    auto a=test(gate,x,books,metrics[{gate.type,"gate"}]);
                    auto b=test(up,x,books,metrics[{up.type,"up"}]);
                    Vec hidden(a.size());
                    for(size_t j=0;j<a.size();++j){
                        float act=a[j]/(1.f+std::exp(-a[j]));
                        if(clamp>1e-6f){act=std::min(act,clamp);b[j]=std::clamp(b[j],-clamp,clamp);}
                        hidden[j]=act*b[j];
                    }
                    // CPU-derived intermediate supplied identically to both dots.
                    test(down,hidden,books,metrics[{down.type,"down"}]);
                    std::cout<<"EXPERT layer="<<l<<" pos="<<pos<<" id="<<id<<" tested\n";
                }
            }
        }
        bool ok=true;std::set<unsigned> covered;size_t calls=0;
        for(auto& entry:metrics){
            covered.insert(entry.first.first);calls+=entry.second.calls;
            ok=entry.second.report(entry.first.first,entry.first.second)&&ok;
        }
        ok=ok&&covered==std::set<unsigned>{21,22,23}&&calls==108;
        std::cout<<"MATRIX_COVERAGE="<<calls<<"/108\nQWEN4 CUDA IQ EXPERT DOTS: "<<(ok?"PASS":"FAIL")<<'\n';
        return ok?0:1;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}
}
