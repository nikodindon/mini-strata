#pragma once
#include "moe.hpp"
#include "cuda_expert_bridge.hpp"
#include <array>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

namespace strata::qwen4 {
// One persistent team per diagnostic pass. Jobs borrow only the immutable
// resident matrices. The team owns its input, descriptors and packed rows.
class MissShadow {
    using Clock=std::chrono::steady_clock;
    std::mutex lock;
    std::condition_variable ready,done;
    bool stopping=false;
    size_t next=0,count=0,pending=0;
    std::exception_ptr error;
    std::vector<std::thread> team;
    std::array<MoeExpert,8> jobs{};
    std::array<unsigned,8> slots{},ids{};
    std::vector<float> input;
    float clamp=0;
    Clock::time_point start,completed;
    void stop(){
        {std::lock_guard<std::mutex> g(lock);stopping=true;}
        ready.notify_all();
        for(auto& t:team)t.join();
    }
    void worker(){
        std::unique_lock<std::mutex> g(lock);
        for(;;){
            ready.wait(g,[&]{return stopping||next<count;});
            if(stopping)return;
            const size_t j=next++;
            g.unlock();
            std::exception_ptr failure;
            try{
                auto result=moe_expert(jobs[j],input,clamp);
                if(result.output.size()!=input.size())throw std::runtime_error("shadow output width");
                std::copy(result.output.begin(),result.output.end(),rows.data()+j*input.size());
            }catch(...){failure=std::current_exception();}
            g.lock();
            if(failure&&!error)error=failure;
            if(!--pending){completed=Clock::now();done.notify_one();}
        }
    }
    static DenseProjection matrix(const CudaExpertMatrix& m){
        return {m.type,m.data,m.bytes,m.in,m.out};
    }
public:
    std::vector<float> rows;
    size_t batches=0,misses=0,exact=0,late=0,values=0;
    double cpu_ms=0,dispatch_ms=0,wait_ms=0,tail_ms=0,copy_ms=0,read_ms=0;
    double squared=0,max_abs=0;
    unsigned worst_layer=0,worst_id=0;
    size_t worst_pos=0,worst_lane=0;
    static double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
    explicit MissShadow(unsigned workers){
        if(!workers||workers>8)throw std::invalid_argument("shadow workers must be 1..8");
        try{for(unsigned i=0;i<workers;++i)team.emplace_back([this]{worker();});}
        catch(...){stop();throw;}
    }
    ~MissShadow(){stop();}
    unsigned workers()const{return unsigned(team.size());}
    void submit(unsigned mask,const std::vector<CudaExpertView>& batch,const std::vector<float>& x,float limit){
        if(!mask||mask>255||batch.size()!=8||x.empty())throw std::invalid_argument("shadow batch");
        start=Clock::now();
        std::unique_lock<std::mutex> g(lock);
        if(count)throw std::logic_error("unconsumed shadow results");
        size_t n=0;
        for(unsigned j=0;j<8;++j)if(mask&(1u<<j)){
            const auto& e=batch[j];
            jobs[n]={matrix(e.gate),matrix(e.up),matrix(e.down)};
            slots[n]=j;ids[n++]=e.id;
        }
        input=x;clamp=limit;rows.resize(n*x.size());
        error=nullptr;next=0;pending=count=n;
        g.unlock();ready.notify_all();
        dispatch_ms+=ms(start);
    }
    void join(){
        const auto returned=Clock::now();
        std::unique_lock<std::mutex> g(lock);
        if(!count)throw std::logic_error("no shadow jobs");
        done.wait(g,[&]{return pending==0;});
        wait_ms+=ms(returned);
        if(error)std::rethrow_exception(error);
        cpu_ms+=std::chrono::duration<double,std::milli>(completed-start).count();
        if(completed>returned){
            ++late;
            tail_ms+=std::chrono::duration<double,std::milli>(completed-returned).count();
        }
    }
    void compare(const std::vector<float>& gpu,size_t pos,unsigned layer){
        std::lock_guard<std::mutex> g(lock);
        if(!count||pending||error||gpu.size()!=8*input.size())throw std::logic_error("invalid shadow comparison");
        for(size_t j=0;j<count;++j){
            const auto* ref=gpu.data()+slots[j]*input.size();
            const auto* cpu=rows.data()+j*input.size();
            if(!std::memcmp(ref,cpu,input.size()*sizeof(float)))++exact;
            for(size_t k=0;k<input.size();++k){
                double delta=std::abs(double(ref[k])-cpu[k]);
                if(!std::isfinite(delta))throw std::runtime_error("nonfinite shadow row");
                squared+=delta*delta;
                if(delta>max_abs){
                    max_abs=delta;worst_layer=layer;worst_pos=pos;worst_id=ids[j];worst_lane=k;
                }
            }
        }
        ++batches;misses+=count;values+=rows.size();count=0;
    }
};
} // namespace strata::qwen4
