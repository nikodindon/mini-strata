#include "strata/qwen4/miss_shadow.hpp"
#include <cassert>
#include <iostream>
using namespace strata::qwen4;

int main(){
#ifdef STRATA_Q4_LLAMA_DOT
    ggml_cpu_init();
#endif
    constexpr size_t n=256;
    std::vector<float> x(n,0.125f);
    std::vector<CudaExpertView> batch;
    std::vector<std::vector<uint8_t>> buffers;
    std::vector<float> gpu(8*n);
    for(unsigned j=0;j<8;++j){
        const unsigned type=21+j%3;
        const auto stride=dense_row_bytes(type,n);
        auto& data=buffers.emplace_back(stride*n,0);
        for(size_t k=0;k<n;++k){
            const uint16_t scale=uint16_t(0x1800+j*64);
            std::memcpy(data.data()+k*stride,&scale,2);
            if(type==23)std::fill_n(data.data()+k*stride+4,4,0x55);
        }
        CudaExpertMatrix v{type,data.data(),data.size(),n,n};
        batch.push_back({100+j,v,v,v});
        DenseProjection m{v.type,v.data,v.bytes,n,n};
        auto ref=moe_expert({m,m,m},x,0.75f);
        std::copy(ref.output.begin(),ref.output.end(),gpu.begin()+j*n);
    }
    assert(std::any_of(gpu.begin(),gpu.end(),[](float f){return f!=0;}));
    for(unsigned workers:{1,3,5,8}){
        MissShadow team(workers);
        for(unsigned mask=1;mask<256;++mask){
            team.submit(mask,batch,x,0.75f);
            team.join();
            team.compare(gpu,0,2);
        }
        assert(team.batches==255&&team.misses==1024&&team.exact==1024&&team.max_abs==0);
        auto changed=gpu;
        changed[6*n+11]+=1;
        team.submit(0x41,batch,x,0.75f);
        team.join();
        team.compare(changed,2,4);
        assert(team.exact==1025&&team.worst_id==106&&team.worst_lane==11&&team.worst_layer==4);
        auto broken=batch;
        broken[0].gate.bytes=0;
        team.submit(1,broken,x,0.75f);
        try{team.join();return 1;}catch(const std::invalid_argument&){}
    }
    std::cout<<"SHADOW_POOL_PASS masks=255 teams=4 types=IQ2_S,IQ3_S,IQ4_XS\n";
}
