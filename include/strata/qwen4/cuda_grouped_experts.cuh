#pragma once
#include "cuda_expert_kernels.cuh"

namespace strata::qwen4::cuda_probe {
// Kernel arguments are passed by value. No device descriptor allocation or
// extra descriptor upload. Host row() validates each matrix before launch.
struct GroupedView {
    const uint8_t *gate,*up,*down;
    unsigned gt,ut,dt,lane;
};
struct GroupedViews { GroupedView view[8]; };

template<int Width>
__device__ __forceinline__ float grouped_row(unsigned type,const uint8_t* w,
        const uint8_t* x,int row,const uint64_t* grid2,const uint32_t* grid3){
    if(type==22)return expert_row<22>(w,x,Width,row,Width/256*82,grid2,grid3);
    if(type==21)return expert_row<21>(w,x,Width,row,Width/256*110,grid2,grid3);
    return expert_row<23>(w,x,Width,row,Width/256*136,grid2,grid3);
}

__global__ void grouped_gate_up(GroupedViews batch,const uint8_t* input,float* hidden,
                                const uint64_t* grid2,const uint32_t* grid3,float clamp){
    const auto& e=batch.view[blockIdx.y];
    const int row=blockIdx.x*4+threadIdx.x/32;
    const float g=grouped_row<2048>(e.gt,e.gate,input,row,grid2,grid3);
    const float u=grouped_row<2048>(e.ut,e.up,input,row,grid2,grid3);
    if((threadIdx.x&31)==0){
        float a=g*sigmoid_device(g),b=u;
        if(clamp>1e-6f){a=fminf(a,clamp);b=fmaxf(-clamp,fminf(b,clamp));}
        hidden[blockIdx.y*512+row]=a*b;
    }
}
__global__ void grouped_down(GroupedViews batch,const uint8_t* packed,float* output,
                             const uint64_t* grid2,const uint32_t* grid3){
    const auto& e=batch.view[blockIdx.y];
    const int row=blockIdx.x*4+threadIdx.x/32;
    const float value=grouped_row<512>(e.dt,e.down,packed+blockIdx.y*2*292,row,grid2,grid3);
    if((threadIdx.x&31)==0)output[e.lane*2048+row]=value;
}
struct GroupedExperts {
    Device<float> hidden{8*512};
    Device<uint8_t> packed{8*2*292};
    uint64_t waves=0,experts=0;
    void run(const GroupedViews& batch,unsigned count,const uint8_t* input,float* output,
             const ExpertCodebooks& books,float clamp){
        if(!count||count>8)throw std::runtime_error("invalid expert wave");
        grouped_gate_up<<<dim3(512/4,count),128>>>(batch,input,hidden.p,books.iq2.p,books.iq3.p,clamp);
        check(cudaGetLastError());
        // Each 512-value vector is exactly two independent Q8_K blocks.
        launch_pack(15,hidden.p,count*512,packed.p);
        grouped_down<<<dim3(2048/4,count),128>>>(batch,packed.p,output,books.iq2.p,books.iq3.p);
        check(cudaGetLastError());
        ++waves;
        experts+=count;
    }
};
}
