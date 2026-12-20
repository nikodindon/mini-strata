#include "strata/qwen4/moe.hpp"
#include <cassert>
#include <iostream>
using namespace strata::qwen4;
static DenseProjection matrix(const float* w,size_t in,size_t out) {
    return {0,reinterpret_cast<const uint8_t*>(w),in*out*4,in,out};
}
int main() {
    // All four expert quant formats, including high index bits/sign/scale.
    std::vector<float> out(256);
    std::vector<uint8_t> b(82);b[1]=0x3c; // IQ2_S d=1, idx=0 -> magnitude 8
    b[2]=255;b[66]=3;b[34]=1; // index 1023 -> 43, negative lane 0
    b[74]=0x21;
    decode_dense_row(22,b.data(),b.size(),out.data(),256);
    assert(out[0]==-16.125f && out[1]==16.125f && out[16]==5.f);
    b.assign(110,0);b[1]=0x3c;b[2]=255;b[66]=1;b[74]=4;b[106]=0x21;
    decode_dense_row(21,b.data(),b.size(),out.data(),256);
    assert(out[0]==3 && out[2]==-45 && out[3]==45 && out[32]==5);
    b.assign(136,0);b[1]=0x3c;b[2]=3;b[4]=15;b[8]=0xf0;
    decode_dense_row(23,b.data(),b.size(),out.data(),256);
    assert(out[0]==31*-127 && out[16]==31*113 && out[32]==-32*-127);
    b.assign(18,0);b[1]=0x3c;b[2]=0xf0;
    decode_dense_row(2,b.data(),b.size(),out.data(),32);
    assert(out[0]==-8 && out[16]==7);
    auto r=moe_route({1000,1001,1002,999},2,2);
    assert(r.ids==std::vector<size_t>({2,1}));
    assert(std::abs(r.weights[0]+r.weights[1]-2)<1e-6);
    auto tie=moe_route({0,0,0},2);assert(tie.ids==std::vector<size_t>({0,1}));
    const float router[]={1,0,0,1},gate[]={1,0},up[]={0,1},down[]={2,3},shared[]={0,0};
    MoeExpert e{matrix(gate,2,1),matrix(up,2,1),matrix(down,1,2)};
    auto m=moe_forward(matrix(router,2,2),matrix(shared,2,1),e,[&](size_t){return e;},{1,2},1);
    float h=2*moe_sigmoid(1);
    assert(m.route.ids[0]==1 && m.shared_gate==0.5f);
    assert(std::abs(m.output[0]-3*h)<1e-6f && std::abs(m.output[1]-4.5f*h)<1e-6f);
    bool rejected=false;try{moe_route({1,2},0);}catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);
    std::cout<<"QWEN4 MOE SELF-TEST: PASS\n";
}
