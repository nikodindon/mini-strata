#include "strata/qwen4/dense_projection.hpp"
#include <cassert>
#include <iostream>
using namespace strata::qwen4;
int main() {
    // All eight groups exercise packed scale/min high bits and Q5 high bits.
    for(uint32_t type:{12u,13u}) {
        size_t bytes=dense_row_bytes(type,256);
        std::vector<uint8_t> b(bytes*2);
        for(size_t blk=0;blk<2;++blk) {
            auto* p=b.data()+blk*bytes;
            p[1]=0x38; p[3]=0x34; // d=0.5, dmin=0.25
            for(int g=0;g<8;++g) {
                unsigned scale=17+g*5,min=5+g*7;
                if(g<4) {p[4+g]|=scale&63;p[8+g]|=min&63;}
                else {
                    p[4+g-4]|=(scale>>4)<<6;
                    p[4+g]|=(min>>4)<<6;
                    p[8+g]=(scale&15)|((min&15)<<4);
                }
                for(int l=0;l<32;++l) {
                    unsigned v=(g*3+l+blk)% (type==12?16:32);
                    p[(type==12?16:48)+(g/2)*32+l]|=(v&15)<<(g%2*4);
                    if(type==13 && v>=16) p[16+l]|=1u<<g;
                }
            }
        }
        std::vector<float> y(512);
        decode_dense_row(type,b.data(),b.size(),y.data(),512);
        for(int i=0;i<512;++i) {
            int g=(i%256)/32,l=i%32,v=(g*3+l+i/256)%(type==12?16:32);
            assert(y[i]==0.5f*(17+g*5)*v-0.25f*(5+g*7));
        }
    }
    std::vector<uint8_t> b(210);
    b[209]=0x38;
    for(int i=0;i<256;++i) {
        int h=i/128,q=(i%128)/32,l=i%32,v=(i*7+3)%64;
        b[h*64+(q%2)*32+l]|=(v&15)<<(q>=2?4:0);
        b[128+h*32+l]|=(v>>4)<<(q*2);
        b[192+i/16]=uint8_t(i/16-8);
    }
    std::vector<float> y(256);
    decode_dense_row(14,b.data(),b.size(),y.data(),256);
    for(int i=0;i<256;++i) assert(y[i]==0.5f*(i/16-8)*((i*7+3)%64-32));
    std::vector<uint8_t> q8(34);q8[1]=0x3c;q8[2]=255;q8[33]=127;
    decode_dense_row(8,q8.data(),q8.size(),y.data(),32);
    assert(y[0]==-1 && y[31]==127);
    const uint8_t bf[]={0x80,0x3f,0x00,0xc0};
    decode_dense_row(30,bf,sizeof(bf),y.data(),2);
    assert(y[0]==1 && y[1]==-2);
    const uint8_t fp[]={0,0x3c,0,0xc0};
    decode_dense_row(1,fp,sizeof(fp),y.data(),2);
    assert(y[0]==1 && y[1]==-2);
    uint8_t iq[18]={0,0x3c,0xf0};
    decode_dense_row(20,iq,sizeof(iq),y.data(),32);
    assert(y[0]==-127 && y[16]==113);
    const float w[]={1,2,3,-1,0,2};
    DenseProjection m{0,reinterpret_cast<const uint8_t*>(w),sizeof(w),3,2};
    assert(m.project({1,2,3,4,5,6},2)==std::vector<float>({14,5,32,8}));
    bool bad=false;
    try {m.project({1,2},1);} catch(const std::invalid_argument&) {bad=true;}
    assert(bad);bad=false;
    try {dense_row_bytes(13,257);} catch(const std::invalid_argument&) {bad=true;}
    assert(bad);bad=false;
    try {auto n=m;--n.bytes;n.validate();} catch(const std::invalid_argument&) {bad=true;}
    assert(bad);
    std::cout<<"QWEN4 DENSE PROJECTION SELF-TEST: PASS\n";
}
