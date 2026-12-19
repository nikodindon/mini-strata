#include "strata/qwen4/embedding.hpp"
#include <cassert>
#include <iostream>
using namespace strata::qwen4;
int main() {
    uint8_t half[]{1,0};
    assert(embedding_fp16(half)==0x1p-24f);
    half[0]=0; half[1]=0xbc;
    assert(embedding_fp16(half)==-1);
    uint8_t iq[18]={0,0x3c};
    for (int j=0;j<16;++j) iq[2+j]=uint8_t(j | ((15-j)<<4));
    float out[32]{};
    decode_embedding_row(20,iq,sizeof iq,out,32);
    const int expected[]{-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    for(int j=0;j<16;++j) {
        assert(out[j]==expected[j]); assert(out[16+j]==expected[15-j]);
    }
    uint8_t q8[34]={0,0x38};
    for(int j=0;j<32;++j) q8[2+j]=uint8_t(112+j);
    decode_embedding_row(8,q8,sizeof q8,out,32);
    for(int j=0;j<32;++j) assert(out[j]==0.5f*(j<16?112+j:j-144));
    std::array<uint32_t,16> rows{};
    for(unsigned h=0;h<16;++h) rows[h]=15-h;
    unsigned reads=0;
    auto read=[&](uint32_t r,uint8_t* p,size_t n) {
        assert(n==72); ++reads;
        for(unsigned b=0;b<4;++b) {
            p[b*18]=0; p[b*18+1]=0x3c;
            for(unsigned j=0;j<16;++j) p[b*18+2+j]=uint8_t(r|r<<4);
        }
    };
    auto v=gather_ple(rows,16,read);
    assert(reads==16);
    for(unsigned h=0;h<16;++h)
        for(unsigned j=0;j<128;++j) assert(v[h*128+j]==expected[15-h]);
    rows[0]=16;
    try { gather_ple(rows,16,read); assert(false); }
    catch (const std::out_of_range&) {}
    assert(reads==16);
    try { decode_embedding_row(20,iq,17,out,32); assert(false); }
    catch(const std::invalid_argument&) {}
    std::cout<<"QWEN4 EMBEDDING SELF-TEST: PASS\n";
}
