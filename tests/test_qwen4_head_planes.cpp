#include "strata/qwen4/head_planes.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <random>
using namespace strata::qwen4::head_planes;

int main(){
    std::mt19937 rng(75);
    for(int sample=0;sample<128;++sample){
        std::array<uint8_t,row> src{},packed{};
        std::array<bool,row> seen{};
        for(auto& b:src)b=uint8_t(rng());
        auto put=[&](int dst,int from){
            assert(dst>=0&&dst<row&&!seen[dst]);
            seen[dst]=true;
            packed[dst]=src.at(from);
        };
        for(int b=0;b<64;++b){
            int base=b/32*tile,l=b%32;
            for(int j=0;j<2;++j)put(base+scale(l)+j,b*34+j);
            for(int j=0;j<8;++j){
                int dst=base+code(l,j);
                assert(dst%4==0);
                for(int k=0;k<4;++k)put(dst+k,b*34+2+4*j+k);
            }
        }
        // Independent inverse mapping for every byte in both tiles.
        for(int i=0;i<row;++i){
            int k=i%tile;
            int offset=k<64?(k/2)*34+k%2:((k-64)/4%32)*34+2+(k-64)/128*4+k%4;
            assert(seen[i]&&packed[i]==src.at((i/tile)*tile+offset));
        }
    }
}
