#include "strata/qwen4/head_planes.hpp"
#include <array>
#include <cassert>
#include <cstdint>
#include <random>
using namespace strata::qwen4::head_planes;

int main(){
    // HC down packs 256 activation blocks. HC up writes only eight,
    // paired with four consecutive rows in each 32-lane weight tile.
    for(int count:{8,16,64,256}){
        std::array<bool,8*tile> written{};
        for(int b=0;b<count;++b){
            auto mark=[&](int k){
                assert(!written.at(k));
                written[k]=true;
            };
            for(int j=0;j<2;++j)mark(activation_scale(b)+j);
            for(int j=0;j<32;++j)mark(activation_byte(b,j));
        }
        for(int b=0;b<(count<32?32:count);++b){
            int t=count<32?0:b/32,l=count<32?b%count:b%32;
            assert(written.at(t*tile+scale(l))&&written.at(t*tile+scale(l)+1));
            for(int j=0;j<32;++j){
                int k=t*tile+code(l,j/4)+j%4;
                assert(written.at(k)&&k==activation_byte(b%count,j));
            }
        }
    }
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
