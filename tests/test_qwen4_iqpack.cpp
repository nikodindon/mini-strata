#include "strata/qwen4/iq_codebooks.hpp"
#include "strata/qwen4/iq_signs.hpp"
#include <cassert>
using namespace strata::qwen4;

static void verify(uint32_t code,unsigned bits){
    auto packed=iq_signed_word(code,bits);
    for(unsigned j=0;j<4;++j){
        int mag=(code>>(8*j))&255;
        assert(mag<=127);
        int value=(bits&(1u<<j))?-mag:mag;
        assert(uint8_t(packed>>(8*j))==uint8_t(value));
    }
}
int main(){
    for(unsigned signs=0;signs<256;++signs){
        for(auto code:iq2s_grid){
            verify(uint32_t(code),signs);
            verify(uint32_t(code>>32),signs>>4);
        }
        for(auto code:iq3s_grid){
            verify(code,signs);
            verify(code,signs>>4);
        }
        verify(0x7f00017fu,signs);
    }
}
