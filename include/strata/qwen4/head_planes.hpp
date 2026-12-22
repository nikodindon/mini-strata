#pragma once
namespace strata::qwen4::head_planes {
constexpr int lanes=32, words=8, tile=34*lanes, row=2*tile;
#ifdef __CUDACC__
#define STRATA_Q4_INDEX __host__ __device__
#else
#define STRATA_Q4_INDEX
#endif
STRATA_Q4_INDEX constexpr int scale(int lane){return 2*lane;}
STRATA_Q4_INDEX constexpr int code(int lane,int j){return 2*lanes+4*(j*lanes+lane);}
#undef STRATA_Q4_INDEX
static_assert(code(31,7)+4==tile && row==2176);
}
