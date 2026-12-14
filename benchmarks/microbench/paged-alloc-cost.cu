#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>

#define CK(x) do { \
    cudaError_t e=(x); \
    if(e!=cudaSuccess) { \
        fprintf(stderr,"%s\n",cudaGetErrorString(e)); \
        exit(1); \
    } \
} while(0)

using Clock=std::chrono::steady_clock;

size_t free_vram() {
    size_t f,t;
    CK(cudaMemGetInfo(&f,&t));
    return f;
}

double elapsed(Clock::time_point a) {
    return std::chrono::duration<double,std::milli>(
        Clock::now()-a).count();
}

int main(int argc,char** argv) {

    constexpr size_t PAGE_BYTES=114688;
    constexpr int LAYERS=10;

    int pages=argc>1 ? atoi(argv[1]):128;

    if(pages<1 || pages>1024)
        return 2;

    CK(cudaFree(0));

    for(int grouped=0;grouped<=1;++grouped) {

        int count=grouped
            ? pages:pages*LAYERS;

        size_t bytes=grouped
            ? PAGE_BYTES*LAYERS:PAGE_BYTES;

        std::vector<void*> ptr(count,nullptr);

        CK(cudaDeviceSynchronize());

        size_t before=free_vram();

        auto t0=Clock::now();

        for(auto& p:ptr)
            CK(cudaMalloc(&p,bytes));

        CK(cudaDeviceSynchronize());

        double alloc_ms=elapsed(t0);

        size_t after=free_vram();

        t0=Clock::now();

        for(auto p:ptr)
            CK(cudaMemset(p,0,bytes));

        CK(cudaDeviceSynchronize());

        double init_ms=elapsed(t0);

        size_t initialized=free_vram();

        t0=Clock::now();

        for(auto p:ptr)
            CK(cudaFree(p));

        CK(cudaDeviceSynchronize());

        double free_ms=elapsed(t0);

        size_t final=free_vram();

        const double payload=
            (double)count*bytes/1048576.0;

        const double actual=
            ((double)before-initialized)/1048576.0;

        printf(
            "MODE=%s PAGES=%d ALLOCS=%d\n",
            grouped?"grouped":"individual",
            pages,count);

        printf(
            "PAYLOAD=%.3f MiB "
            "ALLOCATED=%.3f MiB "
            "TOUCHED=%.3f MiB "
            "OVERHEAD=%.3f MiB\n",
            payload,
            ((double)before-after)/1048576.0,
            actual,actual-payload);

        printf(
            "ALLOC=%.3f ms INIT=%.3f ms "
            "FREE=%.3f ms RESIDUAL=%.3f MiB\n",
            alloc_ms,init_ms,free_ms,
            ((double)before-final)/1048576.0);
    }
}
