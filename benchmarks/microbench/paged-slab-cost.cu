#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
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

    constexpr size_t PAGE_BYTES=1146880;

    const int pages=argc>1
        ? atoi(argv[1]):1024;

    if(pages<1 || pages>1024)
        return 2;

    CK(cudaFree(0));

    for(int slab:{1,4,8,16,32,64,128,256}) {

        std::vector<void*> ptr;
        std::vector<size_t> sizes;

        const int count=(pages+slab-1)/slab;

        ptr.reserve(count);
        sizes.reserve(count);

        CK(cudaDeviceSynchronize());

        const size_t before=free_vram();

        auto t0=Clock::now();

        for(int p=0;p<pages;p+=slab) {

            const int n=std::min(slab,pages-p);
            const size_t bytes=n*PAGE_BYTES;

            void* d=nullptr;
            CK(cudaMalloc(&d,bytes));

            ptr.push_back(d);
            sizes.push_back(bytes);
        }

        CK(cudaDeviceSynchronize());

        const double alloc_ms=elapsed(t0);
        const size_t allocated=free_vram();

        t0=Clock::now();

        for(size_t i=0;i<ptr.size();++i)
            CK(cudaMemset(ptr[i],0,sizes[i]));

        CK(cudaDeviceSynchronize());

        const double init_ms=elapsed(t0);
        const size_t touched=free_vram();

        t0=Clock::now();

        for(auto p:ptr)
            CK(cudaFree(p));

        CK(cudaDeviceSynchronize());

        const double free_ms=elapsed(t0);
        const size_t final=free_vram();

        const double payload=
            pages*PAGE_BYTES/1048576.0;

        const double actual=
            ((double)before-touched)/1048576.0;

        printf(
            "PAGES=%d SLAB=%d ALLOCS=%zu "
            "SLAB_MIB=%.3f\n",
            pages,slab,ptr.size(),
            slab*PAGE_BYTES/1048576.0);

        printf(
            "PAYLOAD=%.3f ALLOCATED=%.3f "
            "TOUCHED=%.3f OVERHEAD=%.3f MiB\n",
            payload,
            ((double)before-allocated)/1048576.0,
            actual,actual-payload);

        printf(
            "ALLOC=%.3f INIT=%.3f FREE=%.3f "
            "TOTAL=%.3f ms RESIDUAL=%.3f MiB\n",
            alloc_ms,init_ms,free_ms,
            alloc_ms+init_ms+free_ms,
            ((double)before-final)/1048576.0);
    }
}
