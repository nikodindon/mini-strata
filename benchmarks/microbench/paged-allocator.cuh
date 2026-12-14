#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <stdexcept>
#include <algorithm>

class PagedKV {

public:

    static constexpr int PAGE = 256;
    static constexpr int HKV = 2;
    static constexpr int RB = 112;

    static constexpr size_t HALF_BYTES =
        (size_t)PAGE * HKV * RB;

    static constexpr size_t PAGE_BYTES =
        2 * HALF_BYTES;

    const int context;
    const int logical_pages;
    const int max_resident;

    std::vector<uint8_t*> physical;
    std::vector<uint8_t*> hk;
    std::vector<uint8_t*> hv;

    uint8_t** dk = nullptr;
    uint8_t** dv = nullptr;

    int resident = 0;
    int peak = 0;

    static void check(cudaError_t e) {
        if(e != cudaSuccess)
            throw std::runtime_error(
                cudaGetErrorString(e));
    }

    PagedKV(int ctx,int limit)
        : context(ctx),
          logical_pages((ctx+PAGE-1)/PAGE),
          max_resident(std::min(limit,logical_pages)),
          physical(logical_pages,nullptr),
          hk(logical_pages,nullptr),
          hv(logical_pages,nullptr)
    {
        if(ctx <= 0 || limit <= 0)
            throw std::invalid_argument("Invalid KV capacity");

        try {
            check(cudaMalloc(
                &dk,logical_pages*sizeof(uint8_t*)));

            check(cudaMalloc(
                &dv,logical_pages*sizeof(uint8_t*)));

            publish();
        } catch(...) {
            if(dk) cudaFree(dk);
            if(dv) cudaFree(dv);
            throw;
        }
    }

    PagedKV(const PagedKV&) = delete;
    PagedKV& operator=(const PagedKV&) = delete;

    ~PagedKV() {
        cudaDeviceSynchronize();

        for(auto* p:physical)
            if(p) cudaFree(p);

        if(dk) cudaFree(dk);
        if(dv) cudaFree(dv);
    }

    void publish() {

        const size_t bytes =
            logical_pages*sizeof(uint8_t*);

        check(cudaMemcpy(
            dk,hk.data(),bytes,
            cudaMemcpyHostToDevice));

        check(cudaMemcpy(
            dv,hv.data(),bytes,
            cudaMemcpyHostToDevice));
    }

    bool ensure(int end) {

        if(end < 0 || end > context)
            return false;

        const int need=(end+PAGE-1)/PAGE;

        if(need > max_resident)
            return false;

        if(need <= resident)
            return true;

        // No changes while previous kernels
        // may still reference the page tables.

        check(cudaDeviceSynchronize());

        const int old=resident;

        for(int p=old;p<need;++p) {

            uint8_t* ptr=nullptr;

            cudaError_t e=cudaMalloc(
                &ptr,PAGE_BYTES);

            if(e!=cudaSuccess) {

                // Roll back the incomplete growth.

                for(int j=old;j<p;++j) {
                    check(cudaFree(physical[j]));
                    physical[j]=nullptr;
                    hk[j]=nullptr;
                    hv[j]=nullptr;
                }

                if(e==cudaErrorMemoryAllocation)
                    return false;

                check(e);
            }

            physical[p]=ptr;
            hk[p]=ptr;
            hv[p]=ptr+HALF_BYTES;
        }

        resident=need;
        peak=std::max(peak,resident);

        publish();

        return true;
    }

    void reset(bool release) {

        check(cudaDeviceSynchronize());

        if(!release)
            return;

        for(int p=0;p<resident;++p) {

            check(cudaFree(physical[p]));

            physical[p]=nullptr;
            hk[p]=nullptr;
            hv[p]=nullptr;
        }

        resident=0;

        publish();
    }

    size_t payload_bytes() const {
        return (size_t)resident*PAGE_BYTES;
    }
};
