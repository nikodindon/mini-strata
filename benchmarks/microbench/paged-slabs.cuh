#pragma once

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

class PagedSlabs {
public:
    static constexpr int PAGE = 256;
    static constexpr int HKV = 2;
    static constexpr int RB = 112;

    static constexpr size_t HALF_BYTES =
        (size_t)PAGE * HKV * RB;

    static constexpr size_t LAYER_BYTES =
        2 * HALF_BYTES;

    struct Slab {
        uint8_t* ptr;
        int first;
        int count;
    };

    const int context;
    const int layers;
    const int logical_pages;
    const int limit;
    const int slab_max;

    std::vector<Slab> slabs;

    std::vector<uint8_t*> hk, hv;

    uint8_t** dk = nullptr;
    uint8_t** dv = nullptr;

    int reserved = 0;
    int peak = 0;

    // Test-only allocation failure injection.
    int fail_after = -1;

    static void check(cudaError_t e) {
        if(e != cudaSuccess)
            throw std::runtime_error(
                cudaGetErrorString(e));
    }

    PagedSlabs(int ctx, int nl, int cap,
               int slab = 64)
        : context(ctx),
          layers(nl),
          logical_pages((ctx+PAGE-1)/PAGE),
          limit(std::min(cap,logical_pages)),
          slab_max(slab)
    {
        if(ctx<1 || nl<1 || cap<1 || slab<1)
            throw std::invalid_argument(
                "Invalid paged KV capacity");

        hk.resize((size_t)layers*logical_pages,
                  nullptr);
        hv.resize(hk.size(),nullptr);

        slabs.reserve(limit);

        try {
            check(cudaMalloc(
                &dk,hk.size()*sizeof(uint8_t*)));

            check(cudaMalloc(
                &dv,hv.size()*sizeof(uint8_t*)));

            publish();
        } catch(...) {
            if(dk) cudaFree(dk);
            if(dv) cudaFree(dv);
            throw;
        }
    }

    PagedSlabs(const PagedSlabs&) = delete;
    PagedSlabs& operator=(const PagedSlabs&) = delete;

    ~PagedSlabs() {
        cudaDeviceSynchronize();

        for(auto& s:slabs)
            cudaFree(s.ptr);

        if(dk) cudaFree(dk);
        if(dv) cudaFree(dv);
    }

    uint8_t** ktable(int l) const {
        return dk+(size_t)l*logical_pages;
    }

    uint8_t** vtable(int l) const {
        return dv+(size_t)l*logical_pages;
    }

    size_t page_bytes() const {
        return layers*LAYER_BYTES;
    }

    size_t payload_bytes() const {
        return reserved*page_bytes();
    }

    void publish() {
        const size_t bytes =
            hk.size()*sizeof(uint8_t*);

        check(cudaMemcpy(
            dk,hk.data(),bytes,
            cudaMemcpyHostToDevice));

        check(cudaMemcpy(
            dv,hv.data(),bytes,
            cudaMemcpyHostToDevice));
    }

    int next_slab(size_t index) const {
        int n=1;

        while(index-- && n<slab_max)
            n=std::min(n*2,slab_max);

        return n;
    }

    bool ensure(int64_t end) {

        if(end<0 || end>context)
            return false;

        const int need=(end+PAGE-1)/PAGE;

        if(need>limit)
            return false;

        if(need<=reserved)
            return true;

        check(cudaDeviceSynchronize());

        const int old=reserved;

        std::vector<Slab> pending;
        pending.reserve(limit-old);

        int cursor=old;

        while(cursor<need) {

            const int count=std::min(
                next_slab(slabs.size()+pending.size()),
                limit-cursor);

            uint8_t* ptr=nullptr;

            cudaError_t e;

            if(fail_after==0) {
                e=cudaErrorMemoryAllocation;
            } else {
                if(fail_after>0)
                    --fail_after;

                e=cudaMalloc(
                    &ptr,count*page_bytes());
            }

            if(e!=cudaSuccess) {

                for(auto& s:pending)
                    check(cudaFree(s.ptr));

                if(e==cudaErrorMemoryAllocation)
                    return false;

                check(e);
            }

            pending.push_back(
                {ptr,cursor,count});

            cursor+=count;
        }

        // All allocations succeeded.
        // Publish the new physical addresses.

        for(auto& s:pending) {

            for(int p=0;p<s.count;++p) {

                for(int l=0;l<layers;++l) {

                    const size_t i=
                        (size_t)l*logical_pages
                        +s.first+p;

                    uint8_t* base=
                        s.ptr+(size_t)p*page_bytes()
                        +(size_t)l*LAYER_BYTES;

                    hk[i]=base;
                    hv[i]=base+HALF_BYTES;
                }
            }

            slabs.push_back(s);
        }

        reserved=cursor;
        peak=std::max(peak,reserved);

        publish();

        return true;
    }

    void reset(bool release) {

        check(cudaDeviceSynchronize());

        if(!release)
            return;

        std::fill(hk.begin(),hk.end(),nullptr);
        std::fill(hv.begin(),hv.end(),nullptr);

        publish();

        for(auto& s:slabs)
            check(cudaFree(s.ptr));

        slabs.clear();
        reserved=0;
    }
};
