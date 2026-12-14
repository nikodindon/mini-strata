#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace strata::qwen35::tiered {

using Clock = std::chrono::steady_clock;

static inline void check(cudaError_t e) {
    if(e!=cudaSuccess)
        throw std::runtime_error(
            cudaGetErrorString(e));
}

class ProgressiveTieredKV {
public:
    static constexpr int PAGE = 256;
    static constexpr int LAYERS = 10;
    static constexpr int RB = 112;
    static constexpr int HKV = 2;

    static constexpr size_t HALF =
        (size_t)PAGE*HKV*RB;

    static constexpr size_t LAYER =
        2*HALF;

    static constexpr size_t PB =
        LAYERS*LAYER;

    const int logical;
    const int capacity;

    uint8_t* gpu = nullptr;

    static constexpr int SLAB = 64;

    std::vector<uint8_t*> host;
    std::vector<uint8_t*> slabs;

    double allocation_ms = 0;
    double transfer_ms = 0;
    std::vector<int> owner;

    int written = 0;
    int committed = 0;
    int prepared = 0;

    std::vector<uint8_t*> hk,hv;

    uint8_t** dk=nullptr;
    uint8_t** dv=nullptr;

    int evicted = 0;

    double migration_ms = 0;

    ProgressiveTieredKV(int pages,int cap)
        : logical(pages),
          capacity(cap),
          host(pages,nullptr),
          owner(cap,-1)
    {
        if(pages<1 || cap<1 || cap>pages)
            throw std::invalid_argument(
                "Invalid capacity");

        hk.resize((size_t)LAYERS*logical,nullptr);
        hv.resize(hk.size(),nullptr);

        slabs.reserve((logical+SLAB-1)/SLAB);

        try {
            check(cudaMalloc(
                &gpu,(size_t)capacity*PB));

            check(cudaMalloc(
                &dk,hk.size()*sizeof(uint8_t*)));

            check(cudaMalloc(
                &dv,hv.size()*sizeof(uint8_t*)));

            publish();
        } catch(...) {
            if(dk) cudaFree(dk);
            if(dv) cudaFree(dv);
            if(gpu) cudaFree(gpu);
            throw;
        }
    }

    ProgressiveTieredKV(const ProgressiveTieredKV&) = delete;

    ProgressiveTieredKV& operator=(
        const ProgressiveTieredKV&) = delete;

    ~ProgressiveTieredKV() {
        cudaDeviceSynchronize();

        for(auto* p:slabs)
            if(p) cudaFreeHost(p);

        if(dk) cudaFree(dk);
        if(dv) cudaFree(dv);
        if(gpu) cudaFree(gpu);
    }

    uint8_t* slot_ptr(int slot) const {
        return gpu+(size_t)slot*PB;
    }

    bool resident(int page) const {
        return page>=0 && page<written &&
            owner[page%capacity]==page;
    }


    int slab_pages(int index) const {
        return std::min(
            SLAB, logical-index*SLAB);
    }

    void ensure_host(int page) {

        const int index = page/SLAB;

        while((int)slabs.size() <= index) {

            const int count =
                slab_pages(slabs.size());

            uint8_t* ptr = nullptr;

            auto start = Clock::now();

            check(cudaHostAlloc(
                &ptr,
                (size_t)count*PB,
                cudaHostAllocDefault));

            slabs.push_back(ptr);

            allocation_ms +=
                std::chrono::duration<
                    double,std::milli>(
                        Clock::now()-start
                    ).count();
        }
    }

    uint8_t* host_layer(
        int page,int layer) const
    {
        const int index = page/SLAB;
        const int local = page%SLAB;
        const int count = slab_pages(index);

        return slabs.at(index)
            + ((size_t)layer*count+local)*LAYER;
    }


    uint8_t** ktable(int l) const {
        return dk+(size_t)l*logical;
    }

    uint8_t** vtable(int l) const {
        return dv+(size_t)l*logical;
    }

    void publish() {
        check(cudaMemcpy(
            dk,hk.data(),
            hk.size()*sizeof(uint8_t*),
            cudaMemcpyHostToDevice));

        check(cudaMemcpy(
            dv,hv.data(),
            hv.size()*sizeof(uint8_t*),
            cudaMemcpyHostToDevice));
    }

    void set_page(int page,uint8_t* base) {

        for(int l=0;l<LAYERS;++l) {

            const size_t i=
                (size_t)l*logical+page;

            hk[i]=base
                ? base+(size_t)l*LAYER
                : nullptr;

            hv[i]=hk[i]
                ? hk[i]+HALF
                : nullptr;
        }
    }

    void reserve_page() {

        if(written>=logical)
            throw std::runtime_error(
                "Logical context full");

        const int slot=written%capacity;
        const int old=owner[slot];

        if(old>=0) {

            if(host[old])
                throw std::runtime_error(
                    "Duplicate migration");


            auto start=Clock::now();

            if((old+1)*PAGE>committed)
                throw std::runtime_error(
                    "Eviction of uncommitted page");

            ensure_host(old);

            auto transfer_start=Clock::now();

            const int index=old/SLAB;
            const int count=slab_pages(index);

            uint8_t* dst=host_layer(old,0);

            check(cudaMemcpy2D(
                dst,
                (size_t)count*LAYER,
                slot_ptr(slot),
                LAYER,
                LAYER,
                LAYERS,
                cudaMemcpyDeviceToHost));

            transfer_ms +=
                std::chrono::duration<
                    double,std::milli>(
                        Clock::now()-transfer_start
                    ).count();

            // Non-null marker: page migrated.
            host[old]=dst;
            set_page(old,nullptr);
            owner[slot]=-1;

            ++evicted;

            migration_ms+=
                std::chrono::duration<
                    double,std::milli>(
                        Clock::now()-start
                    ).count();
        }

        set_page(written,slot_ptr(slot));

        owner[slot]=written;
        ++written;
    }


    bool prepare(int end) {

        if(prepared!=committed ||
           end<=committed ||
           end>logical*PAGE)
            return false;

        const int need=(end+PAGE-1)/PAGE;
        const int first=committed/PAGE;

        // A batch must fit without evicting
        // any of its own pages.
        if(need-first>capacity)
            return false;

        if(need>written) {

            check(cudaDeviceSynchronize());

            // Allocate host storage before
            // changing ownership.
            if(need>capacity)
                ensure_host(need-capacity-1);

            while(written<need)
                reserve_page();

            publish();
        }

        prepared=end;
        return true;
    }

    void commit(int end) {

        if(end!=prepared ||
           end<=committed)
            throw std::runtime_error(
                "Invalid commit");

        check(cudaDeviceSynchronize());

        committed=end;
    }

    void read(int page,uint8_t* dst) const {

        if(page<0 || page>=written)
            throw std::out_of_range("page");

        if(resident(page)) {

            check(cudaMemcpy(
                dst,slot_ptr(page%capacity),
                PB,cudaMemcpyDeviceToHost));

        } else {

            if(!host[page])
                throw std::runtime_error(
                    "Missing host page");

            for(int l=0;l<LAYERS;++l) {
                memcpy(
                    dst+(size_t)l*LAYER,
                    host_layer(page,l),
                    LAYER);
            }
        }
    }

    void reset(bool release=true) {

        check(cudaDeviceSynchronize());

        if(release) {
            for(auto* p:slabs)
                check(cudaFreeHost(p));

            slabs.clear();
        }

        std::fill(
            host.begin(),host.end(),nullptr);

        std::fill(
            owner.begin(),owner.end(),-1);

        written=0;
        committed=0;
        prepared=0;

        std::fill(hk.begin(),hk.end(),nullptr);
        std::fill(hv.begin(),hv.end(),nullptr);

        publish();
        evicted=0;
        migration_ms=0;
        allocation_ms=0;
        transfer_ms=0;
    }
};

} // namespace strata::qwen35::tiered
