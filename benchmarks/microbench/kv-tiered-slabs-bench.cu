#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(cudaError_t e) {
    if(e != cudaSuccess)
        throw std::runtime_error(
            cudaGetErrorString(e));
}

using Clock = std::chrono::steady_clock;

class TieredKV {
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
    int evicted = 0;

    double migration_ms = 0;

    TieredKV(int pages,int cap)
        : logical(pages),
          capacity(cap),
          host(pages,nullptr),
          owner(cap,-1)
    {
        if(pages<1 || cap<1 || cap>pages)
            throw std::invalid_argument(
                "Invalid capacity");

        check(cudaMalloc(
            &gpu,(size_t)capacity*PB));
    }

    TieredKV(const TieredKV&) = delete;

    TieredKV& operator=(
        const TieredKV&) = delete;

    ~TieredKV() {
        cudaDeviceSynchronize();

        for(auto* p:slabs)
            if(p) cudaFreeHost(p);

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

    void append(const uint8_t* data) {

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
            owner[slot]=-1;

            ++evicted;

            migration_ms+=
                std::chrono::duration<
                    double,std::milli>(
                        Clock::now()-start
                    ).count();
        }

        check(cudaMemcpy(
            slot_ptr(slot),data,PB,
            cudaMemcpyHostToDevice));

        owner[slot]=written;
        ++written;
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

    void reset() {

        check(cudaDeviceSynchronize());

        for(auto* p:slabs)
            check(cudaFreeHost(p));

        slabs.clear();

        std::fill(
            host.begin(),host.end(),nullptr);

        std::fill(
            owner.begin(),owner.end(),-1);

        written=0;
        evicted=0;
        migration_ms=0;
        allocation_ms=0;
        transfer_ms=0;
    }
};

static void fill_page(
    uint8_t* dst,int page,int round)
{
    uint32_t x=
        0x9e3779b9u ^
        (uint32_t)(page+1)*7919u ^
        (uint32_t)(round+1)*104729u;

    for(size_t i=0;i<TieredKV::PB;++i) {
        x^=x<<13;
        x^=x>>17;
        x^=x<<5;
        dst[i]=uint8_t(x);
    }
}

int main(int argc,char** argv) {

    const int pages=argc>1
        ? atoi(argv[1]):1024;

    const int cap=argc>2
        ? atoi(argv[2]):128;

    const int rounds=argc>3
        ? atoi(argv[3]):2;

    if(pages<1 || pages>1024 ||
       cap<1 || cap>pages || rounds<1)
        return 2;

    size_t before,total;
    check(cudaMemGetInfo(&before,&total));

    TieredKV kv(pages,cap);

    size_t after;
    check(cudaMemGetInfo(&after,&total));

    std::vector<uint8_t> expected(
        TieredKV::PB);

    std::vector<uint8_t> actual(
        TieredKV::PB);

    printf(
        "LOGICAL_PAGES=%d GPU_CAP=%d "
        "PAGE_BYTES=%zu\n",
        pages,cap,TieredKV::PB);

    printf(
        "GPU_PAYLOAD=%.3f MiB "
        "GPU_ALLOC_DELTA=%.3f MiB\n",
        cap*TieredKV::PB/1048576.0,
        (double(before)-double(after))
            /1048576.0);

    for(int round=0;round<rounds;++round) {

        for(int p=0;p<pages;++p) {

            fill_page(
                expected.data(),p,round);

            kv.append(expected.data());

            // Validate the newly written page.
            kv.read(p,actual.data());

            if(expected!=actual) {
                fprintf(stderr,
                    "WRITE FAIL page=%d\n",p);
                return 3;
            }

            // Validate each newly evicted page.
            if(p>=cap) {

                const int old=p-cap;

                fill_page(
                    expected.data(),old,round);

                kv.read(old,actual.data());

                if(expected!=actual) {
                    fprintf(stderr,
                        "EVICTION FAIL page=%d\n",
                        old);
                    return 4;
                }
            }
        }

        // Full integrity audit.
        for(int p=0;p<pages;++p) {

            fill_page(
                expected.data(),p,round);

            kv.read(p,actual.data());

            if(expected!=actual) {
                fprintf(stderr,
                    "AUDIT FAIL page=%d\n",p);
                return 5;
            }

            const bool should_reside=
                p>=pages-cap;

            if(kv.resident(p)!=should_reside)
                return 6;
        }

        const double migrated=
            kv.evicted*TieredKV::PB
                /1048576.0;

        printf(
            "ROUND=%d WRITTEN=%d "
            "RESIDENT=%d EVICTED=%d "
            "HOST=%.3f MiB "
            "MIGRATION=%.3f ms "
            "MIGRATION_BW=%.1f MiB/s "
            "INTEGRITY=PASS\n",
            round,kv.written,
            std::min(pages,cap),
            kv.evicted,migrated,
            kv.migration_ms,
            kv.migration_ms>0
                ? migrated*1000/
                    kv.migration_ms
                : 0.0);


        printf(
            "SLABS=%zu ALLOC_MS=%.3f "
            "TRANSFER_MS=%.3f "
            "PURE_D2H_BW=%.1f MiB/s\n",
            kv.slabs.size(),
            kv.allocation_ms,
            kv.transfer_ms,
            kv.transfer_ms>0
                ? migrated*1000/kv.transfer_ms
                : 0.0);

        kv.reset();

        if(kv.written || kv.evicted)
            return 7;
    }

    printf("TIERED KV PASS\n");
    return 0;
}
