#include "window-helpers.cuh"
#include "gqa-kernels.cuh"
#include "paged-kernels.cuh"
#include "window-merge.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

constexpr int H = 16;
constexpr int HKV = 2;
constexpr int HD = 256;
constexpr int RB = 112;
constexpr int PAGE = 256;

constexpr size_t PB =
    (size_t)HKV * PAGE * RB;

using Clock = std::chrono::steady_clock;

template<class T>
T* alloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p,n*sizeof(T)));
    return p;
}

#include <stdexcept>


static void check(cudaError_t e) {
    if(e != cudaSuccess)
        throw std::runtime_error(
            cudaGetErrorString(e));
}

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

struct Buffer {
    uint8_t* k = nullptr;
    uint8_t* v = nullptr;
    const uint8_t** kt = nullptr;
    const uint8_t** vt = nullptr;
    cudaEvent_t ready, done;
};

int main(int argc,char** argv) {

    const int ctx =
        argc>1 ? atoi(argv[1]):65536;

    const int nt =
        argc>2 ? atoi(argv[2]):1;

    const int requested_window =
        argc>3 ? atoi(argv[3]):64;

    const int reps =
        argc>4 ? atoi(argv[4]):10;

    if(ctx<nt || ctx>262144 ||
       (nt!=1 && nt!=8) ||
       requested_window<1 || reps<1)
        return 2;

    CK(cudaSetDeviceFlags(cudaDeviceMapHost));

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop,0));

    const int nc=(ctx+PAGE-1)/PAGE;
    const int window=std::min(nc,requested_window);
    const int pos=ctx-nt;

    // Keep an aligned boundary between
    // host and resident page ranges.
    const int requested_host = argc>5
        ? atoi(argv[5]) : nc/2;

    if(requested_host<0 || requested_host>nc)
        return 2;

    const int host_pages =
        requested_host==nc
        ? nc
        : (requested_host/window)*window;

    printf(
        "HYBRID: host_pages=%d gpu_pages=%d\n",
        host_pages,nc-host_pages);


    const size_t bytes=(size_t)nc*PB;
    const size_t stage_bytes=(size_t)window*PB;

    const size_t rows=(size_t)nt*H;
    const size_t q_count=rows*HD;
    const size_t wc=rows*window;

    printf(
        "CTX=%d NT=%d WINDOW=%d PAGES=%d "
        "COPY_ENGINES=%d MAP_HOST=%d\n",
        ctx,nt,window,nc,
        prop.asyncEngineCount,
        prop.canMapHostMemory);

    uint8_t *hk=nullptr,*hv=nullptr;

    const unsigned host_flags=
        prop.canMapHostMemory
        ? cudaHostAllocMapped
        : cudaHostAllocDefault;

    CK(cudaHostAlloc(
        &hk,bytes,host_flags));

    CK(cudaHostAlloc(
        &hv,bytes,host_flags));

    std::mt19937 rng(42);

    std::uniform_real_distribution<float>
        rd(-1.f,1.f),sd(0.01f,1.f);

    auto fill=[&](uint8_t* p) {
        for(size_t i=0;i<bytes;i+=14) {
            __half s=__float2half(sd(rng));
            memcpy(p+i,&s,2);

            for(int j=2;j<14;++j)
                p[i+j]=uint8_t(rng());
        }
    };

    fill(hk);
    fill(hv);

    auto* dq=alloc<float>(q_count);
    auto* dp=alloc<int32_t>(1);

    std::vector<float> hq(q_count);
    for(auto& x:hq) x=rd(rng);

    CK(cudaMemcpy(
        dq,hq.data(),q_count*4,
        cudaMemcpyHostToDevice));

    CK(cudaMemcpy(
        dp,&pos,4,cudaMemcpyHostToDevice));

    auto* wa=alloc<float>(wc*HD);
    auto* wm=alloc<float>(wc);
    auto* wl=alloc<float>(wc);

    auto* sa=alloc<float>(q_count);
    auto* sm=alloc<float>(rows);
    auto* sl=alloc<float>(rows);

    auto* dout=alloc<float>(q_count);

    // Every logical page points either to
    // its original location or a staging slot.

    auto make_table=[
        &](uint8_t* base,bool staged)
    {
        std::vector<const uint8_t*> p(nc);

        for(int c=0;c<nc;++c)
            p[c]=base+
                (size_t)(staged?c%window:c)*PB;

        auto** d=alloc<const uint8_t*>(nc);

        CK(cudaMemcpy(
            d,p.data(),nc*sizeof(uint8_t*),
            cudaMemcpyHostToDevice));

        return d;
    };

    // Fully resident reference.

    Buffer resident;

    resident.k=alloc<uint8_t>(bytes);
    resident.v=alloc<uint8_t>(bytes);

    CK(cudaMemcpy(
        resident.k,hk,bytes,
        cudaMemcpyHostToDevice));

    CK(cudaMemcpy(
        resident.v,hv,bytes,
        cudaMemcpyHostToDevice));

    resident.kt=make_table(resident.k,false);
    resident.vt=make_table(resident.v,false);

    // Two reusable physical staging buffers.

    Buffer buf[2];

    for(auto& b:buf) {

        b.k=alloc<uint8_t>(stage_bytes);
        b.v=alloc<uint8_t>(stage_bytes);

        b.kt=make_table(b.k,true);
        b.vt=make_table(b.v,true);

        CK(cudaEventCreateWithFlags(
            &b.ready,cudaEventDisableTiming));

        CK(cudaEventCreateWithFlags(
            &b.done,cudaEventDisableTiming));
    }

    // Mapped host pointers, for zero-copy.

    Buffer mapped;

    if(prop.canMapHostMemory) {

        CK(cudaHostGetDevicePointer(
            &mapped.k,hk,0));

        CK(cudaHostGetDevicePointer(
            &mapped.v,hv,0));

        mapped.kt=make_table(mapped.k,false);
        mapped.vt=make_table(mapped.v,false);
    }

    cudaStream_t compute,copy;

    CK(cudaStreamCreateWithFlags(
        &compute,cudaStreamNonBlocking));

    CK(cudaStreamCreateWithFlags(
        &copy,cudaStreamNonBlocking));

    CK(cudaDeviceSynchronize());

    RowSel rs{};

    auto part=[&](Buffer& b,int c0,int count) {

        if(nt==8) {

            k_attn_part_turbo3_tiled_window_paged<4,2>
                <<<dim3(count,((nt+1)/2)*H/4),
                   256,0,compute>>>(
                    dq,b.kt,b.vt,dp,
                    0,H,HKV,ctx,nt,
                    0.0625f,window,c0,
                    wa,wm,wl,rs);

        } else {

            k_attn_part_turbo3_gqa_window_paged<8>
                <<<dim3(count,nt*H/8),
                   256,0,compute>>>(
                    dq,b.kt,b.vt,dp,
                    0,H,HKV,ctx,
                    0.0625f,window,c0,
                    wa,wm,wl,rs);
        }

        k_window_merge<<<nt*H,256,0,compute>>>(
            wa,wm,wl,dp,0,H,c0,
            window,count,sa,sm,sl);
    };

    auto finish=[&]() {

        k_window_finish
            <<<nt*H,256,0,compute>>>(
                sa,sl,dq,0,H,dout);
    };

    auto direct=[&](Buffer& b) {

        for(int c0=0;c0<nc;c0+=window)
            part(b,c0,std::min(window,nc-c0));

        finish();
    };

    auto transfer=[
        &](Buffer& b,int c0,int count,
           cudaStream_t stream)
    {
        const size_t n=(size_t)count*PB;

        CK(cudaMemcpyAsync(
            b.k,hk+(size_t)c0*PB,n,
            cudaMemcpyHostToDevice,stream));

        CK(cudaMemcpyAsync(
            b.v,hv+(size_t)c0*PB,n,
            cudaMemcpyHostToDevice,stream));
    };

    // Serial transfer and calculation
    // on the same CUDA stream.

    auto synchronous=[&]() {

        for(int c0=0;c0<nc;c0+=window) {

            int count=std::min(window,nc-c0);

            transfer(buf[0],c0,count,compute);

            part(buf[0],c0,count);
        }

        finish();
    };

    // Double-buffered transfer and calculation.

    auto asynchronous=[&]() {

        int iteration=0;

        for(int c0=0;c0<nc;c0+=window,
            ++iteration)
        {
            Buffer& b=buf[iteration%2];

            const int count=
                std::min(window,nc-c0);

            // Never overwrite a buffer
            // still used by the GPU.
            if(iteration>=2)
                CK(cudaStreamWaitEvent(
                    copy,b.done,0));

            transfer(b,c0,count,copy);

            CK(cudaEventRecord(
                b.ready,copy));

            // Compute waits until the
            // complete K/V window arrives.
            CK(cudaStreamWaitEvent(
                compute,b.ready,0));

            part(b,c0,count);

            CK(cudaEventRecord(
                b.done,compute));
        }

        finish();
    };


    auto hybrid=[&]() {

        int iteration=0;

        // Old pages: double-buffered streaming.
        for(int c0=0;c0<host_pages;
            c0+=window,++iteration)
        {
            Buffer& b=buf[iteration%2];

            const int count=
                std::min(window,host_pages-c0);

            if(iteration>=2)
                CK(cudaStreamWaitEvent(
                    copy,b.done,0));

            transfer(b,c0,count,copy);

            CK(cudaEventRecord(
                b.ready,copy));

            CK(cudaStreamWaitEvent(
                compute,b.ready,0));

            part(b,c0,count);

            CK(cudaEventRecord(
                b.done,compute));
        }

        // Recent pages: direct GPU access.
        for(int c0=host_pages;c0<nc;
            c0+=window)
        {
            const int count=
                std::min(window,nc-c0);

            part(resident,c0,count);
        }

        finish();
    };

    auto run=[&](int mode) {

        switch(mode) {

            case 0:
                direct(resident);
                break;

            case 1:
                synchronous();
                break;

            case 2:
                asynchronous();
                break;

            case 3:
                direct(mapped);
                break;

            case 4:
                hybrid();
                break;
        }

        CK(cudaGetLastError());

        // Both streams are complete before
        // buffers or events can be reused.
        CK(cudaStreamSynchronize(compute));
        CK(cudaStreamSynchronize(copy));
    };

    auto poison=[&]() {

        CK(cudaMemsetAsync(wa,0xff,wc*HD*4,compute));
        CK(cudaMemsetAsync(wm,0xff,wc*4,compute));
        CK(cudaMemsetAsync(wl,0xff,wc*4,compute));

        CK(cudaMemsetAsync(sa,0xff,q_count*4,compute));
        CK(cudaMemsetAsync(sm,0xff,rows*4,compute));
        CK(cudaMemsetAsync(sl,0xff,rows*4,compute));
        CK(cudaMemsetAsync(dout,0xff,q_count*4,compute));
    };

    const char* names[]={
        "RESIDENT","SYNC","ASYNC","ZERO_COPY","HYBRID"
    };

    const int modes=
        prop.canMapHostMemory?5:3;

    std::vector<float> ref(q_count);
    std::vector<float> test(q_count);

    poison();
    run(0);

    CK(cudaMemcpy(
        ref.data(),dout,q_count*4,
        cudaMemcpyDeviceToHost));



    // The full resident output has already
    // been captured in ref.

    if(host_pages>=nc ||
       window>TieredKV::SLAB ||
       TieredKV::SLAB%window!=0) {

        fprintf(stderr,
            "Unsupported physical layout\n");
        return 2;
    }

    const int cap=nc-host_pages;

    const int layer=argc>6
        ? atoi(argv[6]):0;

    if(layer<0 || layer>=TieredKV::LAYERS)
        return 2;

    // Release the full GPU reference.

    CK(cudaFree(resident.k));
    CK(cudaFree(resident.v));
    CK(cudaFree(resident.kt));
    CK(cudaFree(resident.vt));

    resident.k=nullptr;
    resident.v=nullptr;

    if(prop.canMapHostMemory) {
        CK(cudaFree(mapped.kt));
        CK(cudaFree(mapped.vt));
    }

    size_t before,total;
    CK(cudaMemGetInfo(&before,&total));

    TieredKV tier(nc,cap);

    size_t after;
    CK(cudaMemGetInfo(&after,&total));

    printf(
        "PHYSICAL_GPU_ALLOC=%.3f MiB "
        "GPU_PAYLOAD=%.3f MiB\n",
        (double(before)-double(after))
            /1048576.0,
        cap*TieredKV::PB/1048576.0);

    std::vector<uint8_t> page(TieredKV::PB);

    // Reproduce the original K/V for the
    // layer selected for the attention audit.
    //
    // Other layers carry distinct signatures.

    for(int c=0;c<nc;++c) {

        std::fill(
            page.begin(),page.end(),0);

        for(int l=0;l<TieredKV::LAYERS;++l) {

            uint8_t* dst=
                page.data()
                +(size_t)l*TieredKV::LAYER;

            memset(dst,(c+l*17)&255,
                   TieredKV::LAYER);
        }

        uint8_t* dst=
            page.data()
            +(size_t)layer*TieredKV::LAYER;

        memcpy(dst,hk+(size_t)c*PB,PB);

        memcpy(dst+PB,hv+(size_t)c*PB,PB);

        tier.append(page.data());
    }

    if(tier.evicted!=host_pages)
        return 4;

    // Release the original host input too.
    // From here, only TieredKV owns the KV.

    CK(cudaFreeHost(hk));
    CK(cudaFreeHost(hv));

    hk=nullptr;
    hv=nullptr;

    std::vector<const uint8_t*> hkt(
        nc,nullptr);

    std::vector<const uint8_t*> hvt(
        nc,nullptr);

    for(int c=host_pages;c<nc;++c) {

        if(!tier.resident(c))
            return 5;

        uint8_t* base=
            tier.slot_ptr(c%cap)
            +(size_t)layer*TieredKV::LAYER;

        hkt[c]=base;
        hvt[c]=base+PB;
    }

    resident.kt=alloc<const uint8_t*>(nc);
    resident.vt=alloc<const uint8_t*>(nc);

    CK(cudaMemcpy(
        resident.kt,hkt.data(),
        nc*sizeof(uint8_t*),
        cudaMemcpyHostToDevice));

    CK(cudaMemcpy(
        resident.vt,hvt.data(),
        nc*sizeof(uint8_t*),
        cudaMemcpyHostToDevice));

    CK(cudaDeviceSynchronize());

    // Streaming from physically migrated
    // layer-major host slabs.

    auto physical_transfer=[
        &](Buffer& b,int c0,int count)
    {
        if(c0+count>host_pages ||
           c0/TieredKV::SLAB !=
           (c0+count-1)/TieredKV::SLAB)
            throw std::runtime_error(
                "Invalid slab range");

        const uint8_t* src=
            tier.host_layer(c0,layer);

        CK(cudaMemcpy2DAsync(
            b.k,PB,
            src,TieredKV::LAYER,
            PB,count,
            cudaMemcpyHostToDevice,copy));

        CK(cudaMemcpy2DAsync(
            b.v,PB,
            src+PB,TieredKV::LAYER,
            PB,count,
            cudaMemcpyHostToDevice,copy));
    };

    auto physical_run=[&]() {

        int iteration=0;

        for(int c0=0;c0<host_pages;
            c0+=window,++iteration)
        {
            Buffer& b=buf[iteration%2];

            const int count=
                std::min(window,host_pages-c0);

            if(iteration>=2)
                CK(cudaStreamWaitEvent(
                    copy,b.done,0));

            physical_transfer(b,c0,count);

            CK(cudaEventRecord(
                b.ready,copy));

            CK(cudaStreamWaitEvent(
                compute,b.ready,0));

            part(b,c0,count);

            CK(cudaEventRecord(
                b.done,compute));
        }

        for(int c0=host_pages;c0<nc;
            c0+=window)
        {
            part(
                resident,c0,
                std::min(window,nc-c0));
        }

        finish();

        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(compute));
        CK(cudaStreamSynchronize(copy));
    };

    size_t diff=0,invalid=0;

    for(int r=0;r<5;++r) {

        poison();
        physical_run();

        CK(cudaMemcpy(
            test.data(),dout,q_count*4,
            cudaMemcpyDeviceToHost));

        for(size_t i=0;i<q_count;++i) {

            diff+=memcmp(
                &ref[i],&test[i],4)!=0;

            invalid+=
                !std::isfinite(ref[i]) ||
                !std::isfinite(test[i]);
        }
    }

    printf(
        "PHYSICAL_PARITY layer=%d "
        "diff=%zu/%zu invalid=%zu\n",
        layer,diff,q_count*5,invalid);

    if(diff || invalid)
        return 6;

    std::vector<double> timings;

    for(int round=0;round<3;++round) {

        physical_run();

        auto start=Clock::now();

        for(int r=0;r<reps;++r)
            physical_run();

        double ms=std::chrono::duration<
            double,std::milli>(
                Clock::now()-start
            ).count()/reps;

        timings.push_back(ms);
    }

    std::sort(
        timings.begin(),timings.end());

    printf(
        "PHYSICAL_PERF median=%.4f ms "
        "best=%.4f ms "
        "ten_layers=%.4f ms\n",
        timings[1],timings[0],
        timings[1]*10);

    size_t host_allocated=0;

    for(size_t i=0;i<tier.slabs.size();++i)
        host_allocated+=
            tier.slab_pages(i)*TieredKV::PB;

    printf(
        "PHYSICAL_MEMORY "
        "resident_pages=%d "
        "evicted_pages=%d "
        "resident_kv=%.3f MiB "
        "host_payload=%.3f MiB "
        "host_allocated=%.3f MiB "
        "staging=%.3f MiB "
        "scratch=%.3f MiB\n",
        cap,tier.evicted,
        cap*TieredKV::PB/1048576.0,
        tier.evicted*TieredKV::PB/1048576.0,
        host_allocated/1048576.0,
        4*stage_bytes/1048576.0,
        (wc+rows)*(HD+2)*4/1048576.0);

    CK(cudaStreamDestroy(compute));
    CK(cudaStreamDestroy(copy));

    for(auto& b:buf) {

        CK(cudaEventDestroy(b.ready));
        CK(cudaEventDestroy(b.done));

        CK(cudaFree(b.k));
        CK(cudaFree(b.v));
        CK(cudaFree(b.kt));
        CK(cudaFree(b.vt));
    }

    CK(cudaFree(resident.kt));
    CK(cudaFree(resident.vt));

    CK(cudaFree(dq));
    CK(cudaFree(dp));
    CK(cudaFree(wa));
    CK(cudaFree(wm));
    CK(cudaFree(wl));
    CK(cudaFree(sa));
    CK(cudaFree(sm));
    CK(cudaFree(sl));
    CK(cudaFree(dout));

    printf("PHYSICAL HYBRID PASS\n");

    return 0;
}
