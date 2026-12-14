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

    for(int mode=0;mode<modes;++mode) {

        // Repeat parity checks to exercise
        // event and staging buffer reuse.
        size_t diff=0,invalid=0;

        for(int r=0;r<3;++r) {

            poison();
            run(mode);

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
            "PARITY %s diff=%zu/%zu "
            "invalid=%zu\n",
            names[mode],diff,q_count*3,invalid);

        if(diff || invalid)
            return 3;
    }

    // Wall-clock timing includes launches,
    // DMA, CUDA events and synchronization.

    auto measure=[&](int mode) {

        run(mode);

        auto start=Clock::now();

        for(int r=0;r<reps;++r)
            run(mode);

        return std::chrono::duration<
            double,std::milli>(
                Clock::now()-start).count()/reps;
    };

    std::vector<double> timings[5];

    // Rotate benchmark order between rounds.

    for(int round=0;round<3;++round) {

        for(int i=0;i<modes;++i) {

            const int mode=(i+round)%modes;

            timings[mode].push_back(
                measure(mode));
        }
    }

    double median[5]={};

    for(int mode=0;mode<modes;++mode) {

        auto& t=timings[mode];

        std::sort(t.begin(),t.end());

        median[mode]=t[t.size()/2];

        printf(
            "PERF %s median=%.4f ms "
            "best=%.4f ms "
            "ten_layers=%.4f ms\n",
            names[mode],median[mode],t.front(),
            median[mode]*10);
    }

    printf(
        "ASYNC_SPEEDUP=%.4fx "
        "STREAM_OVERHEAD=%+.2f%%\n",
        median[1]/median[2],
        100*(median[2]/median[0]-1));

    printf(
        "MEMORY resident_kv=%.3f MiB "
        "double_buffer=%.3f MiB "
        "scratch=%.3f MiB\n",
        2*bytes/1048576.0,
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

    CK(cudaFree(resident.k));
    CK(cudaFree(resident.v));
    CK(cudaFree(resident.kt));
    CK(cudaFree(resident.vt));

    if(prop.canMapHostMemory) {
        CK(cudaFree(mapped.kt));
        CK(cudaFree(mapped.vt));
    }

    CK(cudaFreeHost(hk));
    CK(cudaFreeHost(hv));

    CK(cudaFree(dq));
    CK(cudaFree(dp));
    CK(cudaFree(wa));
    CK(cudaFree(wm));
    CK(cudaFree(wl));
    CK(cudaFree(sa));
    CK(cudaFree(sm));
    CK(cudaFree(sl));
    CK(cudaFree(dout));


    printf(
        "HYBRID_MEMORY host=%.3f MiB "
        "resident=%.3f MiB "
        "staging=%.3f MiB\n",
        2.0*host_pages*PB/1048576.0,
        2.0*(nc-host_pages)*PB/1048576.0,
        4.0*stage_bytes/1048576.0);

    printf("STREAMING KV PASS\n");

    return 0;
}
