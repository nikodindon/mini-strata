
#include "window-helpers.cuh"
#include "gqa-kernels.cuh"
#include "gqa-windowed.cuh"
#include "tiled-reference.cuh"
#include "tiled-windowed.cuh"
#include "paged-kernels.cuh"
#include "window-reference-merge.cuh"
#include "window-merge.cuh"

template<class T>
T* alloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

struct Result {
    std::vector<float> acc, m, l, out;
};

int main(int argc, char** argv) {

    constexpr int H = 16;
    constexpr int HKV = 2;
    constexpr int HD = 256;
    constexpr int RB = 112;

    const int ctx =
        argc > 1 ? atoi(argv[1]) : 32768;

    const int nt =
        argc > 2 ? atoi(argv[2]) : 1;

    const int reps =
        argc > 3 ? atoi(argv[3]) : 100;

    if (nt < 1 || ctx < nt || reps < 1)
        return 1;

    const int nc = (ctx + 255) / 256;
    const int pos = ctx - nt;

    const size_t kv_bytes =
        (size_t)HKV * ctx * RB;

    const size_t q_count =
        (size_t)nt * H * HD;

    const size_t cells =
        (size_t)nt * H * nc;

    const size_t ac = cells * HD;

    std::mt19937 rng(42);

    std::uniform_real_distribution<float>
        rnd(-1.0f, 1.0f);

    const float amplitude =
        argc > 4 ? std::atof(argv[4]) : 1.f;

    printf("KV amplitude=%g\n", amplitude);

    std::uniform_real_distribution<float>
        scales(0.01f, 1.0f);

    std::vector<uint8_t> kv(kv_bytes);
    std::vector<float> hq(q_count);

    for (auto& x : hq)
        x = rnd(rng);

    auto fill_kv = [&](float gain) {
        for (size_t i = 0; i < kv.size(); i += 14) {
            __half h = __float2half(scales(rng) * gain);
            memcpy(kv.data() + i, &h, 2);

            for (int j = 2; j < 14; ++j)
                kv[i+j] = (uint8_t)(rng() & 255);
        }
    };

    auto* dk = alloc<uint8_t>(kv_bytes);
    auto* dv = alloc<uint8_t>(kv_bytes);
    auto* dq = alloc<float>(q_count);

    auto* dp = alloc<int32_t>(1);



    const int budget = argc > 5
        ? std::max(nt, atoi(argv[5]))
        : 1024;

    const int window =
        std::min(nc, budget / nt);

    const bool use_tiled = nt == 8;

    const size_t rows = (size_t)nt * H;
    const size_t wc = rows * window;

    auto* da = alloc<float>(ac);
    auto* dm = alloc<float>(cells);
    auto* dl = alloc<float>(cells);

    auto* wa = alloc<float>(wc * HD);
    auto* wm = alloc<float>(wc);
    auto* wl = alloc<float>(wc);

    auto* sa = alloc<float>(q_count);
    auto* sm = alloc<float>(rows);
    auto* sl = alloc<float>(rows);

    auto* dout = alloc<float>(q_count);

    fill_kv(1.f);
    CK(cudaMemcpy(dk, kv.data(), kv_bytes,
                  cudaMemcpyHostToDevice));

    fill_kv(amplitude);
    CK(cudaMemcpy(dv, kv.data(), kv_bytes,
                  cudaMemcpyHostToDevice));

    CK(cudaMemcpy(dq, hq.data(),
                  q_count * sizeof(float),
                  cudaMemcpyHostToDevice));

    CK(cudaMemcpy(dp, &pos, sizeof(int32_t),
                  cudaMemcpyHostToDevice));

    RowSel rs{};


    const size_t page_bytes =
        (size_t) HKV * kChunkCells * RB;

    auto* pk = alloc<uint8_t>(nc * page_bytes);
    auto* pv = alloc<uint8_t>(nc * page_bytes);

    auto** dkp = alloc<const uint8_t*>(nc);
    auto** dvp = alloc<const uint8_t*>(nc);

    std::vector<const uint8_t*> hkp(nc);
    std::vector<const uint8_t*> hvp(nc);

    std::vector<int> order(nc);

    for (int c=0;c<nc;++c)
        order[c] = c;

    std::mt19937 page_rng(731);
    std::shuffle(
        order.begin(),order.end(),page_rng);

    CK(cudaMemset(pk,0,nc*page_bytes));
    CK(cudaMemset(pv,0,nc*page_bytes));

    for (int c=0;c<nc;++c) {

        const int physical = order[c];

        uint8_t* dstk =
            pk + (size_t)physical*page_bytes;

        uint8_t* dstv =
            pv + (size_t)physical*page_bytes;

        hkp[c] = dstk;
        hvp[c] = dstv;

        const int count =
            std::min(kChunkCells,
                     ctx-c*kChunkCells);

        const size_t width =
            (size_t)count*RB;

        for (int h=0;h<HKV;++h) {

            const size_t src =
                ((size_t)h*ctx +
                 c*kChunkCells)*RB;

            const size_t dst =
                (size_t)h*kChunkCells*RB;

            CK(cudaMemcpy(
                dstk+dst,dk+src,width,
                cudaMemcpyDeviceToDevice));

            CK(cudaMemcpy(
                dstv+dst,dv+src,width,
                cudaMemcpyDeviceToDevice));
        }
    }

    CK(cudaMemcpy(
        dkp,hkp.data(),nc*sizeof(uint8_t*),
        cudaMemcpyHostToDevice));

    CK(cudaMemcpy(
        dvp,hvp.data(),nc*sizeof(uint8_t*),
        cudaMemcpyHostToDevice));

    printf("PAGED: pages=%d page_bytes=%zu "
           "tables=%zu bytes\n",
           nc,page_bytes*2,
           2*nc*sizeof(uint8_t*));

    auto baseline = [&]() {

        if (use_tiled) {
            k_attn_part_turbo3_tiled_fast<4,2>
                <<<dim3(nc,((nt+1)/2)*H/4),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,nt,
                    0.0625f,nc,da,dm,dl,rs);
        } else {
            k_attn_part_turbo3_gqa<8>
                <<<dim3(nc,nt*H/8),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,
                    0.0625f,nc,da,dm,dl,rs);
        }

        k_attn_merge<false>
            <<<nt*H,256>>>(
                da,dm,dl,dq,dp,0,H,
                nc,dout,rs);
    };

    auto contiguous_windowed = [&]() {

        if (nc <= window) {

            if (use_tiled) {
                k_attn_part_turbo3_tiled_fast<4,2>
                    <<<dim3(nc,((nt+1)/2)*H/4),256>>>(
                        dq,dk,dv,dp,0,H,HKV,ctx,nt,
                        0.0625f,nc,wa,wm,wl,rs);
            } else {
                k_attn_part_turbo3_gqa<8>
                    <<<dim3(nc,nt*H/8),256>>>(
                        dq,dk,dv,dp,0,H,HKV,ctx,
                        0.0625f,nc,wa,wm,wl,rs);
            }

            k_attn_merge<false>
                <<<nt*H,256>>>(
                    wa,wm,wl,dq,dp,0,H,
                    nc,dout,rs);

            return;
        }

        for (int c0=0; c0<nc; c0+=window) {

            const int count =
                std::min(window,nc-c0);


            if (use_tiled) {
                k_attn_part_turbo3_tiled_window<4,2>
                    <<<dim3(count,((nt+1)/2)*H/4),256>>>(
                        dq,dk,dv,dp,0,H,HKV,ctx,nt,
                        0.0625f,window,c0,
                        wa,wm,wl,rs);
            } else {
                k_attn_part_turbo3_gqa_window<8>
                    <<<dim3(count,nt*H/8),256>>>(
                        dq,dk,dv,dp,0,H,HKV,ctx,
                        0.0625f,window,c0,
                        wa,wm,wl,rs);
            }

            k_window_merge<<<nt*H,256>>>(
                wa,wm,wl,dp,0,H,c0,
                window,count,sa,sm,sl);
        }

        k_window_finish<<<nt*H,256>>>(
            sa,sl,dq,0,H,dout);
    };

    auto windowed = [&]() {

        if (nc <= window) {

            if (use_tiled) {
                k_attn_part_turbo3_tiled_fast_paged<4,2>
                    <<<dim3(nc,((nt+1)/2)*H/4),256>>>(
                        dq,dkp,dvp,dp,0,H,HKV,ctx,nt,
                        0.0625f,nc,wa,wm,wl,rs);
            } else {
                k_attn_part_turbo3_gqa_paged<8>
                    <<<dim3(nc,nt*H/8),256>>>(
                        dq,dkp,dvp,dp,0,H,HKV,ctx,
                        0.0625f,nc,wa,wm,wl,rs);
            }

            k_attn_merge<false>
                <<<nt*H,256>>>(
                    wa,wm,wl,dq,dp,0,H,
                    nc,dout,rs);

            return;
        }

        for (int c0=0; c0<nc; c0+=window) {

            const int count =
                std::min(window,nc-c0);


            if (use_tiled) {
                k_attn_part_turbo3_tiled_window_paged<4,2>
                    <<<dim3(count,((nt+1)/2)*H/4),256>>>(
                        dq,dkp,dvp,dp,0,H,HKV,ctx,nt,
                        0.0625f,window,c0,
                        wa,wm,wl,rs);
            } else {
                k_attn_part_turbo3_gqa_window_paged<8>
                    <<<dim3(count,nt*H/8),256>>>(
                        dq,dkp,dvp,dp,0,H,HKV,ctx,
                        0.0625f,window,c0,
                        wa,wm,wl,rs);
            }

            k_window_merge<<<nt*H,256>>>(
                wa,wm,wl,dp,0,H,c0,
                window,count,sa,sm,sl);
        }

        k_window_finish<<<nt*H,256>>>(
            sa,sl,dq,0,H,dout);
    };

    std::vector<float> ref(q_count);
    std::vector<float> test(q_count);

    baseline();

    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    CK(cudaMemcpy(ref.data(),dout,
        q_count*sizeof(float),
        cudaMemcpyDeviceToHost));

    // Poison the scratch and persistent state.
    // Uninitialized reads should produce invalid
    // values instead of silently appearing correct.

    CK(cudaMemset(wa,0xff,wc*HD*sizeof(float)));
    CK(cudaMemset(wm,0xff,wc*sizeof(float)));
    CK(cudaMemset(wl,0xff,wc*sizeof(float)));

    CK(cudaMemset(sa,0xff,q_count*sizeof(float)));
    CK(cudaMemset(sm,0xff,rows*sizeof(float)));
    CK(cudaMemset(sl,0xff,rows*sizeof(float)));


    contiguous_windowed();

    std::vector<float> cw(q_count);
    std::vector<float> pw(q_count);

    CK(cudaGetLastError());

    CK(cudaMemcpy(
        cw.data(),dout,q_count*sizeof(float),
        cudaMemcpyDeviceToHost));

    // Poison scratch before running the paged path.

    CK(cudaMemset(wa,0xff,wc*HD*sizeof(float)));
    CK(cudaMemset(wm,0xff,wc*sizeof(float)));
    CK(cudaMemset(wl,0xff,wc*sizeof(float)));

    CK(cudaMemset(sa,0xff,q_count*sizeof(float)));
    CK(cudaMemset(sm,0xff,rows*sizeof(float)));
    CK(cudaMemset(sl,0xff,rows*sizeof(float)));

    CK(cudaMemset(dout,0xff,q_count*sizeof(float)));

    windowed();

    CK(cudaGetLastError());

    CK(cudaMemcpy(
        pw.data(),dout,q_count*sizeof(float),
        cudaMemcpyDeviceToHost));

    size_t page_diff=0;
    size_t page_invalid=0;

    for(size_t i=0;i<q_count;++i) {

        page_diff +=
            memcmp(&cw[i],&pw[i],sizeof(float))!=0;

        page_invalid +=
            !std::isfinite(cw[i]) ||
            !std::isfinite(pw[i]);
    }

    printf(
        "PAGE_PARITY diff=%zu/%zu invalid=%zu\n",
        page_diff,q_count,page_invalid);

    if(page_diff || page_invalid) {

        fprintf(stderr,"PAGED WINDOW FAIL\n");
        return 1;
    }

    printf("PAGED WINDOW PASS\n");



    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    CK(cudaMemcpy(test.data(),dout,
        q_count*sizeof(float),
        cudaMemcpyDeviceToHost));

    size_t invalid=0, diff=0;
    double sq=0, norm=0, ma=0;

    for (size_t i=0;i<q_count;++i) {

        if (!std::isfinite(ref[i]) ||
            !std::isfinite(test[i])) {
            ++invalid;
            continue;
        }

        if (memcmp(&ref[i],&test[i],sizeof(float)))
            ++diff;

        const double d =
            (double)test[i] - ref[i];

        sq += d*d;
        norm += (double)ref[i]*ref[i];
        ma = std::max(ma,std::abs(d));
    }

    const double l2 =
        sqrt(sq/std::max(norm,1e-30));

    printf(
        "CTX=%d NT=%d CHUNKS=%d WINDOW=%d "
        "WINDOWS=%d\n",
        ctx,nt,nc,window,
        (nc+window-1)/window);

    printf(
        "PARITY diff=%zu/%zu max_abs=%.9g "
        "rel_l2=%.9g invalid=%zu\n",
        diff,q_count,ma,l2,invalid);

    const double full_mib =
        cells*(HD+2)*sizeof(float)/1048576.0;

    const double window_mib =
        (wc+rows)*(HD+2)*sizeof(float)/1048576.0;

    printf(
        "SCRATCH full=%.6f MiB "
        "windowed=%.6f MiB saved=%.6f MiB\n",
        full_mib,window_mib,
        full_mib-window_mib);

    if (invalid || l2 > 2e-5) {
        fprintf(stderr,"NUMERICAL FAIL\n");
        return 2;
    }

    printf("NUMERICAL PASS\n");

    cudaEvent_t begin,end;
    CK(cudaEventCreate(&begin));
    CK(cudaEventCreate(&end));

    auto measure = [&](auto fn) {

        for (int i=0;i<10;++i)
            fn();

        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(begin));

        for (int i=0;i<reps;++i)
            fn();

        CK(cudaGetLastError());
        CK(cudaEventRecord(end));
        CK(cudaEventSynchronize(end));

        float ms=0;

        CK(cudaEventElapsedTime(
            &ms,begin,end));

        return ms/reps;
    };

    std::vector<float> a,b;

    for (int r=0;r<5;++r) {
        if (r%2==0) {
            a.push_back(measure(baseline));
            b.push_back(measure(windowed));
        } else {
            b.push_back(measure(windowed));
            a.push_back(measure(baseline));
        }
    }

    std::sort(a.begin(),a.end());
    std::sort(b.begin(),b.end());

    printf(
        "PERF full=%.4f ms "
        "windowed=%.4f ms "
        "speedup=%.4fx overhead=%+.2f%%\n",
        a[2],b[2],a[2]/b[2],
        100.f*(b[2]/a[2]-1.f));

    CK(cudaEventDestroy(begin));
    CK(cudaEventDestroy(end));


    CK(cudaFree(pk));
    CK(cudaFree(pv));
    CK(cudaFree(dkp));
    CK(cudaFree(dvp));

    CK(cudaFree(dk));
    CK(cudaFree(dv));
    CK(cudaFree(dq));
    CK(cudaFree(dp));
    CK(cudaFree(da));
    CK(cudaFree(dm));
    CK(cudaFree(dl));
    CK(cudaFree(wa));
    CK(cudaFree(wm));
    CK(cudaFree(wl));
    CK(cudaFree(sa));
    CK(cudaFree(sm));
    CK(cudaFree(sl));
    CK(cudaFree(dout));

    return 0;
}
