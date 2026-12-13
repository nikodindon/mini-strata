#include "gqa-kernels.cuh"
#include "gqa-tiled.cuh"

template<class T>
T* alloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}

struct Result {
    std::vector<float> acc, m, l;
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

    std::uniform_real_distribution<float>
        scales(0.01f, 1.0f);

    std::vector<uint8_t> kv(kv_bytes);
    std::vector<float> hq(q_count);

    for (auto& x : hq)
        x = rnd(rng);

    auto fill_kv = [&]() {
        for (size_t i = 0; i < kv.size(); i += 14) {
            __half h = __float2half(scales(rng));
            memcpy(kv.data() + i, &h, 2);

            for (int j = 2; j < 14; ++j)
                kv[i+j] = (uint8_t)(rng() & 255);
        }
    };

    auto* dk = alloc<uint8_t>(kv_bytes);
    auto* dv = alloc<uint8_t>(kv_bytes);
    auto* dq = alloc<float>(q_count);

    auto* dp = alloc<int32_t>(1);

    auto* da = alloc<float>(ac);
    auto* dm = alloc<float>(cells);
    auto* dl = alloc<float>(cells);

    fill_kv();
    CK(cudaMemcpy(dk, kv.data(), kv_bytes,
                  cudaMemcpyHostToDevice));

    fill_kv();
    CK(cudaMemcpy(dv, kv.data(), kv_bytes,
                  cudaMemcpyHostToDevice));

    CK(cudaMemcpy(dq, hq.data(),
                  q_count * sizeof(float),
                  cudaMemcpyHostToDevice));

    CK(cudaMemcpy(dp, &pos, sizeof(int32_t),
                  cudaMemcpyHostToDevice));

    RowSel rs{};

    auto launch = [&](int g) {
        switch (g) {

        case 1:
            k_attn_part_turbo3<false,true>
                <<<dim3(nc,nt*H),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,
                    0.0625f,nc,da,dm,dl,rs);
            break;

        case 2:
            k_attn_part_turbo3_gqa<2>
                <<<dim3(nc,nt*H/2),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,
                    0.0625f,nc,da,dm,dl,rs);
            break;

        case 4:
            k_attn_part_turbo3_gqa<4>
                <<<dim3(nc,nt*H/4),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,
                    0.0625f,nc,da,dm,dl,rs);
            break;


        case 22:
            k_attn_part_turbo3_tiled<2,2>
                <<<dim3(nc,((nt+1)/2)*H/2),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,nt,
                    0.0625f,nc,da,dm,dl,rs);
            break;

        case 42:
            k_attn_part_turbo3_tiled<4,2>
                <<<dim3(nc,((nt+1)/2)*H/4),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,nt,
                    0.0625f,nc,da,dm,dl,rs);
            break;

        case 82:
            k_attn_part_turbo3_tiled<8,2>
                <<<dim3(nc,((nt+1)/2)*H/8),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,nt,
                    0.0625f,nc,da,dm,dl,rs);
            break;
        case 8:
            k_attn_part_turbo3_gqa<8>
                <<<dim3(nc,nt*H/8),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,
                    0.0625f,nc,da,dm,dl,rs);
            break;
        }
    };

    auto capture = [&](int g) {
        CK(cudaMemset(da,0,ac*sizeof(float)));
        CK(cudaMemset(dm,0,cells*sizeof(float)));
        CK(cudaMemset(dl,0,cells*sizeof(float)));

        launch(g);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());

        Result r;
        r.acc.resize(ac);
        r.m.resize(cells);
        r.l.resize(cells);

        CK(cudaMemcpy(r.acc.data(),da,
                      ac*sizeof(float),
                      cudaMemcpyDeviceToHost));

        CK(cudaMemcpy(r.m.data(),dm,
                      cells*sizeof(float),
                      cudaMemcpyDeviceToHost));

        CK(cudaMemcpy(r.l.data(),dl,
                      cells*sizeof(float),
                      cudaMemcpyDeviceToHost));

        return r;
    };

    auto compare = [](const std::vector<float>& a,
                      const std::vector<float>& b) {
        size_t diff = 0, invalid = 0;
        double sq = 0, ref = 0, ma = 0;

        for (size_t i=0; i<a.size(); ++i) {
            if (!std::isfinite(a[i]) ||
                !std::isfinite(b[i])) {
                ++invalid;
                continue;
            }

            if (memcmp(&a[i],&b[i],sizeof(float)))
                ++diff;

            const double d =
                (double)a[i] - (double)b[i];

            sq += d*d;
            ref += (double)a[i]*a[i];
            ma = std::max(ma,std::abs(d));
        }

        printf(" diff=%zu/%zu max_abs=%.9g"
               " rel_l2=%.9g invalid=%zu",
               diff,a.size(),ma,
               sqrt(sq/std::max(ref,1e-30)),
               invalid);
    };

    printf("\nCTX=%d NT=%d CHUNKS=%d REPS=%d\n",
           ctx,nt,nc,reps);

    Result reference = capture(1);

    for (int g : {2,4,8,22,42,82}) {

        Result r = capture(g);

        printf("GQA-%d parity ACC:",g);
        compare(reference.acc,r.acc);

        printf("\nGQA-%d parity MAX:",g);
        compare(reference.m,r.m);

        printf("\nGQA-%d parity SUM:",g);
        compare(reference.l,r.l);

        printf("\n");
    }

    cudaEvent_t begin,end;
    CK(cudaEventCreate(&begin));
    CK(cudaEventCreate(&end));

    auto measure = [&](int g) {
        for (int i=0; i<10; ++i)
            launch(g);

        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());

        CK(cudaEventRecord(begin));

        for (int i=0; i<reps; ++i)
            launch(g);

        CK(cudaGetLastError());
        CK(cudaEventRecord(end));
        CK(cudaEventSynchronize(end));

        float ms = 0;
        CK(cudaEventElapsedTime(&ms,begin,end));

        return ms / reps;
    };

    std::vector<float> times[7];
    const int groups[] = {1,2,4,8,22,42,82};

    // Alternate execution order to reduce
    // systematic thermal and clock bias.
    for (int round=0; round<7; ++round) {
        for (int j=0; j<7; ++j) {
            int i = (round+j)%7;
            times[i].push_back(measure(groups[i]));
        }
    }

    float base = 0.f;

    for (int i=0; i<7; ++i) {
        auto& v = times[i];
        std::sort(v.begin(),v.end());

        float median = v[v.size()/2];

        if (i==0) base=median;

        printf("GQA-%d median=%.4f ms "
               "min=%.4f max=%.4f speedup=%.3fx\n",
               groups[i],median,v.front(),
               v.back(),base/median);
    }

    CK(cudaEventDestroy(begin));
    CK(cudaEventDestroy(end));

    CK(cudaFree(dk));
    CK(cudaFree(dv));
    CK(cudaFree(dq));
    CK(cudaFree(dp));
    CK(cudaFree(da));
    CK(cudaFree(dm));
    CK(cudaFree(dl));

    return 0;
}
