from pathlib import Path
import runpy

root = Path("benchmarks/microbench")

gen = runpy.run_path(str(root / "gen-gqa.py"))

merge = gen["extract"]("k_attn_merge")

merge = merge.replace(
    "sigm(gate[gi])",
    "(1.f / (1.f + expf(-gate[gi])))"
)

(root / "window-reference-merge.cuh").write_text(merge)

# Compatibility with the new typed engine kernels.

(root / "window-helpers.cuh").write_text(r"""
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <type_traits>

template<typename AccT>
__device__ __forceinline__ void q36_store_partial(
    AccT* dst, float value, float sum) {

    if constexpr (std::is_same_v<AccT, __half>)
        *dst = __float2half_rn(value / sum);
    else
        *dst = value;
}

template<typename AccT>
__device__ __forceinline__ float q36_load_partial(
    const AccT* src, float sum) {

    if constexpr (std::is_same_v<AccT, __half>)
        return __half2float(*src) * sum;
    else
        return *src;
}
""")

src = (root / "gqa-normalized-bench.cu").read_text()

# Reuse the exact synthetic data generator.

prefix = src[:src.index("    auto* da =")]
prefix = prefix[prefix.index("template<class T>"):]

init = src[
    src.index("    fill_kv(1.f);"):
    src.index("    auto launch =")
]

out = r"""
#include "window-helpers.cuh"
#include "gqa-kernels.cuh"
#include "gqa-windowed.cuh"
#include "window-reference-merge.cuh"
#include "window-merge.cuh"

""" + prefix

out += r"""
    const int window = argc > 5
        ? std::max(1, std::min(nc, atoi(argv[5])))
        : std::min(nc, 128);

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

""" + init

out += r"""
    auto baseline = [&]() {
        k_attn_part_turbo3_gqa<8>
            <<<dim3(nc,nt*H/8),256>>>(
                dq,dk,dv,dp,0,H,HKV,ctx,
                0.0625f,nc,da,dm,dl,rs);

        k_attn_merge<false>
            <<<nt*H,256>>>(
                da,dm,dl,dq,dp,0,H,
                nc,dout,rs);
    };

    auto windowed = [&]() {
        for (int c0=0; c0<nc; c0+=window) {

            const int count =
                std::min(window,nc-c0);

            k_attn_part_turbo3_gqa_window<8>
                <<<dim3(count,nt*H/8),256>>>(
                    dq,dk,dv,dp,0,H,HKV,ctx,
                    0.0625f,window,c0,
                    wa,wm,wl,rs);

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

    windowed();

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
"""

(root / "gqa-windowed-bench.cu").write_text(out)

print("Generated Windowed Split-K benchmark")
