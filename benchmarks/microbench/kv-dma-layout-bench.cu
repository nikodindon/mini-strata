#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <stdexcept>
#include <chrono>

static void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}

constexpr size_t HALF = 256 * 2 * 112;
constexpr size_t PAGE = 2 * HALF;

int main(int argc, char** argv) {
    const int pages = argc > 1 ? atoi(argv[1]) : 896;
    const int win = argc > 2 ? atoi(argv[2]) : 16;
    const int reps = argc > 3 ? atoi(argv[3]) : 20;

    if (pages < 1 || win < 1 || reps < 1)
        return 2;

    uint8_t* host = nullptr;
    uint8_t* stage = nullptr;

    check(cudaMallocHost(&host, (size_t)pages * PAGE));
    check(cudaMalloc(&stage, (size_t)win * PAGE));

    for (int p = 0; p < pages; ++p) {
        memset(host + (size_t)p * PAGE,
               p % 251, HALF);
        memset(host + (size_t)p * PAGE + HALF,
               (p * 7 + 11) % 251, HALF);
    }

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(
        &stream, cudaStreamNonBlocking));

    auto transfer = [&](int mode, int p, int n) {
        const uint8_t* src = host + (size_t)p * PAGE;

        if (mode == 0) {
            check(cudaMemcpy2DAsync(
                stage, HALF,
                src, PAGE,
                HALF, n,
                cudaMemcpyHostToDevice, stream));

            check(cudaMemcpy2DAsync(
                stage + (size_t)win * HALF, HALF,
                src + HALF, PAGE,
                HALF, n,
                cudaMemcpyHostToDevice, stream));
        } else {
            check(cudaMemcpyAsync(
                stage, src, (size_t)n * PAGE,
                cudaMemcpyHostToDevice, stream));
        }
    };

    std::vector<uint8_t> result((size_t)win * PAGE);

    for (int mode = 0; mode < 2; ++mode) {
        for (int p = 0; p < pages; p += win) {
            int n = std::min(win, pages - p);

            transfer(mode, p, n);
            check(cudaStreamSynchronize(stream));

            check(cudaMemcpy(
                result.data(), stage,
                result.size(), cudaMemcpyDeviceToHost));

            for (int j = 0; j < n; ++j) {
                const uint8_t* src =
                    host + (size_t)(p+j)*PAGE;

                const uint8_t* k = result.data() +
                    (mode == 0 ? (size_t)j*HALF
                               : (size_t)j*PAGE);

                const uint8_t* v = result.data() +
                    (mode == 0 ? (size_t)(win+j)*HALF
                               : (size_t)j*PAGE+HALF);

                if (memcmp(k,src,HALF) ||
                    memcmp(v,src+HALF,HALF)) {
                    printf("INTEGRITY FAIL\n");
                    return 3;
                }
            }
        }
    }

    const char* names[] = {"SPLIT_2D", "CONTIGUOUS"};
    double median[2] = {};

    for (int mode = 0; mode < 2; ++mode) {
        std::vector<double> timings;

        for (int round = 0; round < 4; ++round) {
            auto start = std::chrono::steady_clock::now();

            for (int r = 0; r < reps; ++r) {
                for (int p = 0; p < pages; p += win)
                    transfer(mode, p,
                             std::min(win,pages-p));
            }

            check(cudaStreamSynchronize(stream));

            double ms = std::chrono::duration<
                double,std::milli>(
                std::chrono::steady_clock::now()
                - start).count() / reps;

            if (round > 0) timings.push_back(ms);
        }

        std::sort(timings.begin(), timings.end());
        median[mode] = timings[1];

        double mib = (double)pages * PAGE / 1048576.0;

        printf(
            "%s median=%.4f ms H2D=%.2f MiB/s "
            "INTEGRITY=PASS\n",
            names[mode], median[mode],
            mib * 1000.0 / median[mode]);
    }

    printf("SPEEDUP=%.4fx\n", median[0]/median[1]);

    check(cudaStreamDestroy(stream));
    check(cudaFree(stage));
    check(cudaFreeHost(host));

    return 0;
}
