#include <immintrin.h>
#include <omp.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <chrono>

int main(int argc, char** argv) {
    const size_t mib = argc > 1
        ? std::strtoull(argv[1], nullptr, 10)
        : 560;

    const size_t bytes = mib * 1048576ULL;
    const size_t n = bytes / sizeof(float);

    float* src = static_cast<float*>(
        std::aligned_alloc(64, bytes));

    if (!src) return 1;

    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i)
        src[i] = float(i % 1024) * 0.001f;

    for (int threads : {1, 2, 4, 6, 8, 12}) {
        omp_set_num_threads(threads);

        double best = 0;
        double total = 0;
        double checksum = 0;

        for (int rep = 0; rep < 6; ++rep) {
            double sum = 0;
            auto start =
                std::chrono::steady_clock::now();

            #pragma omp parallel reduction(+:sum)
            {
                const size_t blocks = n / 8;

                const size_t a =
                    blocks * omp_get_thread_num()
                    / omp_get_num_threads();

                const size_t b =
                    blocks * (omp_get_thread_num()+1)
                    / omp_get_num_threads();

                __m256 v0 = _mm256_setzero_ps();
                __m256 v1 = _mm256_setzero_ps();
                __m256 v2 = _mm256_setzero_ps();
                __m256 v3 = _mm256_setzero_ps();

                size_t i = a;

                for (; i + 3 < b; i += 4) {
                    v0 = _mm256_add_ps(v0,
                        _mm256_load_ps(src + i*8));

                    v1 = _mm256_add_ps(v1,
                        _mm256_load_ps(src + (i+1)*8));

                    v2 = _mm256_add_ps(v2,
                        _mm256_load_ps(src + (i+2)*8));

                    v3 = _mm256_add_ps(v3,
                        _mm256_load_ps(src + (i+3)*8));
                }

                for (; i < b; ++i)
                    v0 = _mm256_add_ps(v0,
                        _mm256_load_ps(src+i*8));

                __m256 v = _mm256_add_ps(
                    _mm256_add_ps(v0,v1),
                    _mm256_add_ps(v2,v3));

                alignas(32) float tmp[8];

                _mm256_store_ps(tmp,v);

                for (float x : tmp)
                    sum += x;
            }

            double sec =
                std::chrono::duration<double>(
                    std::chrono::steady_clock::now()
                    - start).count();

            double rate = mib / sec;

            if (rep > 0) {
                best = std::max(best,rate);
                total += rate;
            }

            checksum += sum;
        }

        printf(
            "SIZE=%zu MiB THREADS=%d "
            "AVG=%.1f BEST=%.1f MiB/s "
            "CHECKSUM=%.3f\n",
            mib, threads, total/5,
            best, checksum);
    }

    std::free(src);
}
