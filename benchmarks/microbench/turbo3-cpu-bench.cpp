#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

constexpr int HD = 256;
constexpr int H = 16;
constexpr int HKV = 2;
constexpr int G = 8;
constexpr int PAGE = 256;
constexpr int RB = 112;

using Clock = std::chrono::steady_clock;

struct Partial {
    float m = -INFINITY;
    float l = 0;
    alignas(32) float a[HD] = {};
};

static inline float scale16(const uint8_t* p) {
    uint16_t h;
    std::memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}

static inline int code3(const uint8_t* q, int i) {
    const int bit = 3*i;
    int c = q[bit>>3] >> (bit&7);

    if ((bit&7)>5)
        c |= q[(bit>>3)+1] << (8-(bit&7));

    return c&7;
}

static inline __m256 decode8(
    const uint8_t* p, float s)
{
    const uint32_t bits =
        uint32_t(p[0]) |
        (uint32_t(p[1]) << 8) |
        (uint32_t(p[2]) << 16);

    const __m256i shifts =
        _mm256_setr_epi32(0,3,6,9,12,15,18,21);

    __m256i v = _mm256_srlv_epi32(
        _mm256_set1_epi32(bits), shifts);

    v = _mm256_and_si256(v,
        _mm256_set1_epi32(7));

    __m256 f = _mm256_sub_ps(
        _mm256_cvtepi32_ps(v),
        _mm256_set1_ps(3.5f));

    return _mm256_mul_ps(
        f, _mm256_set1_ps(s*0.25f));
}

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(
        _mm256_castps256_ps128(v),
        _mm256_extractf128_ps(v,1));

    s = _mm_hadd_ps(s,s);
    s = _mm_hadd_ps(s,s);

    return _mm_cvtss_f32(s);
}

template<bool AVX>
static inline void unpack(
    const uint8_t* src, float* dst)
{
    for(int b=0;b<8;++b) {
        const uint8_t* p=src+b*14;
        const float s=scale16(p);

        if constexpr(AVX) {
            for(int j=0;j<4;++j)
                _mm256_store_ps(
                    dst+b*32+j*8,
                    decode8(p+2+j*3,s));
        } else {
            for(int j=0;j<32;++j)
                dst[b*32+j]=
                    (code3(p+2,j)-3.5f)
                    *0.25f*s;
        }
    }
}

template<bool AVX>
static inline float dot(
    const float* q,const float* k)
{
    if constexpr(AVX) {

        __m256 a=_mm256_setzero_ps();
        __m256 b=_mm256_setzero_ps();

        for(int d=0;d<HD;d+=16) {
            a=_mm256_fmadd_ps(
                _mm256_loadu_ps(q+d),
                _mm256_load_ps(k+d),a);

            b=_mm256_fmadd_ps(
                _mm256_loadu_ps(q+d+8),
                _mm256_load_ps(k+d+8),b);
        }

        return hsum(_mm256_add_ps(a,b));

    } else {

        float a=0;

        for(int d=0;d<HD;++d)
            a+=q[d]*k[d];

        return a;
    }
}

template<bool AVX>
static inline void accumulate(
    float* a,const float* v,float w)
{
    if constexpr(AVX) {

        __m256 ww=_mm256_set1_ps(w);

        for(int d=0;d<HD;d+=8) {
            __m256 x=_mm256_load_ps(a+d);

            x=_mm256_fmadd_ps(
                ww,_mm256_load_ps(v+d),x);

            _mm256_store_ps(a+d,x);
        }

    } else {

        for(int d=0;d<HD;++d)
            a[d]+=w*v[d];
    }
}

static void hadamard(float* x) {
    for(int h=1;h<HD;h*=2) {
        for(int i=0;i<HD;i+=2*h) {
            for(int j=0;j<h;++j) {
                float a=x[i+j];
                float b=x[i+j+h];

                x[i+j]=a+b;
                x[i+j+h]=a-b;
            }
        }
    }

    for(int i=0;i<HD;++i)
        x[i]*=0.0625f;
}

static void merge(Partial& dst,
                  const Partial& src)
{
    if(src.l==0) return;

    if(dst.l==0) {
        dst=src;
        return;
    }

    const float m=std::max(dst.m,src.m);

    const float wa=std::exp(dst.m-m);
    const float wb=std::exp(src.m-m);

    dst.l=wa*dst.l+wb*src.l;

    for(int d=0;d<HD;++d)
        dst.a[d]=wa*dst.a[d]+wb*src.a[d];

    dst.m=m;
}

template<bool AVX>
static void attention(
    const uint8_t* k,
    const uint8_t* v,
    const float* q,
    int tokens,
    int first_page,
    int last_page,
    Partial* parts,
    Partial* result)
{
    #pragma omp parallel for schedule(static)
    for(int job=first_page*HKV;
        job<last_page*HKV;++job)
    {
        const int page=job/HKV;
        const int kvh=job%HKV;

        const int n=std::min(
            PAGE,tokens-page*PAGE);

        if(n<=0) continue;

        alignas(32) float x[HD];
        float scores[G][PAGE];

        const size_t base=
            ((size_t)page*HKV+kvh)*PAGE*RB;

        Partial* p=parts+page*H+kvh*G;

        for(int g=0;g<G;++g)
            p[g]=Partial{};

        // Decode K once for eight query heads.

        for(int j=0;j<n;++j) {

            unpack<AVX>(k+base+j*RB,x);

            for(int g=0;g<G;++g) {
                const float* qq=
                    q+(kvh*G+g)*HD;

                float s=dot<AVX>(qq,x)
                    *0.0625f;

                scores[g][j]=s;
                p[g].m=std::max(p[g].m,s);
            }
        }

        // Stable softmax within the page.

        for(int g=0;g<G;++g) {
            for(int j=0;j<n;++j) {

                float w=std::exp(
                    scores[g][j]-p[g].m);

                scores[g][j]=w;
                p[g].l+=w;
            }
        }

        // Decode V once for eight accumulators.

        for(int j=0;j<n;++j) {

            unpack<AVX>(v+base+j*RB,x);

            for(int g=0;g<G;++g)
                accumulate<AVX>(
                    p[g].a,x,scores[g][j]);
        }
    }

    // Merge pages in logical order.

    for(int h=0;h<H;++h) {

        result[h]=Partial{};

        for(int c=first_page;c<last_page;++c)
            merge(result[h],parts[c*H+h]);
    }
}

static std::vector<float> finish(
    const Partial* p)
{
    std::vector<float> out(H*HD);

    for(int h=0;h<H;++h) {

        float x[HD];

        for(int d=0;d<HD;++d)
            x[d]=p[h].a[d]/p[h].l;

        hadamard(x);

        std::memcpy(
            out.data()+h*HD,x,sizeof(x));
    }

    return out;
}

static double compare(
    const std::vector<float>& ref,
    const std::vector<float>& test)
{
    double err=0,den=0,max_abs=0;
    size_t invalid=0;

    for(size_t i=0;i<ref.size();++i) {

        if(!std::isfinite(ref[i]) ||
           !std::isfinite(test[i])) {
            ++invalid;
            continue;
        }

        double d=double(ref[i])-test[i];

        err+=d*d;
        den+=double(ref[i])*ref[i];

        max_abs=std::max(
            max_abs,std::abs(d));
    }

    const double rel=
        std::sqrt(err/std::max(den,1e-30));

    printf("REL_L2=%.9g MAX_ABS=%.9g "
           "INVALID=%zu\n",
           rel,max_abs,invalid);

    return invalid ? INFINITY : rel;
}

int main(int argc,char** argv) {

    const int tokens=argc>1
        ? std::atoi(argv[1]):32768;

    const int reps=argc>2
        ? std::atoi(argv[2]):5;

    if(tokens<1 || tokens>262144 || reps<1)
        return 2;

    const int pages=(tokens+PAGE-1)/PAGE;

    const size_t bytes=
        (size_t)pages*HKV*PAGE*RB;

    std::vector<uint8_t> k(bytes),v(bytes);
    std::vector<float> q(H*HD);

    std::vector<Partial> parts(
        (size_t)pages*H);

    std::mt19937 rng(42);

    std::uniform_real_distribution<float>
        rd(-1.f,1.f),sd(0.01f,1.f);

    auto fill=[&](auto& buf) {

        for(size_t i=0;i<buf.size();i+=14) {

            uint16_t s=_cvtss_sh(
                sd(rng),0);

            std::memcpy(buf.data()+i,&s,2);

            for(int j=2;j<14;++j)
                buf[i+j]=uint8_t(rng());
        }
    };

    fill(k);
    fill(v);

    for(float& x:q) x=rd(rng);

    Partial scalar[H],avx[H];
    Partial left[H],right[H];

    omp_set_dynamic(0);
    omp_set_num_threads(6);

    auto t0=Clock::now();

    attention<false>(
        k.data(),v.data(),q.data(),
        tokens,0,pages,parts.data(),scalar);

    double scalar_ms=
        std::chrono::duration<double,std::milli>(
            Clock::now()-t0).count();

    auto ref=finish(scalar);

    attention<true>(
        k.data(),v.data(),q.data(),
        tokens,0,pages,parts.data(),avx);

    printf("TOKENS=%d KV=%.3f MiB/layer\n",
           tokens,2*bytes/1048576.0);

    printf("SCALAR_MS=%.4f\n",scalar_ms);

    printf("AVX_PARITY ");
    double error=compare(ref,finish(avx));

    // Simulate RAM/VRAM split:
    // compute two independent page ranges.

    int mid=pages/2;

    attention<true>(
        k.data(),v.data(),q.data(),
        tokens,0,mid,parts.data(),left);

    attention<true>(
        k.data(),v.data(),q.data(),
        tokens,mid,pages,parts.data(),right);

    for(int h=0;h<H;++h)
        merge(left[h],right[h]);

    printf("SPLIT_PARITY ");

    double split_error=
        compare(finish(avx),finish(left));

    if(error>1e-4 || split_error>1e-5) {
        printf("NUMERICAL FAIL\n");
        return 1;
    }

    printf("NUMERICAL PASS\n");

    double checksum=0;

    for(int threads:{1,2,4,6,8,12}) {

        omp_set_num_threads(threads);

        double total=0,best=1e30;

        for(int r=-1;r<reps;++r) {

            auto start=Clock::now();

            attention<true>(
                k.data(),v.data(),q.data(),
                tokens,0,pages,
                parts.data(),avx);

            double ms=
                std::chrono::duration<
                    double,std::milli>(
                    Clock::now()-start).count();

            if(r>=0) {
                total+=ms;
                best=std::min(best,ms);
            }

            checksum+=avx[0].a[r<0?0:r%HD];
        }

        double avg=total/reps;

        printf(
            "THREADS=%d AVG=%.4f ms "
            "BEST=%.4f ms "
            "EFFECTIVE_BW=%.1f MiB/s "
            "TEN_LAYERS=%.3f ms\n",
            threads,avg,best,
            2*bytes/1048576.0*1000/avg,
            avg*10);
    }

    printf("CHECKSUM=%.9g\n",checksum);
}
