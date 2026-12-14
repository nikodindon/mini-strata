#include "window-helpers.cuh"
#include "gqa-kernels.cuh"
#include "paged-write-helpers.cuh"
#include "paged-write-reference.cuh"
#include "paged-write.cuh"
#include "progressive-tiered-kv.cuh"
#include "gqa-windowed.cuh"
#include "paged-kernels.cuh"
#include "window-merge.cuh"

#include <random>
#include <cmath>
#include <cstdio>
#include <cstdlib>

constexpr int H=16;
constexpr int HKV=2;
constexpr int HD=256;
constexpr int RB=112;
constexpr int TMAX=512;
constexpr int LAYERS=10;

template<class T>
T* alloc(size_t n) {
    T* p=nullptr;
    CK(cudaMalloc(&p,n*sizeof(T)));
    return p;
}

template<class T>
void upload(T* p,const T* h,size_t n) {
    CK(cudaMemcpy(p,h,n*sizeof(T),
                  cudaMemcpyHostToDevice));
}

template<class T>
std::vector<T> download(T* p,size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(),p,n*sizeof(T),
                  cudaMemcpyDeviceToHost));
    return h;
}


__global__ void progressive_rotate_q(float* q) {
    __shared__ float buf[256];

    const int j=threadIdx.x;
    const size_t i=(size_t)blockIdx.x*256+j;

    buf[j]=q[i];
    fwht256_row(buf);
    q[i]=buf[j];
}

int main(int argc,char** argv) {


    const int target=argc>1
        ? atoi(argv[1]):8193;

    const int cap=argc>2
        ? atoi(argv[2]):8;

    const int rounds=argc>3
        ? atoi(argv[3]):3;

    const int pages=(target+255)/256;

    if(target<1 || target>262144 ||
       cap<1 || cap>pages || rounds<1)
        return 2;

    ProgressiveTieredKV kv(pages,cap);

    const size_t ref_bytes=
        (size_t)HKV*target*RB;

    uint8_t* kr[LAYERS];
    uint8_t* vr[LAYERS];

    for(int l=0;l<LAYERS;++l) {
        kr[l]=alloc<uint8_t>(ref_bytes);
        vr[l]=alloc<uint8_t>(ref_bytes);
    }

    auto* qg=alloc<float>(TMAX*H*HD*2);
    auto* kx=alloc<float>(TMAX*HKV*HD);
    auto* vx=alloc<float>(TMAX*HKV*HD);

    auto* qw=alloc<float>(HD);
    auto* kw=alloc<float>(HD);

    auto* qr=alloc<float>(TMAX*H*HD);
    auto* gr=alloc<float>(TMAX*H*HD);

    auto* qp=alloc<float>(TMAX*H*HD);
    auto* gp=alloc<float>(TMAX*H*HD);

    auto* dp=alloc<int32_t>(1);

    std::vector<float> hqg(TMAX*H*HD*2);
    std::vector<float> hkx(TMAX*HKV*HD);
    std::vector<float> hvx(TMAX*HKV*HD);
    std::vector<float> weights(HD,1.f);

    upload(qw,weights.data(),HD);
    upload(kw,weights.data(),HD);

    RowSel rs{};

    std::mt19937 rng(42);

    std::uniform_real_distribution<float>
        rnd(-1.f,1.f);

    const int pattern[]={
        253,8,512,1,257,512,8,1
    };


    constexpr int WIN=16;

    const size_t PB=ProgressiveTieredKV::HALF;

    auto* stage_k=alloc<uint8_t>(WIN*PB);
    auto* stage_v=alloc<uint8_t>(WIN*PB);

    auto** stage_kt=alloc<const uint8_t*>(pages);
    auto** stage_vt=alloc<const uint8_t*>(pages);

    std::vector<const uint8_t*> hkt(pages);
    std::vector<const uint8_t*> hvt(pages);

    for(int p=0;p<pages;++p) {
        hkt[p]=stage_k+(size_t)(p%WIN)*PB;
        hvt[p]=stage_v+(size_t)(p%WIN)*PB;
    }

    upload(stage_kt,hkt.data(),pages);
    upload(stage_vt,hvt.data(),pages);

    auto* aa=alloc<float>((size_t)H*WIN*HD);
    auto* am=alloc<float>(H*WIN);
    auto* al=alloc<float>(H*WIN);

    auto* sa=alloc<float>(H*HD);
    auto* sm=alloc<float>(H);
    auto* sl=alloc<float>(H);

    auto* out=alloc<float>(H*HD);

    size_t attention_diff=0;
    size_t attention_invalid=0;
    size_t attention_checks=0;

    size_t checks=0;

    size_t qdiff=0,kvdiff=0,invalid=0;

    std::vector<uint8_t> page(
        ProgressiveTieredKV::PB);

    for(int round=0;round<rounds;++round) {

        // Exercise both reset policies.
        kv.reset(round%3!=1);

        int pos=0,step=0;

        while(pos<target) {

            // Maximum number of cells that
            // can be reserved without recycling
            // a page belonging to this batch.
            const int room=
                cap*256-(pos%256);

            const int nt=std::min({
                pattern[step%8],
                target-pos,
                room
            });

            const int end=pos+nt;

            if(!kv.prepare(end)) {
                fprintf(stderr,
                    "PREPARE FAIL pos=%d end=%d\n",
                    pos,end);
                return 3;
            }

            upload(dp,&pos,1);

            for(int l=0;l<LAYERS;++l) {

                const size_t nq=
                    (size_t)nt*H*HD*2;

                const size_t nk=
                    (size_t)nt*HKV*HD;

                for(size_t i=0;i<nq;++i)
                    hqg[i]=rnd(rng);

                for(size_t i=0;i<nk;++i) {
                    hkx[i]=rnd(rng);
                    hvx[i]=rnd(rng);
                }

                upload(qg,hqg.data(),nq);
                upload(kx,hkx.data(),nk);
                upload(vx,hvx.data(),nk);

                k_attn_prep_turbo3
                    <<<dim3(H+HKV,nt),HD>>>(
                        qg,kx,vx,qw,kw,
                        qr,gr,kr[l],vr[l],
                        H,HKV,HD,64,dp,target,
                        1000000.f,1e-6f,
                        nullptr,nullptr,rs);

                k_attn_prep_turbo3_paged
                    <<<dim3(H+HKV,nt),HD>>>(
                        qg,kx,vx,qw,kw,
                        qp,gp,
                        kv.ktable(l),
                        kv.vtable(l),
                        H,HKV,HD,64,dp,target,
                        1000000.f,1e-6f,
                        nullptr,nullptr,rs);

                CK(cudaGetLastError());

                const size_t qn=
                    (size_t)nt*H*HD;

                auto a=download(qr,qn);
                auto b=download(qp,qn);
                auto c=download(gr,qn);
                auto d=download(gp,qn);

                for(size_t i=0;i<qn;++i) {
                    qdiff+=memcmp(
                        &a[i],&b[i],4)!=0;

                    qdiff+=memcmp(
                        &c[i],&d[i],4)!=0;

                    invalid+=!std::isfinite(a[i]);
                    invalid+=!std::isfinite(b[i]);
                    invalid+=!std::isfinite(c[i]);
                    invalid+=!std::isfinite(d[i]);
                }


                // Test the final newly written token.
                float* qlast=qp+(size_t)(nt-1)*H*HD;
                float* glast=gp+(size_t)(nt-1)*H*HD;

                progressive_rotate_q<<<H,HD>>>(qlast);

                const int last=end-1;
                const int nc=(end+255)/256;
                const int host_end=kv.evicted;

                upload(dp,&last,1);

                auto attention=[&](bool hybrid) {

                    for(int c0=0;c0<nc;) {

                        int count=std::min(WIN,nc-c0);

                        // Identical partition for both paths.
                        if(c0<host_end) {

                            count=std::min(
                                count,host_end-c0);

                            count=std::min(
                                count,
                                ProgressiveTieredKV::SLAB
                                -c0%ProgressiveTieredKV::SLAB);

                            count=std::min(
                                count,WIN-c0%WIN);
                        }

                        if(!hybrid) {

                            k_attn_part_turbo3_gqa_window<8>
                                <<<dim3(count,H/8),256>>>(
                                    qlast,kr[l],vr[l],dp,
                                    0,H,HKV,target,
                                    0.0625f,WIN,c0,
                                    aa,am,al,rs);

                        } else {

                            const uint8_t* const* kt;
                            const uint8_t* const* vt;

                            if(c0<host_end) {

                                const uint8_t* src=
                                    kv.host_layer(c0,l);

                                const int slot=c0%WIN;

                                CK(cudaMemcpy2D(
                                    stage_k+(size_t)slot*PB,
                                    PB,
                                    src,
                                    ProgressiveTieredKV::LAYER,
                                    PB,count,
                                    cudaMemcpyHostToDevice));

                                CK(cudaMemcpy2D(
                                    stage_v+(size_t)slot*PB,
                                    PB,
                                    src+PB,
                                    ProgressiveTieredKV::LAYER,
                                    PB,count,
                                    cudaMemcpyHostToDevice));

                                kt=stage_kt;
                                vt=stage_vt;

                            } else {

                                kt=kv.ktable(l);
                                vt=kv.vtable(l);
                            }

                            k_attn_part_turbo3_gqa_window_paged<8>
                                <<<dim3(count,H/8),256>>>(
                                    qlast,kt,vt,dp,
                                    0,H,HKV,target,
                                    0.0625f,WIN,c0,
                                    aa,am,al,rs);
                        }

                        k_window_merge<<<H,256>>>(
                            aa,am,al,dp,0,H,
                            c0,WIN,count,sa,sm,sl);

                        c0+=count;
                    }

                    k_window_finish<<<H,256>>>(
                        sa,sl,glast,0,H,out);

                    CK(cudaGetLastError());

                    return download(out,H*HD);
                };

                auto ref=attention(false);

                CK(cudaMemset(aa,0xff,
                    (size_t)H*WIN*HD*4));

                CK(cudaMemset(am,0xff,H*WIN*4));
                CK(cudaMemset(al,0xff,H*WIN*4));

                CK(cudaMemset(sa,0xff,H*HD*4));
                CK(cudaMemset(sm,0xff,H*4));
                CK(cudaMemset(sl,0xff,H*4));

                auto test=attention(true);

                for(size_t i=0;i<ref.size();++i) {

                    attention_diff+=memcmp(
                        &ref[i],&test[i],4)!=0;

                    attention_invalid+=
                        !std::isfinite(ref[i]) ||
                        !std::isfinite(test[i]);
                }

                ++attention_checks;

                // Restore position for the next layer.
                upload(dp,&pos,1);

                if(attention_diff || attention_invalid) {

                    fprintf(stderr,
                        "ATTENTION FAIL pos=%d end=%d "
                        "layer=%d host_pages=%d "
                        "diff=%zu invalid=%zu\n",
                        pos,end,l,host_end,
                        attention_diff,
                        attention_invalid);

                    return 8;
                }

                ++checks;

            }

            // All ten layers have now written.
            kv.commit(end);

            pos=end;
            ++step;
        }

        // Download the independent reference.

        std::vector<uint8_t> rk[LAYERS];
        std::vector<uint8_t> rv[LAYERS];

        for(int l=0;l<LAYERS;++l) {
            rk[l]=download(kr[l],ref_bytes);
            rv[l]=download(vr[l],ref_bytes);
        }

        // Audit every valid cell, including
        // old pages that have been evicted.

        for(int p=0;p<pages;++p) {

            kv.read(p,page.data());

            const int count=
                std::min(256,target-p*256);

            for(int l=0;l<LAYERS;++l) {

                const uint8_t* pk=
                    page.data()
                    +(size_t)l*
                    ProgressiveTieredKV::LAYER;

                const uint8_t* pv=
                    pk+ProgressiveTieredKV::HALF;

                for(int h=0;h<HKV;++h) {

                    const size_t src=
                        ((size_t)h*target+p*256)
                        *RB;

                    const size_t dst=
                        (size_t)h*256*RB;

                    for(int i=0;i<count*RB;++i) {

                        kvdiff+=
                            rk[l][src+i]!=pk[dst+i];

                        kvdiff+=
                            rv[l][src+i]!=pv[dst+i];
                    }
                }
            }

            if(kv.resident(p)!=
               (p>=pages-cap))
                return 4;
        }

        printf(
            "ROUND=%d TOKENS=%d "
            "CHECKS=%zu EVICTED=%d "
            "SLABS=%zu Q_DIFF=%zu "
            "KV_DIFF=%zu INVALID=%zu "
            "ALLOC_MS=%.3f D2H_MS=%.3f\n",
            round,kv.committed,
            checks,kv.evicted,
            kv.slabs.size(),
            qdiff,kvdiff,invalid,
            kv.allocation_ms,
            kv.transfer_ms);

        if(qdiff || kvdiff || invalid)
            return 5;
    }

    // Rejected requests must not modify
    // the committed sequence.

    const int saved=kv.committed;
    const int written=kv.written;

    bool bounds=!kv.prepare(pages*256+1);
    bool backward=!kv.prepare(saved);

    bool unchanged=
        kv.committed==saved &&
        kv.prepared==saved &&
        kv.written==written;

    printf(
        "REJECT bounds=%d backward=%d "
        "unchanged=%d\n",
        bounds,backward,unchanged);

    for(int l=0;l<LAYERS;++l) {
        CK(cudaFree(kr[l]));
        CK(cudaFree(vr[l]));
    }

    for(void* p:{
        (void*)qg,(void*)kx,(void*)vx,
        (void*)qw,(void*)kw,
        (void*)qr,(void*)gr,
        (void*)qp,(void*)gp,(void*)dp
    }) {
        CK(cudaFree(p));
    }

    if(!bounds || !backward || !unchanged)
        return 6;


    printf(
        "ATTENTION_CHECKS=%zu "
        "ATTENTION_DIFF=%zu "
        "ATTENTION_INVALID=%zu\n",
        attention_checks,
        attention_diff,
        attention_invalid);

    for(void* p:{
        (void*)stage_k,(void*)stage_v,
        (void*)stage_kt,(void*)stage_vt,
        (void*)aa,(void*)am,(void*)al,
        (void*)sa,(void*)sm,(void*)sl,
        (void*)out
    }) {
        CK(cudaFree(p));
    }

    printf("PROGRESSIVE HYBRID ATTENTION PASS\n");

    return 0;
}
