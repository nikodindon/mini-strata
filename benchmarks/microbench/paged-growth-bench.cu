#include "window-helpers.cuh"
#include "gqa-kernels.cuh"
#include "paged-write-helpers.cuh"
#include "paged-write-reference.cuh"
#include "paged-write.cuh"
#include "paged-kernels.cuh"
#include "window-reference-merge.cuh"
#include "paged-allocator.cuh"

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

__global__ void rotate_test_q(float* q) {
    __shared__ float buf[256];

    const int j=threadIdx.x;
    const size_t i=(size_t)blockIdx.x*256+j;

    buf[j]=q[i];
    fwht256_row(buf);
    q[i]=buf[j];
}

int main(int argc,char** argv) {

    constexpr int H=16;
    constexpr int HKV=2;
    constexpr int HD=256;
    constexpr int RB=112;
    constexpr int TMAX=512;

    const int ctx=argc>1
        ? atoi(argv[1]):262144;

    const int target=argc>2
        ? atoi(argv[2]):8193;

    const int limit=argc>3
        ? atoi(argv[3]):64;

    if(target<1 || target>ctx ||
       limit<(target+255)/256)
        return 2;

    PagedKV kv(ctx,limit);

    const size_t ref_bytes=
        (size_t)HKV*target*RB;

    auto* kr=alloc<uint8_t>(ref_bytes);
    auto* vr=alloc<uint8_t>(ref_bytes);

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

    const int nc=(target+255)/256;

    auto* acc=alloc<float>((size_t)H*nc*HD);
    auto* pm=alloc<float>((size_t)H*nc);
    auto* pl=alloc<float>((size_t)H*nc);
    auto* out=alloc<float>(H*HD);

    std::vector<float> hqg(TMAX*H*HD*2);
    std::vector<float> hkx(TMAX*HKV*HD);
    std::vector<float> hvx(TMAX*HKV*HD);
    std::vector<float> weights(HD,1.f);

    upload(qw,weights.data(),HD);
    upload(kw,weights.data(),HD);

    RowSel rs{};

    size_t checks=0;
    size_t write_diff=0;
    size_t read_diff=0;
    size_t invalid=0;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float>
        rnd(-1.f,1.f);

    const int pattern[]={
        253,8,512,1,257,512,8,1
    };

    for(int round=0;round<3;++round) {

        // Round 0: empty cache.
        // Round 1: retain allocations.
        // Round 2: release and rebuild.

        kv.reset(round!=1);

        printf("RESET round=%d resident=%d\n",
               round,kv.resident);

        int pos=0;
        int step=0;

        while(pos<target) {

            const int nt=std::min(
                pattern[step%8],
                target-pos);

            const int end=pos+nt;
            const int before=kv.resident;

            if(!kv.ensure(end)) {

                fprintf(stderr,
                        "Unexpected allocation refusal\n");

                return 1;
            }

            if(kv.resident!=before) {

                printf(
                    "GROW end=%d pages=%d "
                    "payload=%.6f MiB\n",
                    end,kv.resident,
                    kv.payload_bytes()/1048576.0);
            }

            for(auto& x:hqg) x=rnd(rng);
            for(auto& x:hkx) x=rnd(rng);
            for(auto& x:hvx) x=rnd(rng);

            upload(qg,hqg.data(),nt*H*HD*2);
            upload(kx,hkx.data(),nt*HKV*HD);
            upload(vx,hvx.data(),nt*HKV*HD);

            upload(dp,&pos,1);

            k_attn_prep_turbo3
                <<<dim3(H+HKV,nt),HD>>>(
                    qg,kx,vx,qw,kw,
                    qr,gr,kr,vr,
                    H,HKV,HD,64,dp,target,
                    1000000.f,1e-6f,
                    nullptr,nullptr,rs);

            k_attn_prep_turbo3_paged
                <<<dim3(H+HKV,nt),HD>>>(
                    qg,kx,vx,qw,kw,
                    qp,gp,kv.dk,kv.dv,
                    H,HKV,HD,64,dp,ctx,
                    1000000.f,1e-6f,
                    nullptr,nullptr,rs);

            CK(cudaGetLastError());
            CK(cudaDeviceSynchronize());

            // Compare Q and gate after every append.

            const size_t qn=(size_t)nt*H*HD;

            auto a=download(qr,qn);
            auto b=download(qp,qn);
            auto c=download(gr,qn);
            auto d=download(gp,qn);

            for(size_t i=0;i<qn;++i) {

                write_diff+=memcmp(
                    &a[i],&b[i],4)!=0;

                write_diff+=memcmp(
                    &c[i],&d[i],4)!=0;

                invalid+=!std::isfinite(a[i]);
                invalid+=!std::isfinite(b[i]);
                invalid+=!std::isfinite(c[i]);
                invalid+=!std::isfinite(d[i]);
            }

            // Compare attention on the last newly
            // appended token, including all old pages.

            float* qlast=qp+(size_t)(nt-1)*H*HD;
            float* glast=gp+(size_t)(nt-1)*H*HD;

            rotate_test_q<<<H,HD>>>(qlast);

            const int last=end-1;
            const int chunks=(end+255)/256;

            upload(dp,&last,1);

            k_attn_part_turbo3_gqa<8>
                <<<dim3(chunks,H/8),256>>>(
                    qlast,kr,vr,dp,0,H,HKV,target,
                    0.0625f,chunks,acc,pm,pl,rs);

            k_attn_merge<false>
                <<<H,HD>>>(
                    acc,pm,pl,glast,dp,0,H,
                    chunks,out,rs);

            auto ref=download(out,H*HD);

            CK(cudaMemset(
                acc,0xff,(size_t)H*chunks*HD*4));

            CK(cudaMemset(
                pm,0xff,(size_t)H*chunks*4));

            CK(cudaMemset(
                pl,0xff,(size_t)H*chunks*4));

            k_attn_part_turbo3_gqa_paged<8>
                <<<dim3(chunks,H/8),256>>>(
                    qlast,kv.dk,kv.dv,
                    dp,0,H,HKV,ctx,
                    0.0625f,chunks,acc,pm,pl,rs);

            k_attn_merge<false>
                <<<H,HD>>>(
                    acc,pm,pl,glast,dp,0,H,
                    chunks,out,rs);

            CK(cudaGetLastError());

            auto paged=download(out,H*HD);

            for(size_t i=0;i<ref.size();++i) {

                read_diff+=memcmp(
                    &ref[i],&paged[i],4)!=0;

                invalid+=!std::isfinite(ref[i]);
                invalid+=!std::isfinite(paged[i]);
            }

            ++checks;
            ++step;
            pos=end;
        }

        // Verify all accumulated KV bytes.

        auto rk=download(kr,ref_bytes);
        auto rv=download(vr,ref_bytes);

        for(int p=0;p<(target+255)/256;++p) {

            auto pk=download(
                kv.hk[p],PagedKV::HALF_BYTES);

            auto pv=download(
                kv.hv[p],PagedKV::HALF_BYTES);

            const int count=std::min(
                256,target-p*256);

            for(int h=0;h<HKV;++h) {

                const size_t src=
                    ((size_t)h*target+p*256)*RB;

                const size_t dst=
                    (size_t)h*256*RB;

                for(int i=0;i<count*RB;++i) {

                    write_diff+=
                        rk[src+i]!=pk[dst+i];

                    write_diff+=
                        rv[src+i]!=pv[dst+i];
                }
            }
        }

        printf(
            "ROUND=%d write_diff=%zu "
            "read_diff=%zu invalid=%zu\n",
            round,write_diff,read_diff,invalid);
    }

    // Reject invalid logical or physical requests
    // without modifying the existing cache.

    const int saved=kv.resident;

    bool reject_bounds=!kv.ensure(ctx+1);

    bool reject_budget=true;

    if(kv.max_resident<kv.logical_pages) {

        const int beyond=std::min(
            ctx,kv.max_resident*256+1);

        reject_budget=!kv.ensure(beyond);
    }

    const bool unchanged=kv.resident==saved;

    printf(
        "REJECT bounds=%d budget=%d unchanged=%d\n",
        reject_bounds,reject_budget,unchanged);

    const int peak=kv.peak;

    kv.reset(true);

    printf(
        "FINAL resident=%d peak=%d checks=%zu "
        "write_diff=%zu read_diff=%zu invalid=%zu\n",
        kv.resident,peak,checks,
        write_diff,read_diff,invalid);

    const bool pass=
        !write_diff && !read_diff && !invalid &&
        reject_bounds && reject_budget &&
        unchanged && kv.resident==0;

    printf("GROWTH %s\n",pass?"PASS":"FAIL");

    for(void* p:{
        (void*)kr,(void*)vr,
        (void*)qg,(void*)kx,(void*)vx,
        (void*)qw,(void*)kw,
        (void*)qr,(void*)gr,
        (void*)qp,(void*)gp,
        (void*)dp,(void*)acc,
        (void*)pm,(void*)pl,(void*)out
    }) {
        CK(cudaFree(p));
    }

    return pass?0:1;
}
