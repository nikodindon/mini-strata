#include "window-helpers.cuh"
#include "gqa-kernels.cuh"
#include "paged-write-helpers.cuh"
#include "paged-write-reference.cuh"
#include "paged-write.cuh"

template<class T>
T* alloc(size_t n) {
    T* p = nullptr;
    CK(cudaMalloc(&p, n*sizeof(T)));
    return p;
}

template<class T>
T* upload(const std::vector<T>& h) {
    T* p = alloc<T>(h.size());
    CK(cudaMemcpy(p,h.data(),
                  h.size()*sizeof(T),
                  cudaMemcpyHostToDevice));
    return p;
}

template<class T>
std::vector<T> download(T* p,size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(),p,n*sizeof(T),
                  cudaMemcpyDeviceToHost));
    return h;
}

int main(int argc,char** argv) {

    constexpr int H = 16;
    constexpr int HKV = 2;
    constexpr int HD = 256;
    constexpr int RB = 112;
    constexpr int PAGE = 256;

    constexpr uint8_t SENTINEL = 0xA5;

    const int ctx =
        argc > 1 ? atoi(argv[1]) : 2049;

    const int pos =
        argc > 2 ? atoi(argv[2]) : 253;

    const int nt =
        argc > 3 ? atoi(argv[3]) : 8;

    const int n_rot =
        argc > 4 ? atoi(argv[4]) : 64;

    const float amp =
        argc > 5 ? atof(argv[5]) : 1.f;

    if (ctx <= 0 || pos < 0 ||
        nt <= 0 || nt > ctx ||
        pos > ctx-nt ||
        n_rot <= 0 || n_rot > HD ||
        n_rot % 2)
        return 2;

    const int nc = (ctx+PAGE-1)/PAGE;

    const size_t kv_bytes =
        (size_t)HKV*ctx*RB;

    const size_t page_bytes =
        (size_t)HKV*PAGE*RB;

    const size_t q_count =
        (size_t)nt*H*HD;

    const size_t kv_count =
        (size_t)nt*HKV*HD;

    std::mt19937 rng(42);

    std::uniform_real_distribution<float>
        rnd(-1.f,1.f);

    std::vector<float> qg(2*q_count);
    std::vector<float> kx(kv_count);
    std::vector<float> vx(kv_count);
    std::vector<float> qw(HD),kw(HD);

    for(auto& x:qg) x=rnd(rng)*amp;
    for(auto& x:kx) x=rnd(rng)*amp;
    for(auto& x:vx) x=rnd(rng)*amp;

    for(auto& x:qw) x=1.f+0.1f*rnd(rng);
    for(auto& x:kw) x=1.f+0.1f*rnd(rng);

    auto* dqg=upload(qg);
    auto* dkx=upload(kx);
    auto* dvx=upload(vx);
    auto* dqw=upload(qw);
    auto* dkw=upload(kw);

    auto* dp=upload(
        std::vector<int32_t>{pos});

    auto* kr=alloc<uint8_t>(kv_bytes);
    auto* vr=alloc<uint8_t>(kv_bytes);

    auto* qr=alloc<float>(q_count);
    auto* gr=alloc<float>(q_count);

    auto* qp=alloc<float>(q_count);
    auto* gp=alloc<float>(q_count);

    CK(cudaMemset(kr,SENTINEL,kv_bytes));
    CK(cudaMemset(vr,SENTINEL,kv_bytes));

    CK(cudaMemset(qr,0xff,q_count*4));
    CK(cudaMemset(gr,0xff,q_count*4));
    CK(cudaMemset(qp,0xff,q_count*4));
    CK(cudaMemset(gp,0xff,q_count*4));

    // Independent physical allocations.

    std::vector<uint8_t*> pk(nc),pv(nc);
    std::vector<int> order(nc);

    for(int c=0;c<nc;++c) {

        pk[c]=alloc<uint8_t>(page_bytes);
        pv[c]=alloc<uint8_t>(page_bytes);

        CK(cudaMemset(pk[c],SENTINEL,page_bytes));
        CK(cudaMemset(pv[c],SENTINEL,page_bytes));

        order[c]=c;
    }

    std::mt19937 shuffle_rng(731);

    std::shuffle(
        order.begin(),order.end(),shuffle_rng);

    std::vector<uint8_t*> hk(nc),hv(nc);

    for(int c=0;c<nc;++c) {
        hk[c]=pk[order[c]];
        hv[c]=pv[order[c]];
    }

    auto** dkp=upload(hk);
    auto** dvp=upload(hv);

    RowSel rs{};

    const float base=1000000.f;
    const float eps=1e-6f;

    // Historical contiguous write.

    k_attn_prep_turbo3
        <<<dim3(H+HKV,nt),HD>>>(
            dqg,dkx,dvx,dqw,dkw,
            qr,gr,kr,vr,
            H,HKV,HD,n_rot,dp,ctx,
            base,eps,nullptr,nullptr,rs);

    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    // Paged write.

    k_attn_prep_turbo3_paged
        <<<dim3(H+HKV,nt),HD>>>(
            dqg,dkx,dvx,dqw,dkw,
            qp,gp,dkp,dvp,
            H,HKV,HD,n_rot,dp,ctx,
            base,eps,nullptr,nullptr,rs);

    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    auto hkr=download(kr,kv_bytes);
    auto hvr=download(vr,kv_bytes);

    auto hqr=download(qr,q_count);
    auto hgr=download(gr,q_count);
    auto hqp=download(qp,q_count);
    auto hgp=download(gp,q_count);

    size_t kd=0,vd=0,qd=0,gd=0;
    size_t invalid=0;
    size_t sentinel_bad=0;
    size_t padding_bad=0;
    size_t written_bytes=0;

    // Compare every byte, including untouched cells.

    for(int c=0;c<nc;++c) {

        auto k=download(hk[c],page_bytes);
        auto v=download(hv[c],page_bytes);

        for(int h=0;h<HKV;++h) {

            for(int j=0;j<PAGE;++j) {

                const int cell=c*PAGE+j;

                const size_t dst=
                    ((size_t)h*PAGE+j)*RB;

                const bool valid=cell<ctx;

                const bool written=
                    cell>=pos && cell<pos+nt;

                for(int b=0;b<RB;++b) {

                    const uint8_t ak=k[dst+b];
                    const uint8_t av=v[dst+b];

                    if(!valid) {

                        padding_bad+=ak!=SENTINEL;
                        padding_bad+=av!=SENTINEL;

                        continue;
                    }

                    const size_t src=
                        ((size_t)h*ctx+cell)*RB+b;

                    kd+=ak!=hkr[src];
                    vd+=av!=hvr[src];

                    if(!written) {

                        sentinel_bad+=ak!=SENTINEL;
                        sentinel_bad+=av!=SENTINEL;
                        sentinel_bad+=hkr[src]!=SENTINEL;
                        sentinel_bad+=hvr[src]!=SENTINEL;

                    } else {
                        written_bytes+=2;
                    }
                }
            }
        }
    }

    // True bitwise comparison of Q and gate.

    for(size_t i=0;i<q_count;++i) {

        qd+=memcmp(&hqr[i],&hqp[i],4)!=0;
        gd+=memcmp(&hgr[i],&hgp[i],4)!=0;

        invalid+=!std::isfinite(hqr[i]);
        invalid+=!std::isfinite(hqp[i]);
        invalid+=!std::isfinite(hgr[i]);
        invalid+=!std::isfinite(hgp[i]);
    }

    printf(
        "CTX=%d POS=%d NT=%d ROT=%d AMP=%g "
        "PAGES=%d TOUCHED=%d\n",
        ctx,pos,nt,n_rot,amp,nc,
        (pos+nt-1)/PAGE-pos/PAGE+1);

    printf(
        "PARITY K=%zu V=%zu Q=%zu GATE=%zu "
        "INVALID=%zu\n",
        kd,vd,qd,gd,invalid);

    printf(
        "SENTINEL bad=%zu padding_bad=%zu "
        "written_bytes=%zu\n",
        sentinel_bad,padding_bad,written_bytes);

    const bool pass=
        kd==0 && vd==0 &&
        qd==0 && gd==0 &&
        invalid==0 &&
        sentinel_bad==0 &&
        padding_bad==0 &&
        written_bytes==(size_t)nt*HKV*RB*2;

    printf("WRITE %s\n",pass?"PASS":"FAIL");

    for(int c=0;c<nc;++c) {
        CK(cudaFree(pk[c]));
        CK(cudaFree(pv[c]));
    }

    CK(cudaFree(dkp));
    CK(cudaFree(dvp));

    CK(cudaFree(dqg));
    CK(cudaFree(dkx));
    CK(cudaFree(dvx));
    CK(cudaFree(dqw));
    CK(cudaFree(dkw));
    CK(cudaFree(dp));

    CK(cudaFree(kr));
    CK(cudaFree(vr));
    CK(cudaFree(qr));
    CK(cudaFree(gr));
    CK(cudaFree(qp));
    CK(cudaFree(gp));

    return pass?0:1;
}
