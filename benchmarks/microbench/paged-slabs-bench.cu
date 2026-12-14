#include "paged-slabs.cuh"

#include <cstdio>
#include <cstdlib>
#include <cassert>
#include <chrono>

using Clock=std::chrono::steady_clock;

size_t free_vram() {
    size_t f,t;
    PagedSlabs::check(cudaMemGetInfo(&f,&t));
    return f;
}

int main(int argc,char** argv) {

    constexpr int CTX=262144;
    constexpr int LAYERS=10;

    int limit=argc>1 ? atoi(argv[1]):256;

    if(limit<4 || limit>1024)
        return 2;

    PagedSlabs::check(cudaFree(0));

    const size_t initial=free_vram();

    PagedSlabs kv(CTX,LAYERS,limit,64);

    assert(kv.ensure(1));
    assert(kv.reserved==1);

    // Store an independent signature in
    // every layer's first K and V page.

    for(int l=0;l<LAYERS;++l) {

        size_t i=(size_t)l*kv.logical_pages;

        PagedSlabs::check(cudaMemset(
            kv.hk[i],l+1,PagedSlabs::HALF_BYTES));

        PagedSlabs::check(cudaMemset(
            kv.hv[i],l+101,PagedSlabs::HALF_BYTES));
    }

    PagedSlabs::check(cudaDeviceSynchronize());

    // Force failure after one successful
    // allocation inside a multi-slab growth.

    const int old=kv.reserved;
    const auto old_k=kv.hk;
    const auto old_v=kv.hv;
    const size_t old_slabs=kv.slabs.size();

    kv.fail_after=1;

    assert(!kv.ensure(4*256));

    assert(kv.reserved==old);
    assert(kv.hk==old_k);
    assert(kv.hv==old_v);
    assert(kv.slabs.size()==old_slabs);

    kv.fail_after=-1;

    printf("ROLLBACK PASS\n");

    size_t changes=0;

    auto t0=Clock::now();

    for(int p=1;p<=limit;++p) {

        const int before=kv.reserved;

        assert(kv.ensure(p*256));

        if(before!=kv.reserved) {

            ++changes;

            printf(
                "GROW used=%d reserved=%d "
                "slabs=%zu payload=%.3f MiB "
                "actual=%.3f MiB\n",
                p,kv.reserved,kv.slabs.size(),
                kv.payload_bytes()/1048576.0,
                ((double)initial-free_vram())
                    /1048576.0);
        }
    }

    const double ms=
        std::chrono::duration<double,std::milli>(
            Clock::now()-t0).count();

    size_t bad=0;

    std::vector<uint8_t> buf(
        PagedSlabs::HALF_BYTES);

    for(int l=0;l<LAYERS;++l) {

        size_t i=(size_t)l*kv.logical_pages;

        PagedSlabs::check(cudaMemcpy(
            buf.data(),kv.hk[i],buf.size(),
            cudaMemcpyDeviceToHost));

        for(auto v:buf)
            bad+=v!=l+1;

        PagedSlabs::check(cudaMemcpy(
            buf.data(),kv.hv[i],buf.size(),
            cudaMemcpyDeviceToHost));

        for(auto v:buf)
            bad+=v!=l+101;
    }

    // Verify every published GPU pointer.

    std::vector<uint8_t*> k(kv.hk.size());
    std::vector<uint8_t*> v(kv.hv.size());

    PagedSlabs::check(cudaMemcpy(
        k.data(),kv.dk,k.size()*sizeof(uint8_t*),
        cudaMemcpyDeviceToHost));

    PagedSlabs::check(cudaMemcpy(
        v.data(),kv.dv,v.size()*sizeof(uint8_t*),
        cudaMemcpyDeviceToHost));

    assert(k==kv.hk);
    assert(v==kv.hv);

    assert(!kv.ensure(CTX+1));

    if(limit<1024)
        assert(!kv.ensure((limit+1)*256));

    assert(kv.reserved==limit);

    kv.reset(false);
    assert(kv.reserved==limit);

    printf(
        "FINAL limit=%d slabs=%zu changes=%zu "
        "preservation_bad=%zu growth_ms=%.3f\n",
        limit,kv.slabs.size(),changes,bad,ms);

    kv.reset(true);

    assert(kv.reserved==0);
    assert(kv.slabs.empty());

    assert(std::all_of(
        kv.hk.begin(),kv.hk.end(),
        [](auto p){return p==nullptr;}));

    assert(kv.ensure(1));
    assert(kv.reserved==1);

    kv.reset(true);

    printf("SLABS %s\n",bad?"FAIL":"PASS");

    return bad?1:0;
}
