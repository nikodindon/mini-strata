from pathlib import Path

root = Path("benchmarks/microbench")

s = (root / "adaptive-window-bench.cu").read_text()

s = '#include "paged-kernels.cuh"\n' + s \
    if False else s

anchor = '#include "tiled-windowed.cuh"'
assert s.count(anchor) == 1

s = s.replace(
    anchor,
    anchor + '\n#include "paged-kernels.cuh"'
)

# Allocate shuffled physical pages after initialization.

anchor = "    auto baseline = [&]() {"
assert s.count(anchor) == 1

s = s.replace(anchor, r"""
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

""" + anchor,1)

# Replace the windowed benchmark path with
# the paged kernel, preserving the original merge.

a = s.index("    auto windowed = [&]() {")
b = s.index("    std::vector<float> ref",a)

s = s[:a] + r"""
    auto windowed = [&]() {

        if (use_tiled) {

            k_attn_part_turbo3_tiled_fast_paged<4,2>
                <<<dim3(nc,((nt+1)/2)*H/4),256>>>(
                    dq,dkp,dvp,dp,0,H,HKV,ctx,nt,
                    0.0625f,nc,da,dm,dl,rs);

        } else {

            k_attn_part_turbo3_gqa_paged<8>
                <<<dim3(nc,nt*H/8),256>>>(
                    dq,dkp,dvp,dp,0,H,HKV,ctx,
                    0.0625f,nc,da,dm,dl,rs);
        }

        k_attn_merge<false>
            <<<nt*H,256>>>(
                da,dm,dl,dq,dp,0,H,
                nc,dout,rs);
    };

""" + s[b:]

# Poison the actual output and intermediate buffers
# before the paged comparison.

anchor = "    windowed();"
assert s.count(anchor) == 1

s = s.replace(anchor,r"""
    CK(cudaMemset(da,0xff,ac*sizeof(float)));
    CK(cudaMemset(dm,0xff,cells*sizeof(float)));
    CK(cudaMemset(dl,0xff,cells*sizeof(float)));
    CK(cudaMemset(dout,0xff,q_count*sizeof(float)));

""" + anchor,1)

# Stronger numerical requirement:
# pagination must not change any output bits.

s = s.replace(
    "if (invalid || l2 > 2e-5)",
    "if (invalid || diff != 0)"
)

# Replace the irrelevant scratch saving report.

a = s.index("    const double full_mib")
b = s.index("    if (invalid",a)

s = s[:a] + s[b:]

anchor = "    CK(cudaFree(dk));"
assert s.count(anchor) == 1

s = s.replace(anchor,r"""
    CK(cudaFree(pk));
    CK(cudaFree(pv));
    CK(cudaFree(dkp));
    CK(cudaFree(dvp));

""" + anchor,1)

(root / "paged-bench.cu").write_text(s)

print("Generated shuffled-page attention benchmark")
