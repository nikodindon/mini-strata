from pathlib import Path
import re

root = Path("benchmarks/microbench")

s = (root / "adaptive-window-bench.cu").read_text()
p = (root / "paged-bench.cu").read_text()

anchor = '#include "tiled-windowed.cuh"'
assert s.count(anchor) == 1

s = s.replace(
    anchor,
    anchor + '\n#include "paged-kernels.cuh"',
    1
)

# Reuse the validated shuffled-page allocation.

a = p.index("    const size_t page_bytes =")
b = p.index("    auto baseline = [&]() {", a)

page_setup = p[a:b]

anchor = "    auto baseline = [&]() {"
assert s.count(anchor) == 1

s = s.replace(
    anchor,
    page_setup + anchor,
    1
)

# Keep the original contiguous windowed implementation.

a = s.index("    auto windowed = [&]() {")
b = s.index("    std::vector<float> ref", a)

original = s[a:b]

contiguous = original.replace(
    "auto windowed =",
    "auto contiguous_windowed =",
    1
)

# Derive the paged implementation.

paged = original

names = (
    "k_attn_part_turbo3_gqa",
    "k_attn_part_turbo3_tiled_fast",
    "k_attn_part_turbo3_gqa_window",
    "k_attn_part_turbo3_tiled_window",
)

for name in names:

    paged, n = re.subn(
        r"\b" + name + r"(?=\s*<)",
        name + "_paged",
        paged
    )

    assert n == 1, (name,n)

paged, n = re.subn(
    r"\bdq,\s*dk,\s*dv,\s*dp",
    "dq,dkp,dvp,dp",
    paged
)

assert n == 4, n

s = s[:a] + contiguous + paged + s[b:]

# Compare contiguous vs paged windowed paths
# before the regular capture and timing.

anchor = "    windowed();"
assert s.count(anchor) == 1

s = s.replace(anchor,r"""
    contiguous_windowed();

    std::vector<float> cw(q_count);
    std::vector<float> pw(q_count);

    CK(cudaGetLastError());

    CK(cudaMemcpy(
        cw.data(),dout,q_count*sizeof(float),
        cudaMemcpyDeviceToHost));

    // Poison scratch before running the paged path.

    CK(cudaMemset(wa,0xff,wc*HD*sizeof(float)));
    CK(cudaMemset(wm,0xff,wc*sizeof(float)));
    CK(cudaMemset(wl,0xff,wc*sizeof(float)));

    CK(cudaMemset(sa,0xff,q_count*sizeof(float)));
    CK(cudaMemset(sm,0xff,rows*sizeof(float)));
    CK(cudaMemset(sl,0xff,rows*sizeof(float)));

    CK(cudaMemset(dout,0xff,q_count*sizeof(float)));

    windowed();

    CK(cudaGetLastError());

    CK(cudaMemcpy(
        pw.data(),dout,q_count*sizeof(float),
        cudaMemcpyDeviceToHost));

    size_t page_diff=0;
    size_t page_invalid=0;

    for(size_t i=0;i<q_count;++i) {

        page_diff +=
            memcmp(&cw[i],&pw[i],sizeof(float))!=0;

        page_invalid +=
            !std::isfinite(cw[i]) ||
            !std::isfinite(pw[i]);
    }

    printf(
        "PAGE_PARITY diff=%zu/%zu invalid=%zu\n",
        page_diff,q_count,page_invalid);

    if(page_diff || page_invalid) {

        fprintf(stderr,"PAGED WINDOW FAIL\n");
        return 1;
    }

    printf("PAGED WINDOW PASS\n");

""",1)

# Release page buffers and tables.

anchor = "    CK(cudaFree(dk));"
assert s.count(anchor) == 1

s = s.replace(anchor,r"""
    CK(cudaFree(pk));
    CK(cudaFree(pv));
    CK(cudaFree(dkp));
    CK(cudaFree(dvp));

""" + anchor,1)

(root / "paged-windowed-bench.cu").write_text(s)

print("Generated combined paged/windowed benchmark")
