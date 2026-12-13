from pathlib import Path
import re
import runpy

root = Path("benchmarks/microbench")

# Reuse the existing kernel extractor.
gen = runpy.run_path(str(root / "gen-gqa.py"))
extract = gen["extract"]

merge = extract("k_attn_merge")

assert "template<bool Deferred>" in merge
assert "const float* pacc" in merge
assert "pacc[o * HD + d]" in merge

# Identical sigmoid for both benchmark paths.
merge = merge.replace(
    "sigm(gate[gi])",
    "(1.f / (1.f + expf(-gate[gi])))"
)

half = merge.replace(
    "void k_attn_merge(",
    "void k_attn_merge_half(",
    1
)

half = half.replace(
    "const float* pacc",
    "const __half* pacc",
    1
)

half = half.replace(
    "pacc[o * HD + d]",
    "__half2float(pacc[o * HD + d])",
    1
)

(root / "gqa-compact-merge.cuh").write_text(
    merge + "\n\n" + half + "\n"
)

s = (root / "gqa-compact-bench.cu").read_text()

def replace(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new, 1)

replace(
    '#include "gqa-compact.cuh"',
    '#include "gqa-compact.cuh"\n'
    '#include "gqa-compact-merge.cuh"'
)

replace(
    "std::vector<float> acc, m, l;",
    "std::vector<float> acc, m, l, out;"
)

replace(
    "auto* da = alloc<float>(ac);",
    "auto* da = alloc<float>(ac);\n"
    "    auto* dout = alloc<float>(q_count);"
)

# Add merge after every partial-kernel launch.
# CUDA event timings now include the merge.

anchor = """    };

    auto capture = [&](int g) {"""

replace(
    anchor,
    """
        if (g >= 100) {
            k_attn_merge_half<false>
                <<<nt*H,256>>>(
                    dah,dm,dl,dq,dp,0,H,
                    nc,dout,rs);
        } else {
            k_attn_merge<false>
                <<<nt*H,256>>>(
                    da,dm,dl,dq,dp,0,H,
                    nc,dout,rs);
        }
    };

    auto capture = [&](int g) {"""
)

replace(
    "        return r;",
    """        r.out.resize(q_count);

        CK(cudaMemcpy(
            r.out.data(),dout,
            q_count*sizeof(float),
            cudaMemcpyDeviceToHost));

        return r;"""
)

replace(
    "        compare(reference.l,r.l);",
    """        compare(reference.l,r.l);

        printf("\\nGQA-%d parity OUT:",g);
        compare(reference.out,r.out);"""
)

replace(
    "CK(cudaFree(da));",
    "CK(cudaFree(da));\n"
    "    CK(cudaFree(dout));"
)

(root / "gqa-compact-merge-bench.cu").write_text(s)

print("Generated FP16 scratch + final merge benchmark")
