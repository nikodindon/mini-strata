from pathlib import Path

root = Path("benchmarks/microbench")

s = (root / "gqa-compact.cuh").read_text()

assert s.count(
    "pacc[o * HD + j] = __float2half_rn(ob[j]);"
) == 2

s = s.replace(
    "pacc[o * HD + j] = __float2half_rn(ob[j]);",
    """pacc[o * HD + j] =
            __float2half_rn(ob[j] / pl[o]);"""
)

# Ensure the local softmax sums written by
# thread zero are visible before reading them.
old = "const int n = min(kChunkCells, npos - p0);"

assert s.count(old) == 2

s = s.replace(
    old,
    "__syncthreads();\n    " + old
)

(root / "gqa-normalized.cuh").write_text(s)

merge = (
    root / "gqa-compact-merge.cuh"
).read_text()

old = "__half2float(pacc[o * HD + d])"
assert merge.count(old) == 1

merge = merge.replace(
    old,
    "(__half2float(pacc[o * HD + d]) * pl[o])"
)

(root / "gqa-normalized-merge.cuh").write_text(merge)

bench = (
    root / "gqa-compact-stress-bench.cu"
).read_text()

bench = bench.replace(
    '#include "gqa-compact.cuh"',
    '#include "gqa-normalized.cuh"'
)

bench = bench.replace(
    '#include "gqa-compact-merge.cuh"',
    '#include "gqa-normalized-merge.cuh"'
)

(root / "gqa-normalized-bench.cu").write_text(bench)

print("Generated normalized FP16 scratch benchmark")
