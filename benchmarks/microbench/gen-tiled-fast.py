from pathlib import Path

root = Path("benchmarks/microbench")
k = (root / "gqa-tiled.cuh").read_text()

def replace(old,new):
    global k
    assert k.count(old) == 1, old
    k = k.replace(old,new,1)

replace(
    "void k_attn_part_turbo3_tiled(",
    "void k_attn_part_turbo3_tiled_fast("
)

# Hoist the position read outside inner loops.

replace(
    "const int npos = *pos0 + t + valid_r;",
    """const int first_limit = *pos0 + t + 1;
    const int npos = first_limit + valid_r - 1;"""
)

k = k.replace(
    "*pos0 + t + g / G + 1",
    "first_limit + g / G"
)

k = k.replace(
    "*pos0 + t + r + 1",
    "first_limit + r"
)

replace(
    "if (p0 >= npos) return;",
    """if (p0 >= npos) return;

    const bool full_tile =
        valid_r == R &&
        p0 + kChunkCells <= first_limit;"""
)

# Split the V loop into a fast path and
# the existing causal boundary path.

a = k.index(
    "    for (int k = 0; k < n; ++k)"
)

b = k.index(
    "    // Keep the historical inverse Hadamard",
    a
)

slow = k[a:b]

old = """        for (int g = 0; g < N; ++g) {
            if (g / G < valid_r &&
                p0 + k < first_limit + g / G) {
                acc[g] +=
                    sc[g][k] * vs * vcode * 0.25f;
            }
        }"""

new = """        for (int g = 0; g < N; ++g)
            acc[g] +=
                sc[g][k] * vs * vcode * 0.25f;"""

assert slow.count(old) == 1

fast = slow.replace(old,new,1)

fast = fast.replace(
    "k < n;",
    "k < kChunkCells;",
    1
)

k = (
    k[:a]
    + "    if (full_tile) {\n"
    + fast
    + "    } else {\n"
    + slow
    + "    }\n\n"
    + k[b:]
)

(root / "gqa-tiled-fast.cuh").write_text(k)

# Create a benchmark comparing original GQA
# against the optimized tiled variants.

s = (root / "gqa-tiled-bench.cu").read_text()

s = s.replace(
    '#include "gqa-tiled.cuh"',
    '#include "gqa-tiled-fast.cuh"',
    1
)

s = s.replace(
    "k_attn_part_turbo3_tiled<",
    "k_attn_part_turbo3_tiled_fast<"
)

(root / "gqa-tiled-fast-bench.cu").write_text(s)

print("Generated fast-path tiled kernels.")
