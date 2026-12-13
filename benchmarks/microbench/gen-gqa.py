from pathlib import Path
import re

s = Path("src/qwen35/q36_engine.cu").read_text()

def extract(name):
    pattern = (
        r"(?m)^[ \t]*"
        r"(?:template[^\n]*\n)?"
        r"(?:__device__|__global__)"
        r"[^\n;{]*\b" + name + r"\s*\("
    )

    m = re.search(pattern, s)
    assert m, name

    start = m.start()
    brace = s.index("{", m.end())
    depth = 1
    end = brace + 1

    while depth:
        if s[end] == "{":
            depth += 1
        elif s[end] == "}":
            depth -= 1
        end += 1

    return s[start:end]

header = r"""
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

constexpr int kThreads = 256;
constexpr int kChunkCells = 256;

#define CK(call) do { \
    cudaError_t e = (call); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "%s:%d: %s\n", \
                __FILE__, __LINE__, \
                cudaGetErrorString(e)); \
        exit(1); \
    } \
} while (0)

"""

m = re.search(
    r"struct RowSel\s*\{[\s\S]*?\n\};", s
)
assert m

names = [
    "block_sum",
    "block_max",
    "fwht256_row",
    "turbo3_code",
    "k_attn_part_turbo3",
    "k_attn_part_turbo3_gqa"
]

parts = [
    header,
    m.group(0),
    *[extract(n) for n in names]
]

Path("benchmarks/microbench/gqa-kernels.cuh").write_text(
    "\n\n".join(parts) + "\n"
)

print("Extracted:", ", ".join(names))
