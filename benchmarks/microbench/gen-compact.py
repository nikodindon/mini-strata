from pathlib import Path
import re

root = Path("benchmarks/microbench")

s = (root / "gqa-kernels.cuh").read_text()

start = s.index(
    "template<int G>\n"
    "__global__ void k_attn_part_turbo3_gqa("
)

brace = s.index("{", start)
end = brace + 1
depth = 1

while depth:
    if s[end] == "{":
        depth += 1
    elif s[end] == "}":
        depth -= 1
    end += 1

gqa = s[start:end]

tiled = (root / "gqa-tiled-fast.cuh").read_text()

def compact(k, name):
    assert k.count("float* pacc") == 1

    k = k.replace(
        name + "(",
        name + "_half(",
        1
    )

    k = k.replace(
        "float* pacc",
        "__half* pacc",
        1
    )

    k, n = re.subn(
        r"pacc\[o \* HD \+ j\] = ob\[j\];",
        "pacc[o * HD + j] = __float2half_rn(ob[j]);",
        k
    )

    assert n == 1, (name,n)

    return k

out = compact(
    gqa, "k_attn_part_turbo3_gqa"
)

out += "\n\n" + compact(
    tiled, "k_attn_part_turbo3_tiled_fast"
)

out += r"""

// Used only for benchmark readback.
// Not part of the future production path.

__global__ void unpack_partials(
    const __half* in,
    float* out,
    size_t n) {

    const size_t i =
        (size_t)blockIdx.x * blockDim.x
        + threadIdx.x;

    if (i < n)
        out[i] = __half2float(in[i]);
}
"""

(root / "gqa-compact.cuh").write_text(out)

print("Generated compact FP16 scratch kernels")
