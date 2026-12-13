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

k = s[start:end]

def replace(old, new):
    global k
    assert k.count(old) == 1, old
    k = k.replace(old, new, 1)

replace(
    "template<int G>",
    "template<int G, int R>"
)

replace(
    "void k_attn_part_turbo3_gqa(",
    "void k_attn_part_turbo3_tiled("
)

replace(
    "int t0, int H, int HKV, int ctx,",
    "int t0, int H, int HKV, int ctx, int nt,"
)

replace(
    "constexpr int HD = 256;",
    "constexpr int HD = 256;\n"
    "    constexpr int N = G * R;"
)

# Expand arrays from heads to token/head pairs.
k = re.sub(r"\[G\]", "[N]", k)
k = k.replace("g < G", "g < N")

# One tile contains R consecutive tokens
# and G heads from a single KV head.

a = k.index("    const int t =")
b = k.index("    const int p0 =", a)

k = k[:a] + r"""
    const int tile = group / groups_per_token;
    const int tr = tile * R;
    const int t = t0 + tr;

    const int h0 =
        (group % groups_per_token) * G;

    const int kvh = h0 / (H / HKV);

    const int valid_r = min(R, nt - tr);

    if (valid_r <= 0) return;

    // Single contiguous sequence only.
    const int npos = *pos0 + t + valid_r;

""" + k[b:]

# Load each independent query.

replace(
    """        qs[g][j] =
            q[((size_t)t * H + h0 + g) * HD + j];""",
    """        const int r = g / G;
        const int h = h0 + g % G;

        qs[g][j] = r < valid_r
            ? q[((size_t)(t+r)*H+h)*HD+j]
            : 0.f;"""
)

# Preserve each token's causal limit.

replace(
    "scores[g] = a[g] * scale;",
    """scores[g] =
                g / G < valid_r &&
                p < *pos0 + t + g / G + 1
                ? a[g] * scale
                : -INFINITY;"""
)

replace(
    """        const float m = block_max(scores[g], sh);

        const float e =
            p < npos ? expf(scores[g] - m) : 0.f;""",
    """        const int r = g / G;
        const int limit = *pos0 + t + r + 1;

        const bool active =
            r < valid_r && p0 < limit;

        const float m =
            block_max(scores[g], sh);

        const float e =
            active && p < limit
            ? expf(scores[g] - m)
            : 0.f;"""
)

# Map the partial outputs to the historical
# per-token, per-head layout.

old = """        const size_t row =
            (size_t)(t - t0) * H + h0 + g;"""

new = """        const size_t row =
            (size_t)(tr + g / G) * H
            + h0 + g % G;"""

assert k.count(old) == 2
k = k.replace(old,new)

replace(
    "if (j == 0) {",
    "if (j == 0 && active) {"
)

# Match the historical accumulation order.
# Do not add masked terms after a token's
# individual context limit.

replace(
    """        for (int g = 0; g < N; ++g)
            acc[g] += sc[g][k] * vs * vcode * 0.25f;""",
    """        for (int g = 0; g < N; ++g) {
            if (g / G < valid_r &&
                p0 + k < *pos0 + t + g / G + 1) {
                acc[g] +=
                    sc[g][k] * vs * vcode * 0.25f;
            }
        }"""
)

replace(
    "pacc[o * HD + j] = ob[j];",
    """if (g / G < valid_r &&
            p0 < *pos0 + t + g / G + 1) {
            pacc[o * HD + j] = ob[j];
        }"""
)

(root / "gqa-tiled.cuh").write_text(
    "// Experimental single-sequence tiled attention\n"
    + k + "\n"
)

print("Generated gqa-tiled.cuh")
