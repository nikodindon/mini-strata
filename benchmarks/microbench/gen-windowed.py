from pathlib import Path
import runpy
import re

root = Path("benchmarks/microbench")

gen = runpy.run_path(str(root / "gen-gqa.py"))
k = gen["extract"]("k_attn_part_turbo3_gqa")

k = k.replace(
    "k_attn_part_turbo3_gqa(",
    "k_attn_part_turbo3_gqa_window(",
    1
)

# Add a global chunk offset.
k, n = re.subn(
    r"int n_chunk,",
    "int n_chunk, int chunk0,",
    k,
    count=1
)
assert n == 1

# Read KV at the global chunk position.
k, n = re.subn(
    r"\bc\s*=\s*blockIdx\.x\b",
    "c = blockIdx.x + chunk0",
    k,
    count=1
)
assert n == 1

# Store partials at the local window position.
k, n = re.subn(
    r"(\bn_chunk\s*\+\s*)c\b",
    r"\g<1>blockIdx.x",
    k
)
assert n >= 1

(root / "gqa-windowed.cuh").write_text(k)

print("Generated windowed GQA kernel")
print("Local scratch index replacements:", n)
