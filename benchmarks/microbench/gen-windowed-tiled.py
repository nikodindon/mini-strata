from pathlib import Path
import runpy
import re

root = Path("benchmarks/microbench")
gen = runpy.run_path(str(root / "gen-gqa.py"))

k = gen["extract"]("k_attn_part_turbo3_tiled_fast")

k = k.replace(
    "k_attn_part_turbo3_tiled_fast(",
    "k_attn_part_turbo3_tiled_window(",
    1
)

k, n = re.subn(
    r"int n_chunk,",
    "int n_chunk, int chunk0,",
    k,
    count=1
)
assert n == 1

k, n = re.subn(
    r"\bc\s*=\s*blockIdx\.x\b",
    "c = blockIdx.x + chunk0",
    k,
    count=1
)
assert n == 1

k, n = re.subn(
    r"(\bn_chunk\s*\+\s*)c\b",
    r"\g<1>blockIdx.x",
    k
)

assert n == 2, n

(root / "tiled-windowed.cuh").write_text(k)

print("Generated windowed Tile-42")
print("Local index replacements:", n)
