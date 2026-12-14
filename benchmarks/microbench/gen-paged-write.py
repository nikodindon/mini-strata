from pathlib import Path
import runpy

root = Path("benchmarks/microbench")
gen = runpy.run_path(str(root / "gen-gqa.py"))

ref = gen["extract"]("k_attn_prep_turbo3")
k = ref

k = k.replace(
    "k_attn_prep_turbo3(",
    "k_attn_prep_turbo3_paged(",
    1
)

old = "uint8_t* kc, uint8_t* vc,"
assert k.count(old) == 1

k = k.replace(
    old,
    "uint8_t* const* kpages, uint8_t* const* vpages,",
    1
)

old = """    if (rs.kc) {
        kc = (uint8_t*) rs.kc[rs.slot[t]];
        vc = (uint8_t*) rs.vc[rs.slot[t]];
    }
"""

assert k.count(old) == 1
k = k.replace(old, "")

old = """const size_t row = ((size_t) kh * ctx + pos) * (size_t) (HD / 32);"""

assert k.count(old) == 1

k = k.replace(old, """
        const int page = pos / kChunkCells;
        const int cell = pos % kChunkCells;

        uint8_t* kc = kpages[page];
        uint8_t* vc = vpages[page];

        const size_t row =
            ((size_t)kh * kChunkCells + cell)
            * (size_t)(HD / 32);
""".strip(), 1)

(root / "paged-write.cuh").write_text(k)

(root / "paged-write-reference.cuh").write_text(ref)

print("Generated paged Turbo3 write kernel")
