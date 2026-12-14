from pathlib import Path
import runpy

root = Path("benchmarks/microbench")
gen = runpy.run_path(str(root / "gen-gqa.py"))

out = []

for name in (
    "k_attn_part_turbo3_gqa",
    "k_attn_part_turbo3_tiled_fast",
    "k_attn_part_turbo3_gqa_window",
    "k_attn_part_turbo3_tiled_window",
):

    k = gen["extract"](name)

    k = k.replace(
        name + "(",
        name + "_paged(",
        1
    )

    old = """const uint8_t* kc,
    const uint8_t* vc,"""

    assert k.count(old) == 1, name

    k = k.replace(
        old,
        """const uint8_t* const* kpages,
    const uint8_t* const* vpages,""",
        1
    )

    # Remove the old multi-session pointer selection.
    old = """    if (rs.kc) {
        kc = (const uint8_t*) rs.kc[rs.slot[t]];
        vc = (const uint8_t*) rs.vc[rs.slot[t]];
    }
"""

    k = k.replace(old, "")

    anchor = "if (p0 >= npos) return;"
    assert k.count(anchor) == 1, name

    k = k.replace(anchor, anchor + """

    const uint8_t* kc = kpages[c];
    const uint8_t* vc = vpages[c];
""", 1)

    old = "kc + ((size_t)kvh * ctx + p) * RB"

    assert k.count(old) == 1, name

    k = k.replace(
        old,
        "kc + ((size_t)kvh * kChunkCells + j) * RB"
    )

    old = "vc + ((size_t)kvh * ctx + p0) * RB"

    assert k.count(old) == 1, name

    k = k.replace(
        old,
        "vc + (size_t)kvh * kChunkCells * RB"
    )

    out.append(k)

(root / "paged-kernels.cuh").write_text(
    "\n\n".join(out)
)

print("Generated paged GQA and Tile-42 kernels")
