#!/usr/bin/env python3
"""Compare optional Q4TRACE1 full-forward tensor dumps without numpy."""
import argparse
import array
import math
import struct
import sys
from collections import defaultdict
from pathlib import Path


def read_trace(path):
    records = defaultdict(list)
    with path.open("rb") as f:
        if f.read(8) != b"Q4TRACE1":
            raise ValueError(f"{path}: wrong trace magic")
        while header := f.read(12):
            if len(header) != 12:
                raise ValueError(f"{path}: truncated header")
            pos, nlen, count = struct.unpack("<III", header)
            if pos >= 128 or not 1 <= nlen <= 128 or not 1 <= count <= 1000000:
                raise ValueError(f"{path}: invalid record geometry")
            name = f.read(nlen).decode("ascii")
            if len(name) != nlen:
                raise ValueError(f"{path}: truncated name")
            vals = array.array("f")
            raw = f.read(4*count)
            if len(raw) != 4*count:
                raise ValueError(f"{path}: truncated values")
            vals.frombytes(raw)
            if sys.byteorder != "little":
                vals.byteswap()
            if not all(map(math.isfinite, vals)):
                raise ValueError(f"{path}: nonfinite tensor {pos} {name}")
            records[pos, name].append(vals)
    if not records:
        raise ValueError(f"{path}: empty trace")
    return records


def metrics(a, b):
    if len(a) != len(b):
        raise ValueError("shape mismatch")
    ss = sum((x-y)**2 for x, y in zip(a, b))
    sa = sum(x*x for x in a)
    sb = sum(y*y for y in b)
    dot = sum(x*y for x, y in zip(a, b))
    return (math.sqrt(ss/len(a)), math.sqrt(ss/max(sb, 1e-30)),
            dot/math.sqrt(sa*sb) if sa and sb else float("nan"),
            max(abs(x-y) for x, y in zip(a, b)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    native, ref = read_trace(args.native), read_trace(args.reference)
    print(f"Native unique tensors={len(native)} reference={len(ref)}")
    layers = defaultdict(list)
    coverage = defaultdict(set)
    for (pos, name), records in native.items():
        others = ref.get((pos, name), [])
        if not others and name.startswith("ffn_moe_topk-"):
            # For the single-token, ungrouped router the first eight entries
            # of the full sort are the selected experts. The top-k tensor
            # itself can be a view skipped by the backend callback.
            argsort = ref.get((pos, name.replace("topk", "argsort")), [])
            if len(argsort) == 1 and len(records) == 1 and len(argsort[0]) >= len(records[0]):
                others = [argsort[0][:len(records[0])]]
        if len(records) != len(others):
            print(f"SKIP step={pos} {name} occurrences native={len(records)} ref={len(others)}")
            continue
        for occurrence, (a, b) in enumerate(zip(records, others)):
            if len(a) != len(b):
                print(f"SKIP step={pos} {name}[{occurrence}] n={len(a)} ref={len(b)}")
                continue
            if name.startswith("ffn_moe_topk-"):
                ids_a, ids_b = list(map(int, a)), list(map(int, b))
                overlap = len(set(ids_a) & set(ids_b))
                print(f"ROUTE step={pos} {name} common={overlap}/{len(a)} ordered={ids_a == ids_b} native={ids_a} ref={ids_b}")
                continue
            rmse, nrmse, cosine, max_abs = metrics(a, b)
            print(f"STEP {pos} {name}[{occurrence}] n={len(a)} max_abs={max_abs:.7g} "
                  f"rmse={rmse:.7g} nrmse={nrmse:.7g} cosine={cosine:.9f}")
            if name.startswith("l_last-"):
                layer = int(name.split("-")[-1])
                layers[pos].append((layer, nrmse, cosine))
                coverage[pos].add(layer)
    print("===== RESIDUAL SUMMARY =====")
    for pos in sorted({p for p, _ in native}):
        rows = sorted(layers[pos])
        print(f"STEP {pos} layer coverage={len(coverage[pos])}/40")
        for layer, nrmse, cosine in rows:
            print(f"  L{layer:02} nrmse={nrmse:.7g} cosine={cosine:.9f}")
    print("Trace reports differences; no parity threshold applied.")
    return 0 if all(len(coverage[p]) == 40 for p in {p for p, _ in native}) else 2


if __name__ == "__main__":
    raise SystemExit(main())

