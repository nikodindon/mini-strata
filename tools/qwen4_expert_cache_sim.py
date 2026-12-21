#!/usr/bin/env python3
"""Offline byte-bounded expert cache simulation on a Q4TRACE1 route trace.

Reads GGUF header only, never allocates GPU or reads tensor payload.
One cache entry is all three routed matrices for a (layer, expert).
"""
import argparse
from collections import Counter, OrderedDict
from pathlib import Path
import math
import re
import struct

from gguf_reader import GGUFFile, BLOCK_GEOMETRY

MIB = 1 << 20
LAYERS, EXPERTS, TOPK = 40, 256, 8
SHAPES = {"gate": [2048, 512, EXPERTS],
          "up": [2048, 512, EXPERTS],
          "down": [512, 2048, EXPERTS]}


def expert_sizes(path):
    model = GGUFFile(path)
    if model.metadata.get("general.architecture") != "qwen4exp":
        raise ValueError("not a Qwen4 expert model")
    weights = {}
    seen = set()
    for tensor in model.tensors:
        m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight", tensor.name)
        if not m or int(m[1]) >= LAYERS:
            continue
        layer, kind = int(m[1]), m[2]
        geom = BLOCK_GEOMETRY.get(tensor.type_name)
        size = tensor.expected_bytes()
        if ((layer, kind) in seen or tensor.shape != SHAPES[kind]
                or not geom or tensor.shape[0] % geom[0]
                or not size or size % EXPERTS
                or model.data_start + tensor.offset + size > path.stat().st_size):
            raise ValueError(f"invalid expert tensor {tensor.name}")
        seen.add((layer, kind))
        weights.setdefault(layer, {})[kind] = (size // EXPERTS, tensor.type_name)
    if len(seen) != LAYERS * len(SHAPES):
        raise ValueError("incomplete trunk expert tensors")
    for layer, matrices in sorted(weights.items()):
        print(f"LAYER {layer:02} EXPERT_BYTES={sum(v[0] for v in matrices.values())} "
              + " ".join(f"{k}={v[1]}" for k,v in sorted(matrices.items())))
    return {layer: sum(v[0] for v in matrices.values())
            for layer, matrices in weights.items()}


def read_routes(path, tokens):
    records = {}
    full_size = path.stat().st_size
    with path.open("rb") as f:
        if f.read(8) != b"Q4TRACE1":
            raise ValueError("wrong trace magic")
        while header := f.read(12):
            if len(header) != 12:
                raise ValueError("truncated trace header")
            pos, nlen, count = struct.unpack("<III", header)
            if pos >= tokens or not 1 <= nlen <= 128 or not 1 <= count <= 1000000:
                raise ValueError("invalid trace geometry")
            name = f.read(nlen).decode("ascii")
            if len(name) != nlen or f.tell()+4*count > full_size:
                raise ValueError("truncated trace record")
            match = re.fullmatch(r"ffn_moe_(argsort|topk)-(\d+)", name)
            if not match:
                f.seek(4*count, 1)
                continue
            kind, layer = match[1], int(match[2])
            if layer >= LAYERS or count != (EXPERTS if kind == "argsort" else TOPK):
                raise ValueError(f"invalid route geometry {pos} {name}")
            key = pos, layer, kind
            if key in records:
                raise ValueError(f"duplicate route {key}")
            vals = struct.unpack(f"<{count}f", f.read(4*count))
            if any(not math.isfinite(x) or not 0 <= x < EXPERTS or int(x) != x for x in vals):
                raise ValueError(f"invalid expert ID {key}")
            ids = tuple(map(int, vals))
            if len(set(ids)) != count:
                raise ValueError(f"duplicate expert ID {key}")
            records[key] = ids[:TOPK]
    result = []
    for pos in range(tokens):
        row = []
        for layer in range(LAYERS):
            top = records.get((pos, layer, "topk"))
            order = records.get((pos, layer, "argsort"))
            if top is None and order is None:
                raise ValueError(f"missing route {pos} {layer}")
            if top is not None and order is not None and top != order:
                raise ValueError(f"conflicting routes {pos} {layer}")
            row.extend((layer, expert) for expert in (top if top is not None else order))
        result.append(row)
    return result


class LRU:
    def __init__(self, budget, sizes):
        self.budget, self.sizes = budget, sizes
        self.entries = OrderedDict()
        self.used = 0

    def access(self, key):
        if key in self.entries:
            self.entries.move_to_end(key)
            return True
        size = self.sizes[key[0]]
        if size <= self.budget:
            while self.used + size > self.budget:
                old, _ = self.entries.popitem(last=False)
                self.used -= self.sizes[old[0]]
            self.entries[key] = None
            self.used += size
        return False


def static_hot(train, budget, sizes):
    counts = Counter(k for row in train for k in row)
    keys = set()
    used = 0
    # Rank by accesses (equivalent to saved transfer bytes per byte stored).
    for key in sorted(counts, key=lambda k: (-counts[k], k)):
        size = sizes[key[0]]
        if used + size <= budget:
            keys.add(key)
            used += size
    return keys, used


def evaluate(rows, sizes, access):
    total = hit = total_bytes = hit_bytes = 0
    for row in rows:
        for key in row:
            size = sizes[key[0]]
            total += 1
            total_bytes += size
            if access(key):
                hit += 1
                hit_bytes += size
    return total, hit, total_bytes, hit_bytes


def report(label, budget, train, test, sizes):
    if label == "GLOBAL_LRU":
        cache = LRU(budget, sizes)
        evaluate(train, sizes, cache.access)
        warm = cache.used
        access = cache.access
        used = lambda: cache.used
    elif label == "LAYER_LRU":
        caches = [LRU(budget//LAYERS + (i < budget%LAYERS), sizes) for i in range(LAYERS)]
        access = lambda k: caches[k[0]].access(k)
        evaluate(train, sizes, access)
        used = lambda: sum(c.used for c in caches)
        warm = used()
    elif label == "STATIC_TRAINED":
        keys, warm = static_hot(train, budget, sizes)
        access = keys.__contains__
        used = lambda: warm
    else:
        raise ValueError(label)
    total, hits, volume, saved = evaluate(test, sizes, access)
    print(f"{label:15} budget_mib={budget/MIB:.0f} "
          f"warm_mib={warm/MIB:.2f} final_mib={used()/MIB:.2f} "
          f"hits={hits}/{total} hit_pct={100*hits/total:.2f} "
          f"byte_hit_pct={100*saved/volume:.2f} "
          f"miss_payload_mib_per_token={(volume-saved)/MIB/len(test):.2f}")


def self_test():
    sizes = {0: 4, 1: 6}
    c = LRU(10, sizes)
    assert not c.access((0,0)) and not c.access((1,0))
    assert c.used == 10 and c.access((0,0))
    assert not c.access((0,1)) and c.used == 8
    assert (1,0) not in c.entries
    assert not LRU(3,sizes).access((0,0))
    keys, used = static_hot([[(0,0),(1,0)],[(0,0)]], 4, sizes)
    assert keys == {(0,0)} and used == 4
    assert evaluate([[(0,0),(1,0)]], sizes, keys.__contains__) == (2,1,10,4)
    print("EXPERT CACHE SIMULATION SELF-TEST: PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="?")
    parser.add_argument("trace", type=Path, nargs="?")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--train", type=int, default=32)
    parser.add_argument("--budgets", type=int, nargs="+", default=[256,512,1024,1536,2048])
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.model or not args.trace or not 0 < args.train < args.tokens or any(b <= 0 for b in args.budgets):
        parser.error("model, trace, valid train split and positive budgets required")
    sizes = expert_sizes(args.model)
    rows = read_routes(args.trace, args.tokens)
    print(f"ROUTE_COVERAGE={len(rows)*LAYERS}/{args.tokens*LAYERS} "
          f"EXPERT_ACCESSES={len(rows)*LAYERS*TOPK}")
    print(f"EXPERT_TRUNK_MIB={sum(sizes.values())*EXPERTS/MIB:.2f} "
          f"PAYLOAD_MIB_PER_TOKEN={sum(sizes.values())*TOPK/MIB:.2f}")
    print(f"TRAIN_TOKENS={args.train} EVAL_TOKENS={args.tokens-args.train} "
          f"UNIQUE_TRAIN={len(set(k for row in rows[:args.train] for k in row))} "
          f"UNIQUE_EVAL={len(set(k for row in rows[args.train:] for k in row))}")
    for budget in args.budgets:
        for policy in ("GLOBAL_LRU", "LAYER_LRU", "STATIC_TRAINED"):
            report(policy, budget*MIB, rows[:args.train], rows[args.train:], sizes)
    print("EXPERT CACHE SIMULATION COMPLETE (payload only, no GPU performance claim)")


if __name__ == "__main__":
    main()
