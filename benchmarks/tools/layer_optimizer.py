import sys

layers = []

with open(sys.argv[1]) as f:
    for line in f:
        if not line.startswith("LAYERSTAT "):
            continue

        p = line.split()
        counts = list(map(int, p[7:]))

        layer = {
            "id": int(p[1]),
            "slots": int(p[2]),
            "stride": int(p[3]),
            "hits": int(p[4]),
            "misses": int(p[5]),
            "cpu_ms": float(p[6]),
            "counts": sorted(counts, reverse=True),
            "total": sum(counts),
        }

        assert layer["total"] == (
            layer["hits"] + layer["misses"]
        ), f"Counter mismatch: layer {layer['id']}"

        layers.append(layer)

assert layers, "No layer statistics found"

def coverage(layer, slots):
    return sum(layer["counts"][:slots])

def percent(a, b):
    return 100 * a / max(1, b)

budget = sum(
    l["slots"] * l["stride"] for l in layers
)

total = sum(l["total"] for l in layers)
actual_hits = sum(l["hits"] for l in layers)

uniform_hits = sum(
    coverage(l, l["slots"]) for l in layers
)

# Preserve at least four slots per layer.
allocation = [
    min(4, l["slots"]) for l in layers
]

used = sum(
    n * l["stride"]
    for l, n in zip(layers, allocation)
)

while True:
    candidates = [
        i for i, l in enumerate(layers)
        if allocation[i] < len(l["counts"])
        and used + l["stride"] <= budget
        and l["counts"][allocation[i]] > 0
    ]

    if not candidates:
        break

    best = max(
        candidates,
        key=lambda i:
            layers[i]["counts"][allocation[i]]
            / layers[i]["stride"]
    )

    used += layers[best]["stride"]
    allocation[best] += 1

optimized_hits = sum(
    coverage(l, n)
    for l, n in zip(layers, allocation)
)

print()
print("Layer | Actual | Top8 | Top14 | Top24 | Top32 | CPU ms | Slots")
print("-" * 78)

for l, n in zip(layers, allocation):
    cov = [
        percent(coverage(l, k), l["total"])
        for k in (8, 14, 24, 32)
    ]

    print(
        f"{l['id']:5d} | "
        f"{percent(l['hits'], l['total']):5.1f}% | "
        + " | ".join(f"{v:5.1f}%" for v in cov)
        + f" | {l['cpu_ms']:6.1f}"
        + f" | {l['slots']:2d} -> {n:2d}"
    )

print()
print("Layers:", len(layers))
print("Routed entries:", total)
print("Original slots:", sum(l["slots"] for l in layers))
print("Optimized slots:", sum(allocation))
print(f"VRAM budget: {budget / 2**20:.2f} MiB")
print(f"VRAM allocated: {used / 2**20:.2f} MiB")
print(f"Actual hits: {percent(actual_hits, total):.2f}%")
print(f"Static uniform oracle: {percent(uniform_hits, total):.2f}%")
print(f"Static optimized oracle: {percent(optimized_hits, total):.2f}%")

print()
print("SLOTS=" + ",".join(map(str, allocation)))
