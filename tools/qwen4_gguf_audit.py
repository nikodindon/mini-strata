#!/usr/bin/env python3
"""Read-only GGUF inventory for the Qwen4/SM75 bring-up (no CUDA or weights read)."""
import argparse
import collections
import json
import pathlib
import re
from gguf_reader import GGUFFile, BLOCK_GEOMETRY


def audit(path):
    model = GGUFFile(path)
    size = path.stat().st_size
    arch = model.metadata.get("general.architecture")
    groups = {}
    layers = collections.defaultdict(list)
    types = collections.defaultdict(lambda: {"count": 0, "bytes": 0})
    issues = []
    intervals = []
    names = set()
    for t in model.tensors:
        if t.name in names:
            issues.append("duplicate tensor: " + t.name)
        names.add(t.name)
        match = re.match(r"^blk\.(\d+)\.(.*)$", t.name)
        group = match.group(2) if match else t.name
        if match:
            layers[int(match.group(1))].append({"name": group, "type": t.type_name,
                                                  "shape": t.shape})
        key = (group, t.type_name, tuple(t.shape))
        entry = groups.setdefault(key, {"name": group, "type": t.type_name,
                                        "shape": t.shape, "count": 0,
                                        "bytes": 0, "first_tensor": t.name})
        count = t.expected_bytes()
        entry["count"] += 1
        types[t.type_name]["count"] += 1
        if not t.shape or any(d <= 0 for d in t.shape):
            issues.append("invalid shape: " + t.name)
        geom = BLOCK_GEOMETRY.get(t.type_name)
        if count is None or geom is None or not t.shape or t.shape[0] % geom[0]:
            issues.append("unknown or invalid block geometry: " + t.name)
            continue
        entry["bytes"] += count
        types[t.type_name]["bytes"] += count
        start = model.data_start + t.offset
        end = start + count
        if t.offset % model.alignment or end > size:
            issues.append("misaligned or out of file: " + t.name)
        intervals.append((start, end, t.name))
    intervals.sort()
    for previous, current in zip(intervals, intervals[1:]):
        if previous[1] > current[0]:
            issues.append("overlap: " + previous[2] + " / " + current[2])
    metadata = {}
    for key, value in sorted(model.metadata.items()):
        if key.startswith(("general.", str(arch) + ".", "split.", "tokenizer.")):
            if isinstance(value, list):
                metadata[key] = (value if key.startswith(str(arch) + ".") and len(value) <= 128
                                 else {"array_count": len(value)})
            elif key.startswith("tokenizer.") and isinstance(value, str) and len(value) > 1024:
                metadata[key] = {"string_length": len(value)}
            else:
                metadata[key] = value
    available = None
    proc = pathlib.Path("/proc/meminfo")
    if proc.exists():
        for line in proc.read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available = int(line.split()[1]) * 1024
                break
    signatures = collections.defaultdict(list)
    for layer, tensors in sorted(layers.items()):
        signature = tuple(sorted((t["name"], tuple(t["shape"])) for t in tensors))
        signatures[signature].append(layer)
    layer_layouts = [{"layers": layer_ids,
                      "tensors": [{"name": name, "shape": list(shape)}
                                  for name, shape in sig]}
                     for sig, layer_ids in signatures.items()]
    ple = sum(v["bytes"] for v in groups.values() if v["name"] == "per_layer_token_embd.weight")
    experts = sum(v["bytes"] for v in groups.values()
                  if v["name"] in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"))
    total = sum(v["bytes"] for v in types.values())
    return {"file": str(path), "file_bytes": size, "file_gib": round(size / 2**30, 3),
            "architecture": arch, "tensor_count": len(model.tensors),
            "header_bytes": model.data_start, "alignment": model.alignment,
            "known_payload_bytes": total,
            "payload_by_role_bytes": {"ple": ple, "routed_experts": experts,
                                      "other": total - ple - experts},
            "layer_layouts": layer_layouts,
            "host_mem_available_bytes": available,
            "metadata": metadata, "types": dict(sorted(types.items())),
            "tensor_groups": sorted(groups.values(), key=lambda v: (v["name"], v["type"], v["shape"])),
            "issues": issues}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=pathlib.Path)
    args = parser.parse_args()
    result = audit(args.model)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 1 if result["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
