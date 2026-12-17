#!/usr/bin/env python3
"""Check the Qwen4 35B A3B IQ2_M header contract before native engine work.

Consumes qwen4_gguf_audit.py JSON. Checks structural compatibility, not
forward semantics, quantized kernel availability or inference correctness.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

ARCH = "qwen4exp"
ATTN = set(range(3, 40, 4))
RECURRENT = set(range(40)) - ATTN
COMMON = {
    "ffn_down_exps.weight": [512, 2048, 256],
    "ffn_gate_exps.weight": [2048, 512, 256],
    "ffn_up_exps.weight": [2048, 512, 256],
    "ffn_down_shexp.weight": [512, 2048],
    "ffn_gate_inp.weight": [2048, 256],
    "ffn_gate_inp_shexp.weight": [2048],
    "ffn_gate_shexp.weight": [2048, 512],
    "ffn_up_shexp.weight": [2048, 512],
}
for branch in ("attn", "ffn"):
    COMMON.update({
        f"hc_{branch}_down_inject.weight": [8192, 260],
        f"hc_{branch}_norm.weight": [8192],
        f"hc_{branch}_up.weight": [256, 8192],
    })
GDN = {
    "attn_qkv_gate.weight": [2048, 12288],
    "ssm_a": [32],
    "ssm_beta_alpha.weight": [2048, 64],
    "ssm_conv1d.weight": [4, 8192],
    "ssm_dt.bias": [32],
    "ssm_norm.weight": [128],
    "ssm_out.weight": [4096, 2048],
}
PLE = {
    "ple_conv1d.weight": [4, 8192],
    "ple_key.weight": [2048, 8192],
    "ple_norm_conv.weight": [8192],
    "ple_norm_key.weight": [8192],
    "ple_norm_query.weight": [8192],
    "ple_value.weight": [2048, 2048],
}
ATTENTION = {
    "attn_k.weight": [2048, 512],
    "attn_k_norm.weight": [256],
    "attn_output.weight": [4096, 2048],
    "attn_q.weight": [2048, 8192],
    "attn_q_norm.weight": [256],
    "attn_v.weight": [2048, 512],
    "indexer.k_norm.weight": [128],
    "indexer.k_proj.weight": [2048, 128],
    "indexer.q_norm.weight": [128],
    "indexer.q_proj.weight": [2048, 512],
}
MTP = {
    "nextn.eh_proj.weight": [4096, 2048],
    "nextn.enorm.weight": [2048],
    "nextn.hc_head_down.weight": [8192, 256],
    "nextn.hc_head_norm.weight": [8192],
    "nextn.hc_head_up.weight": [256, 8192],
    "nextn.hnorm.weight": [8192],
}
GLOBALS = {
    "output.weight": [2048, 248320],
    "output_hc_down.weight": [8192, 256],
    "output_hc_norm.weight": [8192],
    "output_hc_up.weight": [256, 8192],
    "per_layer_token_embd.weight": [128, 160003584],
    "token_embd.weight": [2048, 248320],
}
META = {
    "block_count": 41, "nextn_predict_layers": 1,
    "embedding_length": 2048, "embedding_length_per_layer_input": 128,
    "attention.head_count": 16, "attention.head_count_kv": 2,
    "attention.key_length": 256, "attention.value_length": 256,
    "attention.indexer.head_count": 4, "attention.indexer.key_length": 128,
    "attention.indexer.top_k": 2048, "full_attention_interval": 4,
    "attention.recurrent_layers": [i in RECURRENT for i in range(41)],
    "attention.compress_ratios": [0 if i in RECURRENT else 4 for i in range(41)],
    "expert_count": 256, "expert_used_count": 8,
    "expert_feed_forward_length": 512, "expert_shared_feed_forward_length": 512,
    "hyper_connection.count": 4, "hyper_connection.low_rank": 256,
    "ssm.conv_kernel": 4, "ssm.group_count": 16, "ssm.inner_size": 4096,
    "ssm.state_size": 128, "ssm.time_step_rank": 32,
    "rope.dimension_count": 64, "rope.dimension_sections": [11, 11, 10, 0],
    "ple.layers": [1], "ple.ngram_size": 3, "ple.heads_per_ngram": 8,
    "ple.conv_kernel": 4,
}
EXPERTS = {"ffn_down_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight"}


def expected_layer(i):
    return COMMON | (GDN if i in RECURRENT else ATTENTION) | (
        PLE if i == 1 else MTP if i == 40 else {})


def validate(a):
    errors = []

    def require(ok, message):
        if not ok:
            errors.append(message)

    require(a["architecture"] == ARCH, "wrong architecture")
    require(not a["issues"], "GGUF inventory has structural issues")
    m = a["metadata"]
    for k, v in META.items():
        require(m.get(ARCH + "." + k) == v, k + " mismatch")
    for k, v in {
        "general.architecture": ARCH, "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen4",
        "tokenizer.ggml.tokens": {"array_count": 248320},
    }.items():
        require(m.get(k) == v, k + " mismatch")
    sizes = m.get(ARCH + ".ple.head_vocab_sizes", [])
    offsets = m.get(ARCH + ".ple.head_offsets", [])
    require(isinstance(sizes, list) and len(sizes) == 16
            and all(type(v) is int and v > 0 for v in sizes), "invalid PLE sizes")
    if len(sizes) == 16 and all(type(v) is int for v in sizes):
        require(offsets == [sum(sizes[:i]) for i in range(16)],
                "PLE head offsets are not a contiguous partition")
        require(sum(sizes) == 160003086 and sum(sizes) <= GLOBALS["per_layer_token_embd.weight"][1],
                "PLE logical row count mismatch (physical table has 498 padding rows)")
    multipliers = m.get(ARCH + ".ple.layer_multipliers", [])
    require(isinstance(multipliers, list) and len(multipliers) == 3
            and all(type(v) is int and v > 0 for v in multipliers),
            "invalid PLE multipliers")
    seen = []
    expected = Counter()
    for i in range(41):
        expected.update((n, tuple(s)) for n, s in expected_layer(i).items())
    expected.update((n, tuple(s)) for n, s in GLOBALS.items())
    for layout in a["layer_layouts"]:
        ts = layout["tensors"]
        mapping = {t["name"]: t["shape"] for t in ts}
        require(len(mapping) == len(ts), "duplicate tensor name in layer layout")
        for i in layout["layers"]:
            seen.append(i)
            require(type(i) is int and 0 <= i < 41, f"invalid layer {i}")
            if type(i) is int and 0 <= i < 41:
                require(mapping == expected_layer(i), f"layer {i} tensor layout mismatch")
    require(sorted(seen) == list(range(41)), "missing or duplicate layers")
    actual = Counter()
    expert_types = Counter()
    ple_bytes = 0
    payload = 0
    group_keys = set()
    for g in a["tensor_groups"]:
        n, s, q, count, size = (g[k] for k in ("name", "shape", "type", "count", "bytes"))
        key = (n, tuple(s), q)
        require(key not in group_keys, f"duplicate quant group: {n} {q}")
        group_keys.add(key)
        require(type(count) is int and count > 0 and type(size) is int and size > 0,
                f"invalid group totals: {n}")
        actual[n, tuple(s)] += count
        payload += size
        if n in EXPERTS:
            expert_types[q] += size
        if n == "per_layer_token_embd.weight":
            require(q == "IQ4_NL" and count == 1, "wrong PLE quantization")
            ple_bytes += size
    require(actual == expected, "tensor group inventory differs from contract")
    require(sum(actual.values()) == a["tensor_count"] == 912, "tensor count mismatch")
    require(payload == a["known_payload_bytes"], "payload size mismatch")
    require(ple_bytes == 160003584 * 72, "PLE byte size mismatch")
    roles = a["payload_by_role_bytes"]
    require(roles["ple"] == ple_bytes and roles["routed_experts"] == sum(expert_types.values())
            and sum(roles.values()) == payload, "payload roles mismatch")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    try:
        a = json.loads(args.audit.read_text())
        errors = validate(a)
    except (OSError, ValueError, KeyError, TypeError) as e:
        errors = [f"invalid audit: {e}"]
    if errors:
        for error in errors:
            print("FAIL:", error)
        return 1
    print("QWEN4 35B STRUCTURAL CONTRACT: PASS")
    print("40 trunk layers: 30 recurrent + 10 indexed attention; MTP layer 40 optional")
    print("PLE: layer 1, 16 heads, 160003086 logical rows, 160003584 physical rows x 72 bytes")
    for k, v in a["payload_by_role_bytes"].items():
        print(f"{k}: {v / 2**30:.3f} GiB")
    print("Forward semantics, tokenizer and CUDA kernels: NOT VALIDATED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
