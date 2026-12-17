"""Regression checks for the Qwen4 35B audit contract."""
import copy
from collections import Counter
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_35b_contract import ARCH, EXPERTS, GLOBALS, META, expected_layer, validate


def sample():
    # Synthetic audit, not a model or numerical reference.
    metadata = {ARCH + "." + k: copy.deepcopy(v) for k, v in META.items()}
    sizes = [10000019, 10000079, 10000103, 10000121, 10000139, 10000141,
             10000169, 10000189, 10000223, 10000229, 10000247, 10000253,
             10000261, 10000271, 10000303, 10000339]
    metadata.update({
        ARCH + ".ple.head_vocab_sizes": sizes,
        ARCH + ".ple.head_offsets": [sum(sizes[:i]) for i in range(16)],
        ARCH + ".ple.layer_multipliers": [23703573157769, 20109073645365, 8052911324071],
        "general.architecture": ARCH, "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen4",
        "tokenizer.ggml.tokens": {"array_count": 248320},
    })
    layouts, counts = [], Counter()
    for i in range(41):
        tensors = expected_layer(i)
        layouts.append({"layers": [i], "tensors": [
            {"name": n, "shape": s.copy()} for n, s in tensors.items()]})
        counts.update((n, tuple(s)) for n, s in tensors.items())
    counts.update((n, tuple(s)) for n, s in GLOBALS.items())
    groups = []
    roles = {"ple": 0, "routed_experts": 0, "other": 0}
    for (n, s), count in counts.items():
        is_ple = n == "per_layer_token_embd.weight"
        # Other byte sizes are placeholders: only accounting is tested here.
        size = 160003584 * 72 if is_ple else count * 4
        roles["ple" if is_ple else "routed_experts" if n in EXPERTS else "other"] += size
        groups.append({"name": n, "shape": list(s), "count": count,
                       "bytes": size, "type": "IQ4_NL" if is_ple else "F32"})
    return {"architecture": ARCH, "issues": [], "metadata": metadata,
            "layer_layouts": layouts, "tensor_groups": groups,
            "tensor_count": 912, "known_payload_bytes": sum(roles.values()),
            "payload_by_role_bytes": roles}


class ContractTests(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(validate(sample()), [])

    def test_reject(self):
        for label, change in [
            ("geometry", lambda x: x["metadata"].__setitem__(ARCH + ".block_count", 40)),
            ("ple offsets", lambda x: x["metadata"][ARCH + ".ple.head_offsets"].__setitem__(1, 0)),
            ("shape", lambda x: x["layer_layouts"][0]["tensors"][0]["shape"].__setitem__(1, 8192)),
            ("duplicate layer", lambda x: x["layer_layouts"][0]["layers"].append(1)),
            ("missing group", lambda x: x["tensor_groups"].pop()),
            ("count", lambda x: x.__setitem__("tensor_count", 911)),
            ("overlap", lambda x: x["issues"].append("overlap")),
        ]:
            with self.subTest(label=label):
                audit = sample()
                change(audit)
                self.assertTrue(validate(audit))


if __name__ == "__main__":
    unittest.main()
