"""Validate the five fixed-input SM75 passes before reporting paired timings."""
import filecmp
import math
import re
import statistics
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(run):
    ids = (run / "tokens.ids").read_text().split()
    passes = (run / "forward.log").read_text().split("FORWARD_RUN_BEGIN ")[1:]
    require(len(ids) == 128 and len(passes) == 5, "expected 128 IDs and five passes")
    modes = ["VERIFY", "GRAPH", "NATIVE", "NATIVE", "GRAPH"]
    files = ["native.f32.verify", "graph.f32", "native.f32", "native.f32.b2", "native.f32.a2"]
    steps = {"GRAPH": [], "NATIVE": []}
    for i, (log, mode, name) in enumerate(zip(passes, modes, files)):
        def field(pattern):
            matches = re.findall("^" + pattern, log, re.M)
            require(len(matches) == 1, f"pass {i}: expected one {pattern}")
            return matches[0]

        require(Path(field(r"output=(.+) force_cpu=0$")).name == name, "wrong pass order")
        for marker in (f"RESIDUAL_MODE={mode}", "HEAD_DEVICE=CUDA", "TRUNK_HC_DEVICE=CUDA",
                       "QSA_DEVICE=CUDA_SHORT_DENSE", "MOE_DEVICE=CUDA_RESIDENT",
                       "CUDA_ROUTER_MODE=WARP_PARALLEL", "CUDA_ROUTER_SELF_TEST bit_exact=6/6"):
            field(marker + "$")
        field("CUDA_GDN_LAYERS=30/30 ")
        field("CUDA_MOE_TOTAL calls=5120 ")
        field("PROFILE_TOTAL tokens=128 ")
        field("FORWARD_RUN_END output=")
        tokens = re.findall(r"^TOKEN pos=(\d+) id=(\d+) ", log, re.M)
        require(tokens == list(zip(map(str, range(128)), ids)), "fixed input sequence changed")
        times = field(r"RESIDUAL_TIMING step_s=(\S+) write_s=(\S+) argmax_s=(\S+) verified=(\d+)$")
        require(int(times[3]) == (10240 if i == 0 else 0), "invalid residual count")
        step, write, argmax = map(float, times[:3])
        combine = sum(float(field(rf"PROFILE stage=combine_{side} seconds=\S+ ms_per_token=(\S+) "))
                      for side in ("attn", "ffn"))
        require(all(math.isfinite(x) and x > 0 for x in (step, write, argmax, combine)), "bad timing")
        path = run / name
        require(path.stat().st_size == 128 * 248320 * 4, f"bad logits size: {name}")
        require(filecmp.cmp(run / "graph.f32", path, shallow=False), f"logits differ: {name}")
        if i:
            steps[mode].append(step)
            print(f"{mode} step_pos_s={128/step:.4f} combine_ms_pos={combine:.4f} "
                  f"write_ms_pos={write*1000/128:.4f} argmax_ms_pos={argmax*1000/128:.4f}")
    a, b = (statistics.mean(steps[k]) for k in ("GRAPH", "NATIVE"))
    print("RESIDUAL_BIT_EXACT=PASS checks=10240 FULL_LOGITS_BIT_EXACT=PASS passes=5")
    print(f"FIXED_INPUT graph_pos_s={128/a:.4f} native_pos_s={128/b:.4f} gain_pct={(a/b-1)*100:.2f}")


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
