#!/usr/bin/env python3
"""Compare greedy runs only where CPU and GPU have identical input history.

No model/GPU load. The first generated ID is predicted by the last prompt
row. The divergent prediction is comparable; rows after it are not.
"""
import argparse
import array
import heapq
import math
import sys
import tempfile
from pathlib import Path

from qwen4_compare_logits import VOCAB, compare


def ids(path, vocab):
    values = [int(x) for x in path.read_text().split()]
    if not values or any(not 0 <= v < vocab for v in values):
        raise ValueError(f"empty or invalid token IDs: {path}")
    return values


def read_row(f, vocab):
    values = array.array("f")
    values.fromfile(f, vocab)
    if sys.byteorder != "little":
        values.byteswap()
    if not all(map(math.isfinite, values)):
        raise ValueError("nonfinite logits")
    return values


def stats(row, candidates):
    top = heapq.nlargest(min(5, len(row)), range(len(row)), key=row.__getitem__)
    peak = row[top[0]]
    z = sum(math.exp(x-peak) for x in row)
    def detail(i):
        # C++ max_element chooses the lowest ID on an exact tie.
        rank = 1 + sum(x > row[i] or (x == row[i] and j < i)
                       for j, x in enumerate(row))
        return f"id={i} rank={rank} logit={row[i]:.9g} p={math.exp(row[i]-peak)/z:.9g}"
    return (peak-row[top[1]], [detail(i) for i in candidates],
            [(i, round(row[i], 6)) for i in top])


def analyze(run, vocab=VOCAB):
    prompt = ids(run/"prompt.ids", vocab)
    cpu = ids(run/"cpu.f32.generated.ids", vocab)
    gpu = ids(run/"cached.f32.generated.ids", vocab)
    if vocab < 2:
        raise ValueError("vocab must contain at least two tokens")
    for mode, gen in (("cpu", cpu), ("cached", gpu)):
        expected = 4*vocab*(len(prompt)+len(gen)-1)
        if (run/f"{mode}.f32").stat().st_size != expected:
            raise ValueError(f"{mode}: wrong size for prompt and generated IDs")
    prefix = next((i for i,(a,b) in enumerate(zip(cpu,gpu)) if a!=b),
                  min(len(cpu),len(gpu)))
    diverged = prefix < min(len(cpu),len(gpu))
    comparable = len(prompt)-1+prefix+int(diverged)
    # If both continuations ended after the same ID, the final emitted ID
    # has not itself been evaluated. The last row predicts that final ID.
    divergence_row = len(prompt)-1+prefix if diverged else None
    print(f"PROMPT_TOKENS={len(prompt)} CPU_GENERATED={len(cpu)} GPU_GENERATED={len(gpu)} SHARED_GENERATED={prefix}")
    print(f"COMPARABLE_LOGIT_ROWS={comparable} DIVERGENCE_ROW={divergence_row}")
    if not diverged and len(cpu)!=len(gpu):
        print("CONTINUATION_LENGTH_MISMATCH (no differing common ID)")
    metrics = []
    with (run/"cpu.f32").open("rb") as cf, (run/"cached.f32").open("rb") as gf:
        for i in range(comparable):
            c,g = read_row(cf,vocab),read_row(gf,vocab)
            d = compare(g,c)
            metrics.append(d)
            index=i-len(prompt)+1
            if index>=0:
                if d["ref"]!=cpu[index] or d["native"]!=gpu[index]:
                    raise ValueError(f"greedy ID does not match stored argmax at row {i}")
            print(f"ROW={i} phase={'prefill' if index<0 else 'generation'} generated_index={index} "
                  f"cpu={d['ref']} gpu={d['native']} top1={d['top1']} top10={d['top10']} "
                  f"max_abs={d['maxabs']:.9g} rmse={d['rmse']:.9g} cosine={d['cosine']:.9g} KL_CPU_GPU={d['kl']:.9g}")
            if i==divergence_row:
                candidates=(cpu[prefix],gpu[prefix])
                for name,row in (("CPU",c),("GPU",g)):
                    margin,details,top=stats(row,candidates)
                    print(f"{name}_TOP1_MARGIN={margin:.9g}")
                    for detail in details:
                        print(f"{name}_CANDIDATE {detail}")
                    print(f"{name}_TOP5={top}")
    assert metrics
    print(f"ALIGNED_TOP1={sum(d['top1'] for d in metrics)}/{len(metrics)} "
          f"MEAN_KL={sum(d['kl'] for d in metrics)/len(metrics):.9g} "
          f"MAX_KL={max(d['kl'] for d in metrics):.9g}")
    print("ALIGNED GREEDY DIAGNOSTIC COMPLETE (post-divergence rows excluded)")
    return comparable,divergence_row


def self_test():
    with tempfile.TemporaryDirectory() as tmp:
        run=Path(tmp)
        prompt=[0,1]
        cases=[([2,3,4],[2,5,4],3,2),
               ([2,3],[2,3],3,None),
               ([2],[2,3],2,None),
               ([2],[3],2,1)]
        for cpu,gpu,expected,div in cases:
            (run/"prompt.ids").write_text("0\n1\n")
            for name,gen in (("cpu",cpu),("cached",gpu)):
                (run/f"{name}.f32.generated.ids").write_text("\n".join(map(str,gen)))
                with (run/f"{name}.f32").open("wb") as f:
                    for predicted in [1]+gen:
                        a=array.array("f",[-2.0]*6)
                        a[predicted]=2.0
                        a[(predicted+1)%6]=1.0
                        if sys.byteorder!="little":
                            a.byteswap()
                        a.tofile(f)
            assert analyze(run,6)==(expected,div)
        # Truncation must fail instead of silently comparing misaligned rows.
        (run/"cached.f32").write_bytes(b"bad")
        try:
            analyze(run,6)
        except ValueError:
            pass
        else:
            raise AssertionError("truncation not rejected")
    print("GREEDY ALIGNMENT SELF-TEST: PASS")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",type=Path,nargs="?")
    p.add_argument("--self-test",action="store_true")
    args=p.parse_args()
    if args.self_test:
        self_test()
    elif args.run:
        analyze(args.run)
    else:
        p.error("run directory required")
