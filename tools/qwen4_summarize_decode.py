"""Check the autoregressive feedback loop and measure decode after the first token."""
import math
import re
import sys
from pathlib import Path
from statistics import mean

from qwen4_cache_replay import MIB, batch_replay, load, verify

FILES = ["native.f32.verify", "control.f32", "native.f32", "native.f32.b2", "native.f32.a2"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def one(log, pattern):
    matches = re.findall("^" + pattern + "$", log, re.M)
    require(len(matches)==1, "expected one " + pattern)
    return matches[0]


def check_pass(run, log, index, prompt, stops, single=False):
    name = FILES[index]
    path = one(log, r"output=(.+) force_cpu=0")
    require(Path(path).name == name and not (run/name).exists(), "unexpected logits file or pass")
    one(log, r"FORWARD_RUN_END output=" + re.escape(path))
    one(log, "DECODE_LOGITS_OUTPUT=OFF")
    one(log, "CACHE_DECAY4=1")
    one(log, "GDN_KPACK enabled=1 .*")
    one(log, "QSA_KPACK enabled=1 .*")
    total = one(log, r"GREEDY_TOTAL prompt_tokens=32 generated=(\d+) decode_steps=(\d+) "
                     r"prefill_seconds=(\S+) decode_seconds=(\S+) decode_tok_s=(\S+) finish=(eos|budget)")
    n, steps = map(int,total[:2])
    prefill, elapsed, rate = map(float,total[2:5])
    require(1<=n<=96 and steps==n-1, "invalid decode length")
    require(all(math.isfinite(x) and x>0 for x in (prefill,elapsed)) and
            math.isclose(rate,steps/elapsed,rel_tol=2e-5), "invalid decode timing")
    ids = list(map(int,(run/(name+".generated.ids")).read_text().split()))
    require(len(ids)==n and all(0<=x<248320 for x in ids), "invalid generated IDs")
    require(not stops.intersection(ids[:-1]) and
            ((total[5]=="eos" and ids[-1] in stops) or
             (total[5]=="budget" and n==96 and ids[-1] not in stops)), "invalid stop")
    emitted = re.findall(r"^GREEDY_TOKEN index=(\d+) id=(\d+)$",log,re.M)
    require([(int(i),int(v)) for i,v in emitted]==list(enumerate(ids)), "output IDs differ")
    tokens = re.findall(r"^TOKEN pos=(\d+) id=(\d+) argmax=(\d+) ",log,re.M)
    require([(int(i),int(v)) for i,v,_ in tokens]==list(enumerate(prompt+ids[:-1])),
            "wrong prompt or greedy feedback")
    require([int(x) for _,_,x in tokens[31:]]==ids, "wrong argmax")
    positions = 32+steps
    one(log, f"MOE_ORDERED_IDS={320*positions}")
    active = single or index in (2,3)
    one(log, f"IQPACK enabled={int(active)} experts={320*positions if active else 0}")
    one(log, rf"RESIDUAL_TIMING .* write_s=0 .* verified={80*positions if index==0 else 0}")
    return ids, elapsed, prefill, total[5]


def summarize(run, single=False):
    text = (run/"forward.log").read_text()
    stops = set(map(int,one(text,r"GREEDY_BUDGET=96 prompt_tokens=32 stop_ids=((?:\d+,)+)").rstrip(",").split(",")))
    prompt = list(map(int,(run/"tokens.ids").read_text().split()))
    logs = text.split("FORWARD_RUN_BEGIN ")[1:]
    require(len(prompt)==32 and len(logs)==5, "expected 32 prompt IDs and five passes")
    passes = [check_pass(run,log,i,prompt,stops,single) for i,log in enumerate(logs)]
    ids,_,_,finish = passes[0]
    require(all(p[0]==ids for p in passes), "greedy continuation differs")
    steps = len(ids)-1
    sizes,rows,_ = load(run/"native.f32.routes",32+steps,None)
    budget = int(one(logs[0],r"CUDA_EXPERT_TOTAL budget_mib=(\d+) .*"))
    stats = batch_replay(rows,sizes,budget*MIB,32 if steps else 0,decay=True)
    verify(run/"forward.log",stats)
    if single:
        misses=stats["full"]["misses"]
        for i,log in enumerate(logs):
            active = i in (2,3)
            one(log,f"EXPERT_UPLOAD single={int(active)} calls={misses if active else 3*misses}")
            one(log,f"OVERLAP_STATS independent={(32+steps)*40} fallback=0 async_experts={misses} serial_experts=0")
        print(f"SINGLECOPY_CHECK misses={misses} calls_a={3*misses} calls_b={misses} upload_bytes={stats['full']['upload_bytes']}")
    print(f"DECODE_CHECK prompt=32 generated={len(ids)} steps={steps} finish={finish} "
          "ids_equal=5/5 routes_equal=5/5 cache_replay=PASS")
    if not steps:
        print("DECODE_ABBA unavailable=first_token_eos")
        return prompt,ids
    tail = stats["evaluation"]
    print(f"DECODE_CACHE hit_pct={tail['hit_pct']:.2f} upload_mib_tok={tail['upload_mib_pos']:.3f}")
    for label,(_,elapsed,prefill,_) in zip(("A1","B1","B2","A2"),passes[1:]):
        print(f"DECODE_PASS {label} tok_s={steps/elapsed:.4f} prefill_s={prefill:.5f}")
    a,b = (mean(passes[i][1] for i in arm) for arm in ((1,4),(2,3)))
    if single:
        print(f"SINGLECOPY_ABBA triple_tok_s={steps/a:.4f} single_tok_s={steps/b:.4f} "
              f"gain_pct={(a/b-1)*100:.2f} saved_ms_tok={(a-b)*1000/steps:.5f} "
              f"decode_calls_saved={2*tail['misses']}")
    else:
        print(f"DECODE_ABBA qsapack_tok_s={steps/a:.4f} iqpack_tok_s={steps/b:.4f} gain_pct={(a/b-1)*100:.2f}")
    return prompt,ids


if __name__=="__main__":
    from strata_tokenizer import Tokenizer
    folder = Path(sys.argv[1])
    prompt,ids = summarize(folder,sys.argv[3:]==["singlecopy"])
    tokenizer = Tokenizer.from_gguf(sys.argv[2])
    (folder/"prompt.txt").write_text(tokenizer.decode(prompt), encoding="utf-8")
    (folder/"continuation.txt").write_text(tokenizer.decode(ids), encoding="utf-8")
