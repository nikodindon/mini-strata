"""Check the autoregressive feedback loop and measure decode after the first token."""
import math
import re
import sys
from pathlib import Path
from statistics import mean

from qwen4_cache_replay import MIB, batch_replay, load, verify, expected_counts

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


def check_grouped(logs,results,layers):
    for i,(log,s) in enumerate(zip(logs,results)):
        counts = tuple(map(int,one(log,r"CUDA_EXPERT_TOTAL budget_mib=(\d+) layers=(\d+) hits=(\d+) misses=(\d+) "
                                    r"evictions=(\d+) hit_bytes=(\d+) upload_bytes=(\d+) used_bytes=(\d+) peak_bytes=(\d+) .*")))
        require(counts==expected_counts(s),f"pass {i} cache mismatch")
        misses,waves=s["full"]["misses"],s["waves"]
        one(log,f"EXPERT_UPLOAD single=1 calls={misses}")
        one(log,f"OVERLAP_STATS independent={layers} fallback=0 async_experts={misses} serial_experts=0")
        one(log,f"GROUPED_STATS waves={waves} experts={8*layers} routed_launches={3*waves}")
        one(log,f"SHARED_SCHEDULE calls={layers} before_wait={s['miss_groups']}")


def check_sweep(logs,sizes,rows,base):
    plans = [tuple(map(int,one(log,r"CACHE_SWEEP a=(\d+) b=(\d+) free_mib=(\d+)"))) for log in logs]
    extra = min(128,2048-base,plans[0][2]-288)//32*32
    a,b = (base,base+extra) if extra>=32 else (base-min(128,(base-327)//32*32),base)
    require(327<=a<b<=2048 and all(p[:2]==(a,b) for p in plans), "invalid sweep plan")
    stats = {m:batch_replay(rows,sizes,m*MIB,32 if len(rows)>32 else 0,decay=True) for m in (a,b)}
    check_grouped(logs,[stats[m] for m in (base,a,b,b,a)],40*len(rows))
    print(f"SWEEP_CHECK base_mib={base} free_verify_mib={plans[0][2]} min_free_mib={min(p[2] for p in plans)}")
    if len(rows)>32:
        for label,mib in zip("AB",(a,b)):
            t=stats[mib]["evaluation"]
            print(f"SWEEP_CACHE {label} mib={mib} hit_pct={t['hit_pct']:.2f} misses={t['misses']} "
                  f"upload_mib_tok={t['upload_mib_pos']:.3f}")
    return stats[a]["evaluation"],stats[b]["evaluation"]


def summarize(run, single=False, sweep=False, wave3=False, top1=False, gdnreg=False):
    top1 = top1 or gdnreg
    single = single or sweep or wave3 or top1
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
    if sweep:
        tail,larger=check_sweep(logs,sizes,rows,budget)
    else:
        stats = batch_replay(rows,sizes,budget*MIB,32 if steps else 0,decay=True)
        verify(run/"forward.log",stats)
    if top1:
        check_grouped(logs,[stats]*5,40*len(rows))
        reference = None
        for i,log in enumerate(logs):
            one(log,"MISS_WIDTH=2")
            one(log,f"HEAD_TOP1 compact={int(gdnreg or i in (0,2,3))} verified={len(rows) if i==0 else 0}")
            if gdnreg:
                count = 30*len(rows)
                one(log,f"GDN_REG calls={count if i in (0,2,3) else 0} checked={count if i==0 else 0}")
            winners = re.findall(r"^TOKEN pos=\d+ id=\d+ argmax=(\d+) logit=(\S+)",log,re.M)
            require(len(winners)==len(rows) and all(math.isfinite(float(v)) for _,v in winners),
                    "missing or invalid top1")
            if reference is None:
                reference = winners
            require(winners==reference,"top1 IDs or reported logits differ")
        if gdnreg:
            print(f"GDNREG_CHECK layers_checked={30*len(rows)} state_and_output=bit_exact top1=gpu")
        else:
            print(f"TOP1_CHECK positions={len(rows)} head_bytes_a={248320*4} head_bytes_b=8")
    elif wave3:
        triples = batch_replay(rows,sizes,budget*MIB,32 if steps else 0,decay=True,width=3)
        check_grouped(logs,[stats,stats,triples,triples,stats],40*len(rows))
        for log,width in zip(logs,(2,2,3,3,2)):
            one(log,f"MISS_WIDTH={width}")
    elif single and not sweep:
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
    if not sweep:
        tail = stats["evaluation"]
        print(f"DECODE_CACHE hit_pct={tail['hit_pct']:.2f} upload_mib_tok={tail['upload_mib_pos']:.3f}")
    for label,(_,elapsed,prefill,_) in zip(("A1","B1","B2","A2"),passes[1:]):
        print(f"DECODE_PASS {label} tok_s={steps/elapsed:.4f} prefill_s={prefill:.5f}")
    a,b = (mean(passes[i][1] for i in arm) for arm in ((1,4),(2,3)))
    if sweep:
        print(f"SWEEP_ABBA a_tok_s={steps/a:.4f} b_tok_s={steps/b:.4f} gain_pct={(a/b-1)*100:.2f} "
              f"saved_ms_tok={(a-b)*1000/steps:.5f} saved_mib_tok={tail['upload_mib_pos']-larger['upload_mib_pos']:.3f}")
    elif gdnreg:
        print(f"GDNREG_ABBA baseline_tok_s={steps/a:.4f} register_tok_s={steps/b:.4f} "
              f"gain_pct={(a/b-1)*100:.2f} saved_ms_tok={(a-b)*1000/steps:.5f}")
    elif top1:
        print(f"TOP1_ABBA cpu_tok_s={steps/a:.4f} gpu_tok_s={steps/b:.4f} "
              f"gain_pct={(a/b-1)*100:.2f} saved_ms_tok={(a-b)*1000/steps:.5f}")
    elif wave3:
        print(f"WAVE3_ABBA pair_tok_s={steps/a:.4f} triple_tok_s={steps/b:.4f} "
              f"gain_pct={(a/b-1)*100:.2f} saved_ms_tok={(a-b)*1000/steps:.5f} "
              f"decode_launches_saved={3*(stats['decode_waves']-triples['decode_waves'])}")
    elif single:
        print(f"SINGLECOPY_ABBA triple_tok_s={steps/a:.4f} single_tok_s={steps/b:.4f} "
              f"gain_pct={(a/b-1)*100:.2f} saved_ms_tok={(a-b)*1000/steps:.5f} "
              f"decode_calls_saved={2*tail['misses']}")
    else:
        print(f"DECODE_ABBA qsapack_tok_s={steps/a:.4f} iqpack_tok_s={steps/b:.4f} gain_pct={(a/b-1)*100:.2f}")
    return prompt,ids


if __name__=="__main__":
    from strata_tokenizer import Tokenizer
    folder = Path(sys.argv[1])
    prompt,ids = summarize(folder,sys.argv[3:]==["singlecopy"],sys.argv[3:]==["sweep"],sys.argv[3:]==["wave3"],sys.argv[3:]==["top1"],sys.argv[3:]==["gdnreg"])
    tokenizer = Tokenizer.from_gguf(sys.argv[2])
    (folder/"prompt.txt").write_text(tokenizer.decode(prompt), encoding="utf-8")
    (folder/"continuation.txt").write_text(tokenizer.decode(ids), encoding="utf-8")
