#!/usr/bin/env python3
"""Compare matching raw little-endian F32 logit rows, not free-running text."""
import argparse
import array
import heapq
import math
import sys
from pathlib import Path

VOCAB = 248320

def compare(a, b):
    # KL(reference || native), stable logsumexp and cosine of centered logits.
    ma, mb = max(a), max(b)
    za = sum(math.exp(x-ma) for x in a)
    zb = sum(math.exp(y-mb) for y in b)
    la, lb = ma+math.log(za), mb+math.log(zb)
    kl = sum(math.exp(y-lb)*((y-lb)-(x-la)) for x,y in zip(a,b))
    am, bm = sum(a)/len(a), sum(b)/len(b)
    dot = sum((x-am)*(y-bm) for x,y in zip(a,b))
    norm = math.sqrt(sum((x-am)**2 for x in a)*sum((y-bm)**2 for y in b))
    topa = heapq.nlargest(10, range(len(a)), key=a.__getitem__)
    topb = heapq.nlargest(10, range(len(b)), key=b.__getitem__)
    return dict(native=topa[0], ref=topb[0], top1=topa[0]==topb[0],
                top10=len(set(topa)&set(topb)), maxabs=max(abs(x-y) for x,y in zip(a,b)),
                rmse=math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/len(a)),
                cosine=dot/norm if norm else float("nan"), kl=max(0.,kl))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--tokens", type=int, required=True)
    args = parser.parse_args()
    size = 4*VOCAB
    if args.tokens < 1 or any(p.stat().st_size != size*args.tokens for p in (args.native,args.reference)):
        parser.error("logit files do not match the requested token count and vocabulary")
    agreement = 0
    with args.native.open("rb") as a, args.reference.open("rb") as b:
        for i in range(args.tokens):
            x,y = array.array("f"),array.array("f")
            x.fromfile(a,VOCAB);y.fromfile(b,VOCAB)
            if sys.byteorder!="little":
                x.byteswap();y.byteswap()
            if not all(map(math.isfinite,x)) or not all(map(math.isfinite,y)):
                raise ValueError(f"nonfinite row {i}")
            d=compare(x,y);agreement+=d["top1"]
            print(f"STEP {i} native={d['native']} ref={d['ref']} top1={d['top1']} top10={d['top10']}/10 "
                  f"max_abs={d['maxabs']:.6g} rmse={d['rmse']:.6g} "
                  f"cosine={d['cosine']:.8f} KL(ref||native)={d['kl']:.6g}")
    print(f"TOP1 AGREEMENT {agreement}/{args.tokens} (diagnostic, not a parity certification)")
    return 0

if __name__=="__main__":
    raise SystemExit(main())
