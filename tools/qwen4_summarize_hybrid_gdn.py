#!/usr/bin/env python3
"""Summarize an existing hybrid GDN run without loading the model."""
import math
import re
import sys
from pathlib import Path
from qwen4_compare_trace import read_trace

run, ref = map(Path,sys.argv[1:])
log = (run/"parity.log").read_text()
rows = re.findall(r"^STEP (\d+) .*?top1=(True|False) top10=(\d+)/10 .*?cosine=(\S+) KL\(ref\|\|native\)=(\S+)$",log,re.M)
if [int(r[0]) for r in rows] != list(range(128)):
    raise SystemExit("incomplete logit comparison")
kl=[float(r[4]) for r in rows]
cos=[float(r[3]) for r in rows]
if not all(math.isfinite(x) for x in kl+cos): raise SystemExit('nonfinite logit metrics')
print(f"TOP1 {sum(r[1]=='True' for r in rows)}/128")
print(f"TOP10_OVERLAP {sum(int(r[2]) for r in rows)}/1280")
print(f"MEAN_KL={sum(kl)/128:.8g} MAX_KL={max(kl):.8g} MAX_KL_POS={kl.index(max(kl))}")
print(f"MIN_COSINE={min(cos):.8g}")
print("TOP1_MISMATCH_POSITIONS",",".join(r[0] for r in rows if r[1]=='False') or "none")
# Verify identical token fixtures before comparing the activations.
if (run/"tokens.ids").read_text().split()!=(ref/"tokens.ids").read_text().split():
    raise SystemExit("different token fixtures")
a=read_trace(run/"hybrid.f32.trace")
b=read_trace(ref/"llama.f32.trace")
route_sum=0
route_total=0
last=[]
layer_max=[0.0]*40
worst=(0.0,0,0)
layer_routes=[0]*40
first_residual=[None]*128
first_router=[None]*128
for pos in range(128):
    for layer in range(40):
        key=(pos,f"l_last-{layer}")
        x,y=a.get(key,[]),b.get(key,[])
        if len(x)!=1 or len(y)!=1 or len(x[0])!=8192 or len(y[0])!=8192:
            raise SystemExit(f"missing residual {key}")
        ss=sum((float(v)-float(w))**2 for v,w in zip(x[0],y[0]))
        refss=sum(float(v)**2 for v in y[0])
        e=math.sqrt(ss/max(refss,1e-30))
        if not math.isfinite(e): raise SystemExit(f"nonfinite residual {key}")
        layer_max[layer]=max(layer_max[layer],e)
        if e>1e-4 and first_residual[pos] is None: first_residual[pos]=(layer,e)
        worst=max(worst,(e,pos,layer))
        if layer==39:last.append(e)
        key=(pos,f"ffn_moe_topk-{layer}")
        x,y=a.get(key,[]),b.get(key,[])
        if not y:
            argsort=b.get((pos,f"ffn_moe_argsort-{layer}"),[])
            if len(argsort)==1 and len(argsort[0])==256:
                y=[argsort[0][:8]]
        if len(x)!=1 or len(y)!=1 or len(x[0])!=8 or len(y[0])!=8:
            raise SystemExit(f"missing router record {key}")
        overlap=len(set(map(int,x[0])) & set(map(int,y[0])))
        route_sum+=overlap
        layer_routes[layer]+=overlap
        if overlap<8 and first_router[pos] is None: first_router[pos]=(layer,overlap)
        route_total+=8
print(f"RESIDUAL_COVERAGE 5120/5120")
print(f"LAST_LAYER_MEAN_NRMSE={sum(last)/len(last):.8g} MAX={max(last):.8g}")
print(f"WORST_RESIDUAL_NRMSE={worst[0]:.8g} POS={worst[1]} LAYER={worst[2]}")
print(f"ROUTER_COMMON_EXPERTS {route_sum}/{route_total} (expected coverage 40960)")
for layer,e in enumerate(layer_max):
    print(f"LAYER {layer:02} MAX_NRMSE={e:.8g} ROUTER_OVERLAP={layer_routes[layer]}/1024")
for pos in sorted({0,1,2,49}|{int(r[0]) for r in rows if r[1]=='False'}):
    print(f"POS {pos} FIRST_RESIDUAL_NRMSE_GT_1E-4={first_residual[pos]} FIRST_ROUTER_CHANGE={first_router[pos]} LAST_LAYER_NRMSE={last[pos]:.8g}")
print("HYBRID DIAGNOSTIC COMPLETE (no parity certification)")
