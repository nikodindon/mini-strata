#!/usr/bin/env python3
"""Locate early hybrid propagation using existing Q4TRACE1 files; no model."""
import argparse
import array
import math
import struct
import sys
from pathlib import Path
from collections import defaultdict
from qwen4_compare_trace import metrics

# (display label, trace name, occurrence, total occurrences, width)
def stages(layer):
    a=[("hc_attn","hc_mixed",0,2,2048)]
    if layer%4==3:
        a += [("qsa_q","Qcur",0,1,4096),("qsa_pregate","attn_pregate",0,1,4096),
              ("qsa_gated","attn_gated",0,1,4096),("projection","attn_output",0,1,2048)]
    else:
        a += [("qkvz","linear_attn_qkvz",0,1,12288),("beta_alpha","beta_alpha",0,1,64),
              ("gdn_gated","final_output",0,1,4096),("projection","linear_attn_out",0,1,2048)]
    return a+[("hc_ffn","hc_mixed",1,2,2048),("router_probs","ffn_moe_probs",0,1,256),
              ("ffn_out","ffn_out",0,1,2048),("residual","l_last",0,1,8192)]

def read_selected(path, names):
    # Skip unused records rather than keeping multi-GB traces resident.
    records=defaultdict(list)
    size=path.stat().st_size
    with path.open("rb") as f:
        if f.read(8)!=b"Q4TRACE1": raise ValueError(f"{path}: invalid trace")
        while header:=f.read(12):
            if len(header)!=12: raise ValueError("truncated header")
            pos,nlen,n=struct.unpack("<III",header)
            if pos>=128 or not 1<=nlen<=128 or not 1<=n<=1000000:
                raise ValueError("invalid trace geometry")
            name=f.read(nlen).decode("ascii")
            if len(name)!=nlen or f.tell()+4*n>size: raise ValueError("truncated trace")
            if name not in names:
                f.seek(4*n,1)
                continue
            v=array.array("f")
            v.frombytes(f.read(4*n))
            if sys.byteorder!="little":v.byteswap()
            if not all(map(math.isfinite,v)):raise ValueError(f"nonfinite {pos} {name}")
            records[pos,name].append(v)
    return records

def tensor(records,pos,layer,stage):
    _,name,occ,total,width=stage
    key=(pos,f"{name}-{layer}")
    rows=records.get(key,[])
    if len(rows)!=total or len(rows[occ])!=width:
        raise ValueError(f"missing/malformed record {key}, expected {total} x {width}")
    return rows[occ]

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("ref",type=Path)
    args=parser.parse_args()
    ids=(args.run/"tokens.ids").read_text().split()
    if len(ids)!=128 or ids!=(args.ref/"tokens.ids").read_text().split():
        raise ValueError("expected identical 128-token fixtures")
    layers=[0,1,2,3,7]
    names={f"{s[1]}-{l}" for l in layers for s in stages(l)}
    a=read_selected(args.run/"hybrid.f32.trace",names)
    b=read_selected(args.ref/"llama.f32.trace",names)
    points={0,1,2,32,49,85}
    for l in layers:
        print(f"LAYER {l}")
        for stage in stages(l):
            errs=[]
            exact=0
            samples=[]
            for pos in range(128):
                x=tensor(a,pos,l,stage);y=tensor(b,pos,l,stage)
                _,e,_,m=metrics(x,y)
                if not math.isfinite(e):raise ValueError("nonfinite metric")
                errs.append(e)
                exact+=x.tobytes()==y.tobytes()
                if pos in points:samples.append(f"p{pos}={e:.3e} (abs={m:.3e})")
            peak=max(errs)
            first=next((i for i,e in enumerate(errs) if e>1e-4),None)
            print(f"  {stage[0]} exact={exact}/128 mean_nrmse={sum(errs)/128:.6g} "
                  f"max_nrmse={peak:.6g} peak_pos={errs.index(peak)} first_gt_1e-4={first}")
            print("    "+" ".join(samples))
    print("EARLY STAGE TRACE DIAGNOSTIC COMPLETE (not a parity gate)")
if __name__=="__main__":
    main()
