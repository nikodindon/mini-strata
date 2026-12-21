#!/usr/bin/env bash
# Hybrid diagnostic, not a native GPU qualification or a speed benchmark.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=$(realpath "${1:?usage: bash tools/qwen4_probe_hybrid_gdn.sh MODEL LLAMA REF [GPU_GDN_LAYERS]}")
LLAMA=$(realpath "${2:?missing llama checkout}")
REF=$(realpath "${3:?missing reference directory}")
LAYERS=${4:-30}
[[ "$LAYERS" =~ ^([0-9]|[12][0-9]|30)$ ]] || { echo "GPU layer count must be 0..30" >&2; exit 2; }
test -r "$MODEL"
test -r "$REF/llama.f32"
test -r "$REF/llama.f32.trace"
mapfile -t IDS < "$REF/tokens.ids"
test "${#IDS[@]}" -eq 128
LIB=$(find "$LLAMA/build" -name libggml-base.so -print -quit)
test -n "$LIB"
LIBDIR=$(dirname "$LIB")
mkdir -p benchmarks/qwen4
RUN=$(mktemp -d benchmarks/qwen4/hybrid-gdn.XXXXXX)
echo "RESULT_DIR=$RUN"
cp "$REF/tokens.ids" "$RUN/tokens.ids"
{
  echo "model=$MODEL"
  echo "reference=$REF"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "gpu_gdn_layers=$LAYERS"
  free -h
  nvidia-smi
} | tee "$RUN/config.log"
g++ -std=c++17 -O3 -march=native -Wall -Wextra \
  -DSTRATA_Q4_LLAMA_DOT -DSTRATA_Q4_LLAMA_HC_GRAPH \
  -DSTRATA_Q4_LLAMA_STATE_GRAPH -DSTRATA_Q4_LLAMA_MOE_GRAPH \
  -DSTRATA_Q4_LLAMA_QSA_GRAPH -DSTRATA_Q4_CUDA_GDN_CHAIN \
  -Iinclude -I"$LLAMA/ggml/include" \
  -c tools/qwen4_forward_probe.cpp -o "$RUN/forward.o"
nvcc -std=c++17 -O3 -arch=sm_75 -Iinclude \
  -c tools/qwen4_cuda_gdn_bridge.cu -o "$RUN/gdn.o"
nvcc -arch=sm_75 "$RUN/forward.o" "$RUN/gdn.o" \
  -L"$LIBDIR" -lggml-cpu -lggml-base -o "$RUN/forward"
export LD_LIBRARY_PATH="$LIBDIR:${LD_LIBRARY_PATH:-}"
export STRATA_Q4_TRACE=1 STRATA_Q4_CUDA_GDN_LAYERS="$LAYERS"
"$RUN/forward" "$MODEL" "$RUN/hybrid.f32" "${IDS[@]}" 2>&1 | tee "$RUN/forward.log"
python3 tools/qwen4_compare_logits.py "$RUN/hybrid.f32" "$REF/llama.f32" \
  --tokens 128 | tee "$RUN/parity.log"

python3 - "$RUN" "$REF" <<'PY' | tee "$RUN/summary.log"
import math
import re
import sys
from pathlib import Path
sys.path.insert(0,"tools")
from qwen4_compare_trace import read_trace

run, ref = map(Path,sys.argv[1:])
log = (run/"parity.log").read_text()
rows = re.findall(r"^STEP (\d+) .*?top1=(True|False) top10=(\d+)/10 .*?cosine=(\S+) KL\(ref\|native\)=(\S+)$",log,re.M)
if len(rows)!=128:
    raise SystemExit("incomplete logit comparison")
kl=[float(r[4]) for r in rows]
cos=[float(r[3]) for r in rows]
print(f"TOP1 {sum(r[1]=='True' for r in rows)}/128")
print(f"TOP10_OVERLAP {sum(int(r[2]) for r in rows)}/1280")
print(f"MEAN_KL={sum(kl)/128:.8g} MAX_KL={max(kl):.8g} MAX_KL_POS={kl.index(max(kl))}")
print(f"MIN_COSINE={min(cos):.8g}")
print("TOP1_MISMATCH_POSITIONS",",".join(r[0] for r in rows if r[1]=='False') or "none")
a=read_trace(run/"hybrid.f32.trace")
b=read_trace(ref/"llama.f32.trace")
route_sum=0
route_total=0
last=[]
layer_max=[0.0]*40
worst=(0.0,0,0)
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
        route_sum+=len(set(map(int,x[0])) & set(map(int,y[0])))
        route_total+=8
print(f"RESIDUAL_COVERAGE 5120/5120")
print(f"LAST_LAYER_MEAN_NRMSE={sum(last)/len(last):.8g} MAX={max(last):.8g}")
print(f"WORST_RESIDUAL_NRMSE={worst[0]:.8g} POS={worst[1]} LAYER={worst[2]}")
print(f"ROUTER_COMMON_EXPERTS {route_sum}/{route_total} (expected coverage 40960)")
for layer,e in enumerate(layer_max):print(f"LAYER {layer:02} MAX_NRMSE={e:.8g}")
print("HYBRID DIAGNOSTIC COMPLETE (no parity certification)")
PY
echo "RESULT_DIR=$RUN"
