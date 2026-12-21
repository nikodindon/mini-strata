#!/usr/bin/env bash
# Free-running greedy text continuation; one resident load, three fresh states.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=$(realpath "${1:?usage: bash tools/qwen4_greedy_smoke.sh MODEL LLAMA [CACHE_MIB] [PROMPT]}")
LLAMA=$(realpath "${2:?missing llama checkout}")
BUDGET=${3:-1536}
PROMPT=${4:-The capital of France is}
[[ "$BUDGET" =~ ^[1-9][0-9]{0,3}$ ]] && (( BUDGET <= 2048 )) || { echo "cache must be 1..2048 MiB" >&2; exit 2; }
test -r "$MODEL"
LIB=$(find "$LLAMA/build" -name libggml-base.so -print -quit)
test -n "$LIB"
LIBDIR=$(dirname "$LIB")
mkdir -p benchmarks/qwen4
RUN=$(mktemp -d benchmarks/qwen4/greedy.XXXXXX)
echo "RESULT_DIR=$RUN"
printf '%s' "$PROMPT" > "$RUN/prompt.txt"
python3 - "$MODEL" "$RUN" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from strata_tokenizer import Tokenizer
run=Path(sys.argv[2])
tk=Tokenizer.from_gguf(sys.argv[1])
prompt=run.joinpath("prompt.txt").read_text()
ids=tk.encode(prompt)
if not 1<=len(ids)<=64 or tk.decode(ids)!=prompt:
    raise SystemExit("prompt must round-trip and contain 1..64 tokens")
run.joinpath("prompt.ids").write_text("".join(f"{i}\n" for i in ids))
print("PROMPT_IDS",ids)
PY
mapfile -t IDS < "$RUN/prompt.ids"
{
  echo "model=$MODEL"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "greedy_budget=64 cache_mib=$BUDGET fresh_states=3"
  free -h
  nvidia-smi
} | tee "$RUN/config.log"
g++ -std=c++17 -O3 -march=native -Wall -Wextra -pthread \
  -DSTRATA_Q4_LLAMA_DOT -DSTRATA_Q4_LLAMA_HC_GRAPH \
  -DSTRATA_Q4_LLAMA_STATE_GRAPH -DSTRATA_Q4_LLAMA_MOE_GRAPH \
  -DSTRATA_Q4_LLAMA_QSA_GRAPH -DSTRATA_Q4_CUDA_GDN_CHAIN -DSTRATA_Q4_CUDA_EXPERT_CACHE \
  -Iinclude -I"$LLAMA/ggml/include" \
  -c tools/qwen4_forward_probe.cpp -o "$RUN/forward.o"
# One CUDA translation unit so shared probe kernel host stubs are emitted once.
printf '#include "qwen4_cuda_expert_bridge.cu"\n#include "qwen4_cuda_gdn_bridge.cu"\n' > "$RUN/bridges.cu"
nvcc -std=c++17 -O3 -arch=sm_75 -Iinclude -Itools \
  -c "$RUN/bridges.cu" -o "$RUN/bridges.o"
nvcc -arch=sm_75 -Xcompiler -pthread "$RUN/forward.o" "$RUN/bridges.o" \
  -L"$LIBDIR" -lggml-cpu -lggml-base -o "$RUN/forward"
unset STRATA_Q4_PAIRED_GDN_OUTPUT STRATA_Q4_SERIAL_HEAD_OUTPUT STRATA_Q4_COPY_WEIGHTS_OUTPUT STRATA_Q4_SERIAL_TRUNK_OUTPUT STRATA_Q4_EPHEMERAL_GRAPH_OUTPUT
export LD_LIBRARY_PATH="$LIBDIR:${LD_LIBRARY_PATH:-}"
export STRATA_Q4_TRACE=0 STRATA_Q4_PROFILE=1 STRATA_Q4_HC_PRECISION=Q8
export STRATA_Q4_HEAD_THREADS=6 STRATA_Q4_TRUNK_THREADS=6 STRATA_Q4_WEIGHT_ACCESS=BORROW STRATA_Q4_GRAPH_POOL=0
export STRATA_Q4_CUDA_GDN_LAYERS=30 STRATA_Q4_CUDA_GDN_MODE=FULL
export STRATA_Q4_GREEDY_TOKENS=64 STRATA_Q4_EXPERT_CACHE_MIB="$BUDGET"
export STRATA_Q4_PAIRED_CPU_OUTPUT="$RUN/cpu.f32"
export STRATA_Q4_PAIRED_STAGING_OUTPUT="$RUN/staging.f32"
"$RUN/forward" "$MODEL" "$RUN/cached.f32" "${IDS[@]}" 2>&1 | tee "$RUN/forward.log"
{
  grep -E '^FORWARD_RUN_BEGIN|^CUDA_GDN_LAYERS=|^CUDA_EXPERT_MODE=|^CUDA_EXPERT_TOTAL|^GREEDY_TOTAL|^PROFILE_TOTAL' "$RUN/forward.log"
  python3 - "$MODEL" "$RUN" <<'PY'
import re,sys
from pathlib import Path
sys.path.insert(0,"tools")
from strata_tokenizer import Tokenizer
run=Path(sys.argv[2]);tk=Tokenizer.from_gguf(sys.argv[1])
log=run.joinpath("forward.log").read_text()
rows=re.findall(r"^GREEDY_TOTAL (.*)$",log,re.M)
assert len(rows)==3
prompt_count=len(run.joinpath("prompt.ids").read_text().split())
results={}
for name,row in zip(("cpu","staging","cached"),rows):
    fields=dict(item.split("=",1) for item in row.split())
    ids=list(map(int,run.joinpath(f"{name}.f32.generated.ids").read_text().split()))
    assert 1<=len(ids)<=64 and all(0<=i<248320 for i in ids)
    assert int(fields["generated"])==len(ids) and int(fields["prompt_tokens"])==prompt_count
    assert int(fields["decode_steps"])==len(ids)-1
    assert run.joinpath(f"{name}.f32").stat().st_size==(prompt_count+len(ids)-1)*248320*4
    decoded=tk.decode(ids)
    run.joinpath(f"{name}.txt").write_text(decoded)
    results[name]=ids
    print(f"\n=== {name.upper()} CONTINUATION ===\n{decoded}\n")
a,b=results["cpu"],results["cached"]
prefix=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))
print(f"CPU_CACHE_SHARED_PREFIX={prefix} cpu_generated={len(a)} cached_generated={len(b)}")
print("CPU_CACHE_IDS_IDENTICAL="+str(a==b))
assert results["staging"]==results["cached"],"staging/cache generated IDs differ"
print("STAGING VS CACHE GENERATED IDS: PASS")
PY
  if cmp -s "$RUN/staging.f32" "$RUN/cached.f32"; then
    echo "STAGING VS CACHE GREEDY LOGITS BIT EXACT: PASS"
  else
    echo "STAGING VS CACHE GREEDY LOGITS BIT EXACT: FAIL"; exit 1
  fi
  echo "GREEDY CONTINUATION DIAGNOSTIC COMPLETE (not chat or coding qualification)"
  echo "RESULT_DIR=$RUN"
} | tee "$RUN/summary.log"
