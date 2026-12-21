#!/usr/bin/env bash
# Fixed-token GDN-only vs staged GPU experts vs cached GPU experts.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=$(realpath "${1:?usage: bash tools/qwen4_profile_experts.sh MODEL LLAMA REF [CACHE_MIB]}")
LLAMA=$(realpath "${2:?missing llama checkout}")
REF=$(realpath "${3:?missing reference directory}")
BUDGET=${4:-1536}
[[ "$BUDGET" =~ ^[1-9][0-9]{0,3}$ ]] && (( BUDGET <= 2048 )) || { echo "cache must be 1..2048 MiB" >&2; exit 2; }
test -r "$MODEL"
mapfile -t IDS < "$REF/tokens.ids"
test "${#IDS[@]}" -eq 128
test "$(stat -c %s "$REF/llama.f32")" -eq $((128*248320*4))
LIB=$(find "$LLAMA/build" -name libggml-base.so -print -quit)
test -n "$LIB"
LIBDIR=$(dirname "$LIB")
mkdir -p benchmarks/qwen4
RUN=$(mktemp -d benchmarks/qwen4/expert-profile.XXXXXX)
echo "RESULT_DIR=$RUN"
cp "$REF/tokens.ids" "$RUN/tokens.ids"
{
  echo "model=$MODEL"
  echo "reference=$REF"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "gpu_gdn_layers=30 gpu_gdn_mode=FULL expert_budget_mib=$BUDGET"
  echo "head_threads=6 trunk_threads=6 weight_access=BORROW graph_pool=EPHEMERAL trace=0"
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
unset STRATA_Q4_PAIRED_CPU_OUTPUT STRATA_Q4_SERIAL_HEAD_OUTPUT STRATA_Q4_COPY_WEIGHTS_OUTPUT STRATA_Q4_SERIAL_TRUNK_OUTPUT STRATA_Q4_EPHEMERAL_GRAPH_OUTPUT
export LD_LIBRARY_PATH="$LIBDIR:${LD_LIBRARY_PATH:-}"
export STRATA_Q4_TRACE=0 STRATA_Q4_PROFILE=1 STRATA_Q4_HC_PRECISION=Q8
export STRATA_Q4_HEAD_THREADS=6 STRATA_Q4_TRUNK_THREADS=6 STRATA_Q4_WEIGHT_ACCESS=BORROW STRATA_Q4_GRAPH_POOL=0
export STRATA_Q4_CUDA_GDN_LAYERS=30 STRATA_Q4_CUDA_GDN_MODE=FULL
export STRATA_Q4_EXPERT_CACHE_MIB="$BUDGET"
export STRATA_Q4_PAIRED_GDN_OUTPUT="$RUN/gdn.f32"
export STRATA_Q4_PAIRED_STAGING_OUTPUT="$RUN/staging.f32"
"$RUN/forward" "$MODEL" "$RUN/cached.f32" "${IDS[@]}" 2>&1 | tee "$RUN/forward.log"
{
  grep -E '^FORWARD_RUN_BEGIN|^CUDA_GDN_LAYERS=|^CUDA_MEMORY|^CUDA_EXPERT_|^PROFILE' "$RUN/forward.log"
  bytes=$((128*248320*4))
  for f in gdn staging cached; do
    test "$(stat -c %s "$RUN/$f.f32")" -eq "$bytes"
    python3 tools/qwen4_compare_logits.py "$RUN/$f.f32" "$REF/llama.f32" --tokens 128 > "$RUN/$f-parity.log"
  done
  python3 - "$RUN" "$BUDGET" <<'PY'
import re,sys,math
from pathlib import Path
run=Path(sys.argv[1]);budget=int(sys.argv[2])
log=(run/'forward.log').read_text()
assert re.findall(r'^CUDA_EXPERT_MODE=(\w+)$',log,re.M)==['CPU','STAGING','CACHE']
assert re.findall(r'^CUDA_GDN_LAYERS=(\d+)/30',log,re.M)==['30']*3
stats=[dict(re.findall(r'(\w+)=(\S+)',line)) for line in log.splitlines() if line.startswith('CUDA_EXPERT_TOTAL ')]
assert len(stats)==2
for expected,s in zip([0,budget],stats):
    assert int(s['budget_mib'])==expected and int(s['layers'])==5120
    assert int(s['hits'])+int(s['misses'])==40960
    assert int(s['peak_bytes'])<=expected*2**20
    if not expected: assert int(s['hits'])==0 and int(s['upload_bytes'])>0
    else: assert int(s['hits'])>0 and int(s['upload_bytes'])<int(stats[0]['upload_bytes'])
    print(f"CACHE_STATS budget={expected} hit_pct={100*int(s['hits'])/40960:.2f} upload_mib_per_token={s['upload_mib_per_token']}")
for name in ['gdn','staging','cached']:
    rows=re.findall(r'^STEP (\d+) .*?top1=(True|False) top10=(\d+)/10 .*?cosine=(\S+) KL\(ref\|\|native\)=(\S+)$',(run/f'{name}-parity.log').read_text(),re.M)
    assert [int(r[0]) for r in rows]==list(range(128))
    kl=[float(r[4]) for r in rows];cos=[float(r[3]) for r in rows]
    assert all(map(math.isfinite,kl+cos))
    print(f"QUALITY {name} top1={sum(r[1]=='True' for r in rows)}/128 top10={sum(int(r[2]) for r in rows)}/1280 mean_kl={sum(kl)/128:.9g} max_kl={max(kl):.9g} min_cosine={min(cos):.9g}")
PY
  if cmp -s "$RUN/staging.f32" "$RUN/cached.f32"; then
    echo "STAGING VS CACHE BIT EXACT: PASS"
  else
    echo "STAGING VS CACHE BIT EXACT: FAIL"; exit 1
  fi
  echo "EXPERT CACHE DIAGNOSTIC COMPLETE (not generation quality certification)"
  echo "RESULT_DIR=$RUN"
} | tee "$RUN/summary.log"
