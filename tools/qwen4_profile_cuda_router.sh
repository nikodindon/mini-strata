#!/usr/bin/env bash
# Paired CUDA profiles. Greedy mode feeds generated tokens back to the model.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=$(realpath "${1:?usage: bash tools/qwen4_profile_cuda_router.sh MODEL LLAMA REF [CACHE_MIB] [router|residual|moe|shadow|pin|overlap|grouped|cache|batch|shared|direct|decay|planes|hcplanes|sharedplanes|kpack|qsapack|iqpack|decode|singlecopy|sweep|wave3|top1|gdnreg]}")
LLAMA=$(realpath "${2:?missing llama checkout}")
REF=$(realpath -e "${3:?missing reference directory}") || {
  echo "Run inside mini-strata-qwen4 with the existing text128 reference directory." >&2
  exit 2
}
BUDGET=${4:-1024}
MODE=${5:-router}
[[ "$MODE" == router || "$MODE" == residual || "$MODE" == moe || "$MODE" == shadow || "$MODE" == pin || "$MODE" == overlap || "$MODE" == grouped || "$MODE" == cache || "$MODE" == batch || "$MODE" == shared || "$MODE" == direct || "$MODE" == decay || "$MODE" == planes || "$MODE" == hcplanes || "$MODE" == sharedplanes || "$MODE" == kpack || "$MODE" == qsapack || "$MODE" == iqpack || "$MODE" == decode || "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]] || exit 2
unset STRATA_Q4_RESIDUAL STRATA_Q4_EXPORT_ROUTES
if [[ "$MODE" == cache ]]; then
  export STRATA_Q4_EXPORT_ROUTES=1
fi
[[ "$BUDGET" =~ ^[1-9][0-9]{0,3}$ ]] && (( BUDGET <= 2048 )) || { echo "cache must be 1..2048 MiB" >&2; exit 2; }
if [[ "$MODE" == cache ]] && (( BUDGET < 64 )); then
  echo "cache replay requires at least 64 MiB" >&2
  exit 2
fi
if [[ "$MODE" == batch || "$MODE" == shared || "$MODE" == direct || "$MODE" == decay || "$MODE" == planes || "$MODE" == hcplanes || "$MODE" == sharedplanes || "$MODE" == kpack || "$MODE" == qsapack || "$MODE" == iqpack || "$MODE" == decode || "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]] && (( BUDGET < 327 )); then
  echo "batch cache needs at least 327 MiB for IQ2_M" >&2
  exit 2
fi
if [[ "$MODE" == sweep ]] && (( BUDGET < 359 )); then
  echo "sweep needs at least 359 MiB for two budgets" >&2
  exit 2
fi
test -r "$MODEL"
mapfile -t IDS < "$REF/tokens.ids"
test "${#IDS[@]}" -eq 128
if [[ "$MODE" == decode || "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]]; then
  IDS=("${IDS[@]:0:32}")
else
  test "$(stat -c %s "$REF/llama.f32")" -eq $((128*248320*4))
fi
LIB=$(find "$LLAMA/build" -name libggml-base.so -print -quit)
test -n "$LIB"
LIBDIR=$(dirname "$LIB")
mkdir -p benchmarks/qwen4
RUN=$(mktemp -d benchmarks/qwen4/cuda-$MODE-profile.XXXXXX)
echo "RESULT_DIR=$RUN"
printf '%s\n' "${IDS[@]}" > "$RUN/tokens.ids"
{
  echo "model=$MODEL"
  echo "reference=$REF"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "gpu_gdn_layers=30 gpu_gdn_mode=FULL expert_budget_mib=$BUDGET"
  echo "head_threads=8 trunk_threads=8 weight_access=BORROW graph_pool=EPHEMERAL trace=0"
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
unset STRATA_Q4_PAIRED_CPU_OUTPUT STRATA_Q4_PAIRED_GDN_OUTPUT STRATA_Q4_PAIRED_STAGING_OUTPUT STRATA_Q4_SERIAL_HEAD_OUTPUT STRATA_Q4_COPY_WEIGHTS_OUTPUT STRATA_Q4_SERIAL_TRUNK_OUTPUT STRATA_Q4_EPHEMERAL_GRAPH_OUTPUT STRATA_Q4_GREEDY_TOKENS STRATA_Q4_PAIRED_HEAD_OUTPUT STRATA_Q4_PAIRED_HC_OUTPUT STRATA_Q4_PAIRED_QSA_OUTPUT STRATA_Q4_PAIRED_MOE_OUTPUT STRATA_Q4_PAIRED_ROUTER_OUTPUT
export LD_LIBRARY_PATH="$LIBDIR:${LD_LIBRARY_PATH:-}"
export STRATA_Q4_TRACE=0 STRATA_Q4_PROFILE=1 STRATA_Q4_HC_PRECISION=Q8
export STRATA_Q4_HEAD_THREADS=8 STRATA_Q4_TRUNK_THREADS=8 STRATA_Q4_WEIGHT_ACCESS=BORROW STRATA_Q4_GRAPH_POOL=0
export STRATA_Q4_CUDA_GDN_LAYERS=30 STRATA_Q4_CUDA_GDN_MODE=FULL
export STRATA_Q4_EXPERT_CACHE_MIB="$BUDGET"
if [[ "$MODE" != router ]]; then
  g++ -std=c++17 -O3 -march=native -pthread -DSTRATA_Q4_LLAMA_DOT \
    -Iinclude -I"$LLAMA/ggml/include" tests/test_qwen4_residual.cpp \
    -L"$LIBDIR" -lggml-cpu -lggml-base -o "$RUN/test-residual"
  "$RUN/test-residual" | tee "$RUN/cpu.log"
  if [[ "$MODE" == shadow ]]; then
    export STRATA_Q4_SHADOW_WORKERS=${STRATA_Q4_SHADOW_WORKERS:-5}
    [[ "$STRATA_Q4_SHADOW_WORKERS" =~ ^[1-8]$ ]] || { echo "expected 1..8 workers" >&2; exit 2; }
    g++ -std=c++17 -O3 -march=native -pthread -DSTRATA_Q4_LLAMA_DOT \
      -Iinclude -I"$LLAMA/ggml/include" tests/test_qwen4_miss_shadow.cpp \
      -L"$LIBDIR" -lggml-cpu -lggml-base -o "$RUN/test-miss"
    "$RUN/test-miss" | tee -a "$RUN/cpu.log"
    export STRATA_Q4_RESIDUAL=SHADOW STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == decode || "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]]; then
    export STRATA_Q4_GREEDY_TOKENS=96 STRATA_Q4_RESIDUAL="${MODE^^}" STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == iqpack ]]; then
    export STRATA_Q4_RESIDUAL=IQPACK STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == qsapack ]]; then
    export STRATA_Q4_RESIDUAL=QSAPACK STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == kpack ]]; then
    export STRATA_Q4_RESIDUAL=KPACK STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == sharedplanes ]]; then
    export STRATA_Q4_RESIDUAL=SHAREDPLANES STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == hcplanes ]]; then
    export STRATA_Q4_RESIDUAL=HCPLANES STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == planes ]]; then
    export STRATA_Q4_RESIDUAL=PLANES STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == decay ]]; then
    export STRATA_Q4_RESIDUAL=DECAY STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == direct ]]; then
    export STRATA_Q4_RESIDUAL=DIRECT STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == shared ]]; then
    export STRATA_Q4_RESIDUAL=SHARED STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == batch ]]; then
    export STRATA_Q4_RESIDUAL=BATCH STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == grouped || "$MODE" == cache ]]; then
    export STRATA_Q4_RESIDUAL=GROUPED STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == overlap ]]; then
    export STRATA_Q4_RESIDUAL=OVERLAP STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == pin ]]; then
    export STRATA_Q4_RESIDUAL=PIN STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  elif [[ "$MODE" == moe ]]; then
    export STRATA_Q4_RESIDUAL=MOE STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/control.f32"
  else
    export STRATA_Q4_RESIDUAL=ABBA STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/graph.f32"
  fi
  # Sample both arms identically. Unsupported telemetry must not fail the bench.
  if [[ "$MODE" == iqpack || "$MODE" == decode || "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]]; then
    stop_gpu_samples() {
      kill "$gpu_sampler" 2>/dev/null || true
      wait "$gpu_sampler" 2>/dev/null || true
    }
    nvidia-smi --query-gpu=timestamp,index,pstate,clocks.current.sm,clocks.current.memory,temperature.gpu,memory.free \
      --format=csv,noheader,nounits --loop=2 >"$RUN/gpu.csv" 2>"$RUN/gpu.err" &
    gpu_sampler=$!
    trap stop_gpu_samples EXIT
  fi
  "$RUN/forward" "$MODEL" "$RUN/native.f32" "${IDS[@]}" 2>&1 | tee "$RUN/forward.log"
  if [[ "$MODE" == iqpack || "$MODE" == decode || "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]]; then
    stop_gpu_samples
    trap - EXIT
  fi
  if [[ "$MODE" == decode || "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]]; then
    python3 tools/qwen4_summarize_decode.py "$RUN" "$MODEL" "$MODE" | tee "$RUN/summary.log"
  else
    python3 tools/qwen4_summarize_residual.py "$RUN" "${MODE/cache/grouped}" | tee "$RUN/summary.log"
    python3 tools/qwen4_compare_logits.py "$RUN/native.f32" "$REF/llama.f32" --tokens 128 > "$RUN/llama-parity.log"
    tail -1 "$RUN/llama-parity.log" | tee -a "$RUN/summary.log"
  fi
  if [[ "$MODE" == cache ]]; then
    python3 tools/qwen4_cache_replay.py "$RUN/native.f32.routes" --verify "$RUN/forward.log" \
      --budgets "$BUDGET" 768 1024 1280 --json "$RUN/cache.json" | tee "$RUN/cache.log" | tee -a "$RUN/summary.log"
  fi
  if [[ "$MODE" == iqpack || "$MODE" == decode || "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]]; then
    {
      echo "GPU_SAMPLE timestamp,index,pstate,sm_MHz,memory_MHz,temp_C,free_MiB"
      if [[ -s "$RUN/gpu.csv" ]]; then
        sed 's/^/GPU_SAMPLE /' "$RUN/gpu.csv"
      else
        echo "GPU_SAMPLE unavailable"
      fi
    } | tee -a "$RUN/summary.log"
  fi
  echo "RESULT_DIR=$RUN" | tee -a "$RUN/summary.log"
  if [[ "$MODE" == singlecopy || "$MODE" == sweep || "$MODE" == wave3 || "$MODE" == top1 || "$MODE" == gdnreg ]]; then
    if [[ -n "${6:-}" ]]; then
      for item in tokens.ids native.f32.generated.ids native.f32.routes; do
        if cmp -s -- "$6/$item" "$RUN/$item"; then
          echo "PREVIOUS_RUN $item=identical" | tee -a "$RUN/summary.log"
        else
          echo "PREVIOUS_RUN $item=different_or_unavailable" | tee -a "$RUN/summary.log"
        fi
      done
    fi
    if tar -czf "$RUN/results.tar.gz" -C "$RUN" summary.log forward.log native.f32.routes prompt.txt continuation.txt; then
      echo "RESULT_ARCHIVE=$RUN/results.tar.gz"
    else
      echo "Archive unavailable. Individual files remain in $RUN." >&2
    fi
  fi
  exit 0
fi
export STRATA_Q4_PAIRED_ROUTER_OUTPUT="$RUN/serial-router.f32"
"$RUN/forward" "$MODEL" "$RUN/parallel-router.f32" "${IDS[@]}" 2>&1 | tee "$RUN/forward.log"
python3 tools/qwen4_compare_logits.py "$RUN/parallel-router.f32" "$RUN/serial-router.f32" --tokens 128 > "$RUN/router-parity.log"
python3 tools/qwen4_compare_logits.py "$RUN/parallel-router.f32" "$REF/llama.f32" --tokens 128 > "$RUN/llama-parity.log"
{
  grep -E '^FORWARD_RUN_BEGIN|^HEAD_DEVICE=|^TRUNK_HC_DEVICE=|^QSA_DEVICE=|^MOE_DEVICE=|^CUDA_ROUTER_MODE=|^CUDA_ROUTER_SELF_TEST|^CUDA_MOE_RESIDENT|^CUDA_MOE_TOTAL|^CUDA_QSA_RESIDENT|^CUDA_HC_ARENA|^CUDA_HC_RESIDENT|^CUDA_HEAD_RESIDENT|^CUDA_MEMORY|^CUDA_EXPERT_TOTAL|^PROFILE' "$RUN/forward.log"
  python3 - "$RUN" <<'PY'
import re,sys,math
from pathlib import Path
run=Path(sys.argv[1])
log=(run/'forward.log').read_text()
assert re.findall(r'^HEAD_DEVICE=(\w+)$',log,re.M)==['CUDA','CUDA']
assert re.findall(r'^TRUNK_HC_DEVICE=(\w+)$',log,re.M)==['CUDA','CUDA']
assert re.findall(r'^QSA_DEVICE=(\w+)$',log,re.M)==['CUDA_SHORT_DENSE','CUDA_SHORT_DENSE']
assert re.findall(r'^MOE_DEVICE=(\w+)$',log,re.M)==['CUDA_RESIDENT','CUDA_RESIDENT']
assert re.findall(r'^CUDA_ROUTER_MODE=(\w+)$',log,re.M)==['SERIAL','WARP_PARALLEL']
assert re.findall(r'^CUDA_ROUTER_SELF_TEST bit_exact=(\d+/\d+)$',log,re.M)==['6/6']
assert re.findall(r'^CUDA_MOE_TOTAL calls=(\d+)',log,re.M)==['5120','5120']
assert re.findall(r'^CUDA_GDN_LAYERS=(\d+)/30',log,re.M)==['30','30']
for name in ('router','llama'):
    rows=re.findall(r'^STEP (\d+) .*?top1=(True|False) top10=(\d+)/10 max_abs=(\S+) rmse=(\S+) cosine=(\S+) KL\(ref\|\|native\)=(\S+)$',(run/f'{name}-parity.log').read_text(),re.M)
    assert [int(r[0]) for r in rows]==list(range(128))
    assert all(math.isfinite(float(x)) for r in rows for x in r[3:])
    print(f"ROUTER_COMPARE reference={name} top1={sum(r[1]=='True' for r in rows)}/128 top10={sum(int(r[2]) for r in rows)}/1280 max_abs={max(float(r[3]) for r in rows):.9g} mean_rmse={sum(float(r[4]) for r in rows)/128:.9g} mean_kl={sum(float(r[6]) for r in rows)/128:.9g}")
import filecmp
exact=filecmp.cmp(run/'serial-router.f32',run/'parallel-router.f32',shallow=False)
print(f"ROUTER_FULL_LOGITS_BIT_EXACT={'PASS' if exact else 'FAIL'}")
print("ROUTER_DIAGNOSTIC_COMPLETE (fixed inputs, no free-generation qualification)")
if not exact: sys.exit(1)
PY
  echo "RESULT_DIR=$RUN"
} | tee "$RUN/summary.log"



