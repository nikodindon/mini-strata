#!/usr/bin/env bash
# Hybrid diagnostic, not a native GPU qualification or a speed benchmark.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=$(realpath "${1:?usage: bash tools/qwen4_probe_hybrid_gdn.sh MODEL LLAMA REF [GPU_GDN_LAYERS]}")
LLAMA=$(realpath "${2:?missing llama checkout}")
REF=$(realpath "${3:?missing reference directory}")
LAYERS=${4:-30}
MODE=${STRATA_Q4_CUDA_GDN_MODE:-FULL}
case "$MODE" in FULL|STATE_ONLY|PROJECTIONS_ONLY) ;; *) echo "invalid GPU GDN mode" >&2; exit 2;; esac
export STRATA_Q4_HC_PRECISION=Q8 STRATA_Q4_CUDA_GDN_MODE="$MODE"
unset STRATA_Q4_PAIRED_CPU_OUTPUT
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
if [[ "$MODE" == STATE_ONLY ]]; then
  RUN=$(mktemp -d benchmarks/qwen4/state-only-gdn.XXXXXX)
elif [[ "$MODE" == PROJECTIONS_ONLY ]]; then
  RUN=$(mktemp -d benchmarks/qwen4/projection-only-gdn.XXXXXX)
else
  RUN=$(mktemp -d benchmarks/qwen4/hybrid-gdn.XXXXXX)
fi
echo "RESULT_DIR=$RUN"
cp "$REF/tokens.ids" "$RUN/tokens.ids"
{
  echo "model=$MODEL"
  echo "reference=$REF"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "gpu_gdn_layers=$LAYERS"
  echo "gpu_gdn_mode=$MODE"
  echo "hc_precision=$STRATA_Q4_HC_PRECISION"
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

python3 tools/qwen4_summarize_hybrid_gdn.py "$RUN" "$REF" | tee "$RUN/summary.log"
if [[ "$MODE" != FULL ]]; then
  python3 tools/qwen4_locate_hybrid_drift.py "$RUN" "$REF" | tee "$RUN/early-drift.log"
fi
echo "RESULT_DIR=$RUN"
