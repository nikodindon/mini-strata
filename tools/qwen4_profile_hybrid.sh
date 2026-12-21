#!/usr/bin/env bash
# Paired optimized CPU vs SM75 GDN. Diagnostic fixed tokens; not free generation.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=$(realpath "${1:?usage: bash tools/qwen4_profile_hybrid.sh MODEL LLAMA REF [GPU_GDN_LAYERS]}")
LLAMA=$(realpath "${2:?missing llama checkout}")
REF=$(realpath "${3:?missing reference directory}")
LAYERS=${4:-30}
MODE=${STRATA_Q4_CUDA_GDN_MODE:-FULL}
case "$MODE" in FULL|STATE_ONLY|PROJECTIONS_ONLY) ;; *) echo "invalid GPU GDN mode" >&2; exit 2;; esac
[[ "$LAYERS" =~ ^([1-9]|[12][0-9]|30)$ ]] || { echo "GPU layer count must be 1..30" >&2; exit 2; }
test -r "$MODEL"
mapfile -t IDS < "$REF/tokens.ids"
test "${#IDS[@]}" -eq 128
test "$(stat -c %s "$REF/llama.f32")" -eq $((128*248320*4))
LIB=$(find "$LLAMA/build" -name libggml-base.so -print -quit)
test -n "$LIB"
LIBDIR=$(dirname "$LIB")
mkdir -p benchmarks/qwen4
RUN=$(mktemp -d benchmarks/qwen4/optimized-hybrid.XXXXXX)
echo "RESULT_DIR=$RUN"
cp "$REF/tokens.ids" "$RUN/tokens.ids"
{
  echo "model=$MODEL"
  echo "reference=$REF"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "gpu_gdn_layers=$LAYERS gpu_gdn_mode=$MODE"
  echo "head_threads=6 trunk_threads=6 weight_access=BORROW graph_pool=EPHEMERAL trace=0"
  free -h
  nvidia-smi
} | tee "$RUN/config.log"
g++ -std=c++17 -O3 -march=native -Wall -Wextra -pthread \
  -DSTRATA_Q4_LLAMA_DOT -DSTRATA_Q4_LLAMA_HC_GRAPH \
  -DSTRATA_Q4_LLAMA_STATE_GRAPH -DSTRATA_Q4_LLAMA_MOE_GRAPH \
  -DSTRATA_Q4_LLAMA_QSA_GRAPH -DSTRATA_Q4_CUDA_GDN_CHAIN \
  -Iinclude -I"$LLAMA/ggml/include" \
  -c tools/qwen4_forward_probe.cpp -o "$RUN/forward.o"
nvcc -std=c++17 -O3 -arch=sm_75 -Iinclude \
  -c tools/qwen4_cuda_gdn_bridge.cu -o "$RUN/gdn.o"
nvcc -arch=sm_75 -Xcompiler -pthread "$RUN/forward.o" "$RUN/gdn.o" \
  -L"$LIBDIR" -lggml-cpu -lggml-base -o "$RUN/forward"
unset STRATA_Q4_SERIAL_HEAD_OUTPUT STRATA_Q4_COPY_WEIGHTS_OUTPUT STRATA_Q4_SERIAL_TRUNK_OUTPUT STRATA_Q4_EPHEMERAL_GRAPH_OUTPUT
export LD_LIBRARY_PATH="$LIBDIR:${LD_LIBRARY_PATH:-}"
export STRATA_Q4_TRACE=0 STRATA_Q4_PROFILE=1 STRATA_Q4_HC_PRECISION=Q8
export STRATA_Q4_HEAD_THREADS=6 STRATA_Q4_TRUNK_THREADS=6 STRATA_Q4_WEIGHT_ACCESS=BORROW STRATA_Q4_GRAPH_POOL=0
export STRATA_Q4_CUDA_GDN_LAYERS="$LAYERS" STRATA_Q4_CUDA_GDN_MODE="$MODE"
export STRATA_Q4_PAIRED_CPU_OUTPUT="$RUN/cpu.f32"
"$RUN/forward" "$MODEL" "$RUN/hybrid.f32" "${IDS[@]}" 2>&1 | tee "$RUN/forward.log"
{
  grep -E '^FORWARD_RUN_BEGIN|^HEAD_THREADS=|^TRUNK_THREADS=|^TRUNK_POOL_TOTAL|^WEIGHT_ACCESS|^GRAPH_POOL=|^CUDA_GDN_MODE=|^CUDA_GDN_LAYERS=|^CUDA_MEMORY|^PROFILE' "$RUN/forward.log"
  bytes=$((128*248320*4))
  test "$(stat -c %s "$RUN/cpu.f32")" -eq "$bytes"
  test "$(stat -c %s "$RUN/hybrid.f32")" -eq "$bytes"
  # Ensure the baseline didn't use CUDA and the hybrid actually did.
  test "$(grep -c '^CUDA_GDN_LAYERS=' "$RUN/forward.log")" -eq 2
  grep -q '^CUDA_GDN_LAYERS=0/30' "$RUN/forward.log"
  grep -q "^CUDA_GDN_LAYERS=$LAYERS/30" "$RUN/forward.log"
  if cmp -s "$RUN/cpu.f32" "$REF/llama.f32"; then echo "OPTIMIZED CPU VS LLAMA BIT EXACT: PASS"; else echo "OPTIMIZED CPU VS LLAMA BIT EXACT: FAIL"; exit 1; fi
  python3 tools/qwen4_compare_logits.py "$RUN/hybrid.f32" "$RUN/cpu.f32" --tokens 128 > "$RUN/parity.log"
  python3 - "$RUN/parity.log" <<'PY'
import re, sys, math
from pathlib import Path
lines = Path(sys.argv[1]).read_text().splitlines()
rows = []
for line in lines:
    if not line.startswith("STEP "):
        continue
    m = re.fullmatch(r"STEP (\d+) native=\d+ ref=\d+ top1=(True|False) top10=(\d+)/10 max_abs=\S+ rmse=\S+ cosine=(\S+) KL\(ref\|\|native\)=(\S+)", line)
    if not m:
        raise ValueError(f"unexpected parity row: {line}")
    pos, top1, top10, cos, kl = m.groups()
    rows.append((int(pos), top1 == "True", int(top10), float(cos), float(kl)))
if [r[0] for r in rows] != list(range(128)) or not all(0 <= r[2] <= 10 and math.isfinite(r[3]) and math.isfinite(r[4]) for r in rows):
    raise ValueError("invalid or incomplete logit coverage")
print(f"TOP1 {sum(r[1] for r in rows)}/128")
print(f"TOP10_OVERLAP {sum(r[2] for r in rows)}/1280")
peak = max(rows, key=lambda r:r[4])
print(f"MEAN_KL={sum(r[4] for r in rows)/128:.9g} MAX_KL={peak[4]:.9g} MAX_KL_POS={peak[0]}")
print(f"MIN_COSINE={min(r[3] for r in rows):.9g}")
print("TOP1_MISMATCH_POSITIONS", ",".join(str(r[0]) for r in rows if not r[1]))
print("HYBRID LOGIT DIAGNOSTIC COMPLETE (not a parity or generation quality certification)")
PY
  echo "RESULT_DIR=$RUN"
} | tee "$RUN/summary.log"
