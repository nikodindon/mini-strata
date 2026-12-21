#!/usr/bin/env bash
# CPU-only paired profile: same immutable weights, fresh recurrent states.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=$(realpath "${1:?usage: bash tools/qwen4_profile_graph.sh MODEL LLAMA REF [THREADS] [TOKENS]}")
LLAMA=$(realpath "${2:?missing llama checkout}")
REF=$(realpath "${3:?missing reference directory}")
THREADS=${4:-6}
COUNT=${5:-32}
[[ "$THREADS" =~ ^([2-9]|[12][0-9]|3[012])$ ]] || { echo "threads must be 2..32" >&2; exit 2; }
[[ "$COUNT" =~ ^(32|64|128)$ ]] || { echo "tokens must be 32,64,128" >&2; exit 2; }
mapfile -t IDS < "$REF/tokens.ids"
test "${#IDS[@]}" -eq 128
test "$(stat -c %s "$REF/llama.f32")" -eq $((128*248320*4))
LIB=$(find "$LLAMA/build" -name libggml-base.so -print -quit)
test -n "$LIB"
LIBDIR=$(dirname "$LIB")
mkdir -p benchmarks/qwen4
RUN=$(mktemp -d benchmarks/qwen4/graph-profile.XXXXXX)
echo "RESULT_DIR=$RUN"
printf '%s\n' "${IDS[@]:0:COUNT}" > "$RUN/tokens.ids"
{
  echo "model=$MODEL"
  echo "reference=$REF"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "threads=$THREADS tokens=$COUNT"
  free -h
  lscpu
} > "$RUN/config.log"
g++ -std=c++17 -O3 -march=native -Wall -Wextra -pthread \
  -DSTRATA_Q4_LLAMA_DOT -DSTRATA_Q4_LLAMA_HC_GRAPH \
  -DSTRATA_Q4_LLAMA_STATE_GRAPH -DSTRATA_Q4_LLAMA_MOE_GRAPH \
  -DSTRATA_Q4_LLAMA_QSA_GRAPH -DSTRATA_Q4_PERSISTENT_GRAPH_POOL \
  -Iinclude -I"$LLAMA/ggml/include" tools/qwen4_forward_probe.cpp \
  -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" -lggml-cpu -lggml-base -o "$RUN/forward"
unset STRATA_Q4_PAIRED_CPU_OUTPUT STRATA_Q4_SERIAL_HEAD_OUTPUT STRATA_Q4_COPY_WEIGHTS_OUTPUT STRATA_Q4_SERIAL_TRUNK_OUTPUT
export LD_LIBRARY_PATH="$LIBDIR:${LD_LIBRARY_PATH:-}"
export STRATA_Q4_HC_PRECISION=Q8 STRATA_Q4_TRACE=0 STRATA_Q4_PROFILE=1
export STRATA_Q4_HEAD_THREADS=6 STRATA_Q4_WEIGHT_ACCESS=BORROW STRATA_Q4_TRUNK_THREADS="$THREADS" STRATA_Q4_GRAPH_POOL=1 STRATA_Q4_EPHEMERAL_GRAPH_OUTPUT="$RUN/ephemeral.f32"
"$RUN/forward" "$MODEL" "$RUN/persistent.f32" "${IDS[@]:0:COUNT}" 2>&1 | tee "$RUN/forward.log"
{
  grep -E '^FORWARD_RUN_BEGIN|^HEAD_THREADS=|^TRUNK_THREADS=|^TRUNK_POOL_TOTAL|^GRAPH_POOL|^WEIGHT_ACCESS|^PROFILE' "$RUN/forward.log"
  if awk '/^GRAPH_POOL_TOTAL / {
      split($2,a,"="); split($3,b,"=");
      n++; if(n==1)first=a[2]==0 && b[2]==0;
      if(n==2)second=a[2]>0
    } END {exit !(n==2 && first && second)}' "$RUN/forward.log"; then
    echo "GRAPH POOL COVERAGE: PASS"
  else
    echo "GRAPH POOL COVERAGE: FAIL"
    exit 1
  fi
  bytes=$((COUNT*248320*4))
  test "$(stat -c %s "$RUN/ephemeral.f32")" -eq "$bytes"
  test "$(stat -c %s "$RUN/persistent.f32")" -eq "$bytes"
  status=0
  if cmp -s "$RUN/ephemeral.f32" "$RUN/persistent.f32"; then echo "EPHEMERAL VS PERSISTENT BIT EXACT: PASS"; else echo "EPHEMERAL VS PERSISTENT BIT EXACT: FAIL"; status=1; fi
  if cmp -s -n "$bytes" "$RUN/ephemeral.f32" "$REF/llama.f32"; then echo "EPHEMERAL VS LLAMA PREFIX BIT EXACT: PASS"; else echo "EPHEMERAL VS LLAMA PREFIX BIT EXACT: FAIL"; status=1; fi
  if cmp -s -n "$bytes" "$RUN/persistent.f32" "$REF/llama.f32"; then echo "PERSISTENT VS LLAMA PREFIX BIT EXACT: PASS"; else echo "PERSISTENT VS LLAMA PREFIX BIT EXACT: FAIL"; status=1; fi
  echo "RESULT_DIR=$RUN"
  exit "$status"
} | tee "$RUN/summary.log"
