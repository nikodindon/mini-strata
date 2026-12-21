#!/usr/bin/env bash
# Paired HC F32 diagnostic. One resident model load; fresh CPU and hybrid state.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=$(realpath "${1:?usage: bash tools/qwen4_probe_hc_precision.sh MODEL LLAMA REF}")
LLAMA=$(realpath "${2:?missing llama checkout}")
REF=$(realpath "${3:?missing reference directory}")
LAYERS=30
test -r "$MODEL"
test -r "$REF/llama.f32"
test -r "$REF/llama.f32.trace"
mapfile -t IDS < "$REF/tokens.ids"
test "${#IDS[@]}" -eq 128
LIB=$(find "$LLAMA/build" -name libggml-base.so -print -quit)
test -n "$LIB"
LIBDIR=$(dirname "$LIB")
mkdir -p benchmarks/qwen4
RUN=$(mktemp -d benchmarks/qwen4/hc-f32-paired.XXXXXX)
echo "RESULT_DIR=$RUN"
mkdir "$RUN/cpu"
cp "$REF/tokens.ids" "$RUN/tokens.ids"
cp "$REF/tokens.ids" "$RUN/cpu/tokens.ids"
{
  echo "model=$MODEL"
  echo "reference=$REF"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "gpu_gdn_layers=$LAYERS"
  echo "hc_precision=BOTH_F32 (all trunk HC, output head unchanged)"
  df -h "$RUN"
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
export STRATA_Q4_HC_PRECISION=BOTH_F32 STRATA_Q4_CUDA_GDN_MODE=FULL
export STRATA_Q4_PAIRED_CPU_OUTPUT="$RUN/cpu/llama.f32"
"$RUN/forward" "$MODEL" "$RUN/hybrid.f32" "${IDS[@]}" 2>&1 | tee "$RUN/forward.log"
# Same-policy CPU is the reference for the hybrid numerical comparison.
python3 tools/qwen4_compare_logits.py "$RUN/hybrid.f32" "$RUN/cpu/llama.f32" \
  --tokens 128 | tee "$RUN/parity.log"
# Also quantify each policy's departure from the original llama.cpp logits.
python3 tools/qwen4_compare_logits.py "$RUN/cpu/llama.f32" "$REF/llama.f32" \
  --tokens 128 | tee "$RUN/cpu-vs-original.log"
python3 tools/qwen4_compare_logits.py "$RUN/hybrid.f32" "$REF/llama.f32" \
  --tokens 128 | tee "$RUN/hybrid-vs-original.log"
{
  python3 - "$RUN" <<'PY'
import math, re, sys
from pathlib import Path
run = Path(sys.argv[1])
for label, name in [
    ("HYBRID F32 HC vs CPU F32 HC", "parity.log"),
    ("CPU F32 HC vs ORIGINAL LLAMA Q8 HC", "cpu-vs-original.log"),
    ("HYBRID F32 HC vs ORIGINAL LLAMA Q8 HC", "hybrid-vs-original.log"),
]:
    rows = re.findall(r"^STEP (\d+) .*?top1=(True|False) top10=(\d+)/10 .*?cosine=(\S+) KL\(ref\|\|native\)=(\S+)$",
                      (run/name).read_text(), re.M)
    if [int(r[0]) for r in rows] != list(range(128)):
        raise SystemExit(f"incomplete comparison: {name}")
    kl = [float(r[4]) for r in rows]
    cos = [float(r[3]) for r in rows]
    if not all(math.isfinite(x) for x in kl+cos):
        raise SystemExit(f"nonfinite metrics: {name}")
    print(label)
    print(f"TOP1={sum(r[1]=='True' for r in rows)}/128 TOP10={sum(int(r[2]) for r in rows)}/1280 "
          f"MEAN_KL={sum(kl)/128:.8g} MAX_KL={max(kl):.8g} MIN_COSINE={min(cos):.8g}")
log = (run/"forward.log").read_text()
chunks = re.findall(r"FORWARD_RUN_BEGIN ([^\n]+)\n(.*?)FORWARD_RUN_END", log, re.S)
if len(chunks) != 2:
    raise SystemExit("missing paired runs")
for title, chunk in chunks:
    tokens = re.findall(r"^TOKEN pos=(\d+) .*? seconds=(\S+)$", chunk, re.M)
    if [int(p) for p,_ in tokens] != list(range(128)):
        raise SystemExit("missing timing samples")
    seconds = sum(float(t) for _,t in tokens)
    if not math.isfinite(seconds) or seconds<=0:
        raise SystemExit("invalid timing sum")
    print(f"{title} FORWARD_SECONDS={seconds:.6g} TOKENS_PER_SECOND={128/seconds:.6g}")
PY
  echo "===== SAME POLICY RESIDUAL AND ROUTER COMPARISON ====="
  python3 tools/qwen4_summarize_hybrid_gdn.py "$RUN" "$RUN/cpu"
} | tee "$RUN/summary.log"
echo "RESULT_DIR=$RUN"
