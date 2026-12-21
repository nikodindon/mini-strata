#!/usr/bin/env bash
# Real-model CPU reference gate. Run the two resident processes sequentially.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
MODEL=${1:?usage: bash tools/qwen4_qualify_cpu.sh MODEL LLAMA_CHECKOUT [--text128]}
LLAMA=${2:?usage: bash tools/qwen4_qualify_cpu.sh MODEL LLAMA_CHECKOUT [--text128]}
MODEL=$(realpath "$MODEL")
LLAMA=$(realpath "$LLAMA")
test -r "$MODEL"
LIB=$(find "$LLAMA/build" -name libggml-base.so -print -quit)
LLIB=$(find "$LLAMA/build" -name libllama.so -print -quit)
test -n "$LIB"
test -n "$LLIB"
LIBDIR=$(dirname "$LIB")
LLIBDIR=$(dirname "$LLIB")

MODE=${3:-}
if (( $# > 3 )) || [[ -n "$MODE" && "$MODE" != "--text128" ]]; then
  echo "usage: bash tools/qwen4_qualify_cpu.sh MODEL LLAMA_CHECKOUT [--text128]" >&2
  exit 2
fi
mkdir -p benchmarks/qwen4
if [[ "$MODE" == "--text128" ]]; then
  RUN=$(mktemp -d benchmarks/qwen4/text128.XXXXXX)
else
  RUN=$(mktemp -d benchmarks/qwen4/qualify32.XXXXXX)
fi
echo "RUN=$RUN"
# Fixed IDs: known three-token prefix, repeated tokens, high IDs, PLE EOS,
# and enough positions to cross multiple 4-token boundaries.
IDS=(
  42 17 1024 42 0 17 1024 1024
  248319 248318 248317 42 248044 17 42 1024
  0 1 2 3 4 5 6 7
  12345 54321 100000 200000 42 17 1024 42
)
if [[ "$MODE" == "--text128" ]]; then
  python3 - "$MODEL" "$RUN" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from strata_tokenizer import Tokenizer

model, run = sys.argv[1], Path(sys.argv[2])
prompt = """Create a small Python module for a local weather station. It reads a CSV file with timestamps, temperatures, and humidity measurements. Reject missing or malformed rows, calculate the average temperature per day, and return a dictionary sorted by date.

Voici les contraintes : aucune dépendance externe, des messages d'erreur clairs, un test unitaire pour les données invalides et un exemple d'utilisation. La fonction ne doit jamais modifier le fichier original.

Example:
def summarize(rows):
    results = {}
    for row in rows:
        day = row['timestamp'][:10]
        results.setdefault(day, []).append(float(row['temperature']))
    return results

Explain how you would test empty input, negative temperatures, duplicate timestamps, and a file with Unicode characters. 日本語のコメントも扱えるようにしてください。
"""
tok = Tokenizer.from_gguf(model)
ids = tok.encode(prompt, parse_special=False)
if len(ids) < 128:
    raise SystemExit(f"Text fixture too short: {len(ids)} tokens")
(run / "prompt.txt").write_text(prompt, encoding="utf-8")
(run / "tokens.ids").write_text("".join(f"{i}\n" for i in ids[:128]))
print(f"TEXT PREFIX: 128 of {len(ids)} tokens")
PY
  mapfile -t IDS < "$RUN/tokens.ids"
fi
N=${#IDS[@]}
printf '%s\n' "${IDS[@]}" > "$RUN/tokens.ids"
{
  echo "model=$MODEL"
  echo "mini_strata=$(git rev-parse HEAD)"
  echo "llama=$(git -C "$LLAMA" rev-parse HEAD)"
  echo "tokens=$N"
  free -h
} | tee "$RUN/config.log"

g++ -std=c++17 -O3 -march=native -Wall -Wextra \
  -DSTRATA_Q4_LLAMA_DOT -DSTRATA_Q4_LLAMA_HC_GRAPH \
  -DSTRATA_Q4_LLAMA_STATE_GRAPH -DSTRATA_Q4_LLAMA_MOE_GRAPH \
  -DSTRATA_Q4_LLAMA_QSA_GRAPH \
  -Iinclude -I"$LLAMA/ggml/include" tools/qwen4_forward_probe.cpp \
  -L"$LIBDIR" -Wl,-rpath,"$LIBDIR" -lggml-cpu -lggml-base \
  -o "$RUN/forward"
g++ -std=c++17 -O2 -Wall -Wextra -Wno-deprecated-declarations \
  -I"$LLAMA/include" -I"$LLAMA/ggml/include" tools/qwen4_llama_logits.cpp \
  -L"$LLIBDIR" -L"$LIBDIR" -Wl,-rpath,"$LLIBDIR:$LIBDIR" \
  -lllama -lggml -lggml-base -o "$RUN/oracle"

export STRATA_Q4_TRACE=1
"$RUN/oracle" "$MODEL" "$RUN/llama.f32" "${IDS[@]}" 2>&1 | tee "$RUN/oracle.log"
"$RUN/forward" "$MODEL" "$RUN/native.f32" "${IDS[@]}" 2>&1 | tee "$RUN/forward.log"

python3 tools/qwen4_compare_logits.py "$RUN/native.f32" "$RUN/llama.f32" \
  --tokens "$N" | tee "$RUN/parity.log"

status=0
if cmp -s "$RUN/native.f32" "$RUN/llama.f32"; then
  echo "FULL LOGITS BIT EXACT: PASS" | tee -a "$RUN/parity.log"
else
  echo "FULL LOGITS BIT EXACT: FAIL" | tee -a "$RUN/parity.log"
  status=1
fi

if python3 - "$RUN" "$N" <<'PY' | tee "$RUN/residual-gate.log"
import sys
from pathlib import Path
sys.path.insert(0, "tools")
from qwen4_compare_trace import read_trace

run = Path(sys.argv[1])
n = int(sys.argv[2])
native = read_trace(run / "native.f32.trace")
ref = read_trace(run / "llama.f32.trace")
passed = 0
for pos in range(n):
    for layer in range(40):
        key = (pos, f"l_last-{layer}")
        a, b = native.get(key, []), ref.get(key, [])
        if len(a) == len(b) == 1 and len(a[0]) == len(b[0]) == 8192 and a[0].tobytes() == b[0].tobytes():
            passed += 1
        else:
            print(f"RESIDUAL MISMATCH step={pos} layer={layer}")
print(f"RESIDUAL BIT EXACT: {passed}/{n*40}")
sys.exit(0 if passed == n*40 else 1)
PY
then
  :
else
  status=1
fi

# Detailed diagnostics on failure, without treating approximate equality as pass.
if (( status != 0 )); then
  python3 tools/qwen4_compare_trace.py "$RUN/native.f32.trace" "$RUN/llama.f32.trace" \
    > "$RUN/trace-parity.log" || true
fi
echo "RESULT_DIR=$RUN"
if (( status == 0 )); then
  echo "QWEN4 CPU ${N}-TOKEN REFERENCE GATE: PASS"
else
  echo "QWEN4 CPU ${N}-TOKEN REFERENCE GATE: FAIL"
fi
exit "$status"
