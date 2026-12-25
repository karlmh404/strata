#!/usr/bin/env bash
# Capture a dense reference trace and evaluate a reversible prefix codec.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build results
model="${1:-models/stories110M.bin}"
tokenizer="${2:-models/llama2.c/tokenizer.bin}"
python3 - <<'PY'
from pathlib import Path
src = Path("models/llama2.c/run.c").read_text()
call = "matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);"
if src.count(call) != 1:
    raise SystemExit("Unexpected upstream classifier")
Path("build/strata_hidden.c").write_text(src.replace(call, "/* classifier deferred */"))
PY
gcc -O3 -mavx2 -std=gnu11 -ffp-contract=off -fno-fast-math \
    -I build -I models/llama2.c benchmarks/research/trace.c \
    -o build/strata-trace -lm
trace=$(mktemp results/progressive.XXXXXXXX)
echo "Trace: $trace"
./build/strata-trace "$model" "$tokenizer" "$trace"
OPENBLAS_NUM_THREADS=2 python3 benchmarks/research/progressive.py "$trace"
