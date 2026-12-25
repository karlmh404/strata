#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build
if ! grep -qw avx2 /proc/cpuinfo; then
    echo "This comparison requires AVX2 on Linux." >&2
    exit 2
fi
python3 - <<'PY'
from pathlib import Path

src = Path("models/llama2.c/run.c").read_text()
call = "matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);"
if src.count(call) != 1:
    raise SystemExit("Unexpected upstream classifier. Check your llama2.c revision.")
# All projections run outside forward(), including both FP32 baselines.
Path("build/strata_hidden.c").write_text(src.replace(call, "/* classifier deferred */"))
PY
gcc -O3 -mavx2 -std=gnu11 -ffp-contract=off -fno-fast-math \
    -I build -I models/llama2.c benchmarks/real/compare.c \
    -o build/strata-compare -lm
./build/strata-compare "${1:-models/stories260K.bin}" "${2:-models/tok512.bin}"
