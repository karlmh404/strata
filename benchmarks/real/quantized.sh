#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build results
model="${1:-models/stories42M.bin}"
tokenizer="${2:-models/llama2.c/tokenizer.bin}"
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
# All projections run outside forward().
Path("build/strata_hidden.c").write_text(src.replace(call, "/* classifier deferred */"))
PY
gcc -O3 -mavx2 -std=gnu11 -ffp-contract=off -fno-fast-math \
    -I build -I models/llama2.c benchmarks/real/quantized.c \
    -o build/strata-quantized -lm
log=$(mktemp results/quantized.XXXXXXXX)
echo "Run log: $log"
{
    grep -m1 'model name' /proc/cpuinfo
    gcc --version | sed -n '1p'
    sha256sum "$model" "$tokenizer" models/llama2.c/run.c \
        benchmarks/real/{projection.c,compare.c,screen.h,tiled.h,quantized.c,quantized.sh}
    ./build/strata-quantized "$model" "$tokenizer"
} 2>&1 | tee "$log"
