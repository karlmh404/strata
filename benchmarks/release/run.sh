#!/usr/bin/env bash
# Run the three-primitive feasibility milestone on an existing checkpoint.
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build results
if ! grep -qw avx2 /proc/cpuinfo; then
    echo "This experiment requires Linux AVX2." >&2
    exit 2
fi
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
python3 benchmarks/release/reasoning.py
gcc -O3 -mavx2 -std=gnu11 -Wall -Wextra -Werror \
    -ffp-contract=off -fno-fast-math benchmarks/release/packed.c \
    -o build/strata-packed -lm
./build/strata-packed --self-test
if [[ $# == 1 ]]; then
    trace=$1
elif [[ $# == 0 ]]; then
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
    trace=$(mktemp results/release-trace.XXXXXXXX)
    ./build/strata-trace models/stories110M.bin models/llama2.c/tokenizer.bin "$trace"
else
    echo "Usage: $0 [existing-trace]" >&2
    exit 2
fi
echo "Trace: $trace"
grep -m1 'model name' /proc/cpuinfo
gcc --version | sed -n '1p'
sha256sum "$trace" benchmarks/release/{packed.c,reasoning.py,run.sh} src/strata/necessity.py
./build/strata-packed "$trace"
