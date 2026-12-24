#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

mkdir -p build

python - <<'PY'
from pathlib import Path

source = Path("models/llama2.c/run.c").read_text()

original = "matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);"

replacement = """
    if (!strata_skip_classifier) {
        double projection_start = strata_clock();

        matmul(s->logits, x, w->wcls, p->dim, p->vocab_size);

        dense_projection_time +=
            strata_clock() - projection_start;
    }
"""

if source.count(original) != 1:
    raise SystemExit("Unexpected upstream classifier implementation")

Path("build/strata_upstream.c").write_text(
    source.replace(original, replacement, 1)
)
PY

gcc -O2 -std=gnu11 \
    -fno-fast-math \
    -ffp-contract=off \
    -fno-tree-vectorize \
    -I build \
    -I models/llama2.c \
    benchmarks/real/generation.c \
    -o build/strata-generation \
    -lm
