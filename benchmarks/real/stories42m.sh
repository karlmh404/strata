#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

mkdir -p models results

model=models/stories42M.bin
tokenizer=models/llama2.c/tokenizer.bin
url=https://huggingface.co/karpathy/tinyllamas/resolve/main/stories42M.bin

sha256sum -c - <<'HASHES'
9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd  models/llama2.c/run.c
50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361  models/llama2.c/tokenizer.bin
HASHES

if [[ ! -f "$model" ]]; then
    echo "Downloading Stories42M"
    curl -fL --retry 3 -C - \
        -o "$model.part" "$url"
    mv "$model.part" "$model"
fi

python - "$model" <<'PY'
import struct
import sys

with open(sys.argv[1], "rb") as f:
    dim, hidden, layers, heads, kv, vocab, seq = struct.unpack(
        "<7i", f.read(28)
    )

print("Model dimensions:", dim)
print("Hidden dimensions:", hidden)
print("Layers:", layers)
print("Vocabulary:", abs(vocab))
print("Context length:", seq)

assert abs(vocab) == 32000
assert dim == 512
PY

log=$(mktemp results/stories42m.XXXXXXXX)

echo "Run log: $log"

{
    grep -m1 'model name' /proc/cpuinfo
    gcc --version | sed -n '1p'

    sha256sum "$model" "$tokenizer" \
        models/llama2.c/run.c \
        benchmarks/real/{projection.c,compare.c,compare.sh,screen.h,tiled.h}

    unset STRATA_AUDIT_ONLY

    STRATA_PAIR_ONLY=1 \
        bash benchmarks/real/compare.sh "$model" "$tokenizer"

} 2>&1 | tee "$log"
