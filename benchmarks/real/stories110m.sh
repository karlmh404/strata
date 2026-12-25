#!/usr/bin/env bash
# Run the projection comparison on the same pretrained 32k vocabulary.
set -euo pipefail
cd "$(dirname "$0")/../.."

mkdir -p models results
model=models/stories110M.bin
tokenizer=models/llama2.c/tokenizer.bin
url=https://huggingface.co/karpathy/tinyllamas/resolve/main/stories110M.bin
sha=515267168726a1ed1317a64a408492e6af3b67c1f71c5bd98c01d9d721803a24

sha256sum -c - <<'HASHES'
9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd  models/llama2.c/run.c
50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361  models/llama2.c/tokenizer.bin
HASHES

if [[ ! -e "$model" ]]; then
    echo "Downloading Stories110M (439 MB). A partial download can resume."
    curl --fail --location --silent --show-error --retry 3 --continue-at - \
        --output "$model.part" "$url"
    printf '%s  %s\n' "$sha" "$model.part" | sha256sum -c -
    mv -n -- "$model.part" "$model"
fi
printf '%s  %s\n' "$sha" "$model" | sha256sum -c -

log=$(mktemp results/stories110m.XXXXXXXX)
echo "Run log: $log"
{
    grep -m1 'model name' /proc/cpuinfo
    gcc --version | sed -n '1p'
    sha256sum "$model" "$tokenizer" models/llama2.c/run.c \
        benchmarks/real/{projection.c,compare.c,compare.sh,screen.h,tiled.h}
    bash benchmarks/real/quantized.sh "$model" "$tokenizer"
    if [[ "${STRATA_FULL_DECODE:-0}" == 1 ]]; then
        STRATA_PAIR_ONLY=1 bash benchmarks/real/compare.sh "$model" "$tokenizer"
    fi
} 2>&1 | tee "$log"
