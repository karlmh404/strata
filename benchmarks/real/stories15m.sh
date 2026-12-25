#!/usr/bin/env bash
# Run the two fast selectors on the same pretrained 32k vocabulary.
set -euo pipefail
cd "$(dirname "$0")/../.."

mkdir -p models results
model=models/stories15M.bin
tokenizer=models/llama2.c/tokenizer.bin
url=https://huggingface.co/karpathy/tinyllamas/resolve/main/stories15M.bin
sha=cd590644d963867a2b6e5a1107f51fad663c41d79c149fbecbbb1f95fa81f49a

sha256sum -c - <<'HASHES'
9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd  models/llama2.c/run.c
50a52ef822ee9e83de5ce9d0be0a025a773d019437f58b5ff9dcafb063ece361  models/llama2.c/tokenizer.bin
HASHES

if [[ ! -e "$model" ]]; then
    echo "Downloading Stories15M (60.8 MB). A partial download can resume."
    curl --fail --location --silent --show-error --retry 3 --continue-at - \
        --output "$model.part" "$url"
    printf '%s  %s\n' "$sha" "$model.part" | sha256sum -c -
    mv -n -- "$model.part" "$model"
fi
printf '%s  %s\n' "$sha" "$model" | sha256sum -c -

log=$(mktemp results/stories15m.XXXXXXXX)
echo "Run log: $log"
{
    grep -m1 'model name' /proc/cpuinfo
    gcc --version | sed -n '1p'
    sha256sum "$model" "$tokenizer" models/llama2.c/run.c \
        benchmarks/real/{projection.c,compare.c,compare.sh,screen.h,tiled.h}
    unset STRATA_AUDIT_ONLY
    STRATA_PAIR_ONLY=1 bash benchmarks/real/compare.sh "$model" "$tokenizer"
} 2>&1 | tee "$log"
