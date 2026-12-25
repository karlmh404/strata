#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $# != 1 || ! -f $1 ]]; then
    echo "Usage: $0 results/release-trace.<suffix>" >&2
    exit 2
fi
if ! grep -qw avx2 /proc/cpuinfo; then
    echo "Requires AVX2" >&2
    exit 2
fi
mkdir -p build
sha256sum "$1" benchmarks/release/packed.c
for group in 16 32 64; do
    gcc -O3 -mavx2 -std=gnu11 -Wall -Wextra -Werror \
        -ffp-contract=off -fno-fast-math -DSTRATA_GROUP="$group" \
        benchmarks/release/packed.c -o "build/strata-packed-g$group" -lm
    "./build/strata-packed-g$group" --self-test
    "./build/strata-packed-g$group" "$1"
done
