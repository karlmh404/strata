#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p build
flags=(-O3 -std=gnu11 -Wall -Wextra -Werror)
gcc "${flags[@]}" -Isrc/strata/native src/strata/native/necessity.c \
    benchmarks/release/native_reasoning.c -o build/strata-native-reasoning
gcc "${flags[@]}" -fPIC -shared src/strata/native/necessity.c \
    -o build/libstrata-necessity.so
./build/strata-native-reasoning
python3 benchmarks/release/model_probe.py --self-test
