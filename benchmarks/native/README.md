# Native projection benchmark

Compares dense int16 output projection against certified
candidate elimination using an int8 coarse representation.

Both paths use native CPU vectorization when AVX2 is available.

The benchmark includes coarse projection, residual bounds,
candidate filtering and exact refinement in its measured time.

Initialization is excluded. Two warmup queries are used,
and execution order alternates to reduce systematic bias.

The SIMD implementation is restricted to the synthetic input
domain documented in the source.

## Build

    g++ -O3 -march=native -std=c++17 \
        benchmarks/native/projection.cpp \
        -o build/strata-bench

## Run

    ./build/strata-bench 32768 1536 64 6

Arguments are vocabulary size, hidden dimension, query count
and quantization shift.

A speedup above 1.0 indicates improvement over the native
integer reference. Candidate elimination alone does not
establish a performance improvement.

This experiment does not yet represent floating-point LLM
inference or end-to-end generation.

## Certification strategies

Two strategies are available:

    ./build/strata-bench 32768 1536 64 6 grouped
    ./build/strata-bench 32768 1536 64 6 staged

The staged strategy evaluates an exact incumbent before
applying global and grouped residual bounds.

For a larger synthetic experiment:

    ./build/strata-bench 151936 1536 32 6 staged

The larger configuration matches the output projection
dimensions of Qwen2.5-1.5B, but does not use its weights.
