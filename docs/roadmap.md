# Strata development roadmap

Strata is an experimental inference primitive for certified greedy output
projection. The goal is to preserve the reference classifier's selected
token while reducing projection latency. It does not reduce the number
of generated tokens.

## Current implementation

The integer reference and FP32 experiments support conservative score
intervals. The tiled AVX2 kernel supports even widths up to 2048 and
vocabularies divisible by 32. Other shapes fall back to the row-wise
selector in the current benchmark. The arithmetic assumptions are
documented in benchmarks/real/screening.md.

The pretrained experiments use a common FP32 transformer body.
The blockwise INT8 control is approximate and uses FP32 scales.
Its results do not establish an advantage over llama.cpp.

## Towards a reusable release

- [x] Integer reference, numerical adversarial tests and FP32 validation.
- [x] Native CPU kernels and independent greedy decoding experiments.
- [x] Blockwise INT8 control and wider tiled accumulation.
- [ ] Investigate heavy refinement cases and bound their latency.
- [ ] Extract the core from benchmark code into a standalone native
  library with an explicit reference arithmetic contract, a portable
  fallback, and runtime SIMD dispatch.
- [ ] Add a trace interface for pretrained classifiers and activations
  from modern open-weight models. Measure actual large vocabulary shapes,
  memory requirements, candidate counts and latency distributions.
- [ ] Compare against actual GGML/llama.cpp quantized kernels with
  documented reference semantics and matched hardware, including memory
  and independent generation measurements.
- [ ] Package the library with tests, reproducible examples, build
  instructions and explicit supported configurations.
- [ ] Evaluate certified top-k and sampling separately. Greedy selection
  is the first supported primitive; sampling equivalence needs its own
  definition and verification.

## Validation strategy

Use existing CPU hardware and small models for fast regression tests,
then scale to larger open weights when memory and compute allow.
Record the machine, compiler, checkpoint, source revision and raw
measurements. Separate projection speed from end-to-end decoding.
Publish failures and limitations alongside positive results. No paid
service is necessary for the initial CPU library and experiments.

A first release should expose a stable, documented interface, pass
correctness tests for its supported domain, and state performance and
memory tradeoffs honestly. A research novelty claim needs a separate
prior-art review and stronger comparisons.
