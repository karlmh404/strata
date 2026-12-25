# Adaptive computation milestone

This is an experimental milestone toward Strata's adaptive inference
runtime, not a production release or a claim of research priority.

## Three operations

- **Cancel:** represent a score as an affine expression over named
  deferred integer values. Compare differences, cancelling identical
  terms before resolving them.
- **Refine:** start with sound integer intervals for unresolved values.
  Ask for tighter intervals only when a comparison is undecided. The
  widest score contribution is refined first; fall back to exact
  evaluation if no further interval is available.
- **Fuse:** detect repeated, explicitly supplied affine state transition
  traces and compile their composition into a single integer affine map.
  The bounded LRU cache promotes a trace after two observations.

The Python implementation is in `src/strata/necessity.py`. Its
correctness contract is intentionally narrow: integer affine expressions,
immutable debt identities, deterministic pure resolvers, sound declared
bounds and sound refinements. It is not a general neural reasoning
system. A dishonest bound can yield an incorrect result without calling
the resolver. Fusion requires an explicit trace; it does not discover
semantic macros from language or neural activations. Python arbitrary
precision avoids integer overflow but its operation cost is not constant.

The benchmark is synthetic and uses pre-existing bounded values to
simulate progressively revealing information. Both engines use identical
answers and integer operations. Counts exclude compilation, cache
dispatch, interval work and Python object allocation; measured elapsed
time includes those costs. No tokenizer or model is involved.

## Native progressive precision

The native AVX2 prototype stores an eight-bit exponent/mantissa prefix
in 32-row tiles, with independently recoverable, bit-packed row tails.
Normal in-window weights use 20 tail bits; escapes use 32 bits. No second
exact output-head copy is needed in the selector. The benchmark separately
allocates a dense baseline, and its total process memory is therefore
larger than the selector payload. Metadata includes row bases, tail
offsets and outward-inflated group and row L2 norms.

The exact reference is sequential binary32 multiply/add (no FMA). For
a prefix row C, original row W, and query x:

    |W*x - C*x| <= sum_g ||W_g - C_g||_2 ||x_g||_2

The residual is exact in binary64: represented normal weights truncate
their fraction, so subtraction is exact by Sterbenz; escapes use zero.
Products of binary32 values are representable in binary64 over this
domain. Norm sums and their square roots are inflated by 1e-12 and
rounded up to binary32. The relative summation error over at most 2048
nonnegative terms is less than 1e-12 in round-to-nearest binary64.
The same inflation covers the binary64 residual-bound dot. The screen
adds a conservative 8*d*FLT_EPSILON times the norm product and
8*d*FLT_MIN for the combined binary32 arithmetic error (including
underflow). The precondition on the norm product prevents intermediate
overflow. The final bound is rounded outward with nextafter.
Both the coarse and canonical dot accumulate at most d products;
the combined gamma bounds for d<=2048 are smaller than the allowance.
A full proof and independent validation on other architectures are
release gates, not implied by the audit.

The supported domain is finite binary32, dimensions divisible by 16
up to 2048, vocabularies divisible by 32 up to 256,000, round-to-nearest,
gradual underflow, AVX2, and a conservative score magnitude limit.
Nonfinite inputs or unsupported magnitudes are rejected. The codec
round-trips exact bit patterns including signed zero and subnormals.
The selector computes an exact incumbent and skips rows only when their
upper score bound cannot beat it, retaining first-index tie semantics.

## Run

    pytest -q
    bash benchmarks/release/run.sh

The default captures a new Stories110M trace using existing model files;
no model is downloaded. To use a trace already captured by the
progressive experiment:

    bash benchmarks/release/run.sh results/progressive.<suffix>

Traces and binaries remain ignored local artifacts. The timed benchmark
uses three alternating-order replays per activation after an untimed
audit; time excludes trace loading, packing and the interval audit.
It reports arithmetic mean per projection, not end-to-end generation.
Logical payload counts stored prefix/metadata and accessed tail bytes,
not measured memory bus traffic or cache misses.

## Development results

AMD EPYC 9V74, GCC 14.2.0, Python 3.12:

- Seven new unit tests passed, including 500 randomized integer cases.
- Synthetic decision experiment: 2,000 decisions, zero mismatches;
  6,000 baseline exact debt calls vs 1,227 adaptive calls and 6,006
  interval refinements. 192,000 baseline vs 1,258 fused/executed
  affine transitions (excluding compile and dispatch). The baseline
  took 24.51 ms; the Python necessity engine took 163.57 ms. This
  workload is deliberately simple and does not establish a speedup.
- Native self-test: 128 decisions, 4,096 interval checks, zero mismatches.
- Stories110M: 24,576,000 weights bitwise reconstructed, 192 decisions,
  6,144,000 interval checks, zero violations/mismatches. Stored selector
  payload 92,625,203 bytes (94.2% of FP32); mean logical payload 31.7%
  of FP32; mean exact rows 37.24, max 253.
- Packed FP32 5,985.57 us vs reversible 6,186.79 us per projection
  (0.967x). The reversible prototype is not faster on this run.

## Release gates

1. Reproduce the native results on the Intel N95 and compare with
   the existing block INT8 and tiled implementations.
2. Profile the codec and make it faster than strong baselines; measure
   actual bandwidth, peak memory and end-to-end decode.
3. Move the decision algebra to a compiled backend with a cheap dispatch
   interface, and benchmark nontrivial workloads and negative controls.
4. Establish whether learned models can generate useful debt graphs and
   reusable transitions. Benchmark actual tokenizer counts, model calls,
   wall time and task accuracy against matched reasoning baselines.
5. Establish the contribution relative to existing symbolic execution,
   compiler fusion, certified decoding and latent reasoning literature.

Do not label the current result a token-saving LLM or a world-first.
