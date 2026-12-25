# Greedy projection with a query-dependent error bound

Run from the root of Strata with the same model files and llama2.c revision
listed in benchmarks/real/environment.txt. The comparison needs GCC, Python 3
and Linux on x86-64 with AVX2. It builds in build/ and leaves upstream intact.

    bash benchmarks/real/compare.sh

To run the checks without measuring time:

    STRATA_AUDIT_ONLY=1 bash benchmarks/real/compare.sh

## Experiment

All methods use the same transformer. A generated copy of run.c defers its
final classifier. Each method receives the same final normalized hidden
vectors in replay, then feeds back its own tokens in greedy decoding.

| Method | Design |
| --- | --- |
| Dense FP32 | Original matmul and first maximum |
| Packed FP32 | Compute 32 rows in parallel with AVX2, keeping FP32 addition order |
| Grouped | Existing per-row scales and groups of 16 with outward rounding |
| Screen C | One query margin, portable C integer dot, exact seed and refinement |
| Screen AVX2 | Same selection policy with explicit AVX2 integer dots |
| Tiled AVX2 | Pack 32 rows by pairs of columns, filter by the best lower bound |

All methods are built together with GCC -O3 -mavx2, contraction off and
fast math off. GCC may auto-vectorize the portable C code. The comparison
keeps all representations in memory. Packed FP32 requires another 4 bytes
per weight and Tiled AVX2 another byte per weight on top of the original
Strata data. An application can discard unused copies.

The tiled layout supports even dimensions through 2048 and vocabulary sizes
divisible by 32. Other shapes use Screen AVX2 and the program reports that
fallback. The common selector supports dimensions 1 through 2048. Use
compatible trusted llama2.c checkpoints and tokenizers with at least 128
context positions. The default experiment uses Stories260K.

## Margin

Write a row and activation vector as w = a (p + r) and x = h (q + e).
The scales a and h are positive powers of two. Rounding and clipping give
|p| <= 127, |q| <= 32767, |r| <= 1 and |e| <= 1 coordinatewise.
For A = dot(p,q) and dimension d, the real dot-product error obeys

    |dot(w,x) - a h A| <= a h (sum |q| + 128 d).

This follows by expanding the missing products as r q + (p + r) e.
The first term costs at most sum |q| and the second at most 128 d.
Thus all rows share the same margin in integer units.

Retain the original FP32 rounding allowance from projection.c. With row
bound 128 a, query bound 32768 h and FLT_EPSILON = 2^-23, it becomes

    4 d^2 FLT_EPSILON (128 a) (32768 h) + 4 d FLT_MIN
      = a h (2 d^2) + 4 d FLT_MIN.

This is deliberately loose. With separate FP32 multiply and add, finite
inputs of magnitude at most 2^20 and d <= 2048, the usual worst-case
accumulation factor (2 d u)/(1 - 2 d u), u = 2^-24, is bounded by
4 d FLT_EPSILON. Multiply by sum |w_j x_j| <= d (128 a)(32768 h).
The additive term covers absolute rounding errors near underflow.
The environment check requires nearest rounding and gradual underflow.
This analysis assumes the scalar FP32 accumulation order used here.

For M = sum |q| + 128 d + 2 d^2 use the limits

    lower = (A - M) a h - 4 d FLT_MIN
    upper = (A + M) a h + 4 d FLT_MIN.

A and M, their sum and difference, and scaling by a h are exact in
binary64 in this domain. Even for a nonzero binary32 subnormal input the
scale products are normal binary64. The final addition or subtraction
can round. Rounding to nearest is monotone and a binary32 reference
logit is exactly representable in binary64, so these rounded bounds
still contain that binary32 value. This argument targets the reference
logits and makes no claim of outward rounding for real-valued dots.

### Query-dependent rounding allowance

The tiled selector tightens the FP32 rounding term. Since each activation
coordinate satisfies |x_j| <= h (|q_j| + 1), we have

    sum |w_j x_j| <= 128 a h (sum |q| + d).

Using the same conservative FP32 rounding factor as above, the rounding
allowance in units of a h is at most d (sum |q| + d) / 16384.
Round this expression upward using integer arithmetic. The new tiled
margin is

    M = sum |q| + 128 d + ceil(d (sum |q| + d) / 16384).

Keep the absolute underflow allowance unchanged. No change is made to
the integer dot, exact FP32 accumulation order or tie-breaking. Screen C
and Screen AVX2 retain the previous margin for comparison. The paired
audit reports refinement counts over all captured positions, the timed
decode window, and positions refining at least 10% of the vocabulary.

Each 512-coordinate integer block has absolute sum at most
512 * 127 * 32767 = 2,130,641,408, within signed int32. Longer rows
in Screen AVX2 accumulate blocks in int64. Tiled AVX2 widens each
512-coordinate signed int32 block to binary64 and sums the widened
blocks. The largest possible absolute sum across 2048 coordinates is
8,522,565,632, well below the binary64 exact integer limit 2^53.
Convert the dot to binary64 or int64 before
adding the margin. Retain all rows with upper >= the highest lower bound.
Refinement visits tiled candidates in ascending row order and updates on
strict improvement. The seeded row-wise methods explicitly compare tied
indices. All methods preserve the first maximum.

## Reading the numbers

The audit compares both screening intervals against every dense logit,
checks the SIMD integer dots against portable C and compares packed FP32
logits bit for bit with the original. A violation, wrong token or dot
mismatch stops the run. Passing on this input is empirical evidence.

Timing uses one warmup followed by nine rounds in rotating order with
alternating direction. Each projection sample averages seven replays of
the same activations, including argmax. Decode time starts at the last
prompt token, includes the first generated token, and excludes earlier
prefill, setup, packing, validation sweeps and text I/O. Each generated
token is checked against the saved dense trace. Six prompts are each
limited to 128 total positions. Repetition measures timing variability
and adds no new prompts.

Speedups are medians of ratios within rounds. They can differ from ratios
of the displayed medians. IQR gives the middle half of the nine decode
ratios. Compare Tiled AVX2 with Packed FP32 before attributing gains to
integer screening. This experiment covers greedy selection on one CPU
thread. It does not evaluate sampling, token count reduction or other
inference engines.
