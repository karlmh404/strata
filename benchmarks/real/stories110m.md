# Stories110M scaling test

From the repository root:

    bash benchmarks/real/stories110m.sh

The runner uses the existing pinned llama2.c source and tokenizer and
downloads a roughly 439 MB trusted checkpoint from the same TinyLlamas
repository. It verifies all three SHA-256 hashes. The output projection
has 32,000 rows and 768 columns. The wider tiled path widens bounded
int32 partial sums to binary64 before combining them.

The default experiment compares packed FP32, blockwise INT8 and Strata
on the same captured activations, including all interval and integer
dot audits. Raw results are saved in results/. For a shorter correctness
run set STRATA_AUDIT_ONLY=1. To also compare independent greedy decoding,
set STRATA_FULL_DECODE=1 (this increases runtime considerably).

The new wide overflow tests use alternating extreme weights and queries
and verify the scalar integer dots and signed SIMD sums, including a
partial final block and rows exceeding int32 range in both directions.
See screening.md for the bound and quantized.md for the timing protocol.

Stories110M is still a small pretrained model. This experiment extends
the validated hidden width but does not establish scaling to current
billion-parameter models or production quantized inference.

## Initial experiment on AMD EPYC

On an AMD EPYC 9V74 with GCC 14.2.0, using the development workspace's
reconstructed projection.c (SHA-256
65acc09c0db41b3991f5b4b2516334a0a05a3f3cbe18b221cd247a515e13e263),
192 decisions passed 6,144,000 interval checks and the integer-dot
checks. The blockwise INT8 control differed once; Strata matched all
192 winners. Median exact refinements were three, p95 was 2,286 and the
worst case was 25,855 of 32,000. The decode-only mean was 839.212.

Six paired projection rounds:

| Round | Packed FP32 us | Block INT8 us | Strata us |
| --- | ---: | ---: | ---: |
| 1 | 4775.72 | 1796.29 | 1690.48 |
| 2 | 4494.62 | 1936.16 | 2210.16 |
| 3 | 4871.73 | 1810.35 | 1893.49 |
| 4 | 5393.22 | 1715.37 | 1844.77 |
| 5 | 5874.30 | 2434.62 | 2333.58 |
| 6 | 5376.23 | 1965.34 | 1983.71 |

The median paired speedups were 2.642x versus packed FP32 and 0.973x
versus block INT8. This first run found no speed advantage over the
approximate block INT8 control. Rare decisions with many refinements
are a priority for further work. These are projection-only timings
from the development workspace, not measurements on the Intel N95
or independent decoding throughput.
