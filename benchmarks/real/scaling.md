# Scaling results

Single-threaded greedy decoding on Intel N95, GCC 16.2.1, with the
packed FP32 baseline and tiled AVX2 before the query-dependent rounding
change. The reported throughput ratios are medians of paired ratios.

| Model | Projection speedup | Decode speedup | Packed tokens/s | Tiled tokens/s | Token mismatches |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stories15M (c75b16a) | 2.517x | 1.412x | 78.78 | 111.05 | 0 |
| Stories42M (d72cb34) | 2.342x | 1.148x | 24.50 | 28.21 | 0 |

Each test used six prompts, 192 audited decisions, 6,144,000 interval
checks and eight paired rounds. Both methods generated matching greedy
tokens, and the tiled method won all eight rounds for both metrics.
These are timings on one machine and a small set of activations.

For Stories42M, the previous rounding allowance produced a median of three
exact rows per decision but a maximum of 22,895 out of 32,000. The mean
was 369.526. This motivated replacing the dimension-only rounding term
with the query-dependent bound in screening.md.

The Stories42M checkpoint SHA-256 is

    9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b

Run benchmarks/real/stories42m.sh after applying the change to measure
the effect on the same hardware. Candidate counts are not latency
measurements, and these results do not establish an advantage over
quantized inference engines or a reduction in generated token count.

## Query-dependent bound results on Intel N95

At commit 2e5274a, Stories42M retained zero token mismatches and zero
bound violations in 6,144,000 interval checks. The worst exact row
count fell from 22,895 to 28, the median from three to two and the mean
from 369.526 to 2.870. Median paired projection speedup was 2.616x
and decode speedup was 1.175x, both winning eight out of eight rounds.
The packed and tiled median decoding rates were 24.67 and 29.16
tokens/s respectively.

## Blockwise INT8 comparison on Intel N95

At commit 4685c63, the projection-only benchmark on the dense
trajectory produced these results (six paired rounds).

| Model | Packed FP32 us | Block INT8 us | Strata us | Strata vs block INT8 | Block INT8 mismatches | Strata mismatches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stories15M | 3204.48 | 1266.99 | 1049.69 | 1.218x | 0/192 | 0/192 |
| Stories42M | 5763.52 | 2270.61 | 1944.08 | 1.165x | 1/192 | 0/192 |

The larger model required 81,920,000 bytes for the tiled INT8 and
original FP32 weight payload, versus 18,432,000 for the standalone
blockwise INT8 classifier. Metadata, temporary allocations and other
model weights are excluded. The latter is an approximate control,
not a production inference engine.
