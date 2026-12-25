# Reversible precision experiment

Strata's current native selector stores the INT8 screen and original
FP32 rows separately. The Stories110M experiment on Intel N95 at
d8bc861 measured 3,800.89 us per projection, compared with 3,584.17 us
for the approximate block INT8 control. The median paired speedup was
0.948x and the worst case required 25,855 of 32,000 exact rows.

The research question is whether a single, reversible representation
can screen the entire vocabulary using a small prefix and retrieve the
remaining bits only for rows that could win. The original FP32 values
must remain recoverable, without a second full copy of the output head.

## Representation

For each row, choose a window of 15 consecutive normal IEEE-754
exponents maximizing the number of represented weights. An eight-bit
prefix contains the sign, the four-bit exponent offset (15 reserved for
escapes), and the top three fraction bits. For a normal in-window
weight, the tail contains the remaining 20 fraction bits. An escape
stores the complete original 32-bit pattern in the tail. Escapes
approximate to zero during the first screen. A one-byte base and a
seek offset make each row independently recoverable.

Let C be the reconstructed prefix weights and R = W - C. For a query
x partitioned into groups g, Cauchy-Schwarz gives the real-arithmetic
bound

    |(W_i - C_i) x| <= sum_g ||R_ig||_2 ||x_g||_2.

Use the approximate winner as an exact incumbent and retain rows
whose upper bounds can equal or exceed its reference score.
The experiment adds a conservative FP32 rounding allowance and
an empirical float64 numerical slack. A production certificate must
replace that slack with a proved outward bound.

## Reproduce

    bash benchmarks/research/progressive.sh

The launcher requires the existing Stories110M checkpoint, tokenizer,
llama2.c source, AVX2 and NumPy. It captures the same six prompts of up
to 32 positions and saves the reference output matrix, activations
and sequential FP32 logits under results/. The binary trace stays
local. The Python experiment can be replayed independently:

    python3 benchmarks/research/progressive.py results/progressive.<suffix>

The simulation checks bitwise reconstruction, all score intervals and
the reference winner among surviving rows. It does not write an actual
packed prefix/tail checkpoint. The weight traffic model counts one
prefix byte per weight, row-aligned tails for surviving rows, row base,
row offset and FP32 group norm metadata. It excludes cache effects,
alignment overhead beyond row-tail padding, scratch, and CPU execution
time. NumPy uses original dense logits to emulate exact refinement.

## Initial results

Stories110M, 32,000 x 768, 192 decisions, in the development workspace
with GCC 14.2.0 and NumPy. All 24,576,000 FP32 weight bit patterns
round-tripped. The escape rate was 0.103%. All 6,144,000 interval checks
and 192 selected reference winners matched for each group size.

| Group size | Estimated stored payload / FP32 | Mean exact rows | Max exact rows | Estimated read payload / FP32 |
| --- | ---: | ---: | ---: | ---: |
| 16 | 0.941 | 36.9 | 250 | 0.316 |
| 32 | 0.910 | 275.4 | 4,192 | 0.290 |
| 64 | 0.894 | 892.0 | 4,200 | 0.286 |

These are feasibility estimates, not measured speedups. The
group-16 tradeoff is the first target for a native packed prototype.

## An alternative that failed

We also explored reusing the projection of earlier hidden states.
An SVD basis trained on the first four prompts was evaluated on
positions 8 through 31 of the other two prompts (48 positions).
Ranks 8, 16, 32, 64, 96 and 128 were tested. Even rank 128 left a
mean of 31,998 of 32,000 rows potentially eligible under a residual
norm certificate. Selecting the closest earlier hidden state gave
median cosine similarity 0.658 and a mean of 31,999.9 eligible rows.
This simple cache/subspace approach is not a useful candidate filter
on this workload.

## Related work and novelty

Lossless floating-point model compression and certified vocabulary
screening are established research areas. See DFloat11
(https://arxiv.org/abs/2504.11651), CSV-Decode
(https://arxiv.org/abs/2511.21702), Exact Vocabulary Decoding from Far
Memory with Groupwise Residual Certificates
(https://openreview.net/forum?id=9bHeCnjXo9), and Unweight
(https://research.cloudflare.com/papers/unweight-2026.pdf).

The narrower research objective here is to make the reversible weight
representation itself the searchable, randomly refinable output-head
storage, dispensing with a separate original FP32 copy. This difference
is a hypothesis to evaluate, not a claim of being first. The next steps
are a native packed codec, certified runtime rounding bounds, handling
tied input embeddings without duplication, BF16 support, and matched
comparisons against actual inference engines.
