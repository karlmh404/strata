# Comparison with blockwise INT8

Run from the repository root with the same trusted model and tokenizer
files as the FP32 comparison.

    bash benchmarks/real/quantized.sh
    bash benchmarks/real/quantized.sh models/stories15M.bin models/llama2.c/tokenizer.bin

The benchmark runs the existing exact selector regression and interval
audits, 2,048 additional signed INT8 dot tests against scalar integer
arithmetic, and replays the same pretrained hidden vectors through
three selectors.

| Selector | Weight format | Selection |
| --- | --- | --- |
| Packed FP32 | Original FP32 packed by row tiles | Full reference logits |
| Block INT8 | Groups of 32 signed INT8 weights and FP32 scales | Approximate logits |
| Strata tiled AVX2 | Row-wise INT8 and original FP32 | Certified greedy winner |

The blockwise baseline quantizes each activation group on every replay
and uses AVX2 signed byte products and FP32 scale accumulation. The
pairwise integer products cannot saturate int16 because bytes lie
between -127 and 127 inclusive. Weight preprocessing is excluded from
all timings. The baseline uses FP32 scales and is an independent kernel,
not GGML Q8_0 or a llama.cpp integration.

The audit checks greedy agreement on the same dense trajectory and
reports the reference score lost by any disagreement. Approximate
mismatches are allowed and recorded. A mismatch in either exact
implementation stops the run. The quantized classifier does not feed
back its own tokens in this experiment, so these numbers are projection
times and token agreement, not independent decode throughput or a
language quality evaluation.

Timing includes query quantization, projection and argmax. One warmup
and six balanced execution orders are used; each order replays all
captured activations once. Ratios are computed within rounds before
taking their median. STRATA_AUDIT_ONLY=1 skips timing.

The benchmark also reports the weight payload sizes. Strata needs access
to original FP32 weights in addition to its INT8 screening weights,
whereas the approximate INT8 baseline needs only its packed weights.
The payload excludes metadata, scratch space, unused benchmark copies
and all other model weights. This memory cost is important when
evaluating deployment feasibility.

Next steps include actual GGML/llama.cpp quantized kernels, larger
hidden dimensions and vocabulary sizes, broader workloads and
independent generation. This experiment does not establish a speedup
over production inference engines.
