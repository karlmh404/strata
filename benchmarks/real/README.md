# Pretrained model validation

This experiment evaluates Strata against a pretrained
Stories260K model using llama2.c as the reference engine.

The original FP32 classifier weights are retained.

A low-precision integer representation is used to
construct approximate output scores. Conservative
error bounds include quantization and floating-point
rounding contributions.

Candidates that cannot improve the incumbent are
discarded. Remaining candidates are evaluated using
the reference floating-point projection.

## Scope

- Pretrained model weights
- Real transformer hidden activations
- Greedy token selection
- Deterministic tie-breaking
- Controlled floating-point arithmetic

This experiment measures token agreement and candidate
elimination. It does not measure inference speed.

The reference engine still computes its full logits
for comparison.

The floating-point implementation is experimental and
is restricted to its documented numerical domain.

## Upstream

Reference engine:
https://github.com/karpathy/llama2.c

Model:
https://huggingface.co/karpathy/tinyllamas

Upstream dependencies and model checkpoints are not
included in this repository.

## Independent generation

Build and run:

    benchmarks/real/build_generation.sh

    ./build/strata-generation \
        models/stories260K.bin \
        models/tok512.bin

The benchmark compares dense greedy generation against
Strata-driven generation. The dense classifier is bypassed
when Strata is enabled.

Both paths independently select subsequent tokens.

The experiment compares complete token-decision traces,
projection latency and end-to-end decoding throughput.

Initialization and warmup are excluded from measured time.
Execution order alternates to reduce systematic bias.

The reference uses controlled scalar floating-point arithmetic.
This benchmark is not a comparison against production
optimized inference engines.
