# Certified candidate elimination

## Objective

Given a weight matrix W and an input vector x, find the row
with the largest inner product with x.

## Coarse representation

Each weight is decomposed into a coarse component Q and an
integer residual R:

    W = sQ + R

where s is a power-of-two scale.

## Error bounds

For each row, the exact score is:

    W_i x = sQ_i x + R_i x

Partition the residual and query into groups.

For each group, the absolute contribution of the residual is
bounded by:

    max(abs(R_group)) * sum(abs(x_group))

Summing these contributions gives a conservative score bound.

Each exact score lies inside:

    lower_i <= score_i <= upper_i

## Elimination

Let T be the largest lower bound across the vocabulary.

Any candidate whose upper bound is strictly below T cannot
be the maximum scoring candidate.

Evaluate the remaining candidates exactly and choose the
first maximum.

## Guarantees and limitations

The reference implementation uses bounded int16 inputs and
int64 arithmetic to avoid floating-point rounding ambiguity.

Equal-score candidates are preserved so that deterministic
tie-breaking matches the reference implementation.

The current implementation establishes algorithmic correctness
for the supported integer domain. It does not yet demonstrate
a runtime improvement or equivalence to floating-point models.

## Staged certification

The native implementation supports a hierarchical
certification strategy.

A global residual bound is computed from the maximum
absolute residual across the weight matrix and the L1
norm of the query.

The candidate with the highest approximate score is
evaluated exactly to establish an initial incumbent.

Candidates are then processed in three stages:

1. Global residual bound.
2. Grouped residual bound.
3. Exact integer evaluation.

A candidate is rejected whenever its upper bound cannot
improve the current incumbent.

If the upper bound equals the incumbent score, the
candidate may also be rejected when its index is greater
than the incumbent index.

This preserves deterministic first-maximum tie-breaking.

The incumbent is updated whenever a better candidate
is discovered.

The strategy reduces certification overhead and exact
evaluations without introducing approximation errors
within the supported integer domain.

## Floating-point residual certification

Weights are quantized using independent row-wise scales.

The projection error is decomposed into weight residual
and activation residual contributions. Both contributions
are bounded over groups of 16 elements.

An additional conservative term accounts for FP32
multiplication and accumulation error.

Interval calculations use outward rounding in FP64.

The implementation assumes binary32 and binary64 arithmetic,
round-to-nearest mode, gradual underflow and no reassociation
or floating-point contraction in the reference projection.

The validation harness audits every computed interval
against the corresponding dense reference logit.

The numerical self-test covers ties, zero activations,
subnormal inputs, large values and partial groups.

This is empirical validation within the supported domain,
not equivalence to every floating-point inference backend.
