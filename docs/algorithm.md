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
