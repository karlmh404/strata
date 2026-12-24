import argparse

import numpy as np

from strata.projection import CertifiedProjection


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--vocab", type=int, default=8192)
    parser.add_argument("--dim", type=int, default=512)
    parser.add_argument("--shift", type=int, default=4)
    parser.add_argument("--queries", type=int, default=32)

    args = parser.parse_args()
    rng = np.random.default_rng(42)

    weights = rng.integers(
        -8000, 8000,
        size=(args.vocab, args.dim),
        dtype=np.int16,
    )

    projection = CertifiedProjection(weights, shift=args.shift)

    eliminated = 0
    mismatches = 0

    for _ in range(args.queries):
        query = rng.integers(
            -1000, 1000,
            size=args.dim,
            dtype=np.int16,
        )

        reference = projection.reference(query)
        result = projection.select(query)

        eliminated += result.eliminated
        mismatches += (
            result.token != reference.token
            or result.score != reference.score
        )

    total = args.queries * args.vocab
    rate = eliminated / total

    print("Strata projection experiment")
    print("-" * 40)
    print(f"Vocabulary:      {args.vocab:,}")
    print(f"Dimensions:      {args.dim:,}")
    print(f"Queries:         {args.queries}")
    print(f"Total candidates:{total:>12,}")
    print(f"Eliminated:      {eliminated:>12,}")
    print(f"Elimination rate:{rate:>11.2%}")
    print(f"Mismatches:      {mismatches}")

    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
