# Strata

Strata is an experimental inference research project exploring
whether expensive neural network computations can be avoided
without changing token-selection results.

The initial implementation investigates certified candidate
elimination in language model output projections.

## Principles

- Exactness before performance.
- No model retraining.
- Conservative numerical bounds.
- Deterministic reference implementations.
- Reproducible experiments.

## Status

Early research prototype. No inference speedup has been established.
The initial implementation operates on integer matrices rather
than full floating-point language models.

## Development

    python3 -m venv .venv
    source .venv/bin/activate
    pip install -e '.[dev]'
    pytest

See docs/algorithm.md for the mathematical foundation.
