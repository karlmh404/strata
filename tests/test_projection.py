import numpy as np
import pytest

from strata.projection import CertifiedProjection


@pytest.mark.parametrize("seed", range(16))
@pytest.mark.parametrize("shift", [1, 4, 8])
def test_matches_reference(seed, shift):
    rng = np.random.default_rng(seed)

    weights = rng.integers(
        -8000, 8000,
        size=(512, 127),
        dtype=np.int16,
    )

    query = rng.integers(
        -1000, 1000,
        size=127,
        dtype=np.int16,
    )

    projection = CertifiedProjection(weights, shift=shift)

    expected = projection.reference(query)
    actual = projection.select(query)

    assert actual.token == expected.token
    assert actual.score == expected.score
    assert 1 <= actual.candidates <= len(weights)


def test_tie_breaking():
    weights = np.array(
        [[10, 20], [10, 20], [1, 2]],
        dtype=np.int16,
    )

    query = np.array([3, 4], dtype=np.int16)

    projection = CertifiedProjection(weights)

    assert projection.select(query).token == 0


def test_zero_query():
    weights = np.array(
        [[1, 2], [-3, 4]],
        dtype=np.int16,
    )

    query = np.zeros(2, dtype=np.int16)

    projection = CertifiedProjection(weights)

    assert projection.select(query).token == 0


def test_extreme_values():
    weights = np.array(
        [
            [-32768, 32767],
            [32767, -32768],
            [32767, 32767],
        ],
        dtype=np.int16,
    )

    query = np.array([-32768, 32767], dtype=np.int16)

    projection = CertifiedProjection(weights)

    assert (
        projection.select(query).token
        == projection.reference(query).token
    )


def test_invalid_dtype():
    with pytest.raises(TypeError):
        CertifiedProjection(np.ones((2, 2)))
