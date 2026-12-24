from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ProjectionResult:
    token: int
    score: int
    candidates: int
    vocabulary: int

    @property
    def eliminated(self) -> int:
        return self.vocabulary - self.candidates

    @property
    def elimination_rate(self) -> float:
        return self.eliminated / self.vocabulary


class CertifiedProjection:
    """Exact integer token selection using conservative bounds."""

    def __init__(
        self,
        weights: np.ndarray,
        shift: int = 4,
        group_size: int = 64,
    ):
        weights = np.asarray(weights)

        if weights.dtype != np.int16:
            raise TypeError("weights must use int16")

        if weights.ndim != 2 or min(weights.shape) == 0:
            raise ValueError("weights must be a non-empty matrix")

        if weights.shape[1] > 1_000_000:
            raise ValueError("matrix width exceeds safe integer bounds")

        if not 1 <= shift <= 8:
            raise ValueError("shift must be between 1 and 8")

        if group_size < 1:
            raise ValueError("group_size must be positive")

        self.weights = weights.astype(np.int64)
        self.vocabulary, self.dimensions = weights.shape
        self.scale = 1 << shift

        self.coarse = (
            self.weights + self.scale // 2
        ) // self.scale

        residual = self.weights - self.coarse * self.scale

        self.groups = np.arange(
            0, self.dimensions, group_size
        )

        self.residual_bounds = np.maximum.reduceat(
            np.abs(residual),
            self.groups,
            axis=1,
        )

    def _query(self, query: np.ndarray) -> np.ndarray:
        query = np.asarray(query)

        if query.dtype != np.int16:
            raise TypeError("query must use int16")

        if query.shape != (self.dimensions,):
            raise ValueError("invalid query dimensions")

        return query.astype(np.int64)

    def reference(self, query: np.ndarray) -> ProjectionResult:
        query = self._query(query)

        scores = self.weights @ query
        token = int(np.argmax(scores))

        return ProjectionResult(
            token=token,
            score=int(scores[token]),
            candidates=self.vocabulary,
            vocabulary=self.vocabulary,
        )

    def select(self, query: np.ndarray) -> ProjectionResult:
        query = self._query(query)

        approximate = (self.coarse @ query) * self.scale

        group_magnitudes = np.add.reduceat(
            np.abs(query),
            self.groups,
        )

        errors = self.residual_bounds @ group_magnitudes

        lower = approximate - errors
        upper = approximate + errors

        threshold = np.max(lower)

        candidates = np.flatnonzero(upper >= threshold)

        exact = self.weights[candidates] @ query

        winner = int(np.argmax(exact))
        token = int(candidates[winner])

        return ProjectionResult(
            token=token,
            score=int(exact[winner]),
            candidates=len(candidates),
            vocabulary=self.vocabulary,
        )
