"""Exact decision algebra for deferred integer computations.

A deliberately restricted research runtime, not a language model.
"""
from dataclasses import dataclass
from operator import index


@dataclass(frozen=True)
class Debt:
    name: str
    lower: int
    upper: int
    resolve: object
    refine: object = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("Invalid debt name")
        object.__setattr__(self, "lower", index(self.lower))
        object.__setattr__(self, "upper", index(self.upper))
        if (self.lower > self.upper or not callable(self.resolve)
                or (self.refine is not None and not callable(self.refine))):
            raise ValueError("Invalid debt")


@dataclass(frozen=True)
class Affine:
    constant: int = 0
    terms: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "constant", index(self.constant))
        combined = {}
        for k, v in self.terms:
            if not isinstance(k, str) or not k:
                raise ValueError("Invalid term name")
            combined[k] = combined.get(k, 0) + index(v)
        object.__setattr__(self, "terms", tuple(sorted(
            (k, v) for k, v in combined.items() if v)))

    @staticmethod
    def debt(name):
        return Affine(0, ((name, 1),))

    def __add__(self, other):
        if not isinstance(other, Affine):
            other = Affine(index(other))
        terms = dict(self.terms)
        for key, coefficient in other.terms:
            terms[key] = terms.get(key, 0) + coefficient
        return Affine(self.constant + other.constant,
                      tuple(sorted((k, v) for k, v in terms.items() if v)))

    __radd__ = __add__

    def __mul__(self, coefficient):
        coefficient = index(coefficient)
        return Affine(self.constant * coefficient,
                      tuple((k, v * coefficient) for k, v in self.terms
                            if v * coefficient))

    __rmul__ = __mul__

    def __sub__(self, other):
        return self + (-1 * other)


@dataclass(frozen=True)
class Decision:
    winner: int
    resolved: tuple
    comparisons: int
    refinements: int = 0


def choose(scores, debts):
    """Minimize exact integer scores, with first-index ties.

    Bounds are a caller contract. Resolvers must be deterministic and
    side-effect free. Resolved values are checked and memoized per decision.
    """
    scores = tuple(scores)
    debts = tuple(debts)
    if not scores:
        raise ValueError("No candidates")
    by_name = {d.name: d for d in debts}
    if len(by_name) != len(debts):
        raise ValueError("Duplicate debt")
    if any(k not in by_name for s in scores for k, _ in s.terms):
        raise ValueError("Unknown debt")
    values = {}
    bounds = {d.name: (d.lower, d.upper) for d in debts}
    refinements = 0
    best = 0
    for i in range(1, len(scores)):
        delta = scores[i] - scores[best]
        while True:
            lo = hi = delta.constant
            pending = []
            for name, coefficient in delta.terms:
                if name in values:
                    a = b = values[name] * coefficient
                else:
                    lower, upper = bounds[name]
                    a, b = sorted((lower * coefficient, upper * coefficient))
                    if a != b:
                        pending.append((b - a, name))
                lo += a
                hi += b
            if lo >= 0:
                break
            if hi < 0:
                best = i
                break
            _, name = max(pending)
            d = by_name[name]
            lower, upper = bounds[name]
            if d.refine is not None:
                refined = d.refine(lower, upper)
                if refined is not None:
                    a, b = map(index, refined)
                    if not lower <= a <= b <= upper or (a, b) == (lower, upper):
                        raise ValueError("Refinement must strictly narrow the interval")
                    bounds[name] = (a, b)
                    refinements += 1
                    continue
            value = index(d.resolve())
            if not lower <= value <= upper:
                raise ValueError(f"Debt {name} violated its declared bounds")
            values[name] = value
    return Decision(best, tuple(values), len(scores) - 1, refinements)


@dataclass(frozen=True)
class Macro:
    """A verified composite of integer affine state transitions."""
    scale: int
    bias: int

    def __call__(self, value):
        return self.scale * value + self.bias

    @classmethod
    def compile(cls, operations):
        scale, bias = 1, 0
        for a, b in operations:
            a, b = index(a), index(b)
            scale, bias = a * scale, a * bias + b
        return cls(scale, bias)


class FusionCache:
    """Compile repeated transition traces; bound retained macros by count."""

    def __init__(self, capacity=128, min_hits=2):
        if capacity < 1 or min_hits < 2:
            raise ValueError("Invalid fusion policy")
        self.capacity = capacity
        self.min_hits = min_hits
        self.entries = {}

    def execute(self, operations, value):
        operations = tuple((index(a), index(b)) for a, b in operations)
        value = index(value)
        hits, macro = self.entries.pop(operations, (0, None))
        hits += 1
        if macro is None and hits >= self.min_hits:
            macro = Macro.compile(operations)
        self.entries[operations] = hits, macro
        if len(self.entries) > self.capacity:
            self.entries.pop(next(iter(self.entries)))
        if macro is not None:
            return macro(value), 1
        for a, b in operations:
            value = a * value + b
        return value, len(operations)
