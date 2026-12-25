"""Controlled exact-integer experiment; no LLM or tokenizer involved."""
import random
from time import perf_counter

from strata.necessity import Affine, Debt, FusionCache, choose


def run():
    rng = random.Random(42)
    cache = FusionCache()
    operations = tuple((1, rng.randint(-10, 10)) for _ in range(32))
    inputs = [(rng.randint(0, 1000), rng.randint(0, 1023), rng.randint(0, 1023))
              for _ in range(2000)]

    def chain(value):
        for a, b in operations:
            value = a * value + b
        return value

    t = perf_counter()
    expected = []
    for shared, a, b in inputs:
        common = chain(shared)
        scores = [common + chain(a), common + chain(b), common + 512]
        expected.append(min(range(len(scores)), key=scores.__getitem__))
    baseline_time = perf_counter() - t

    exact_calls = refinements = executed_steps = 0
    t = perf_counter()
    for (shared, a, b), winner in zip(inputs, expected):
        def resolve(value):
            def call():
                nonlocal exact_calls, executed_steps
                exact_calls += 1
                result, steps = cache.execute(operations, value)
                executed_steps += steps
                return result
            return call

        bias = sum(bias for _, bias in operations)
        def narrow(value):
            def refine(lo, hi):
                # Stop after two binary refinements; harder comparisons
                # must execute the exact transition through the fusion cache.
                if hi - lo < 256:
                    return None
                mid = (lo + hi) // 2
                return (lo, mid) if value <= mid else (mid + 1, hi)
            return refine

        debts = [
            Debt("shared", -320, 1320, resolve(shared)),
            Debt("a", bias, bias + 1023, resolve(a), narrow(a + bias)),
            Debt("b", bias, bias + 1023, resolve(b), narrow(b + bias)),
        ]
        common = Affine.debt("shared")
        decision = choose([common + Affine.debt("a"),
                           common + Affine.debt("b"), common + 512], debts)
        if decision.winner != winner or "shared" in decision.resolved:
            raise AssertionError("Decision or cancellation mismatch")
        refinements += decision.refinements
    elapsed = perf_counter() - t
    print(f"Controlled workload: {len(inputs)} decisions, zero mismatches")
    print(f"Baseline exact calls: {3*len(inputs)}; deferred exact calls: {exact_calls}")
    print(f"Interval refinements: {refinements}")
    print(f"Executed affine transitions: baseline {3*len(inputs)*len(operations)}, fused {executed_steps}")
    print(f"Baseline: {baseline_time*1000:.2f} ms; necessity runtime: {elapsed*1000:.2f} ms")
    print("Transition counts exclude compilation, bounds and dispatch. No token savings measured.")


if __name__ == "__main__":
    run()
