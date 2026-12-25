import random
import unittest

from strata.necessity import Affine, Debt, FusionCache, Macro, choose


class NecessityTests(unittest.TestCase):
    def test_cancellation_never_calls_shared_resolver(self):
        def forbidden():
            self.fail("Cancelled debt was evaluated")
        x = Affine.debt("shared")
        result = choose([x + 4, x + 7], [Debt("shared", -100, 100, forbidden)])
        self.assertEqual(result.winner, 0)
        self.assertFalse(result.resolved)

    def test_ties_negative_weights_and_bounds(self):
        x = Affine.debt("x")
        result = choose([3*x, 2*x + 5, 3*x], [Debt("x", -10, 10, lambda: 5)])
        self.assertEqual(result.winner, 0)
        self.assertEqual(result.resolved, ("x",))
        self.assertEqual(choose([x, -1*x], [Debt("x", 1, 2, lambda: 1)]).winner, 1)

    def test_bad_resolver(self):
        with self.assertRaisesRegex(ValueError, "violated"):
            choose([Affine.debt("x"), Affine()], [Debt("x", -1, 1, lambda: 5)])

    def test_progressive_refinement(self):
        def forbidden():
            self.fail("Exact evaluation was not necessary")
        def refine(lo, hi):
            mid = (lo + hi) // 2
            return (lo, mid) if 9 <= mid else (mid + 1, hi)
        x = Affine.debt("x")
        result = choose([Affine(20), x], [Debt("x", 0, 100, forbidden, refine)])
        self.assertEqual(result.winner, 1)
        self.assertGreater(result.refinements, 0)
        self.assertFalse(result.resolved)

    def test_invalid_refinement(self):
        with self.assertRaisesRegex(ValueError, "strictly narrow"):
            choose([Affine(), Affine.debt("x")],
                   [Debt("x", -1, 1, lambda: 0, lambda a,b: (a,b))])

    def test_random_exact_equivalence(self):
        rng = random.Random(42)
        for _ in range(500):
            vals = [rng.randint(-30, 30) for _ in range(8)]
            debts = [Debt(str(j), v-10, v+10, lambda v=v: v)
                     for j, v in enumerate(vals)]
            scores, exact = [], []
            for _ in range(6):
                constant = rng.randint(-40, 40)
                c = [rng.randint(-5, 5) for _ in vals]
                scores.append(Affine(constant) + sum(
                    a*Affine.debt(str(j)) for j, a in enumerate(c)))
                exact.append(constant + sum(a*v for a, v in zip(c, vals)))
            self.assertEqual(choose(scores, debts).winner,
                             min(range(len(exact)), key=exact.__getitem__))

    def test_fusion_generalizes_and_evicts(self):
        rng = random.Random(7)
        cache = FusionCache(capacity=1)
        ops = [(rng.randint(-3, 3), rng.randint(-20, 20)) for _ in range(20)]
        for i in range(100):
            expected = i
            for a, b in ops:
                expected = a*expected + b
            self.assertEqual(Macro.compile(ops)(i), expected)
            self.assertEqual(cache.execute(ops, i), (expected, len(ops) if i == 0 else 1))
        cache.execute([(2, 1)], 3)
        self.assertEqual(cache.execute(ops, 5)[1], len(ops))


if __name__ == "__main__":
    unittest.main()
