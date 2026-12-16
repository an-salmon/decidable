import unittest
from fractions import Fraction as F
from importlib.util import find_spec

from decidable import JetSample, check_self_concordance, dispatch
from decidable.fragments import SelfConcordanceClaim


class InterpolationTests(unittest.TestCase):
    def check_gap(self, d, gap, expected):
        points = [JetSample(0, 0, 1, -1), JetSample(d, gap, 1, 1)]
        self.assertEqual(check_self_concordance(points).status, expected)

    def test_strict_limits_and_unbounded_branch(self):
        for gap in (0, F(2, 3), 2, 3):
            self.check_gap(1, gap, "disproved")
        for gap in (F(2, 3) + F(1, 10**30), 1, 2 - F(1, 10**30)):
            self.check_gap(1, gap, "verified")
        for d in (2, 3):
            self.check_gap(d, 10**30, "verified")
            self.check_gap(d, -10, "disproved")

    def test_saturated_gluing(self):
        samples = [JetSample(0, 0, 1), JetSample(1, F(1, 2), 2), JetSample(2, 1, 1)]
        for pair in (samples[:2], samples[1:]):
            self.assertEqual(check_self_concordance(pair).status, "verified")
        result = check_self_concordance(samples)
        self.assertEqual(result.status, "disproved")
        self.assertIn("point 1", result.reason)
        for end in (JetSample(1, 1, 2), JetSample(1, F(1, 2), 2, 0), JetSample(1, 1, 3)):
            self.assertEqual(check_self_concordance([samples[0], end]).status, "disproved")

    def test_dispatch(self):
        points = [JetSample(1, -1, 1), JetSample(2, F(-1, 2), 2), JetSample(3, F(-1, 3), 3)]
        result = dispatch("self_concordance", "check_self_concordance", SelfConcordanceClaim(points))
        self.assertEqual(result.status, "verified")

    def test_inputs(self):
        p = JetSample(0, 0, 1)
        self.assertEqual(check_self_concordance([]).status, "verified")
        for invalid in (JetSample(0, 0, 0), JetSample(0, 0, 1, 2)):
            self.assertEqual(check_self_concordance([invalid]).status, "disproved")
        with self.assertRaises(ValueError):
            check_self_concordance([p, p])
        for bad in (True, 1.0, "1"):
            with self.assertRaises(TypeError):
                check_self_concordance([JetSample(0, bad, 1)])

    @unittest.skipUnless(find_spec("z3"), "requires interpolation extra")
    def test_exact_enumeration(self):
        from examples.self_concordance import survivors

        rules = set(survivors())
        self.assertEqual(len(rules), 311)
        self.assertIn(("outside", "d", "H^-0.5"), rules)
        self.assertIn(("left", "H^0.5", "K^0.5", "G", "+"), rules)
        self.assertNotIn(("outside", "d", "1"), rules)
