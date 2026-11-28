import unittest

from decidable import Term, dispatch, equality_implies
from decidable.fragments import EqualityImplicationClaim


class EqualityTests(unittest.TestCase):
    def test_congruence_propagates_through_hypothesis_and_two_functions(self):
        a, b, c, d = map(Term, "abcd")
        def f(t):
            return Term("f", (t,))
        def g(t):
            return Term("g", (t,))
        claim = EqualityImplicationClaim(g(b), g(d), ((a, c), (f(a), b), (f(c), d)))
        self.assertEqual(dispatch("equality", "equality_implies", claim).status, "verified")

    def test_functions_can_be_noninjective_and_have_fixed_points(self):
        a, b = map(Term, "ab")
        fa, fb = Term("f", (a,)), Term("f", (b,))
        self.assertEqual(equality_implies(a, b, equations=((fa, fb),)).status, "disproved")
        self.assertEqual(equality_implies(fb, b, equations=((fa, a),)).status, "disproved")
        self.assertEqual(equality_implies(Term("f", (fa,)), a, equations=((fa, a),)).status, "verified")

    def test_deep_syntactically_equal_terms_and_argument_order(self):
        a, b = map(Term, "ab")
        x, y = Term("h", (a, b)), Term("h", (b, a))
        self.assertEqual(equality_implies(x, y).status, "disproved")
        x, y = Term("a"), Term("a")
        for _ in range(1500):
            x, y = Term("f", (x,)), Term("f", (y,))
        self.assertEqual(equality_implies(x, y).status, "verified")

    def test_invalid_signature_and_claim_type(self):
        a = Term("a")
        with self.assertRaises(ValueError):
            equality_implies(a, Term("a", (a,)))
        with self.assertRaises(TypeError):
            Term("f", ("x",))
        self.assertEqual(dispatch("equality", "equality_implies", a).status, "unsupported")
