"""Logarithm normalization and its original domain guard."""

import unittest

from sympy import Add, Mul, Pow, Rational, exp, log, symbols

from decidable._quadrature_identity import same_closed_form
from decidable.parameters import PositiveParameters
from decidable.quadrature import verify_quadrature


def ln(argument):
    # Exercise the checker, not SymPy's eager logarithm simplifications.
    return log(argument, evaluate=False)


class LogNormalizationTests(unittest.TestCase):
    def setUp(self):
        self.p, self.q = symbols("p q")
        self.parameters = PositiveParameters((self.p, self.q))

    def same(self, left, right):
        return same_closed_form(left, right, self.parameters)

    def test_public_gap_quadrature(self):
        p, gap = self.p, self.q
        field = self.parameters.field
        result = verify_quadrature(-1, field.from_sympy(p),
                                   field.from_sympy(p + gap), ln((p + gap)/p),
                                   parameters=self.parameters)
        self.assertEqual(result.status, "verified")
        wrong = verify_quadrature(-1, field.from_sympy(p),
                                  field.from_sympy(p + gap), ln((p + gap)/p) + 1,
                                  parameters=self.parameters)
        self.assertEqual(wrong.status, "inconclusive")

    def test_expanded_multivariate_products_and_multiplicities(self):
        p, q = self.p, self.q
        numerator = ((2*p + q + 1)**3 * (p + 3*q)**2).expand()
        denominator = (p*q*(q + 1)**2).expand()
        expected = 3*ln(2*p + q + 1) + 2*ln(p + 3*q) - ln(p) - ln(q) - 2*ln(q + 1)
        self.assertTrue(self.same(ln(numerator/denominator), expected))
        self.assertFalse(self.same(ln(numerator/denominator), expected + ln(p)))

    def test_rational_units_and_primitive_associates(self):
        p, q = self.p, self.q
        self.assertTrue(self.same(ln((2*p + 2*q)/3), ln(p + q) + ln(2) - ln(3)))
        self.assertTrue(self.same(ln((p + q)/6), ln(5*p + 5*q) - ln(30)))
        self.assertTrue(self.same(ln((-2*p - 2)/(-3*q - 3)),
                                  ln(p + 1) - ln(q + 1) + ln(Rational(2, 3))))
        self.assertFalse(self.same(ln(2*p + 2*q), ln(p + q)))

    def test_rational_constants_without_parameters(self):
        left = ln(Rational(72, 175))
        right = 3*ln(2) + 2*ln(3) - 2*ln(5) - ln(7)
        self.assertTrue(same_closed_form(left, right, None))
        self.assertTrue(same_closed_form(ln(Rational(1, 8)), -3*ln(2), None))
        self.assertTrue(same_closed_form(ln(1), 0, None))
        self.assertFalse(same_closed_form(ln(12), ln(2) + ln(3), None))
        self.assertEqual(verify_quadrature(-1, 3, 8, ln(Rational(8, 3))).status,
                         "verified")

    def test_mixed_sign_irreducible_factor(self):
        p = self.p
        # Both sides contain log|p**2-p+1|, although a standalone log of
        # that factor cannot pass the existing coefficient-sign guard.
        self.assertTrue(self.same(ln(p**3 + 1) - ln(p + 1),
                                  ln(p**4 + p**2 + 1) - ln(p**2 + p + 1)))
        with self.assertRaises(ValueError):
            self.same(ln(p**2 - p + 1), ln(p**2 - p + 1))

    def test_symbol_power_uses_shared_atom(self):
        p = self.p
        self.assertTrue(self.same(ln(Pow(p, Rational(-3, 2), evaluate=False)),
                                  -Rational(3, 2)*ln(p)))
        self.assertTrue(self.same(ln((p**2 + p)/p), ln(p + 1)))
        self.assertTrue(self.same(ln(p**3), 3*ln(p)))

    def test_polynomial_context_and_other_special_atoms(self):
        p, q = self.p, self.q
        self.assertTrue(self.same((ln(p*q) + exp(p))**2,
                                  (ln(p) + ln(q) + exp(p))**2))
        self.assertFalse(self.same(ln(p + q), ln(p) + ln(q)))
        self.assertFalse(self.same(ln(p), exp(p)))

    def test_reject_nonpositive_and_unproved_arguments_before_cancellation(self):
        p, q = self.p, self.q
        for argument in (0, -1, -p, p-q, (p-q)**2, (p-q)**-2):
            term = ln(argument)
            cancelled = Add(term, Mul(-1, term, evaluate=False), evaluate=False)
            with self.subTest(argument=argument), self.assertRaises(ValueError):
                self.same(cancelled, 0)
        with self.assertRaises(ValueError):
            self.same(ln(-2), ln(-2))
        self.assertEqual(verify_quadrature(0, 1, 2, ln(-p),
                                           parameters=self.parameters).status, "unsupported")

    def test_original_poles_are_not_erased_by_factorization(self):
        p, q = self.p, self.q
        bad = Mul(p-q, Pow(p-q, -1, evaluate=False), evaluate=False)
        with self.assertRaises(ValueError):
            self.same(ln(bad), 0)
        with self.assertRaises(ValueError):
            self.same(ln(Pow(0, -1, evaluate=False)), 0)
        # The identical shape with a certified nonzero factor is legitimate.
        good = Mul(p+q, Pow(p+q, -1, evaluate=False), evaluate=False)
        self.assertTrue(self.same(ln(good), 0))

    def test_unsupported_syntax_stays_unsupported(self):
        p = self.p
        for argument in (symbols("foreign", positive=True), exp(p), Rational(1, 2)*1.0):
            with self.subTest(argument=argument), self.assertRaises(TypeError):
                self.same(ln(argument), 0)
        with self.assertRaises(TypeError):
            self.same(log(p, 2, evaluate=False), 0)
        with self.assertRaises(TypeError):
            self.same(ln(Pow(p+1, Rational(1, 2), evaluate=False)), 0)
        # Outer reciprocal of a logarithm still has no rational sign proof.
        with self.assertRaises(TypeError):
            self.same(Pow(ln(p), -1, evaluate=False), 0)

    def test_generator_order_is_consistent(self):
        p, q = self.p, self.q
        for order in ((p, q), (q, p)):
            parameters = PositiveParameters(order)
            self.assertTrue(same_closed_form(ln((p + 2*q)**2),
                                             2*ln(p + 2*q), parameters))


if __name__ == "__main__":
    unittest.main()
