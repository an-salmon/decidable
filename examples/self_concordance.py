"""Decide the bounded two-point grammar from Scratch with exact arithmetic."""

from itertools import combinations_with_replacement, permutations, product
from fractions import Fraction as F

import z3

from decidable import JetSample, check_self_concordance


def atoms(p, q, a, b):
    # p=sqrt(d), q=sqrt(G), a=1/sqrt(H), b=1/sqrt(K).
    values = {"1": 1}
    for key, root in zip("dHKG", (p, 1 / a, 1 / b, q)):
        for suffix, power in zip(("", "^-1", "^0.5", "^-0.5", "^2"), (2, -2, 1, -1, 4)):
            values[key + suffix] = (root ** power if power > 0 else 1 / root ** (-power))
    return values


def candidates(keys):
    for i, j in permutations(keys, 2):
        if not set(i + j) & set("KG"):
            yield ("inside", i, j)
            yield ("outside", i, j)
    for i in keys:
        for j, k in combinations_with_replacement(keys, 2):
            if len(set(i + j + k) & set("dHKG")) >= 2:
                for op in ("+", "*"):
                    yield ("left", i, j, k, op)
                    yield ("right", i, j, k, op)


def violation(rule, v):
    kind, i, j, *tail = rule
    if kind == "inside":
        return v[i] >= v[j]  # membership implies strict comparison
    if kind == "outside":
        return v[i] < v[j]   # strict comparison implies membership
    k, op = tail
    rhs = v[j] + v[k] if op == "+" else v[j] * v[k]
    return (v[i] > rhs) if kind == "left" else (v[i] < rhs)


def survivors():
    # Eliminate false claims cheaply with realizable rational probes.
    rules = list(candidates(atoms(*([F(1)] * 4))))
    print("Candidates", len(rules))
    for p, a in product(map(F, ("1", "1/4", "4", "1/16", "16")), repeat=2):
        d = p * p
        gap = d / a**2
        if check_self_concordance([JetSample(0, 0, a), JetSample(d, gap, a)]).status != "verified":
            raise ArithmeticError("quadratic probe failed")
        v = atoms(p, p / a, a, a)
        rules = [r for r in rules if (r[0] == "outside" and d < a) or not violation(r, v)]
    print("After quadratic and exterior tests", len(rules))
    # -log on Pythagorean pairs gives rational square roots of d and G.
    for scale in map(F, ("1", "1/16", "16", "1/256", "256")):
        for u, v, t in [(3, 5, 4), (4, 5, 3), (5, 13, 12), (9, 41, 40)]:
            for i, j in [(u, v), (v, u)]:
                a, b = (i * scale)**2, (j * scale)**2
                values = atoms(t * scale, t / (i * j * scale), a, b)
                rules = [r for r in rules if r[0] == "outside" or not violation(r, values)]
    print("After logarithmic tests", len(rules))
    grid = [F(2)**i for i in range(-5, 6)]
    for p, q, a, b in product(grid, repeat=4):
        if abs(a - b) > p * p:
            continue
        if check_self_concordance([JetSample(0, 0, a), JetSample(p * p, q * q, b)]).status == "verified":
            values = atoms(p, q, a, b)
            rules = [r for r in rules if r[0] == "outside" or not violation(r, values)]
    print("After interpolation tests", len(rules))
    p, q, a, b = z3.Reals("p q a b")
    d, gap = p * p, q * q
    ab = a * b
    interior = z3.And(
        a - b < d, b - a < d,
        (a + b + d) * (a + b - ab * gap) < 4 * ab,
        (a + b - d) * (a + b + ab * gap) < 4 * ab,
    )
    saturated = z3.And(z3.Or(a - b == d, b - a == d), ab * gap == d)
    v = atoms(p, q, a, b)
    for r in rules:
        if r[0] == "left" and r[-1] == "+" and r[1] in r[2:4]:
            yield r  # positivity
            continue
        solver = z3.SolverFor("QF_NRA")
        solver.add(p > 0, q > 0, a > 0, b > 0)
        solver.add(d >= a if r[0] == "outside" else z3.Or(interior, saturated))
        solver.add(violation(r, v))
        result = solver.check()
        if result == z3.unknown:
            raise RuntimeError(solver.reason_unknown())
        if result == z3.unsat:
            yield r


if __name__ == "__main__":
    valid = list(survivors())
    print("Valid", len(valid))
    for rule in valid:
        if rule[0] != "left" or rule[-1] != "+" or rule[1] not in rule[2:4]:
            print(*rule)
