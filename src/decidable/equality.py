"""Ground equality entailment for single-sorted uninterpreted functions."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .report import CheckResult


@dataclass(frozen=True)
class Term:
    """A named constant or an application of a fixed-arity function."""

    symbol: str
    arguments: tuple[Term, ...] = ()

    def __post_init__(self):
        if type(self.symbol) is not str or not self.symbol:
            raise ValueError("a symbol must be a nonempty string")
        if type(self.arguments) is not tuple or not all(isinstance(t, Term) for t in self.arguments):
            raise TypeError("arguments must be a tuple of terms")


def equality_implies(left: Term, right: Term, *, equations: Sequence[tuple[Term, Term]] = ()) -> CheckResult:
    """Decide whether the ground equations entail left = right in every model."""
    terms = []
    indices = {}
    arities = {}

    def index(term):
        if not isinstance(term, Term):
            raise TypeError("equality operands must be terms")
        # Postorder by object identity avoids recursive hashing of deep terms.
        stack = [(term, False)]
        while stack:
            node, ready = stack.pop()
            if id(node) in indices:
                continue
            if ready:
                arity = len(node.arguments)
                if arities.setdefault(node.symbol, arity) != arity:
                    raise ValueError(f"inconsistent arity for {node.symbol!r}")
                indices[id(node)] = len(terms)
                terms.append(node)
            else:
                stack.append((node, True))
                stack.extend((child, False) for child in node.arguments)
        return indices[id(term)]

    goal = index(left), index(right)
    hypotheses = [(index(a), index(b)) for a, b in equations]
    nodes = [(node.symbol, tuple(indices[id(t)] for t in node.arguments)) for node in terms]
    parent = list(range(len(nodes)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def merge(i, j):
        i, j = root(i), root(j)
        if i == j:
            return False
        parent[i] = j
        return True

    for a, b in hypotheses:
        merge(a, b)
    changed = True
    while changed:
        changed = False
        representatives = {}
        for i, (symbol, arguments) in enumerate(nodes):
            key = symbol, tuple(root(arg) for arg in arguments)
            if merge(i, representatives.setdefault(key, i)):
                changed = True

    scope = "All single-sorted interpretations satisfying the supplied ground equations"
    if root(goal[0]) == root(goal[1]):
        return CheckResult("verified", scope, "Congruence closure identifies the goal terms")
    return CheckResult("disproved", scope, "The goal terms are distinct in the quotient model")
