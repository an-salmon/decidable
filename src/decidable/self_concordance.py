"""Exact one-dimensional C^3 interpolation. See docs/self-concordance.md."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from .report import CheckResult


@dataclass(frozen=True)
class JetSample:
    """Values of x, f', 1/sqrt(f'') and optionally the derivative of that radius."""

    x: int | Fraction
    gradient: int | Fraction
    radius: int | Fraction
    slope: int | Fraction | None = None


def _exact(value: object) -> Fraction:
    if type(value) not in (int, Fraction):
        raise TypeError("sample coordinates must be int or Fraction")
    return Fraction(value)


def check_self_concordance(samples: Sequence[JetSample]) -> CheckResult:
    """Decide existence of an interpolant with f'' > 0 on the real line.

    Samples must be strictly ordered. A disproof identifies a point or the
    left index of an offending interval, using zero-based indexing.
    """
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        raise TypeError("expected a sequence of JetSample objects")
    points = []
    slopes = []
    for sample in samples:
        if not isinstance(sample, JetSample):
            raise TypeError("expected JetSample")
        x, g, a = map(_exact, (sample.x, sample.gradient, sample.radius))
        if points and x <= points[-1][0]:
            raise ValueError("sample locations must be strictly increasing")
        points.append((x, g, a))
        slopes.append(None if sample.slope is None else _exact(sample.slope))

    scope = f"C^3 standard self-concordant interpolant on R with f'' > 0 at all points, {len(points)} samples"
    for i, (_, _, a) in enumerate(points):
        if a <= 0 or (slopes[i] is not None and abs(slopes[i]) > 1):
            return CheckResult("disproved", scope, f"Invalid radius or slope at point {i}")

    for i, ((x, g, a), (y, h, b)) in enumerate(zip(points, points[1:])):
        d, gap = y - x, h - g
        if abs(b - a) > d:
            return CheckResult("disproved", scope, f"Radius changes too fast on interval {i}")
        if abs(b - a) == d:
            if gap * a * b != d:
                return CheckResult("disproved", scope, f"Wrong gap on saturated interval {i}")
            forced = (b - a) / d
            for j in (i, i + 1):
                if slopes[j] is not None and slopes[j] != forced:
                    return CheckResult("disproved", scope, f"Incompatible forced slope at point {j}")
                slopes[j] = forced
        else:
            total = 1 / a + 1 / b
            if (a + b + d) * (total - gap) >= 4:
                return CheckResult("disproved", scope, f"Gap at or below lower limit on interval {i}")
            if (a + b - d) * (total + gap) >= 4:
                return CheckResult("disproved", scope, f"Gap at or above upper limit on interval {i}")
    return CheckResult("verified", scope, "All interval bounds and shared slopes are compatible")
