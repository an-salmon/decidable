# Finite interpolation for scalar self-concordance

Given strictly increasing locations $x_i$, prescribe $g_i=f'(x_i)$,
$a_i=1/\sqrt{f''(x_i)}$ and optionally $v_i=r'(x_i)$ where
$r=1/\sqrt{f''}$. Thus $f'''(x_i)=-2v_i/a_i^3$. The checker accepts
integers and fractions in these coordinates, including the radius itself.
It decides existence of a $C^3$ function on the whole real line with
$f''>0$ and $|f'''|\le 2(f'')^{3/2}$. This gives the same finite derivative
data as allowing any open interval containing the observations.

## Criterion

Require $a_i>0$ and $|v_i|\le1$ whenever supplied. On each consecutive
pair put $d=x_{i+1}-x_i$, $G=g_{i+1}-g_i$, $a=a_i$, $b=a_{i+1}$.
Reject $|a-b|>d$. There are two remaining cases.

* If $|a-b|=d$, require $abG=d$ and force both endpoint slopes to
  $(b-a)/d$. All assignments at each sample must agree.
* If $|a-b|<d$, require both strict inequalities
  $$ (a+b+d)(1/a+1/b-G)<4,\qquad
     (a+b-d)(1/a+1/b+G)<4. $$

The first strict condition implies $G>0$ by $1/a+1/b\ge4/(a+b)$.
Consequently the second is automatic when $d\ge a+b$.

For example, the triples $(x,g,a)=(0,0,1),(1,1/2,2),(2,1,1)$ pass
each two-point test separately. Together they force slopes $+1$ and
$-1$ at the middle point, which rules out a $C^3$ interpolant.

## Proof

Differentiation gives $|r'|\le1$. Conversely a positive $C^1$ radius with
this derivative bound gives the required regularity and self-concordance
by integrating $f''=1/r^2$ twice. On a translated interval $[0,d]$,
$G=\int_0^d r(t)^{-2}\,dt$ and
$$ L(t)=\max(a-t,b-d+t)\le r(t)\le U(t)=\min(a+t,b+d-t). $$

Saturation forces a straight line and integration gives $G=d/(ab)$.
In the slack case integration of $U^{-2}$ on either side of its peak
gives $1/a+1/b-4/(a+b+d)$. When $d<a+b$, integration of $L^{-2}$
gives $4/(a+b-d)-1/a-1/b$. Equality at either finite bound would
force pointwise equality with the corresponding envelope by continuity.
Each envelope has an interior corner, so equality is impossible.

To prove sufficiency, fix **any** two endpoint slopes in $[-1,1]$ in the
slack case. The following approximation preserves endpoints exactly.
For any positive polygonal admissible radius $P$, approximate its step
derivative in $L^1$ by continuous piecewise linear functions in $[-1,1]$,
using short ramps at jumps and at the ends to impose the specified
slopes. Their integrals tend to $b-a$. To correct each integral, mix the
approximant with a fixed continuous function having the same endpoint
slopes and integral strictly above or below $b-a$, as needed. Both
correctors exist by using a plateau at $+1$ or $-1$ with short end ramps,
since $|b-a|<d$. The mixing coefficient tends to zero. Integrate from
$a$ to obtain radii converging uniformly to $P$, eventually positive and
with the required slopes and values. Their inverse-square integrals converge.

Apply this to $U$ and, if positive, $L$. For $d\ge a+b$ use instead
$\max(L,\epsilon)$ for $0<\epsilon<\min(a,b)$. Its plateau has length
$d-a-b+2\epsilon$, so the integral diverges as $\epsilon$ decreases to
zero, including at $d=a+b$. Thus we can bracket any admissible $G$
by two smooth-enough radii with identical endpoint data. Their convex
mixtures preserve those data, positivity and the derivative bound. The
integral varies continuously, giving the prescribed value exactly.

Assign zero to all still-free slopes. Glue adjacent radii with matching
derivatives. At each outer end ramp its derivative continuously to zero
over a distance shorter than half the endpoint radius, then continue
constantly. This yields a global positive $C^1$ radius. Choose the first
integration constant to match the initial gradient. The same extension
works for one sample, and a quadratic handles the empty list.

## Decision scope and replay

Clearing positive denominators gives a semialgebraic description.
Real closed field decision applies to algebraic claims about a fixed
finite tuple of these observations, with auxiliary real variables as
needed. This does not eliminate alternating quantification over points
of one unknown function. Function values and multivariate jets are
outside the implementation.

The [example](../examples/self_concordance.py) replays the
[Scratch grammar](https://github.com/asalmonmm-hue/Scratch/blob/9b4898acb535bb4d5e057e6f2955f4f51375a33e/ipm-conjectures/signatures/geometry.py).
It uses distinct points, $H=a^{-2}$, $K=b^{-2}$, and the positive
distances $d,G$. For interior pairs use the criterion above. For domain
tests only, allow an open interval with blow-up at finite ends as in
[Nemirovski and Todd, §2.1](https://www2.isye.gatech.edu/~nemirovs/Published.pdf).
An exterior point at distance $d$ is possible exactly when $d\ge a$.
Indeed a nearer boundary would leave $r$ bounded away from zero, hence
bounded curvature and finite function value there. The example
$-\log(a-t)$ at zero realizes every such exterior test in the positive
direction. This justifies using the same $d,a$ for a quadratic interior
probe and a separate logarithmic exterior probe.

Install the optional solver with `python -m pip install -e '.[interpolation]'`
and run `python examples/self_concordance.py`. Rational witnesses eliminate
17,309 of 17,620 formulas. Positivity proves 300 survivors directly.
Z3 checks the remaining 11 by seeking a counterexample in nonlinear real
arithmetic, with positive square-root variables for the distances.
An unknown solver result raises an exception. These decisions assume the
analytic reduction proved above and trust the solver for unsatisfiability.
