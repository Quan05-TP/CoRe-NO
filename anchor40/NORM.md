# When can a correction beat a reference under every candidate law?

[Implementation](minor.py) · [The finite-state version](../hull39/THEORY.md)

**Setting.** At a fixed exterior record subtract one reference field
from each hidden outcome. The residual Y is random. Use Euclidean
coordinates divided by the square root of the number of cells so
that the norm here is exactly the spatial RMS. Let P₁,…,Pₗ denote a
finite list of conditional distributions of Y with finite first
moments. The task is to find one correction a that strictly improves
the expected norm under every listed law. Individual states can
lose. All guarantees below are conditional on the list. Source fit,
posterior confidence and a good match at the exterior do not imply
membership of an unknown target law.

For law j define

    Gⱼ(a) = Eⱼ[‖Y‖ − ‖Y − a‖]
    gⱼ = Eⱼ[1{‖Y‖ > 0} Y/‖Y‖]
    mⱼ = Pⱼ(Y = 0).

A zero denominator contributes the zero vector to g. Then

    ∃ a, minⱼ Gⱼ(a) > 0  iff  0 ∉ conv ⋃ⱼ B(gⱼ, mⱼ).

Here B is a closed Euclidean ball. Equivalently the minimum over all
probability vectors λ of ‖Σ λⱼ gⱼ‖ − Σ λⱼ mⱼ is positive. Thus two
laws with the same conditional means can give different answers. In
one dimension Y = 1 surely favors a positive update. A second law
with Y = −1 with probability 3/4 and Y = 7 otherwise has the very same
mean but favors a negative update. No common correction improves both.

**Proof.** Along a unit direction u the right derivative at zero is
gⱼ·u − mⱼ, by dominated convergence with difference quotients bounded
by one. Each gain is concave, so any common strict improvement requires
these derivatives to be positive. Conversely positive derivatives for
a finite list give a common sufficiently small step. Strict separation
of zero from the compact convex hull is equivalent to existence of the
direction. For fixed mixture weights the set of convex combinations
is a ball of center Σ λⱼ gⱼ and radius Σ λⱼ mⱼ. This proves both
forms. It also protects against arbitrary mixtures of the listed laws,
since gain is linear in the law. If all gain functions are replaced by
fractional gains with positive fixed denominators the strict sign test
is unchanged. At a zero denominator a strict improvement is impossible.

## A finite safe step for an empirical list

Choose a cutoff c ≥ 0. Redefine g to retain only atoms of length
greater than c, m to include every remaining atom, and put

    hⱼ = Eⱼ[1{‖Y‖ > c}/‖Y‖]
    Lⱼ(a) = gⱼ·a − mⱼ‖a‖ − hⱼ‖a‖²/2.

Use the zero convention and finite h. The concave square root lies
below its tangent at a positive squared residual. The reverse triangle
inequality bounds each discarded atom's gain below by −‖a‖. These
give Gⱼ(a) ≥ Lⱼ(a) for every step, without smoothing the loss. For
c = 0 on finite support the best minimum L is positive precisely when
a common strict improvement exists. Increasing c can be conservative.

The maximum of minⱼ Lⱼ over a is

    min_{λ in simplex} (‖Σ λⱼgⱼ‖ − Σ λⱼmⱼ)₊² / (2 Σ λⱼhⱼ).

When the denominator vanishes the numerator is zero, and the value
is zero. In fact a law with h = 0 already rules out positive lower
gain. Otherwise all h are positive and the optimum lies within a
common compact ball by the quadratic penalty. Concave-linear minimax
permits exchanging a and λ. The inner optimum points along the mixed
g with length (‖g‖ − m)₊/h. For any trial λ this supplies a dual
upper bound for the **minorant** game. Any trial correction supplies a
primal lower bound by taking its worst listed minorant. The routine
keeps the better of the best step so far and the zero step, even if it
stops early. For h > 0 the mixture derivative equals the individual
minorants at the inner optimizer, so shifting mass from the greatest
toward the least payoff and bisecting the line derivative decreases
the upper bound in exact arithmetic. The gap does not bound the gap
to optimal real-world risk.

Run `python -m anchor40.minor`. The CPU test checks exact inequality
directions for 640 double precision random mixtures, including zero
atoms and truncation, and examples with no direction, an atom at zero,
and an analytic optimum. Largest observed surrogate gap 4.09 × 10⁻⁶.
This is an optimization check only. Predicting which laws plausibly
hold from the exterior and transporting their residual directions
remain separate problems.
