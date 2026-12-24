# Propagation of identifiable changes

[Implementation](response.py) · [Prior evidence](ORBIT.md) ·
[Paired simulation](quartet.py) · [Comparisons](COMPARATORS.md).

## What can be identified?

Let four rows of X be the exterior measurements under an intervention,
with corresponding strips Y. Write H for the three signed contrasts
orthogonal to the quartet average, and D for differencing consecutive
observations at each site, rescaled by the square root of their time
separation. An estimate from a single row x is

    F(x) = b(x) + L(x)[xD].

The background b is not forced to vanish when the visible boundary is
still. It may encode typical responses or conceal failures of the second
path. Accordingly measuring F alone cannot establish the mechanism.
During training only, each of the four contexts is required to send
the same three *measured* changes through the same map that produced
its response, comparing L(x)[HXD] to HY. Also penalize HF(X) − HY.
These are different constraints. At inference a row has neither its
quartet mean nor a pair. A detached head estimates the probability
that each of the three eventual signed predictions improves on zero.

The subspace restriction has a quantitative implication. Set U = HXD,
V = HY after any fixed input metric and output projection. If the
operator has norm at most K, then for each unit left singular vector
a of U with singular value s, the directional residual obeys

    ||aᵀ(V − UL)||₂ ≥ max(0, ||aᵀV||₂ − sK).

Sum the squares over the orthonormal left singular vectors. This
follows from the reverse triangle inequality and submultiplicativity.
At s = 0 the error component is unavoidable for any frozen map. Full
row rank makes unrestricted fitting of three secants uninformative.
K is a diagnostic, not an imposed universal Lipschitz constant.
The composite F can change its context and b. The bound does not
apply to F without a further assumption. A complementary, model-free
two-point check under bounded measurement noise is that the two
observation balls overlap when their centers are no farther than twice
the noise radius. At a point of overlap a common prediction incurs
worst-case error at least half the distance between the two targets.
This is a worst-case statement, not an error floor on the noiseless test.

## Phase and scale

For each of four reorientations the action is a learned projection of
the observed change, with a conditional diagonal gain and a shared
readout. The static and alternating temporal modes have independent
real outputs. The two remaining quadratures are reconstructed as a sum
of eight complex components per transverse band and wall. Each has
an amplitude linear in the change at fixed context, and powers zero
through four of a single learned complex multiplier. The two directions
are initialized at opposite signs of four phase advances. Damping is
positive and below 1.08. Two staggered Givens rotations exchange
transverse bands with a depth-dependent angle. They have the same
action on both quadratures. Transforms are undone and averaged after
mapping back to physical coordinates. For fixed conditioning, linearity
in the change and zero response to a static exterior follow by composition.

Each temporal quadrature has eight incoming components for five
depths. This representation is deliberately overcomplete for a
heterogeneous hidden medium. A path's phase is **not uniquely identified**
by such a fit. Reversal can even be absorbed by permuting the directions
and changing the signs of the learned angles. Compare no changes to
nominal phase, zero phase advance, independent depth, removal of
cross-scale mixing, shuffled depth, unweighted contrasts, no frozen
operator loss, no background, a level-blind version and direct output.
Interpret a favorable end metric alongside direct signed-response
quality, transfer on unseen examples and actual reliability.
No test has yet established these claims in this document.

`python -Bm continuum25.response` checks both geometries, permutation
and singleton invariance, finite gradients, checkpoint restoration,
and superposition and null inputs of the frozen response.
