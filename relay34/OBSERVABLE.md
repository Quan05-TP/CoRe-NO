# What exterior consistency can establish

There are 75 observed scalars at 20 sites, providing 55 independent
first differences. Keep the original readings for the estimator. The
[geometric model](geometry.py) imposes the differences alone as exact
linear constraints on a set of space-time modes. Work in units of
one observed RMS difference. Ignore the degenerate constant history in
the following discussion. The neural calculation protects the zero
divisor and outputs zero on exact constants at operational precision.

Let B map coefficient vector a to the differences d, and C map it to
all 160 changes in the target strip. The proposed family uses two
quadratures of damped or windowed particles with joint spatial and
temporal phase. The coordinates are cellular distances and frame
indices. They have no calibration in physical seconds. If B has full
row rank, the complete set of possible predictions satisfying the
difference constraints is

    C B† d + C (I − B† B) z.

B† is its minimum-norm right inverse. The two terms can be implemented
as fixed matrix products, with no iterative solve on test data. The
first is the interpolant. In the second term a learned function of
the 75 values supplies z. The model is trained on synthetic data to
predict a plausible interior correction and its risk. In [the reader](continuation.py)
each reflection has its own pair of matrices. After undoing each
reflection, the average lies in the mean of the four affine sets.
Each member matches d in its own latent coordinates. Auxiliary
supervision addresses the phase product at depth one relative to
each deeper point. It does not provide an extra sensor at inference.

### A sharp conditional ambiguity calculation

For a row vector l, a scalar response l C a is fixed by d for every
feasible a exactly when l C (I − B† B) vanishes. Along any nonzero
projection we can move in both directions in the kernel without
changing d. For a Euclidean energy bound ‖a‖ ≤ R, the feasible interval
has midpoint l C B† d and radius

    sqrt(R² − ‖B† d‖²) ‖l C (I − B† B)‖.

This follows by orthogonality and equality in Cauchy–Schwarz. A negative
radicand rejects the energy bound. For the vector of responses the
minimax Euclidean error over this ball equals the square-root term
times the largest singular value of C (I − B† B). Opposite singular
vectors give the lower bound by the triangle inequality. The midpoint
attains it. With a simulated prior we may improve mean error at the
expense of worst-case error. A network cannot reduce this worst-case
ambiguity using d alone.

### A limitation found before any new test answers

For the reference 512-column dictionary B has rank 55 and C (I − B† B)
has rank **160** in double precision. The 16-dimensional center is
also unconstrained in the absence of an energy limit. A perfect fit to
d here cannot certify a single target coordinate. Our learned model can
still use other measured levels, source priors and the conditional
distribution of corrections. Any advantage must survive an independent
transfer comparison, rank and phase controls, and a measured risk
comparison. Removing the affine offset, changing the modal basis,
zeroing distance or time on the target side, and an unrestricted
coordinate decoder test these different explanations. The earlier
nonlinear [ambiguity pairs](../resolve31/development/PAIR_RESULTS.md)
probe the actual flow law and have a different meaning. This linear
calculation makes no impossibility claim about every permissible PDE.
