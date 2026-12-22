# Learning whether an intervention changes the predicted interior

An exterior measurement can resolve a known ambiguity for a given
physical prior. It cannot in general identify the hidden dynamics. The
model should estimate a response and a *conditional risk difference*
between concrete decisions that use that response. All comparisons on a
particular input must use the same information, including the knowledge
built into the candidate priors. We distinguish geometric uniqueness from
a gain in expected performance.

## Two tests of the same propagation rule

H15 measured the external pressure over a wide interval and temperature
at two nearby depths. Here both plans have identical cost and are feasible
on two new families of blind files. A good propagation rule must predict
the signed change deep inside, with no interior observation. It should
also anticipate a new measurement at the edge when that entire station's
history is removed. A method that only interpolates along time might pass
one-step validation at an existing station but fail the second check.

We use the following identity. Split observation features into an earlier
or more distant group U and an innovation V orthogonal to U under a
reference training distribution. For an output coefficient T, define

    b = projection of T onto span(U)
    d = projection of T onto span(V)
    variance removed by V = E[d²]

The exact identity holds under orthogonal least squares, with a
population criterion. A neural predictor outside the fitting distribution
has no such guarantee. Test whether it can estimate the actual difference

    D = (T − b)² − (T − b − d)² = 2 d (T − b) − d².

For the decision to preserve a coefficient, b is zero and d is the
forecast itself. For the decision to add a set of readings, b can be a
pilot estimate. A signed average of D weights high-impact mistakes. Binary
classification of D > 0 can give the wrong action, even when calibrated.
In the final physical metric we therefore measure trajectory RMSE in
addition to the per-band energy difference.

## Why time and scale belong in the same operator

For stationary linear response with an unknown dispersion law, the
conditional cross-covariance depends on both spatial and temporal
displacement. A displacement has real and imaginary quadratures
that compose by complex multiplication. A temporal phase drift can be
indistinguishable from a change of length scale at a single distance.
At mixed distances one can compare *relative* phase. Distinct physical
systems can share a coarse-to-fine projection rule without sharing a
numerical dispersion relation.

We include a more general alternative to hand-designed waves. Learn
the relation between delayed nested groups and signed output modes from
the source distribution. Estimate the transformations on a disjoint fit
subset and keep the query independent of every other query. The
experimental question is whether the resulting interactions outperform
earlier covariance filters, standard neural predictors and strong
same-data regression. A rank witness in H15 still rules out any
distribution-free promise of exact recovery.
