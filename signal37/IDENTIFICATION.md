# Which response can an exterior array identify?

The main H31 and H36 prediction task has **one** exterior record per query.
Here we ask a prior question, in a more informative experiment. Suppose we
knew the exact distribution of a measured exterior vector, for instance
from an infinite ensemble of independent replicas of the same physics.
Could two systems still predict opposite internal changes? This is about
identification of a response law. It differs from recovering one hidden
state and from ranking methods on a finite, shifted benchmark.

Sparse rulers and covariance sampling already use coordinate differences.
See [Romero, López-Valcarce and Leus](https://arxiv.org/abs/1311.0737) for
compression under structured second moments and
[Eldar, Li, Musco and Musco](https://arxiv.org/abs/1905.05643) for
finite-sample Toeplitz estimation. We specialize the question to **which
input filters survive a signed output contrast**. A full field covariance
need never be reconstructed. We make no priority claim for lag coverage.

## Setup

Use a zero-mean real second-order stationary field F on the integer
space-time lattice. The two spatial axes are oriented. Its covariance
k(d) equals k(−d). Reflection in space alone and reversal in time alone
are separate assumptions, neither used here. Let A be measured
space-time points at t ≤ 0, X = F(A), and P a subset of A. At every
query q, let Yq = F(q,2) − F(q,1). Define

    D = {a − b modulo simultaneous sign, a,b in A}
    (T_d)[q,p] = 1{(q,2) − p = d} − 1{(q,1) − p = d}
    C = Cov(Y,F(P)) = Σ_d k(d) T_d.

Take the representative with positive time when it is nonzero. Both
terms in T have positive time. The exterior law specifies each k in D.

## Sharp filter criterion

A scalar filter wᵀF(P) has a uniquely determined vector of covariances
with Y over this family of fields **if and only if**

    w belongs to the intersection of ker(T_d) over d outside D.

Sufficiency follows by substitution. For necessity take any violating
lag d, independent standard Gaussian lattice noise W, and 0 < a < 1.
The fields

    F±(z) = (W(z) ± a W(z − d)) / √(1 + a²)

are stationary with variance one and covariance ±a/(1+a²) at ±d, zero
at all other nonzero lags. The two exterior vectors have exactly the
same law N(0,I). Their cross moments differ by 2a T_d w/(1+a²).
Consequently even knowing the entire exterior distribution cannot
supply the missing direction universally. This is a uniform statement
over the indicated class. A particular law on the boundary of the
positive semidefinite cone or a more restrictive PDE prior may determine
more lags.

The following construction avoids any rank tolerance. For every
unknown d and each output cell q, the row T_d[q,:] contains either
nothing, one signed entry or two opposite entries. Join the indices of
two entries. Join a singleton to a common ground node. Each connected
component separate from ground supplies one indicator vector. These
indicators are a basis, since each equation forces equality along an
edge or a zero value. Cancellation across adjacent times can preserve
filters even if individual lead covariance entries are missing.
[Implementation](identify.py) checks the graph against dense matrix
rank and exact integer annihilation for each published design.

Let B collect independent surviving filters as columns. A best linear
mean-square predictor from U = BᵀF(P) is

    C B Cov(U)† U.

This prediction is unique almost surely even for singular Cov(U).
For a Gaussian field the formula is also the conditional mean and a
conditional spatial RMSE minimizer by central symmetry. It need not be
a conditional median for non-Gaussian data. For a full Gaussian
conditional distribution also require the contrast covariance
V = Cov(Y). Compute its signed lag coefficients by differencing in both
arguments. All nonzero coefficients must have measured lags for uniform
identification of V, by the same paired construction. Given V, the
remaining covariance is V − C B Cov(U)† Bᵀ Cᵀ. A gain in expected
**squared** error depends only on C and the exterior covariance.
Identification does not imply large gain, low conditional variance,
or a stable finite-sample inverse.

## A diagnostic pair with identical inputs

The pilot P comprises eight shared positions at frames 0 and −1.
The central response has 16 cells. The missing 10 × 10 region separates
every target by at least four cells along one axis from A. All within-
target spatial offsets are at most three on each axis. For an unknown
cross lag in this geometry, V therefore coincides in both fields.
With the original array and P = A, set G = a T_d/(1+a²). Draw identical
inputs X and independent E with covariance 2I − G Gᵀ. Construct
Y± = ±G X + E. These are exact coupled finite marginals. For any common
forecast f(X) the pair-averaged excess squared Euclidean error above
the two conditional means is

    E‖f(X)‖² + ‖G‖²_F.

The best common prediction is zero. Conditional on X the symmetric
mixture also minimizes expected spatial RMSE at zero. These fields are
a rigorous counterexample within the broad stationary class. They are
not a claim of identical records in a particular acoustic or convection
simulation. The counterexample cannot establish impossibility with a
known wave equation, known spectrum or informative additional data.

## Geometry before any fit

The [layout inventory](basis.csv) counts equivalence only by simultaneous
sign. [Coverage](coverage.csv) also tabulates deliberately stronger
symmetries. For P = A the original 75 measurements have **zero** of
2,400 required lead entries. For the common pilot there are 288 distinct
oriented cross lags and 74 additional within-target contrast lags
including zero. The following counts use P = pilot.

|Array|Distinct positions|Readings|Unknown cross lags|Unknown contrast lags|Filter dimension of 16|
|---|---:|---:|---:|---:|---:|
|fixed|20|75|288|42|0|
|cover20|20|75|30|33|0|
|cover25|25|75|0|6|16|
|risk24|24|75|0|3|16|
|risk25|25|75|0|0|16|

The [risk25 schedule](optimal.json) takes 25 readings at each of
0 and −1, five at −2 and 20 at −3. This is a constructive upper
bound. We do not assert that 25 sites are necessary. It certifies a
forecast using the pilot after calibration on **all 75** exterior
coordinates. It does not identify the best predictor using all 75
query values, for which the surviving filter dimension is only 24.
Increasing physical locations changes instrument cost even with a
fixed number of readings. Every predictive comparison must state
which cost, if any, is held constant.
