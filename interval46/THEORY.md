# What can a sparse array identify from the outside?

Suppose the joint law of the 75 raw readings is known. For instance we
could have infinitely many replicas of one stationary experiment. We
ask which linear combinations of readings have a known covariance with
**every** target change. This is an upper bound on the information in
one query under the assumptions below.

Use an unknown zero-mean real second-order stationary process on the
integer space-time grid. Simultaneous sign reversal preserves a
covariance lag. Reversing just the time coordinate need not. No isotropy
or known dispersion is assumed. This extends [H37](../signal37/IDENTIFICATION.md)
and the references there on covariance sampling and sparse rulers.
The layouts are in [geometry.py](geometry.py). Measurement noise, if
present in the following argument, is either part of the same field
or independent of it with a known covariance that can be subtracted.

## Identification

Let X contain the 75 readings at sites A. Let Y be the 16 signed
increments in the hole from h−1 to h. D is the set of lags A−A
modulo simultaneous sign. Write C = Cov(Y,X) = Σ k(d) T_d. An entry of
T_d is the indicator that the late target minus the input has lag d
minus the corresponding early indicator. Define S_d similarly by
expanding Cov(Y,Y) with signs +,−,−,+ on its four products.

**Claim.** The filters b for which Cov(Y,bᵀX) is identified for every
admissible law are exactly the intersection of the nullspaces of
T_d for d outside D. The full response covariance is identified if
and only if each S_d outside D vanishes.

D suffices to read off all k(d) it contains from Cov(X,X). For the
converse choose one nonzero missing lag d and spectra
1 ± 2ε cos(dᵀω) on the frequency torus with 0 < ε < 1/2. They are
nonnegative, normalized and differ only at the two signed copies of d
in covariance space. The corresponding real Gaussian fields have
identical laws on X. The two cross-covariances differ by 2ε T_d and
the target covariances by 2ε S_d. Consequently failure of any one
of the nullspace conditions is witnessed by a pair of valid laws.
This also shows why a pointwise lower bound on prediction error over
*all* stationary fields would be too strong. A field with a more
restrictive law may be perfectly predictable.

## Audit of this experiment

Run `python -B -m interval46.theory` to reproduce the integer tables and
rational elimination in [theory.py](theory.py). Entries separated by
slashes correspond to h = 0, 1, 2.

| Layout | Spatial matches out of 400 | Missing T lags | Dimension of intersection | Missing S lags |
|---|---:|---:|---:|---:|
| Cover | 400 | 0 / 134 / 268 | 75 / 50 / 25 | 9 |
| Even | 256 | 159 / 332 / 474 | 0 / 0 / 0 | 21 |
| Cross | 0 | 334 / 466 / 532 | 0 / 0 / 0 | 33 |

For Cover the subspace consists of every input from the last 3−h
frames. Older frames would require unobserved time differences.
All layouts identify the marginal variance of every target increment
because they include the zero and one-step temporal lags at zero spatial
offset. For example on Cover at h = 0, the optimal linear predictor
C Cov(X,X)⁺ X and its total squared risk are identified. The **joint**
covariance of the prediction error can still differ. Gaussianity would
extend the linear result to the conditional mean. Without such an
assumption the theorem concerns only second moments. Even under
Gaussianity, trace risk and expected spatial RMS are distinct criteria.

## What the fitted algorithm can claim

The [candidate library](laws.py) supplies spatial and temporal priors
and solves for a response after removing an unknown offset. For each
fixed law, write P for the restricted precision and i for the three
entries of a held site. The conditional residual there is
Pᵢᵢ⁻¹ (P X)ᵢ. Subtracting that residual gives a linear prediction
whose coefficients on all three entries are zero. The code tests
these coefficients. Evidence, scale, clipping and the final mixture
are data dependent and use all sites. The residual diagnostics of the
mixture are therefore internal checks. They have no independent
out-of-sample calibration guarantee.

[Witness](transport.py) matches the displacement from input to query
with exterior pairs. It transfers products of the latest exterior
residual and an exterior change, then applies them to the recent
observed change. A one-delay analogue uses the earlier change.
The two-delay correction is identically zero. With exact spatial
matches the geometry approximation disappears. The statistical
approximation remains. The residual of a deleted exterior site has a
different conditioning neighborhood from an unmeasured interior site.
One record supplies very few products, their sampling errors are
correlated, and stationarity can fail. None of the rank calculations
imply that this estimator wins, that the inferred dynamics are unique,
or that one can recover the actual realized hidden change.
