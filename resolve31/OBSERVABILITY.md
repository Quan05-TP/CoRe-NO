# What the exterior can identify

A good central forecast and recovery of the hidden state are different
claims. The following experiment puts a number on that distinction. It
uses independent analytic solutions, no precomputed numerical trajectories
and no stored H30 or H31 answers.

## Construction

[twins.py](twins.py) uses a periodic square of side 20 and the exact
75 coordinates of the exterior instrument. Let k run through a half
disk of nonzero integer wave vectors of radius m, in units of 2π/20.
Use the real and imaginary parts of the following functions as real
basis elements. The radial amplitude is proportional to
(1 + |k|² / 0.21)⁻⁰·⁶⁴. Time is scaled by the sample spacing h.

* Sound uses exp(i k·x ± i 1.16 |k| t). Each traveling branch solves
  u_tt = 1.16² Δu.
* A passive scalar uses exp(i k·(x − vt) − 0.035 |k|²(t + 4h)), with
  v = (0.37, −0.64). Each solves u_t + v·∇u = 0.035 Δu. This linear
  control omits active buoyancy and turbulent feedback.

For a fixed basis H maps real coefficients to all measured values.
B maps these coefficients to the 16 future increments. Nothing in B
appears in the computation of H. Use an orthonormal basis N for the
kernel of H and P = I − NNᵀ for its row-space projector. An SVD with
relative tolerance 10⁻¹¹ implements this split. We check the measured
residuals of both physical solutions before using any score.

## Which subspace is observable

An output test vector w defines an exactly recoverable scalar wᵀBc
for all coefficients c if and only if NᵀBᵀw = 0. Necessity follows by
perturbing c by any invisible vector. Sufficiency follows from
Bᵀw ∈ range(Hᵀ). The recoverable dimension in the entire 16-dimensional
output space is 16 − rank(BN). It counts structurally zero functionals
as recoverable. For a fixed zero-mean unit Gaussian distribution on c,
the conditional mean is BPH⁺x, with covariance BNNᵀBᵀ. The trace of this
covariance divided by ||B||²_F is the irreducible **mean squared**
error fraction. Exact recoverability may be badly conditioned in the
presence of noise. Report the condition number of the retained H spectrum.

## A separate bound for the actual loss

Draw c from a standard normal, r = Pc, d = (I − P)c. Present r + d and
r − d with exactly the same stored input Hr. The signed increments are
y± = Br ± Bd. For every prediction z, including the output of an
arbitrarily expensive solver supplied only Hr and the exact law,

    (RMSE(z, y+) + RMSE(z, y−)) / 2 ≥ ||Bd||₂ / 4.

This follows by adding the two distances and applying the triangle
inequality. The midpoint Br attains equality. A randomized prediction
based only on the same exterior cannot improve this expectation. In
squared loss the average squared error equals the sum of ||z−Br||²/16
and ||Bd||²/16 exactly. We check both identities for every pair. For a
strict improvement over zero on **both** sides one needs

    2〈z,Br〉 − ||z||² > 2 |〈z,Bd〉|.

Neither the direction of Bd nor the margin is handed to the predictor.
At evaluation the midpoint uses the full-precision projected
coefficients as an oracle. It does not pay the conditioning cost of
inverting rounded measurements. The loss lower bound still applies
after rounding to one shared float32 input.

## Limits of the conclusion

For each law, radius and sampling interval there are 64 paired initial
states. Radii 2, 4, 6, 8 and spacings 0.5, 1, 1.5 were fixed by the
generator. The same coefficient draws reappear at all three spacings.
Pairs in different settings are dependent. At spacing 1 the sound basis
with radius 8 leaves about 78.3% of target squared energy invisible.
The empirical mean RMSE ceiling for improvement over zero is 11.92%
on these twins. The radius-2 observation matrix has full column rank.
A method that fails at radius 2 has a problem beyond this particular
ambiguity. An unknown law, finite precision and restricted source
families can still matter.

These bounds concern the two prescribed solution classes. In particular
they do not bound the scores on seismic media or explain every error on
real turbulence. The posterior over source simulations is an estimate
of possible response variation. It is not a proof of identifiability
for an unobserved target law.
