# Which part of the propagation relationship is recovered?

Exploration on older cases only, during the separate [H21](../h21/PROTOCOL.md)
blind run. No held answers or predictions from H18–21 enter these fits.
The inputs are the [reduced bank](../h20/DEVELOPMENT.md) and the
previously used historical fields. Each trajectory gets 75 scalar
values. The simulator that generated it is unavailable. An unobserved
law at deployment need not lie in the span of the training generators.

## Three diagnostic tests

* [Five response normalizations](contrast.py) and [all scores](contrast22.json).
  Estimate a signed linear mapping in the centered, standardized trace
  separately on each of 12 numerical populations. Predict using their
  tempered directional likelihoods and either a measured speed proxy
  or no proxy. The proxy only measures scalar change. All methods fit
  their constant nonnegative multiplier on a simulation calibration set.
* [Add an interaction between trace components](chaos.py) and
  [all scores](chaos22.json). Use predictive principal directions
  of the one-step linear reconstruction in the train fold. Regress
  residuals on products of pairs from 14 whitened components, after
  subtracting the regularized linear prediction of those products.
  The additive branch is not exactly even once residualized.
  Its name in these files refers to the original quadratic features.
  Reversing this branch changes its sign in a fixed fit.
* [Transfer and ablations](shells.py) and [all scores](shells22.json).
  Train on the six source banks for which dense predictions are
  possible. Predict five signed increments throughout the 10 by 10
  withheld square. Score per-side depth quadratures and successive
  nested means. Use a scalar fit on the calibration data. A reversal
  reverses station histories at the recorded indices, which need not
  be equally spaced. The reflected perturbation flips the signs of
  deviations about each station mean. These interventions can be
  outside training support. They are sensitivity checks.

The table reports percentage reductions over the zero prediction with
the dense interaction mapping. Columns one and two use mean vector
RMSE. Columns three through six use pooled squared error. The mean
column is the spatial mean of the center increment, and texture is
the mean-free remainder. Quadratures combine a signed real and imaginary
component of four successive time differences. Both components matter.

|Historical task and layout|Full|Reverse time|Mean|Texture|Depth 1|Depth 5|
|---|---:|---:|---:|---:|---:|---:|
|Layer long|6.28|−15.44|14.05|4.11|51.90|7.93|
|Gauss long|12.56|−30.29|32.25|2.37|47.21|3.37|
|Forced short|3.10|−0.85|4.30|6.16|34.72|9.63|

The original applied model does use time order, yet makes much worse
predictions at depth. A large drop can reflect poor extrapolation
or genuine uncertainty. Merely improving a depth-pair product is
insufficient, since both fields may be reversed in sign. A weighted
linear predictor already gets 11.76% on Gauss and 2.57% on Forced.
An additional quadratic term helps a little. On all twelve source
families the long-history hybrid comparison gives 6.41% against
5.53% on Layer, but −2.75% against −1.87% on maze pressure.
None of these fits qualifies as a new primary model.

## Separate reserved data

[Collect](reserve.py) corrected and masked observations on 240
independent starts per wave archive, 240 new forcing settings in 48
shards and 26 new 3D simulations with eight views per volume. Audit
initial hashes against 856 prior wave fields and 64 prior volumes,
and the driving parameter tuples against 760 prior examples.
Use the same public [sources and spatial quadrature](../h20/DATA.md).
The global Wave-Layer and Wave-Gauss indices are 9972 to 10211.
Forced uses train shards 44 through 91. Volume uses train runs
24 through 49. No claim of a new PDE follows from new starts.

~~~sh
python -Bm observatory.h22.contrast SIM contrast22.json
python -Bm observatory.h22.chaos SIM chaos22.json
python -Bm observatory.h22.shells SIM DIAG/historical.npz shells22.json
python -Bm unittest observatory.h22.tests_expansion
python -Bm observatory.h22.reserve check CURATOR PRIOR
python -Bm observatory.h22.reserve waves CURATOR PRIOR 4
python -Bm observatory.h22.reserve forced CURATOR PRIOR 2
python -Bm observatory.h22.reserve volume CURATOR PRIOR 2
python -Bm observatory.h22.reserve release CURATOR PRIOR BLIND
~~~
