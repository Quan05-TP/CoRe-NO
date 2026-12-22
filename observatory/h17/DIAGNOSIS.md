# Propagation errors measured before the H17 fit

The H15 timestamp audit found 102 pressure frames spaced by 2/101,
the same nominal cadence as the H15 wave solvers. The last exterior
frame in the seven-cutoff extension is 48. Its two labels at 49 and
50 are paired to the same cutoff as the forecast. At the main cutoff
of 50 those indices are 51 and 52. No lag correction is made.

[The post-hoc test](h15_lag.json) holds five central forecasts fixed
for each of the 400 independent pressure trajectories. The mean over
eight seeds of the normalized inner product goes from 0.424 at the
correct time to 0.461 against the preceding target. In the opposite
direction it goes down to 0.331. The mean is computed after pooling
the inner products across time, space and trajectories within a seed.
The sign of the first change is shared by both material cohorts and
all twelve replayed neural models. On thermal data the corresponding
figures are 0.539, 0.412 and 0.260. [Reproduce](lead.py) using the
H15 curator copy, prediction replay, pin and an output path.

## Can the propagation solver explain a whole frame?

[dispersion.py](dispersion.py) launches right-travelling sinusoids
with exact initial velocity and homogeneous impedance. We match the
bulk stencil, time step and number of subdivisions in the H15 centered
and flux-limited solvers. The latter is checked against its reference
on interior cells. Periodic boundaries remove wall effects. The phase
of the observed Fourier mode relative to the analytic value divided
by the temporal angular frequency gives delay in frames. Positive
values indicate late arrival. This is a phase measurement modulo a
period. [Full measurements](dispersion.csv) include output amplitude.

|Scheme|Grid|Median lag after 24 frames|Largest absolute lag|
|---|---:|---:|---:|
|Damped centered|180|0.079|2.834|
|Damped centered|240|0.060|3.678|
|Limited flux|200|−0.003|0.035|
|Limited flux|260|−0.002|0.025|

The largest errors are slow, long waves in the damped prior, for
which a fixed per-substep damping rate changes with resolution.
The uniform bulk error of the flux-limited prior is small on this
grid of 50 frequencies and speeds. None of this experiment simulates
the unknown scattering interfaces, numerical boundaries, actual
initial states or inversion from partial observations. The test
cannot establish or exclude a cause for the statistical lag.

~~~bash
python -Bm observatory.h17.dispersion dispersion.csv
~~~


## Why the full kernel result cannot be used as evidence of a win

A fit-only check found an extremely weak external trace in the reflect
solver on the shorter layout. This trajectory has nonzero interior change.
Its ratio of target RMS to floored observation standard deviation is
150669.78. In contrast the 99.99th percentile is below 2.51. This single
point has enormous influence in normalized least squares. A normalized
covariance of inputs alone is unaffected by the response outlier.

[Controlled check](leverage.json) using [leverage.py](leverage.py) on
a laptop. Select 6,144 evenly spaced rows per simulator from the eight
numerical fit partitions, use 4,608 for the small regression and 512
each for validation, unused calibration and evaluation. Swap the last
reflect fitting row for row 441260 from the full source. The change
raises the original stack evaluation error from 0.03832 to 471.54.
The robust kernel error goes from 0.038260 to 0.038259. This is an
intentional challenge on the source distribution. It cannot quantify
the exact contribution to the full H15 error.

[bounded.py](bounded.py) reuses the feature banks and all source samples
with weights 1 / (0.25 + RMS of normalized response). Every response
then has weighted RMS below one. It also computes Gram matrices and
solves in float64, and allows the validation set to prefer an individual
predictor. The original and robust kernels must both be reported. No
held samples are changed, downweighted or discarded by either comparator.
