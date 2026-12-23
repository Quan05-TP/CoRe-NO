# H19 development log

All results here inform design. They use earlier trajectories. The new
evaluation fields remain unjoined with any prediction. H17 and H18 have
separate prospective protocols.

## Reweighting does not cure the missing phase

We tested whether fitting the objective in physical units would fix
the different behavior of ordinary and maze propagation. Two layouts,
two seeds, four models and six objectives gave 96 fits, budgeted at 19 s
per fit. These local exploratory results are percentages relative to
predicting zero change. Positive is better. Use the long view for the
two acoustic columns, the short for thermal. Each number averages two
seed-specific gains. Training used the reduced H18 simulation bank.

| Model and loss | Ordinary | Maze | Oceananigans | Forced |
|---|---:|---:|---:|---:|
| Dual.Transfer | 6.98 | −0.79 | 19.13 | 14.19 |
| Dual.Transfer+Real | 6.40 | −1.40 | 18.49 | 12.46 |
| Rim.Joint | 7.02 | −0.76 | 19.11 | 11.24 |
| Rim.Joint+Real | 5.83 | −1.70 | 20.87 | 9.83 |
| Flow.Joint | 7.76 | −1.30 | 15.47 | 13.49 |
| Flow.Joint+Real | 6.45 | −2.25 | 16.37 | 12.08 |
| Dispatch.NoLaw | 5.83 | −6.79 | 15.07 | 14.69 |
| Dispatch.NoLaw+Real | 4.48 | −6.07 | 11.97 | 11.80 |

[All models, losses, seeds and quartiles](units_pilot.json).
The Real objective on the principal endpoint equals within-source mean
trajectory RMSE divided by within-source mean target RMS, with small
numerical floors. Its [test](tests_physical.py) checks the identity
through the actual normalized training pipeline. Compared with the
default, the dense alternatives also change auxiliary weights, so the
comparison cannot isolate a causal effect of weighting alone. Compare
the five suffixes for that question. In this screen all objectives
lose to zero change on the maze. The [arrival analysis](PATHS.md)
explains one limit on direct propagation in that condition.

The next [test](modes.py) anchors each complex mode to actual measured
temporal contrasts before gating. Signed rotations and exchange between
different wavelengths can be disabled separately. The positive real
arm has no learned phase rotation or independent source. Flat and
reverse arms change the forecast coordinate. Only a comparison with
equally trained controls can establish whether these restrictions help.


## Direct phasor restriction

[Two seeds, 21 seconds per fit, 48 trials](cone_pilot.json) on the same
reduced H18 sources and development layouts. Positive and Strict disallow
a learned residual carrier. Only Positive locks the quadrature angle.
The center columns use signed increments and report gain over persistence.

| Arm | Ordinary | Maze | Oceananigans | Forced |
|---|---:|---:|---:|---:|
| Cone.Joint | 5.60 | −1.23 | 17.05 | 13.49 |
| Cone.Free | 5.99 | −1.12 | 16.46 | 10.59 |
| Cone.Strict | 5.38 | −0.67 | 13.44 | 12.52 |
| Cone.Real | 6.11 | −1.26 | 17.20 | 12.72 |
| Cone.Same | 6.01 | −1.03 | 16.32 | 15.59 |
| Cone.Positive | −0.03 | −0.12 | 1.66 | 0.02 |
| Cone.Flat | 3.26 | −1.18 | 17.84 | 7.32 |
| Cone.Reverse | 4.87 | −1.44 | 17.91 | 12.29 |
| Cone.Static | 4.92 | −1.42 | 18.08 | 12.92 |
| Dual.Free | 7.07 | −1.91 | 15.28 | 15.81 |
| Dual.Transfer | 7.28 | −0.78 | 18.97 | 13.73 |
| Opening.Kinetic | 7.50 | −1.34 | 21.29 | 10.96 |

Flat reduces ordinary and forced gain. Yet the constrained model loses
to an older arm, and disabling wavelength exchange helps on forced flow.
On Oceananigans a frozen clock improves mean gain in this screen. That
is weak evidence for the claimed transport mechanism. These trials
motivate measuring the *additional* recoverable response between origins
and testing paired identification with a scalar budget.


## Predictable subspace and innovations

[64 local runs](fold_pilot.json), two seeds per arm and layout, 22 s
each including feature fitting and validation, same 360-window batch.
Uses all six previous and six paired source families in small local
partitions, including the updated three-stage integrator for plumes.
Gains are in percent against predicting zero change. Long layout for
waves and short layout for thermal cases are descriptive views.

|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Response.Joint|11.07|19.99|1.00|−1.33|15.45|0.59|
|Response.NoEarly|10.69|20.56|1.08|−2.03|17.00|2.47|
|Response.NoNew|10.38|20.51|0.88|−1.34|16.23|3.28|
|Response.Single|10.27|20.03|0.65|−1.40|15.49|3.27|
|Response.Blind|10.27|21.65|1.00|−1.79|15.20|0.53|
|Response.Variance|9.87|21.28|0.69|−1.64|12.57|3.10|
|Cone.Joint|10.21|18.12|0.83|−2.46|15.37|3.99|
|Opening.Kinetic|11.63|20.02|1.32|−1.91|16.62|−1.06|
|Dual.Transfer|10.23|21.19|2.09|−1.85|15.95|0.85|
|Flow.Joint|12.35|21.51|1.61|−2.52|13.73|3.66|
|Pencil.Response|10.05|22.50|1.06|−3.19|14.19|3.48|

The jointly predictable basis has an isolated advantage over the
variance basis in ocean convection. Its two conditional corrections
do not consistently beat their removal. Even the blind version can
exploit raw measurements via the original encoder. None improves
the historical maze panel. A second test uses a soft posterior over
multiple precision maps estimated on rate-stratified traces. A third
asks whether coupling the temporal frequency to the signed phase
delay with distance and allowing a return path helps.


## Is the displacement loss neglecting slow changes?

For a normalized target d and prediction p the trajectory contribution
is RMS(p−d) / (0.25 + RMS(d)). At p = 0 its value depends on signal
energy. Away from the floor, the derivative norm with respect to p
is 1 / [4(0.25 + RMS(d))]. A small value does not imply negligible
gradients. We therefore measured the norm at the model parameters in
[a pretraining check](explain_loss.py). Each source contributes the
same sample count, using a common initialization. One random 256-row
subset per family, seed 29153, and endpoint term alone.

|Reader|Long bumps|Long plumes|Short bumps|Short plumes|
|---|---:|---:|---:|---:|
|Flow.Joint|2.211|.043|.273|.014|
|Flow.Free|2.510|.065|.365|.041|
|Match.Joint|2.501|.060|.386|.029|
|Arrival.Joint|1.218|.062|.351|.059|

[All 96 measurements](magnitude.json). The nonsymmetric pressure
initializations can create a common gradient across acoustic samples.
These are norms of minibatch averages at initialization. They cannot
establish causal suppression of another source. To test that mechanism
we include a timed [preconditioner](units.py). Estimate inverse powers
of gradient strength with a deterministic training subset per source,
clip and normalize across sources. The cost precedes the optimizer
inside the budget. An independent check verifies that unit weights
recover the original objective, including the paired-window penalty.
