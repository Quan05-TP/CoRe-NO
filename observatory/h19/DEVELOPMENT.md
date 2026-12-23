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
