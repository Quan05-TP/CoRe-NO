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
