# Dependence on the arbitrary zero of the instrument

This is an exploratory choice among candidates. It only uses the
development sources and H29 labels. H30 and H31 do not enter the probe.

## What changed

A previous network used the absolute level to decide whether reflection
of the vertical axis should change the sign of a fluctuation. This is a
useful shortcut if a sensor has the expected calibration. With a different
offset it can reverse the vote of half the network views. A second input
gave the absolute RMS after subtracting a learned thermal background.
Neither value should control the dynamics of a wave with a shifted datum.

The [alternative](../boundary.py) first centers observed levels, scales
them by their standard deviation and computes exact single-site
differences scaled by their own RMS. It estimates stratification using
the contrast of the two sides and the rate of change relative to the
level spread. It carries the dimensional RMS of the differences through
to the output. For positive a and arbitrary b, the level and difference
features of a x + b equal those of x, and the increment scales by a,
up to roundoff and the floors on small scales. No such exact identity
is assumed for a physical dictionary, a numerical refinement, a success
probability or the full predictor.

## Evidence

[Scales](scales.csv) contains 78 exploratory evaluations of 13 rules on
two source simulations and three seeds. Finite uses a smooth transition
at a log motion ratio of −1.94. It changes both the action coefficients
and the retrieval metric. It was selected after inspecting development
errors. The final implementation is [here](../identification.py).
On 28,768 cases per seed the largest absolute difference from the pilot
forecast divided by one plus the absolute pilot forecast was below
3 × 10⁻¹⁴ for the three constrained LiftNative checkpoints.

[Units](units.csv) takes the first 48 examples from each of the 23
development groups, repeats each row with two new encodings, then converts
the predicted increments back to native units. For each group, divide the
mean norm of the change in forecast by the mean norm of the true increment.
The entries in the last two columns are 100 times this quantity averaged
over groups and three seeds. The three skill columns average
100 × (1 − mean field RMSE divided by Hold RMSE) over the same groups.
The subset is deterministic and can differ markedly from the full set.

| Training source | Network | Native | x + 0.5 | 0.1 x + 0.21 | Offset discrepancy | Rescaled discrepancy |
|---|---|---:|---:|---:|---:|---:|
| Constrained | LiftNative | 23.32 | 19.89 | 19.31 | 15.13 | 21.76 |
| Constrained | Lift | 22.95 | 22.94 | 22.94 | 0.10 | 0.11 |
| Free slip | LiftNative | 23.09 | 19.76 | 19.26 | 15.45 | 21.80 |
| Free slip | Lift | 22.63 | 22.64 | 22.64 | 0.10 | 0.11 |

[Full native checks](robust.csv) include all local development cases. With
constrained training, the mean of the two public wave scores goes from
16.27 to 15.28, and the released convection score goes from 1.64 to
1.35. Simulated horizontal flow remains below Hold. The three runs of
the centered model score slightly higher on the high-shift geology as
a group, 50.69 versus 50.46. No result here establishes a win over a
matched strong baseline. An absolute performance comparison of H29
production and these development networks would conflate model size,
training time, simulation support and inference procedure.

[Source fits](../walls.py) · [Sensitivity check](../scale_check.py) ·
[Action-space search](../direction_check.py) · [Earlier factors](FACTORS.md)
