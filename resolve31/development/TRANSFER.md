# Can source evidence or a different clock explain missed responses?

These local checks use already-scored H29 examples and simulations. They
are outside the [H31 decision](../DECISION.md). All scores are percent
reductions in mean per-window RMS error versus predicting no change.
The choice comparisons average the scores from three development fits.

## When do plausible propagation laws help?

We use the [spectral library](../evidence.py) to condition a second
candidate on the exterior. [Selection](../support_choice.py) uses
exterior evidence and disagreement between forecasts. A tree ensemble
learns the gain of six different blend weights on separate synthetic
sources. Test outcomes have no role in fitting the gate. The table
extracts columns from [all 1,500 rows](choice.csv).

|Development panel|March|Spectral candidate|Evidence and forecasts|Mean candidate weight|
|---|---:|---:|---:|---:|
|Analytic sound, radius 2|9.86|81.43|81.11|0.97|
|Analytic sound, radius 8|−0.62|5.81|5.69|0.86|
|Analytic transport, radius 2|46.25|90.12|89.72|0.97|
|Analytic transport, radius 8|−0.47|10.81|10.76|0.92|
|Layer|15.71|−15.74|14.96|0.04|
|Gauss|16.28|−35.74|15.16|0.04|
|Periodic|53.25|27.54|30.63|0.93|
|DevitoIn|55.32|−0.52|54.99|0.03|
|DevitoOut|50.79|8.22|50.69|0.01|
|Roll, four views|1.51|−6.09|−0.03|0.33|

The spectral construction captures the controlled family. Its measured
agreement on observed coordinates does not establish that its conditional
distribution of future interior changes is right. In particular, the
gate shifts almost entirely to a weaker candidate on Periodic. This
procedure is excluded from the prospective primary.

## Change the physical interval while holding the cutoff state fixed

[Reference simulation](../clock_test.py) uses a periodic horizontal box
of width 3.9 with no slip at the plates, Rayleigh number 100,000 and
Prandtl number 0.7. See the [source description](https://huggingface.co/datasets/chelseajohn/FNOBenchmark)
and [pySDC implementation](https://parallel-in-time.org/pySDC/coverage/z_91faa57f8583c837_RayleighBenard3D_py.html).
The reduced simulator has different damping, resolution, initial states
and integration. It does not reproduce the released dynamics exactly.
At a fixed cutoff, vary both the history duration and forecast horizon.
There are two views for each orientation. Average these within start.
Use the same three fitted seeds throughout.

|Grid and orientation|Starts|Interval 0.125|Interval 0.5 with 95% interval|0.5 minus 0.125|0.5 minus depth phase disabled|
|---|---:|---:|---:|---:|---:|
|32² × 20 horizontal|256|−1.07|−1.07 [−1.70, −0.50]|0.00 [−0.66, 0.62]|−0.10 [−0.29, 0.09]|
|32² × 20 vertical|256|14.09|9.04 [7.29, 10.74]|−5.06 [−6.74, −3.44]|0.40 [−0.05, 0.84]|
|48² × 24 horizontal|128|−0.57|−1.34 [−2.50, −0.38]|−0.76 [−1.71, 0.08]|−0.18 [−0.54, 0.11]|
|48² × 24 vertical|128|14.79|6.31 [3.74, 8.89]|−8.48 [−11.37, −5.78]|−0.17 [−0.78, 0.45]|

[Pointwise intervals](clockIntervals.csv) use [10,000 paired draws](../clock_intervals.py)
of starts within warm-up strata, conditional on the fitted models. The
grids use independent starts. We cannot attribute differences between
their rows to resolution. [Smaller grid](clock1.csv) uses seed 3189411
and batch 32. [Larger grid](clock2.csv) uses seed 3191748 and batch 16.

The [median](shift.csv) RMS of the last flank increment divided by the
contemporaneous spatial standard deviation is 0.283–0.348 across the
four released convection views. Our earlier no-slip simulation gives
0.189 horizontally and 0.161 vertically. Interval 0.5 gives 0.250–0.267
and 0.287–0.295 respectively. The closer external rates do not fix the
horizontal failure. With this interval March reports a mean win
probability of 0.62 on both horizontal panels. Only 0.456 and 0.458
of those windows improve over no change. The simpler LiftNative
readout even beats March by 1.42 points [0.72, 2.17] vertically on
the smaller grid. This is evidence against treating the added phase
as an established improvement for this task.

For the two released sound panels the same exterior ratios are 0.777
and 0.945, versus 0.698 and 0.902 for the initial members of two source
quartet families. These one-dimensional summaries do not test distance
dependent phase or match the boundary conditions. See the
[reference description](https://arxiv.org/html/2405.19101v2).
