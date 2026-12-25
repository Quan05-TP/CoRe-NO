# Choosing measurements on a simulated prior

This is development. The external examples in this note are the already
[released H29 cases](../../inverse29/RESULTS.md). The previous large
experiment obtained 35.43 and 41.35 skill for its leading Wave-Layer
and Wave-Gauss controls. The small runs below are not competitive at
those scores. They use different data, shorter histories of optimization
and one laptop GPU. No estimate in this note uses a reserved H32 score.

The target is the future signed increment from +1 to +2 in the
central four by four. All 333 admissible coordinates are exterior to the
central ten by ten and end by frame 0. Each reader has only 75. The first
16 are identical. Different designs have equal counts and **different
information**. Within a fixed design, all readers see the same values.

## Study

Use 6,144 simulated starts each for layered waves, Gaussian media and
surface pulses. Wave quartets cross two speeds with two bandwidths.
For a pulse the four views cross two widths with two cutoff times.
For three-dimensional convection use 768 starts, three time steps, two
orientations and sixteen cyclic offsets. A four-view training group in
this case is a set of offsets of one simulation, not an intervention on
the physics. No relative view is fed to the reader. The source split
separates whole simulations. The training streams are equal mixtures of
the two pressure media, surface pulses and convection, with each
of those three streams receiving 24 quartets per update.

For an exterior coordinate, the decrease in the Gaussian conditional
covariance of the target is ggᵀ, where g is cross covariance divided
by the square root of the conditional reading variance plus noise.
[Trace](../design.py) uses the trace of this decrease. It is **a layout**
here and distinct from the older Trace forecaster. Spectral estimates
the decrease of the squared Frobenius norm of the remaining covariance.
Difficult raises its relative remainder to the third power before
averaging across scenarios. [Tracks](../tracks.py) uses the latter
criterion and selects groups of time series in reflected positions.
These are greedy decisions, with no global optimality claim. The last
three scalars need not be symmetric. TracksS has the same address set
as TracksA and is omitted from the neural experiment.

[Gaussian estimates](pilot.csv) cover 21 designs, two noise values,
three temperatures and 25 calibration or evaluation panels. Choose
the settings within each layout on calibration only, with equal total
weight on flow and waves and uniform weights within each group. The
calibration skill of the linear conditional mixture changes from 3.85
for fixed to 5.50 for Difficult. A change in this criterion need not
survive training a nonlinear reader.

## Results on released cases

Skill is 100 times one minus mean per-window RMS error divided by the
mean RMS error of predicting zero. Higher is better. The rows below
average three seeds at 4,096 updates each. H and V are horizontal and
vertical sections of the same six runs. In and Out use Devito with
different geology. The latter has only one independent geology.

|Reader|Layout|Layer|Gauss|Periodic|In|Out|H|V|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|H31 DynamicCouple|fixed|17.47|18.62|2.58|49.23|54.19|−1.91|7.27|
|H31 LiftNative|fixed|16.72|18.34|2.49|49.19|55.88|−2.23|7.25|
|H31 March|fixed|16.10|17.17|4.89|50.13|55.44|−3.28|4.06|
|H31 SymWide|fixed|17.45|19.17|0.81|47.53|52.62|−1.10|8.29|
|Regress|fixed|15.65|17.09|0.64|47.81|52.45|−0.85|6.98|
|Regress|Tracks|18.35|20.22|1.55|51.88|50.75|−0.58|5.78|
|Regress|Spectral|15.29|18.42|0.11|52.72|56.11|−1.97|5.28|
|Regress|TracksA|15.84|19.64|−1.96|49.60|51.14|−0.60|7.08|
|Regress|random0|12.63|17.04|0.34|49.35|53.28|−2.26|2.42|

Tracks improves over fixed on both pressure media and DevitoIn on
every seed of Regress. It loses on DevitoOut and the vertical section
on every seed. At the separate 12-second training cap the same
comparison gives 17.03 vs 14.06 on Layer, 19.01 vs 16.01 on Gauss,
47.63 vs 44.83 on In, 42.58 vs 46.18 on Out and 6.03 vs 7.17 on V.
No horizontal configuration beats predicting zero on average in the
table. A design change cannot be counted as an architectural win.

[All individual fits](fits.csv) include nine further single-seed fits.
[Budget receipts](budget.csv) cover 36 individual and six shared fits,
with both clocks on each trajectory. At fixed steps all methods share
the same row draw hash within a seed. Initialization and graph capture
are timed. The cap uses the last eligible 256-step checkpoint. Training
timer excludes common data generation, scoring and policy fitting.
GPU time is hardware dependent.

## Can sixteen pilot measurements choose the rest?

A [shared model](../multiview.py) uses one sampled action per training
example. It learns to read fixed, Tracks, Spectral and TracksA using
the same total number of updates. A [selector](../router.py) uses only
the first 16 measured scalars to choose which 59 additional buffered
measurements to retrieve. Fit trees to realized gains on independent
simulation calibration starts. Compare against always choosing the
design with the highest average calibration gain. These are archival
retrieval decisions. The proposed policy requires historical recordings.

|Shared, 4,096 updates|Layer|Gauss|Periodic|In|Out|H|V|
|---|---:|---:|---:|---:|---:|---:|---:|
|Constant on calibration|13.81|17.05|−2.97|45.37|46.93|−0.83|7.35|
|Relative pilot features|14.36|17.30|−1.24|45.88|48.31|−0.75|6.95|
|Select on the answer, inadmissible|22.68|26.55|9.61|56.12|57.42|1.68|15.23|

Even the small gains do not persist across systems. The last row
measures a hindsight selection gap, including unpredictable noise.
It does not establish how much of that gap a pilot can close.
See [shared fits](shared.csv) and [all policies](route.csv). The
clairvoyant and random decisions are diagnostics only. The policy is
never used to choose an arm after exposing new test responses.
