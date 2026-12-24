# H21 outcome on blind increments

**No broad win.** The prospectively [nominated](NOMINATION_SHA256.txt)
Full-pace-coherent was better than Trace under the common pilot on
all five primary panels at both checkpoints. It did not win reliably
against the full roster on any panel. The strongest earlier models and
controls matter here.

## Receipt and time accounting

See [protocol](PROTOCOL.md), [prediction seal](PREDICTIONS_SHA256.txt)
and [risk arrays](results/cluster.npz). The seal covers 2,335 files.
The result was opened after publication of the digest. The [scoring
adapter](../h22/h21_contiguous.py) was committed before release.
It copies the selected target columns to contiguous storage, checks
all values for equality, and leaves the exact check on the zero forecast
enabled. The maximum pre-copy discrepancy in the synthetic Hold check
was 4.44e−16. All 10,000 paired resamples were independently replayed
from the exported array.

This single RTX 4060 Laptop run is separate from the A800 campaign.
All 1,120 neural fits (70 methods, two layouts, eight seeds) returned
a validation checkpoint and an update-1,024 forecast within 27 s. The
slowest 1,024-step check took 21.265 s. The median completed steps were
3,712 with a range of 1,296 to 25,040. The median per-fit duration was
26.797 s. Inference and calibration took medians of 0.016 and 0.172 s
outside the fit clock. The 22 analytical jobs produced 13 estimators
for each layout. Their maximum time was 23.203 s. See [all neural
times](results/runtime.csv) and [all analytical times](results/closed.csv).
The common time and common update tests do not equalize FLOPs, number of
parameters, or cumulative development and hyperparameter search effort.

## What counts as a strong baseline?

Each number below is the percent reduction in mean per-example spatial
RMSE by this **one** nominee. Positive is better. Use the same 75 exterior
values for everyone in the pilot contest. [Conventional](../../assay23/FAMILIES.md)
takes the best of 13 analytical and 16 standard or adapted neural readers.
All takes the best of the other 82 entries including prior research
architectures and retrained controls. Never pool predictions over seeds.

|Panel|vs Hold|vs Trace|vs conventional|vs all|Rank of 83|Best competitor|
|---|---:|---:|---:|---:|---:|---|
|Wave-Layer|11.03|18.62|5.30|−1.73|18|Full-equal-coherent|
|Wave-Gauss|17.24|41.90|4.88|−1.79|15|Passage.Fixed|
|Forced|1.92|27.03|0.47|−0.89|5|Shell.Move-pace-coherent|
|Volume|29.12|30.08|16.42|−0.49|2|Shuffle-pace-coherent|
|Damped|0.13|13.97|−0.40|−0.50|36|Full-equal-coherent|
|Family-weighted|12.50|26.70|5.85|−1.02| | |

[Primary inference](results/main.csv) resamples clusters and reselects
rivals within each iteration. The common pilot joint 95% range against
all rivals was [−2.92, −0.68] and the fixed-seed range was [−2.09, −0.64].
The equally weighted five-panel mean was −1.08%. At 1,024 steps these
figures were −1.11% [−2.69, −0.87] joint, [−1.97, −0.85] fixed and
−1.18% unweighted. Volume ranked first at the common step (+0.33%)
but won zero of eight seeds against the per-seed best and had a joint
range of [−3.32, 1.27]. The expanded contest including either fixed
layout was worse at −2.62% timed and −2.50% at 1,024 steps.
A single hypothesis about the number of gradient steps does not account
for the cross-method ranking.

[Secondary families](results/families.csv) give timed gains of 6.32%
against the strongest standard neural reader and 6.20% against the
best analytical reader. Against their union the joint range was
[3.43, 6.85] and at equal steps the gain was 3.79% [1.53, 5.38].
Only Volume met both positive-interval and all-seed criteria against
the union at both checkpoints. Removing one independent cluster at
a time and reselecting opponents put its timed gain in [15.05, 17.46].
In Forced this span was [−0.01, 0.82], and in Damped [−0.47, −0.33].
The five panels are **two families** with new starts and a new damped
archive. The best timed model in Volume using the shuffled
control is a meaningful negative mechanism test.

## Predictive value and reliable action

On [the timed nominee](results/acquire.csv), the pilot correctly
chose the better branch for 50%, 53%, 51%, 71%, and 49% of examples,
using seed-averaged loss per action. Correlations between predicted
and observed layout gains were −.060, .096, .006, .006 and −.025.
The choice underperformed the better fixed array for this same reader
by 1.90%, .07%, .07%, 1.80% and .49%. A label-informed choice for
each episode could still improve pilot RMSE by 6.55%, 3.20%, 3.95%,
5.11% and 3.72%. This is headroom with hindsight. The latter comparison
cannot identify how much is predictable from the first 16 readings.

Use all cases, including the cost of rejecting an update. AUC measures
whether the forecast improves on zero change. A global scale and a
separate nonnegative scale for each example use labels to optimize
one existing direction. Both are upper envelopes for the evaluated
point forecasts. They are excluded from rankings.

|Panel|Wrong half-space (%)|Common-scale gain|Separate-scale gain|AUC|Brier|Probability gate gain|
|---|---:|---:|---:|---:|---:|---:|
|Wave-Layer|13.54|11.85|20.21|.575|.221|11.11|
|Wave-Gauss|9.17|17.73|28.90|.426|.207|16.95|
|Forced|33.02|2.60|10.50|.584|.245|2.00|
|Volume|14.13|29.28|44.23|.652|.178|29.13|
|Damped|44.96|.58|9.61|.509|.263|.31|

See [direction](results/means/direction.csv),
[event calibration](results/means/prob.csv) and [all decisions](results/means/decision.csv).
A single amplitude adjustment has little room to help. Large per-case
envelopes coexist with poor ordering of useful predictions. For example
Gauss is appreciably better than zero change overall but has a Brier
score worse than the in-panel empirical constant (.180) and AUC below
one half. The empirical constant is retrospective.

## Relative phase and scale

Use [the prespecified factor analysis](../../assay23/FACTORS.md)
and [its results](results/means/factors.csv). Each ray score is at
a quarter-cycle per sample over four consecutive increments. Near
and far are the first and fifth *missing* cells. The two annulus
comparisons use the full spectrum and disjoint pixels. Each cosine
is weighted by true destination power. All entries below are means
over seeds. Skill is squared error reduction in percent relative to
zero at that frequency or band. It differs from the primary vector
RMSE improvement.

|Panel|Near ray skill|Far ray skill|Relative cosine|Far cosine|10 rim to 4 cosine|6 rim to 4 cosine|Core mean skill|
|---|---:|---:|---:|---:|---:|---:|---:|
|Wave-Layer|48.9|19.53|.204|.507|.384|.476|45.86|
|Wave-Gauss|46.1|13.10|.128|.310|.469|.414|38.31|
|Forced|14.2|1.23|.125|.132|.139|.104|−2.95|
|Volume|6.6|−14.27|.136|.361|.564|.864|48.62|
|Damped|17.7|.01|.040|.078|.143|.364|1.51|

For the damped archive, the far ray has only 1.33% of the reference
energy. The decomposition into destination amplitude, anchor phase
and relative phase gives −19.10, 41.34 and 77.75 points of reference
power. The negative contribution is a suppression of misaligned
oscillations. In particular a generic amplitude boost can worsen error.
The two phase terms can cancel. These oracle substitutions are
mathematical diagnostics only.

The [signed depth test](results/means/signed.csv) and [moment
checks](results/means/moments.csv) support a more limited distinction.
Second moment depth 1 to 5 skill on Layer is .160 against .036 from
the point field's product. In Volume the corresponding values are
−.321 and −1.202. Better relative moments can still be worse than
zero. In Volume both the final signed core mean (.550) and its texture
(.412) have positive skill despite poor rapid temporal variation.
Forced remains difficult even in its averaged quadratures. In
particular success of the core mean on Volume does not establish
reconstruction of time evolution across scales.

## Thermal stress, outside the main contest

[Paired runs](PAIRED.md) give +.26%, −5.97% and −7.58% versus zero
change on rb12, rb20 and the difference, respectively. Predicted
success rates on the two runs average 87.1% and 78.4%, compared with
realized rates of 51.9% and 39.8%. Thresholding at .5 accepts every
case. The repeated windows share one initialization. They cannot
establish a population rate or a new independent win.

## Replay

From the repository root with numerical library thread counts set
to one, the first two steps need only published results and the code.
The other steps require the original bank and sealed run.

~~~sh
python -Bm observatory.h21.tournament replay observatory/h21/results
python -Bm assay23.analysis_report 21 observatory/h21/results families_check.csv
python -Bm observatory.h22.h21_contiguous TRIAL PIN RESULTS WORK
python -Bm observatory.h21.direction TRIAL PIN RESULTS WORK
python -Bm observatory.h21.recover TRIAL PIN RESULTS WORK
python -Bm observatory.h21.channel TRIAL PIN RESULTS WORK
python -Bm assay23.analysis_factors 21 TRIAL WORK RESULTS
python -Bm assay23.analysis_compact RESULTS MEANS signed moments direction prob decision factors
~~~

The seed summaries preserve reader, panel, frequency and action
identity. Empty mean entries indicate some missing statistics, with
availability in the final column. Angles are excluded from arithmetic
averaging. [The digest](results/means/diagnostic_hashes.json) covers
the full local tables and published summaries. See also [all risks
including stress](results/risk.csv) and [selection](select.py).
