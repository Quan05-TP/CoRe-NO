# H48. A gain on both porous A stages, with an important attribution limit

[Protocol](PLAN.md) · [Paired A simulations](../aperture47/STAGES.md) · [All tables](report)

**Vector** is the nominated estimator throughout. On the two newly
reserved A stages, it gains 12.08% over the 22 Cross comparators at
135 s. With the stronger set of 24 including GroupDeep and OddDeep,
it gains 4.54% [3.02, 5.99] at 135 s and 4.17% [3.02, 5.47] at
16,384 steps. All eight differences favor it at both budgets, including
when examining each stage separately. However, **Plain**, a fit of the
same network without the auxiliary direction, cost supervision or final
gain, has slightly lower risk on both stages on average. We have no
evidence here that the direction task is necessary for those gains.

## Same 75 scalar readings, same target, same fitting limits

Each input has 25 exterior sites at three sample times. Predict the
signed change in a central 4 × 4 region with all sites in the surrounding
10 × 10 hole unmeasured. The primary task uses contemporaneous exterior
data. Moving the three observation times earlier leaves the target fixed.
Ratio means total spatial RMS over queries divided by that of a zero
change. Gain % is 100 × (1 − ratio / best competing ratio). Reselect the
winner for every cluster resample, seed comparison and endpoint.
These are implementations adapted to the observation geometry. The
table concerns our version of each method.

|Panel|135 s ratio|135 s leader among 24|Gain %|Fixed step gain %|
|---|---:|---|---:|---:|
|[ISOBEL sound](report/Archive/leaders.csv)|0.9904|GroupDeep|−0.38|+1.03|
|Porous C center|0.5129|GroupDeep|−1.53|−0.75|
|Porous C boundary|0.5991|GroupDeep|−0.69|+2.17|
|[Raw room](report/Room/leaders.csv)|1.0008|Hold|−0.08|−0.08|
|[Guided plate](report/Plate/leaders.csv)|0.7322|GroupDeep|+1.08|+3.76|
|[Solar energy](report/Solar/leaders.csv)|0.5650|GroupDeep|−2.72|−3.40|
|Solar vertical|0.5391|GroupDeep|−1.58|−1.52|
|[Single source 0](report/Single/leaders.csv)|0.9835|GroupDeep|+0.33|+0.30|
|Single source 1|0.9723|DirectMix|+0.31|−0.06|
|[Diffuse 0](report/Diffuse/leaders.csv)|0.9973|DirectMix|−0.02|−0.04|
|Diffuse 1|0.9980|DirectMix|−0.01|+0.05|
|[Porous A early](report/Stages/leaders.csv)|0.7038|GroupDeep|+4.64|+3.88|
|Porous A late|0.5372|GroupDeep|+4.41|+4.54|

The table contains 13 individual panels. It excludes Combined and Movies
from the counts. Their physical units overlap the rows. Only four recorded
rooms, twelve paired C settings and ten paired A runs support clustered
comparisons here. The single records remain descriptive. Time and step
columns below count panels with positive average gain. Both requires eight
positive seeds at both endpoints plus positive lower pointwise 95% paired
bounds at both. There is no multiple-testing correction. The A and
elastic panels were reserved jointly with H47, and other panels were
already used during development.

|Competitor pool|135 s|16,384 steps|Both|
|---|---:|---:|---|
|22 prior Cross controls|8|8|C boundary, A early, A late|
|24 including strengthened controls|5|7|A early, A late|
|Every rival, including diagnostic replays and both layouts|0|1|None|

Against the 24 controls, ISOBEL together with both C planes gives
−0.63% [−1.48, −0.23] at 135 s (0 of 8) and +0.97% [−0.47, 1.56]
at fixed steps (8 of 8). This weights the rooms by ½ and each C
plane by ¼. With the prior 22 controls it gives +2.09% [0.76, 3.18]
and +1.18% [−0.31, 2.36]. Against Trace, TraceJ0, FullAKR and DeltaAKR
individually at 135 s the composite gains are +33.33%, +16.97%,
+15.68% and +12.60%. The corresponding equal-stage A gains are
+53.64%, +32.73%, +32.94% and +30.87%. The leading controls are
substantially harder to beat.

## What the interventions support

* [A stages](report/Stages/pairs.csv) at 135 s. Removing sign reversal
  gives +6.36% in favor of Vector. One reference frame gives +9.42%.
  Dropping direction supervision alone gives +1.20% [0.12, 2.26].
  Removing cross-frame information gives +0.005% [−1.28, 1.13].
  The full Plain comparison gives −0.62% [−1.81, 0.53], three of
  eight signs positive. The latter holds Plain fixed through the
  resampling. The stronger selection-adjusted variants envelope has
  zero positive signs and a different interval because it reselects
  the best action for each comparison.
* [Archive](report/Archive/pairs.csv). Plain also has the lower 135 s
  composite risk by 0.30% on the gain scale. At this endpoint dropping
  direction supervision changes the comparison by −0.007%, while a
  single coordinate system costs 3.39%. Additional compute and
  structural assumptions change together in several refits. The safest
  claim is evidence for shared coordinate representations here.
* [Spatial mechanism](report/Archive/spectra.csv). In sound, 61.36% of
  target energy lies beyond the mean and first two cosine contrasts.
  Vector improves on Concord's pooled cosine there from 0.055 to 0.192,
  but the spatial mean has a negative squared-error gain of −1.17%.
  In C boundary the spatial mean carries 61.42% of energy. The pooled
  cosine of 0.827 is close to GroupDeep's 0.829. These diagnostics
  use squared error, separate from the primary RMS statistic.
* [Confidence](report/Archive/calibration.csv). Expected versus actual
  win rate over zero change is 61.7% versus 47.9% on sound, with AUC
  0.516. In C center it is 87.8% versus 79.4%, AUC 0.807. Rejected
  samples and high-confidence failures still count. The control
  cannot certify recoverability.
* Forecasting remains weak. Against 24 controls the room/C composite
  gives −4.28% and −4.37% at delays one and two at 135 s. A stages
  give −1.44% and −3.69%. A new unobserved time interval is a
  materially harder test of dynamics than simultaneous reconstruction.

## Checks and reproduction

The [analysis](analysis.py) verifies the inputs, target hashes, physical
grouping, devices, source bank, draw prefix and budget settings across
the H47 and H48 returns. Seven archives, 35,130 queries, 64 additional
fits on eight distinct A800 devices and 896 prediction files were
verified. There are no independent training repeats from copying the
training table to all seven directories. Each new method is trained
from scratch. [Training](report/Archive/training.csv) at 135 s selects
median steps 131,456 for Vector, 227,968 for GroupDeep and 168,192 for
Plain. The corresponding 16,384 updates take 16.96 s, 9.78 s and 13.23 s.
[Prediction timing](report/Archive/timing.csv) includes diagnostics in
the Vector bundle. No claim of equal inference speed.

Run `python -B -m orbit48.analysis Summary48KEY.zip DIGEST Summary47KEY.zip PREVIOUS orbit48/report`
using the key and two saved digests in each manifest. Use
`python -B -m orbit48.check_report` to regenerate the count table from
the committed CSV files. Keep the [H47 summary](../aperture47/RESULTS.md)
with the [original paired tests](../aperture47/RESERVE.md).
