# H43 result, 45,660 windows

[Plan](DECISION.md) · [Pre-score commitment](commitment/archive.json) · [Returned archive](return.json) · [Full tables](TABLES.md) · [CSV files](report)

The preregistered Coupling.Learned proposal failed the broad, matched
decoder and rotating thermal tests. All 328 fits and 660 GPU files
passed the receipt check on eight distinct A800s. All 1,671 forecast
sets plus 96 replays were scored. The results use every window.
Seven panels have public sources, including two singletons. The six
additional simulation panels test new draws from familiar families.

## Five replicated external panels

Use 75 exterior observations and predict the signed change at the
central 16 positions between two future snapshots. The comparison is
based on relative changes in the mean normalized window RMS error,
with equal weights for Cylinder, FSI, Foil, RIHAC and Heated.
Positive values favor the proposal. Intervals use paired resampling
of source units and training seeds, with selection repeated in each
resample. Five panels do not represent five independent equations.

|Reference|32,768 updates|270 seconds|Stable wins|
|---|---:|---:|---:|
|Best practical separately by panel|−3.13% [−4.12, −2.29]|−3.33% [−4.55, −2.35]|0/5|
|Best common practical model|−0.08% [−0.77, 0.53]|+0.75% [−0.06, 1.19]|See mean|
|Same observations, best decoder separately|−0.26% [−0.96, +0.04]|+0.06% [−0.55, +0.36]|0/5|
|Trace|+39.86% [+35.85, +42.79]|+39.05% [+35.08, +41.94]|5/5|
|Zero change|+10.04% [+8.01, +11.24]|+8.84% [+6.67, +10.16]|3/5|

The point estimate for the common practical rival at the clock cap
is favorable in 7 of 8 seeds. With all interventions retained, a
single fixed spatial action on the same predictor wins over the learned
choice in every seed at 270 seconds. The relative loss is 0.31%
[0.04, 1.01]. The best common result is therefore sensitive to what
is allowed in the comparator pool. The seven public panels give
−3.22% and −3.01% against panel-specific practical leaders.

## Mechanism checks

* [Air](report/strata.csv) has one room. At the clock cap the gain
  over the best practical model at each sampling stride is +1.53%,
  −0.64%, and −12.90% for 1, 2 and 4. The respective normalized errors
  are 0.395, 0.532 and 1.123. Equal numbers of windows at each
  stride do not imply equal weights in the pooled error ratio.
  Fixing the last eight choices to the full spatial program improves
  the air result over the adaptive action. Changing the decoder while
  preserving the observations also matters at fixed updates.
* RIHAC loses to zero change at all nine width and stride pairs at
  the clock cap. [The predicted win probability](report/calibration.csv)
  is 85.79%, the actual frequency 37.54% and the AUC 0.5053.
  The highest-ranked quarter is 12.79% worse than zero change.
  Deleting the long-term interaction changes the pooled gain by
  less than 0.01 percentage points. This rules out that interaction
  as a sufficient explanation. It does not establish a physical
  impossibility or prove which variable is missing.
* Heated is measured in speed. At width 60 and stride 1 the error
  is 1.146 relative to zero change. With stride 2 it is 0.744. The
  aggregate improves over zero by 27.84% at the clock cap but trails
  the strongest practical control by 1.81%. The same time scale does
  not work equally well at each width.
* [Conv seed 4311479](report/seed_risk.csv) showed an isolated loss
  spike at update 106,496. The time checkpoint is at 118,528.
  Its mean over the seven public panels is 0.94020 at fixed updates
  and 1.01873 at the cap, the lowest among the eight Conv fits for
  both comparisons. We retained it. This check does not identify
  the cause of the spike.

## Important control failure

The original Ridge, Nystrom, FullAKR and CenterAKR fits have extreme
error. The reported near-100% improvements over AKR must **not** be
used as evidence of superiority. The source includes delayed arrivals
with essentially zero observed variation and finite hidden changes.
Dividing these changes by the observed scale before a squared-error
fit gives individual samples extreme influence. An independent
[development diagnostic](../kernel45/bounded.py) checks this directly.
The original comparisons remain intact, including all competing
neural methods and Hold. Adding more controls can only tighten the
panel-specific minimum. It cannot turn the 0/5 result into a success.

The timing comparison equates the training cutoff per fit. Setup,
inference, aggregate development, parallelism and preprocessing costs
are separate. There is no equal end-to-end cost claim. All confidence
intervals are pointwise. This experiment gives no replicated acoustic
win and no evidence that the current confidence head certifies
recoverability in unknown physical systems.
