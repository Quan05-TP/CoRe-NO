# H19 prospective test of recovery across an unmeasured region

## Endpoint

Reconstruct u(t+2) − u(t+1) at the central 4 × 4 sites of a
20 × 20 observed scalar. The full 10 × 10 square containing these
sites is unmeasured at *every* time. Score the root mean squared
error across the 16 sites, take its arithmetic mean across cases
and average the eight independent seed risks. A single replica makes
each prediction. A positive gain in percent equals 100(1 − risk /
rival risk). The zero prediction for this **increment** is Hold.

On [new starts and drivers](DATA.md) test two wave media and two
thermal settings. The main panels are Layer (240), Gauss (240),
Forced (200) and Volume (20 complete 3D runs × 8 nonoverlapping
2D tiles). Average relative gains with weights 1/4 each. Layer and
Gauss share a governing equation. Forced and Volume share a physical
family. These are four transfer settings for two families.
Report new pressure data (300, including 100 maze starts) as a
separate stress test. Its results cannot improve the primary score.
Report the worst failures even if the primary score passes.

## Acquired information and training

For each seed and source regime, fit one acquisition policy for
everyone. A common pilot of 16 readings selects one extension of 59
retrospective scalar readings. These include irregular intervals over
twelve saved frames or the latest four intervals. Training the policy
uses paired differences of the two probe risks on the separate design
fold. This requires stored histories. The observer receives no driver,
coordinates of sources, material, physical clock, simulator label,
hidden value, sibling tile or unacquired reading. Both frozen plans
and the older learned policy are also evaluated at 75 values. Neither
the model nor the common policy uses a test example's outcome to
choose where to measure.

All readers can use the same numerical sources and labels in a regime.
The [stock](stock.py) contains six repacked sources and six new
[simulation families](NUMERICS.md), totaling 3,604,480 windows.
The latter 1,179,648 supply labels at five times and 100 locations
including paired forecast origins. Splits keep adjacent views and
slices from each volume together. The full panel mixes all twelve
sources. Exclusion fits on only the six sources of the opposite
physical family. Original fits on the six repacked sources alone.
Design choices and development knowledge are shared across regimes.
Comparisons to dense readers match the availability and use of
hidden-region training labels. A Bare counterpart removes this
supervision for each nominee. Some competitors use only the endpoint.

## Locked selection rule

The [assignment](matrix.py) fixes candidates, comparisons and ties.
[Local development](DEVELOPMENT.md) is exploratory. Evaluate all
development entrants on both layouts for four fresh development
seeds at 48 seconds per fit. Give 75% weight to the following
historical score and 25% to validation gain on the three new sources
of that family, at the selected checkpoint.

* At Twelve, average four gains over Hold on Layer and Gauss official
  training starts and on earlier ordinary and maze pressure starts.
* At Thermal1Now, average two gains on the earlier convection and
  forced-heating conditions.

The criterion is 65% of the two family mean plus 35% of their
minimum, averaged over development seeds. [Nominate](nominate.py)
the highest eligible candidate once, before predicting the anonymous
exterior inputs. Resolve ties in listed order. Every other candidate
stays in the competition. A challenger winning after unblinding
cannot replace the nominee. The acquisition policy is common and
cannot choose a separate nominee for each physical system.

## Budget and comparisons

Assign the eight new training seeds one per A800. A cap per layout,
method and seed includes model creation, graph preparation and
validation. Use 85 seconds for both and original, 58 seconds for
each exclusion fit, and 42 seconds per policy probe. Batch size is
384, evenly distributed over available sources. Use only validation
checks reached within the time budget and the same selection rule.
Report a separate 1,536-update comparison at fixed batch size, measured
fit and prediction times, memory and step counts. Supplemental calibration
receives up to 20 seconds per neural reader. These calibrated actions
do not define the main endpoint. The thirteen conventional estimators
use no SGD and their time is reported separately. Equal wall-clock
caps do not establish identical FLOPs, development or inference cost.

Include Trace, kernel, support, adaptive and nearest-neighbor methods,
the zero increment, earlier learned readers, conventional architectures
with direct and structured inputs, [sparse adaptations](../h18/REFERENCES.md),
stripped counterparts and refitted mechanism controls. This is a
comparison of these specific implementations on the sparse task.
The [tournament](tournament.py) reselects the best alternative on
each of 10,000 paired bootstrap draws, both with seeds held fixed
and with jointly resampled seeds. Keep tiles together, stratify
pressure by medium, and also check whole-file clusters for Forced
and pressure. There are only two pressure files per material.
Use the most conservative of the percentile interval lower
endpoints. Report pointwise uncertainty without claims of simultaneous
coverage across all earlier research.

A stable panel win requires positive gain, 8/8 victories against
the best competitor **within each seed**, and a positive minimum
lower endpoint. A regime passes if all four panels are stable and
the macro lower endpoint is positive in *both* contests below.

1. All rivals receiving exactly the same readings.
2. The same rivals plus fixed layouts and the earlier policy on
   all methods, including the nominee, at equal observation count.

Publish the mixed, opposite-family and original-bank verdicts
separately. State the named subset, fixed update result, raw error
and strongest comparator when a restricted comparison looks better.

## Mechanism and identifiability

For each dense main reader measure depth-dependent phase, the
change in error from rim to center, timing at equal temporal
support, and DCT band energy, error and coherence. Preserve the
common acquisition decision. No time realignment is allowed in
scoring. A spatial band diagnostic alone cannot establish an
energy transfer law. [Interventions](assess.py) applied to a
frozen fit are distinct from relearning the model without a term.
Neither can be used to select a winning prediction per test case.

Evaluate selection probabilities, realized improvement, calibration,
coverage, missed improvements, false positives and total risk after
deferrals. A zero action still incurs the error of Hold. For models
with a distribution of possible responses also compare path spread
and the signal-to-spread score to a normalized-amplitude reference.
Post hoc top-half selection within a panel is diagnostic only.
[Exact interval tests](INTERVALS.md) use independent shared histories
and a fixed finite law class. Measure minimax excess and strict
improvement for every compatible response on the constant mode.
This guarantee is conditional on membership in that class.
It does not certify public-benchmark predictions.

## Audit

Use the [cohort and development digests](DATA.md) and pinned
[witness file](uncertainty.py). Send only the anonymous query
arrays, historical development data, training programs and numerical
banks to the workers. Hash the selected model, code, source records,
predictions, probes, checkpoints and mechanism outputs using
[seal](seal.py). Publish the digest before joining the public outcomes
in a separate process. [Verify](verify.py) independently from exported
losses and cluster identities. Any repairs needed after the seal
must be documented and preserve the locked predictions.


The [joint field certificate](SEPARATION.md) additionally tests all
nominees and specified controls for full-field improvement and
improvement after the best nonnegative scalar rescaling. Use the
closed-form worst MSE gain and the same 256 histories per layout and
law set. The exact conic solution and alternative actions cannot
change the blind point forecasts or the ranking.

## Final inventory before eight-device training

Retain the six nominees in listed tie order. Arrival.Fixed and
Arrival.Joint share the same clock across two propagation directions.
Passage.Fixed transports a scale frame with coherent phase spread.
Passage.Rigid fixes the orientation along a path. Caustic.Joint
allows propagation speed to move the envelope. Shelter.Joint acts on
a candidate set in field space. The risk criterion alone decides
among the six. Do not change the candidate list after seeing the
fresh development or main fits.

|Stage|Entrants per regime|Layouts|Seeds per layout|Regimes|Fits|
|---|---:|---:|---:|---:|---:|
|Development|26|2|4|1|208|
|Policy probes|1|2|8|4|64|
|Mixed|99|2|8|1|1,584|
|Opposite family|26|2|8|2|832|
|Original|13|2|8|1|208|

These 2,624 main, exclusion and reference fits have 32 shared
policy records. Development seeds are 21377 to 21380. Evaluation
seeds are 124231, 201449, 305937, 408521, 523211, 640997, 751759,
877811. Thirteen additional non-SGD estimators bring the mixed
comparison to 112 entries including the nominee. There are 79
dense mixed readers and 16 full-field certificate readers. Expect
10,886 files in the seal. The [assignment](matrix.py) rotates both
layout and method order across devices. Use the [eight-device
instructions](QUICKSTART.md) and publish the exact code digest.

Two diagnostic mixed readers were added after a preflight on local
development examples exposed a derivative discrepancy. Shelter.Tangent
tracks the line searches during differentiation. Shelter.Deferred fits
the posterior mean and applies the fixed contamination decision at
inference. They are competitors and cannot replace the primary.
The [derivative test](tests_shelter.py) specifies the counterexample.

The separately collected H20 observation study has its own starts
and uses no H19 test results to alter this schedule. No decision in
that study can replace a registered H19 forecast.
