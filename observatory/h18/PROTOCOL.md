# H18 locked pre-prediction design

## Question and estimand

Can exterior changes determine the phase and size of interior motion
in a new medium, a new thermal driver and a new number of dimensions?
Use the same 75 exterior scalar values as in [H17](../h17/PROTOCOL.md).
Predictions are the signed second future increment u(t+2)−u(t+1)
at 16 cells in the center. The entire 10 × 10 square of a 20 × 20
field is unavailable at every time. Score by RMSE within a trajectory,
then average over trajectories and eight seeds. There is no test-time
ensemble. A lower risk wins. Report 100(1−risk / comparator risk).

The [population](DATA.md) has 600 new acoustic starts in three media,
200 new Dedalus forcing conditions, 20 new 3D volumes with eight
nonoverlapping slice tiles each, and 19 smoke settings with eight
trajectories each. The smoke tracer is separate. It cannot improve the
main score. Preassigned main panels are Pressure (equal media),
Forced and Volume. Combine relative gains with weights 1/2, 1/4, 1/4
in that order. Each attributed result refers to these simulation
families and splits. These are not all official machine learning test
splits. The 3D inputs are slices of a volumetric process.

The anonymous input digest is
`3fa87c5dc115bf7b40a0a3051116ae4f978109555b55c59d9301a1d4b151f3d8`.
File shape, exterior variation, channel identity, clock and consistency
are checked in advance. Replay confirms agreement between the
center endpoint and a second extraction of the dense labels. Hidden
fields remain on the curator's machine. No blind panel has been used
to fit a model or rank an arm. [Historical screens](DEVELOPMENT.md)
explicitly used previously seen validation data to design the search.
The initial set of candidates is therefore part of the estimated method.

## Information

The first 16 readings come from two time points. A common source-trained
policy chooses one set of 59 additional historical readings. Long and
short probes sample different times and stations. This acquisition
requires stored histories. It does not simulate a newly installed sensor.
The policy is fitted once per seed and regime on a separate design fold
using the paired loss difference between two common probe readers.
Every model being compared on the common design sees the exact same
values and layout for each seed and case. Separate contests offer
either fixed layout and a previously developed policy, all at the
same measurement count. No unknown medium ID, driver, velocity, physical
tick size, unacquired history or other example is supplied to a reader.
All competitors have access to the same numerical training panels in
a given regime and can use their labels. For explicit matches in label
usage compare to dense readers and to the stripped endpoint-only versions.
Access to a dataset does not imply each architecture uses every field.


## Selection and resources

The [matrix](matrix.py) and [training](registered.py) specify the full
roster and assignment. The twelve-source training bank includes the
ten preceding numerical panels, read-only. New sources include 147,456
pressure pairs and 65,536 thermal pairs of consecutive forecast origins,
giving 425,984 new windows. All pairs are kept intact in their split.
The combined total is 3,309,568 windows, with 2,689,024 for fitting.
Only the last four generators provide additional supervision at five
times on 100 cells. Only the last two supply paired origins. Each update
samples 360 origins evenly over the available banks. The same sampler
feeds comparisons that ignore the extra labels. Large normalized targets
are not filtered out of the benchmark.

[Nomination](nominate.py) runs 19 development alternatives at 54 s per
layout, four development seeds and both layouts. Of these 152 independent
fits, four structures can be nominated, in tie order Opening.Kinetic,
Rim.Joint, Transfer.Joint and Dual.Transfer. They represent local
increments, a measured rim correction, conditional paths and combined
station and local innovations with a conditional path decoder.
Historical acoustic validation averages the older, H15 ordinary and
H15 maze gains at FourHybrid. Thermal validation averages the older,
H15 convection and 40 older heating conditions at Thermal1Now. Each
family score takes 60% of the historical average and 40% of validation
gain on the new generator of that family at the selected checkpoint.
The criterion is 65% of the two-family mean plus 35% of their minimum,
averaged over development seeds. Nominate exactly once. A later superior
simplification remains a challenger.

Each GPU is assigned one new seed from the eight in the matrix. A common
A800 training cap per model and layout includes model construction, graph
preparation and validation. Use 93 s on twelve or ten sources, 63 s on
the six sources remaining after each family exclusion. The pilot proxies
have 45 s each. Only on-time validation checkpoints qualify. A common
2,048-update comparison reports raw output with the same batch size.
The supplemental risk estimator has the same separate 20 s upper limit
per neural model. Classical methods run on the same data without SGD
and report time separately. We do not equate FLOPs, power consumption,
inference time or total development work. Some models can make more
updates per second. Calibration never replaces the primary forecast.


## Comparisons and success rule

There are 1,072 main fits (67 neural readers), 736 family-exclusion
fits (23 neural readers in each direction), 176 ten-source fits
(11 neural readers) and 13 conventional analytical outputs per
regime, with the same missingness as the neural readers.
The three [adaptations](REFERENCES.md) use only the allowed readings.
Their results are task-specific. No claim extends to all possible
implementations of the named architectures.

The [tournament](tournament.py) reselects the best challenger per panel
on every paired bootstrap draw. Report 10,000 draws each for independent
units with fixed seeds and jointly resampled seeds. Keep all slices
of a 3D volume and all runs of a smoke setting together. Stratify the
sound resample by medium. Also resample whole archive files for sound
and whole five-condition shards for the forced panel. The few files per acoustic stratum impose a severe
limitation on inference beyond the released start distribution. Report
the lowest of the percentile interval lower endpoints. These are
pointwise intervals, with finite competitor sets and no general control
of errors across exploratory studies.

A stable panel win requires positive gain, victory against the best
alternative independently for 8/8 seeds and a strictly positive lowest
lower endpoint. A regime passes only with all three stable panels and
a positive conservative macro lower endpoint, in **both** the same
readings and the extended fixed-budget contests. The latter includes
the same reader with a fixed layout or earlier policy. Report separate
verdicts for the full regime, dropping all same-family training sources
and omitting the newest two simulators. The last two restrict fitting
trajectories. Architecture and development knowledge are still shared.


## Mechanisms and isolation

- Report phase advance between depths, a synchronized comparison and
  predictions at equal temporal supports, with no retiming. The
  [cross-power diagnostic](causal.py) at a period of four frames
  cancels common temporal phase. Its energy-weighted resultant can
  ignore weak regions, so include mass, support and amplitude.
- Report the fraction of true variance, excess squared error and
  temporal change coherence by spatial DCT band. This is a field
  diagnostic. No spectral energy flux can be inferred from it alone.
- Distinguish a reduction in the residual of already measured exterior
  differences from improvements at depth. Suppress feedback and force
  single or equal paths **with frozen weights**. Score these outputs
  separately from retrained ablations. No intervention forecast enters
  a selection, acquisition decision or final prediction.
- Report conditional gain, coverage and errors from [risk estimation](risk.py)
  for all fitted neural readers. Compare each to its own raw forecast
  and to competitors with equal access to calibration. Separate empirical
  risk reduction from uniqueness in the inverse problem.

No seal may be created before all runs, training logs and predictions
pass the inventory check. Publish the nomination and prediction digests
before attaching any response to that run. The test archive is unavailable
to the training code. Conditionally on the exact prediction seal the
scoring and public risk replay are deterministic. Failures are reportable.
