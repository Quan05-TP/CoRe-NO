# What is left of the propagation hypothesis?

The first [paired study](CONTROLLED_RESULT.md) showed an excessive
response to recent inputs. The present study uses disjoint starts.
The [generator](crossing.py) crosses 96 × 64 and 120 × 80 simulations,
four warm-up times, two background generators with frequencies 1 to 3,
two pulse widths, both signs and two ages. The same seed pairs the
two grids in coefficient, clock, start and intervention location.
The initial draws on those grids are not the same continuous field.
Keep both grids in a single resampled block. Every estimation method
is given one trace of 75 exterior values, no pulse parameters and no
companion. A pair is only a unit of supervision and subsequent analysis.

## Development, before the new decision

The following figures are exploratory. They use 384 calibration blocks
and the same 128 screening blocks throughout. A block supplies 16
observations. No test examples enter model selection. Skill for the
ordinary change uses one minus a pooled root mean squared error ratio.
Signed skill uses one minus a pooled squared error ratio of the half
difference between responses to positive and negative pulses. The width
interaction uses the difference of those responses between widths.

* [Single-trace coefficient fitting](age_gain.py) lets weights vary
  with the history. Minimizing the residual of the paired products
  includes the error induced by changing the weights on a background
  common to the pair. Add [full spatial transfer](age_operator.py)
  and eliminate spatial coefficients using a Schur solve.
  Four timed seeds gave mean signed skill 7.50 on Long and 8.78
  on Short with simple averaging. The best versions added little on
  Long. A history-dependent scalar correction reached 9.93 on Short.
* [Exterior perturbation filtering](age_filter.py) estimates a
  component of the individual trace that is sensitive to a pulse.
  Subtracting it and measuring the change in forecast tests a finite
  directional derivative. The estimated change was too small for
  reliable Long corrections. The short-layout error at the first lag
  was partly predictable from the derivative. A linear regression
  fitted on true paired increments, even allowed to use the difference
  at evaluation, gave negative signed skill in each of the four cases
  formed by sensor layout and lag. The true difference alone discards
  information about the local state.
* [Nested prediction](age_ladder.py) predicts innovations in an
  additional set of readings, and estimates their internal impact by
  low rank transport. After 3,072 steps on a single seed, starting at
  the most recent observations gave 5.87 versus 4.29 for a scrambled
  ordering on Long, but 5.81 versus 6.31 on Short. Direct fitting gave
  5.73 and 6.66. These trials did not support replacing a direct action
  with a fixed propagation sequence.
* [Contrast transport](age_transfer.py) with the first 1,024 new
  training starts and 2,048 steps obtained 2.63 and 3.50 on Long and
  Short. Supplying constants instead of temporal and scale features
  in the transport term obtained 4.13 and 4.83. An unconstrained
  transport from estimated exterior modes can be unnecessary when the
  operator already depends on those same modes.

## Effect of training support

With the same 1,024 higher-resolution starts and width 160, run the
same Balanced objective, one seed, a common matched batch size of 96
and a 4,608-update cap. Report the best development checkpoint, using
the same selection rule. Only training offsets change. [Code](age_broad.py).

|Training|Long ordinary|Signed|Interaction|Short ordinary|Signed|Interaction|
|---|---:|---:|---:|---:|---:|---:|
|Exact clocks and center|4.01|3.19|2.34|5.70|5.39|3.62|
|More clock offsets|5.86|5.65|3.52|7.30|7.68|1.59|
|More center offsets|5.83|5.49|2.03|7.02|6.77|1.54|
|Both|6.87|7.11|2.54|7.35|8.30|2.48|

There is useful regularization from exposure to the same pulse at
nearby times and locations. The Short interaction result argues
against equating this with improved scale transfer. The high-resolution
training population is from [separate random seeds](age_augment.py).
The syntax in this table reflects the stored temporal indices only.
Training the formal candidates with both shifts is a development
choice, not independent evidence of the benefit of augmentation.
