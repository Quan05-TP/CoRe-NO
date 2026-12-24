# How to read and reproduce the H25 score

Read [the locked decision](DECISION.md) before interpreting a rank. This
document describes its implementation and additional diagnostics, written
while training was in progress. The proposed model remains
`Response.Inward.adjusted`. The inference problem is to predict a *change*
deep in a region with no interior history. Numerical test trajectories
are not laboratory observations. Nothing here tests uniqueness of the
full PDE given one history.

## Decision tables

* **decision.csv** gives the two budgets separately for the pilot.
  **joint.csv** applies the same rule to both. A positive stable result
  needs a strictly positive lower 95% bound and all eight paired
  replicates ahead of all rivals. The result is withheld on fixed
  panels regardless of apparent separation. The broad claim also
  requires non-loss there and on the two auxiliary scattering panels.
* **envelopes.csv** gives percentage-point gains in skill, two-sided
  intervals, percent relative error reductions, the worst paired
  result and the number of strict wins. A scalar gain of 1 is one
  point of Hold-normalized skill. A reduction of 1 is 1 percent of the
  opponent's error. The numbers are not interchangeable. In the macro,
  `one` uses the best single method by family-averaged normalized
  risk. `perPanel` takes the weighted average of the separate minima.
  The latter can be stronger than any single method. `selection.csv`
  counts bootstrap winner fractions with equal allocation among ties.
  A displayed first name in a tie is only a representative.
* **fields.csv** contains mean per-case vector RMSE, corresponding
  mean Hold RMSE, skill, pooled squared skill, fraction improving on
  Hold, ties and physical RMSE for Collision. **interventions.csv**
  uses sums of squared signed residuals divided by the corresponding
  sums of signed signal energy, aggregated before division. File and
  quartet counts are not counts of independent governing equations.
  The first sign contrast changes speed or heating polarity. The
  second changes wave-source smoothing or compares pulse widths.
  The third is an interaction. The sign basis, divided by four, is
  `[-,+,-,+]`, `[+,+,-,-]`, `[-,+,+,-]`. Only the first contrast is
  decisive for the signed task. Age 3 and 7 denote the time-index
  offsets of the last observed frame after excitation.
* **paired.csv** reports intervals for each single comparison and each
  skill. **replicates.csv** keeps all seed risks. **ablation.csv**
  uses the raw primary against raw variants. **strata.csv** reports
  the fixed-design panels by factor, omitting one factor level at a
  time for the porous material. Uniform has a zero length code.
  **stresses.csv** compares minima on these descriptive slices.
* **cost.csv** distinguishes setup and subsequent training, loading,
  calibration forward pass and fit, prediction and adjustment. The
  initialization column is inside setup. Model-specific setup is
  inside the training budget. Sealed observations, calibration data
  loading, framework imports, common checks and artifact I/O are
  separate. The two checkpoints come from a single fit. Do not add
  their costs as if trained independently. Per-case forward times
  are throughput figures in contiguous batches, not online latency.
  The two arrays are alternative potential actions. No deployed row
  can use both. In **legacy_cost.csv**, the inverse tiles are shared by
  all historical rules and replicates. A repeated inverse hash should
  only be charged once. The prior costs in H24 are additional.

| Comparison set | Entries for external / signed | Interpretation |
|---|---:|---|
| sameBudget | 58 / 58 | 29 other architectures or variants outside Response, raw and adjusted |
| sameAll | 86 / 86 | previous set plus every competing Response, also raw and adjusted |
| current | 92 / 92 | all matched plus Hold, Trace, TraceJ0, Ridge, Nyström and FullAKR |
| historical | 43 / 0 | H24 rules on identical observations with a different library and cost |
| broad | 135 / 92 | current plus the available historical control |

The raw primary is compared separately. Adding it gives 137 external
and 94 signed entries including the primary. Both settings are reported
for all learned methods. Adjusting a model includes a fitted support
and amplitude prior. There are 44 learned configurations, not 137
independently designed competitors. The restricted Strong, Reference,
trace, analytical, Response and nonResponse minima are diagnostic.

## Why resample these units?

[Paired two-way bootstrap](resampling.py) draws 8 replicate indices
and the original number of clusters per panel, with replacement,
10,000 times. It uses the Cartesian product of multiplicities, which
accounts for the same trained predictor being used on many cases and
the same case appearing under many predictors. Ordinals of H24 runs
pair with the new runs. Deterministic methods have identical values
in all eight copies. Cluster sizes enter both sums, preserving window
weighting. Keep the three windows of a colliding start, the four
quartets of a source file and any repeated initial states together.
Do not resample the single DNS trajectory or the fixed Porous grid.
The weighted macro uses 1/4 Layer + 1/4 Gauss + 1/2 Collision.
The [reserve](RESERVE.md) and [deployment](DEPLOY.md) identify the
public and simulation tasks separately.

Within a panel, models and checkpoints use exactly the same draws.
The case stream differs by panel and the replicate draw is common
across panels. Every draw recomputes ratios and minima. A winner
envelope can be optimistic under ties and the maximum is nonsmooth.
Treat the percentile intervals as an operational comparison, especially
with eight training seeds and 23 thermal starts. They are not a proof
of nominal coverage. For raw ablations the extra centered bootstrap
maximum of absolute deviations, standardized by each bootstrap standard
deviation, pools 14 controls × 3 panels × 3 policies × 2 budgets.
The 95th percentile gives the simultaneous multiplier. Use a second
family of the same size for the first signed contrast. No simultaneous
claim on exploratory diagnostics or stress panels. A vanished
denominator is undefined.

## What do the diagnostic quantities measure?

[Depth and scale](pathwise.py). Form opposing rays of five distinct
cells at each of four transverse positions. The last increment at
depths 4 and 5 covers exactly the target patch. Split each transverse
section into its mean and orthogonal residual. The temporal component
`q=(y₀−y₂)+i(y₁−y₃)` uses four consecutive increments. Let
`c_d=conj(q_d)·qhat_d`. Alignment uses the real summed cross power
divided by the product of both norms. Relative phase uses
`Re sum(c_d conj(c_1)) / sum(|c_d c_1|)` over all corresponding
rays. Report mass, power ratio, gain and error alongside alignment.
Zero power carries no angle. A coherent forecast can have the wrong
amplitude or a global phase defect. This diagnostic cannot identify
a latent propagation speed. The reported Fourier mode has index one
over four equally indexed samples. These indices are not a supplied
physical frequency. See [timestamp check](CLOCK.md).

[Transfer](ambiguity.py). Contrast the full field, moving action,
background recovered by subtraction and the average squared error of
the frozen operator applied in **each** context. `frozenMean` is the
error after averaging the four maps, only a diagnostic. The frozen
operator has no single definition for mixed layouts, so the fixed
layouts alone get this measure. The weakest and strongest quartiles
use only the observed RMS change contrast. In mixed pilot quartets
the common eight pilot differences replace incompatible change maps.
Ties remain inside their tail, even if tails overlap. The reported
cosine is pooled across components, quartets, contexts and replicates.
The corresponding perfect nonnegative common gain ceiling is
100 times the squared positive part of that cosine. This uses answers
for diagnosis only and cannot count as an estimator.

[Identifiability](RESPONSE.md). The rank check divides the unwhitened
innovation and response by the square root of 75 and 16 respectively.
The declared K values are caps in this metric. No assertion is made
that the trained predictor satisfies a particular cap. For overlap
under bounded noise use the same measurement RMS radius for both
examples. In the pilot case require the same actual layout. Convexity
of the pilot halfspace ensures that a midpoint remains in the same
action. Each compatible pair contributes at least its response distance
to the sum of worst-case errors. Greedily take disjoint edges in
descending order of target distance and divide by **all** cases for
`meanFloor`. The largest pair half-distance is a lower bound on the
maximum. Both refer to adversarial perturbations, not the observed
noiseless mean error. The check on source interventions restricts
pairs to siblings.

[Predictive success](reliability.py). Compare the source-calibrated
probability, raw singleton head, source event rate and 0.5 against the
same final action beating Hold strictly. The signed head forecasts
success of the raw sign action. The four singleton forecasts per
quartet face the same label. Reliability bins have width 0.1 with
probability one in the final bin. Compute mean within-seed AUROC
with a half point per tie and state the number defined. Retention at
a tie boundary gives the same fractional weight to all tied records.
The pre-release test caught an off-by-one in cumulative sums of tie
groups. The corrected version matches direct fractional selection.
`brier_pairs.csv` reports the change in Brier score, positive for an
improvement. `layout.csv` also reports a one-seed development-reader
replay on all eight arrays with unit-only intervals. A different array
at equal count is different information. The fixed-array replays are
necessary for interpreting a pilot effect.

## Reproduction order

The [assessment archive](assessment.json) lists exact source names and
digests for the NumPy-only part. Use unoptimized Python so all
assertions run. The Windows and Linux score hosts use the same source
bytes. A source path beginning with `ROOT` refers to the local archive.
`HOME25` denotes the acquisition and deployment store on the cluster.
The commands use variables for the actual archives and SHA-256 values
and assume execution from the repository root.

~~~sh
python -Bm continuum25.test_blind_score
python -Bm continuum25.training_verify "$TRAIN" "$RESULTS/training" "$T_SHA"
python -Bm continuum25.seal pack "$HOME25" "$PRED"
python -Bm continuum25.seal audit "$PRED" "$P_SHA" "$ROOT" "$RESULTS/prediction"
~~~

Publish the audited `all_predictions25.json` first. Its digest is PIN.
After that publication, open the public archive in chronological order
and join four precomputed Trace files. Pass this bundle only to the
scoring stage. The three parts can be restarted independently with
the original PIN.

~~~sh
python -Bm continuum25.custody "$ROOT" "$RESULTS/prediction/all_predictions25.json" "$PIN" "$PACK"
for PART in aux time fixed
do
    python -Bm continuum25.reduce_host "$HOME25" "$PIN" "$PACK" "$PACK_SHA" "$PART" "$PART.zip" "$WORK"
    SHA=$(sha256sum "$PART.zip" | cut -d' ' -f1)
    python -Bm continuum25.integrate "$ROOT" "$PIN" "$PART.zip" "$SHA" "$PART" "$PACK_SHA"
done
python -Bm continuum25.judgement "$ROOT" "$RESULTS" "$PIN"
python -Bm continuum25.reconcile "$RESULTS/final"
~~~

Use a fresh output path for repeated runs. The calculator refuses to
replace differing tables. In the distributed run, move each artifact
between hosts with its digest and check that digest on receipt. The
separate [artificial exercise](artificial.py) uses independent random
arrays for every prediction. It cannot produce a real manifest. Its
public regression tests include a quarter-period shift, scaling,
ties, missing denominators, clustered draws with unequal group sizes,
exact quartet inversion, restricted perturbation directions and a
winner change under the bootstrap.
