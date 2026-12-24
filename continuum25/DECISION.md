# Decision lock for H25

**Population and estimand.** Predict the signed increment from +1 to
+2 on the central 4 by 4 cells. The central 10 by 10 hole has never
been measured, not even in the past. Never add a missing prior field
to a prediction. Only 75 exterior scalars in one history, at lags
0 through 12 inclusive. No known equation ID, physical clock, initial
condition, solver setup, mesh label, other window, sibling or candidate
forecast from the other layout. Physical units, nominal grid conventions,
trained simulations, conditional priors and acquisition geometries are
known. This is **task-specific** blinded evaluation of continuous fields.
It is neither a published leaderboard nor a benchmark of full-state
time steppers. The previously used wave populations are not new laws.

**Primary choice before opening a single forecast.** Use
[Response.Inward](RESPONSE.md) with the source-fitted support and
amplitude control below. It is one network per array, with shared
weights across systems. An average over four reflections of the
same measurements is inside the clock. No seed ensemble. At deployment
choose Thermal1Now when the mean of the 16 pilot measurements is
above .244, otherwise Twelve. Both contain these 16 and 59 additional
distinct points. No other information is used in the acquisition step.
This explicit choice uses the typical level of a dimensionless scalar
as a cue. It can misclassify a new pressure offset. Replay **the same
decision for every estimator** and report both individual fixed
layouts. No claim of learned system identification from this shortcut.

**Objectives.** There are two simultaneous scientific requirements.
(1) Transfer the final field response on real held-out files from
numerical archives. (2) Recover weak responses to controlled changes
on a private paired simulation split. The latter is a **within-family**
check. It cannot replace the first. Neither answers whether the speed
map or the exact hidden dynamics are identifiable.

## Rows and interpretation

* [Main](RESERVE.md) Wave-Layer and Wave-Gauss, 480 new cases each,
  and [Collision](COLLISION.md), 23 distinct starts with three
  disjoint windows each. Group by start, keep all three observations
  together. Macro risk gives one half to waves, equally divided
  between the two archives, and one half to the new thermal task.
  Report physical as well as dimensionless Collision RMSE. This
  does not give three independent laws or experimental validation.
* [Porous](RESERVE.md), all 92 fixed conditions, and
  [FilterDNS](STRESS.md), one high-Rayleigh trajectory in 536
  non-overlapping windows, are separate descriptive tests with no
  random-start interval. Include sensitivities to Rayleigh number
  and correlation length, and consecutive DNS blocks. No favorable
  exclusion, and no win on **all** systems if either is lost.
* [The Well scattering](SCATTER.md) is auxiliary, reporting two
  further panels with 100 rows each. Keep them outside the primary
  mean. For repeated initial hashes, combine affected units in
  each panel. Use common draws for the paired rows within a panel.
* In the [quartet bank](quartet.py) reserve all independent files
  1464 through 1535, on eight shards, 576 per family. In each use
  the first 4 wave starts and first 2 plume starts at both ages,
  for four quartets per file. Keep every sibling and age together.
  This fixed subsample limits inference traffic. It is independent
  of model or magnitude. Verify the whole source file. Use a fixed
  label-blind row shuffle and contiguous batches. Propagation
  diagnostics may pair **after** prediction but a deployed answer
  must never be revised. Report both fixed layouts and the pilot
  policy. Different siblings may follow different pilot decisions.
* For intervention tests use the three signed Hadamard contrasts
  in [channels](channels.py), divided by four. They denote local
  speed or pulse polarity, source bandwidth or pulse width, and
  their interaction. Use the pooled sum of squared central residuals
  divided by the sum of squared signed changes for each contrast.
  The **first** contrast on each family is the primary signed
  endpoint, with both ages pooled for plume. Also report by age
  and source resolution. The zero-change action, every retained
  failure and all ties count.

## Equal offers, measured costs

Use the [training commitment](TRAIN.md), [amendment](VALIDATION.md)
and [exact deployed digest](launch.json). The earlier unlaunched
bundle in training.json is superseded. For every one of the 44
entrants use both checkpoints on the same fit path, all eight seeds
and the same arrays. No development thresholds select checkpoints.
The 300 second budget is primary, with the same decision required at
32,768 updates as corroboration. This controls training opportunity
and example exposure separately. It does not equalize FLOPs, earlier
research effort, parameter counts or evaluation time. Report setup,
training, post-processing and batch inference separately.
All 44 are run raw and with the **same** support rule. Count a
competitor's better variant when comparing to its envelope. Report
the raw primary separately as a paired control.

The direct effects are assessed against every non-Response reader,
including [the optimized comparators](COMPARATORS.md), the paired
secant models, Rate, Lift and the projected reflection group. Report
a stricter all-reader envelope including every **other** Response
variant. Show the raw Inward outside that envelope to isolate the
calibration increment. No re-nomination if a control is better.

Additional controls on the same 75 inputs are Hold, Trace and TraceJ0
as in [H15](../observatory/h15/trace.py), ridge, full-data adaptive
kernel regression as in [stack](../observatory/h15/stack.py) with
384 landmarks, and kernel and linear alternatives. Each learner
using the new bank gets the same study and source calibration
partitions. State any analytical cost outside the training cap.
The 43 [H24 decisions](../transfer24/judgment.py) are an additional
external-panel check with a much more expensive prior and **different**
training library. Keep their wave inverse, finer refit and thermal
readers. Use the pilot split above for the family of the inverse,
without the older homogeneous fallback. No homogeneous panel is
planned here. Use all eight trained thermal replicates and pair by
ordinal replicate. Report the H24 envelope separately, include it
in the broadest comparison, and do not call this variant a direct
rerun of the H24 protocol. Analytical or older algorithms with
different budgets can refute practical dominance. Comparisons to
them cannot establish equal training cost by themselves.

## Support, reporting and diagnostics

Use the first 32 quartets of each file in the study-independent source
calibration partition, indices 1440–1463. No challenge input or label
is used for fitting. Two bins use the same pilot cutoff as acquisition.
Separate an untrustworthy displacement from a likely normal change
with the following common calibration. Extract log RMS of centered
positions, fast pilot differences, repeated-site changes at each time
separation, observed level and normalized lag and spatial agreement,
without other rows. Use a regularized within-bin Mahalanobis score
in this representation. Fix trust to one up to the 99th percentile
on calibration inputs, then multiply by the squared ratio of that
quantile to the observed **squared** distance. This measures support
for a prior, not identifiability. Estimate a nonnegative [0,1.5]
scalar on the central response in each bin by ten reweighted least
squares iterations for a smooth mean RMSE. Apply it to the full strip.
Cap its central RMS at the 99.5th source percentile of target RMS
relative to the observed change RMS with floor 1e-6. Apply the
support factor last. In particular, support can attenuate a valuable
answer. Publish both variants for every model and test this risk.
No free calibration step for the proposal alone.

For the deployed prediction use the source labels from the same
calibration rows to estimate the chance of strictly improving on Hold
in the central patch and each of four 2 by 2 quadrants. Use a common
regularized logistic model per event with confidence logits, predicted
scale, amplitude, support, observed features and their bounded
standardizations. Include the unmodified model head, raw empirical
rates and constant .5 as controls on the same prediction. Keep all
rows. Report Brier, success frequency, reliability bins, AUROC where
defined and retained-risk curves including ties. Compare the primary
probability model to alternative forecasters **of the same event**.
On interventions additionally audit the raw three logits of Inward
for signed improvement of the raw response. This is a practical
predictability test, not evidence of structural uniqueness.

For waves measure complex quadrature (first minus third increment,
second minus fourth increment) over the four times, with depth one
to five from opposing sides. Report alignment, power and cross-depth
phase relative to depth one, including transverse mean vs residual and
unmodified errors. For heat report the same decomposition, and energy
and gain in the surrounding and deep bands. Compare to Stationary,
NoPhase, NoScale, Wrong, Independent, Free, NoMap, NoPair, NoStatic,
Neutral and Direct. No interpretation of a learned multiplier as
true speed. On controlled data contrast the frozen action on observed
differences with the full function, its background and the moving
action. A fixed map cannot evade a null observation direction.
Report bound diagnostics for compatible exterior measurements under
a common bounded perturbation and contrast success under weak excitation.

## Statistics

For external cases divide mean central vector RMSE across cases and
seeds by mean Hold RMSE, without an additive floor, reporting absolute
values as well. If the denominator vanishes report no ratio. Use
100 times one minus this risk for skill points. Also report pooled
squared skill, relative error reduction and fraction beating Hold.
Compare the primary to each method under the same policy. Find the
best **rival** on each panel and evaluate the macro against these
separate minima and against the best single model. Ties do not win.
Use 10,000 paired bootstrap draws of replicate indices across models
and of independent units within panels. Reselect the best per panel
in every draw. For signed pooled risks resample numerator and denominator
together. Do not interpret repeated deterministic solutions as
independent. Report two-sided 95% percentile intervals. A stable
win requires the lower gain endpoint above zero and the primary
beating **all** corresponding rivals in **every** matched replicate
on that panel. A broad superiority claim requires this simultaneously
on the primary panels and macro at both clocks, the same conclusion
on the primary signed effects, and no loss on the descriptive and
additional panels. Report simultaneous, familywise intervals for
the raw mechanism contrasts on the primary panels as an extra
check. Single favorable rows or an exploratory best arm do not count.

**Optional extensions.** Use the pre-existing Evolution.Direct and
Evolution.Cascade fits on all eight arrays for the equal-count
acquisition replay. These are from the one-seed development series,
outside the paired training comparison. Compare long, short and
pilot policies with every fixed action. Never choose an array after
seeing its response. Historical development scores are ineligible.

Verify signatures for the complete trained and deployed artifacts
and publish the prediction commitments before scoring. Write corrections
for any implementation faults, with the original logs retained,
without changing the target, nomination or criteria. The harder
tests may fail. Neither a particular publication outcome nor universal
strict improvement is a consequence of this evaluation.
