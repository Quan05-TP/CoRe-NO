# Decision and evaluation lock for the external transfer study

This document completes [the archive contract](ARCHIVES.md) after the
[input receipt](COHORT.md), the [inverse pass](FRONT.md) and its [mesh](MESH.md)
and [timing controls](TIMES.md). It uses neither H22 nor H23 answers.
Simulation results for the separate [paired trial](CONTROLLED_RESULT.md)
are available but are not input to this estimator. No measurement inside
the hole, family identifier, challenge statistics or answer is used in
fitting or deciding. The numerical families and simulator priors are
known to method developers. The assignment, medium, state, parameters,
response and elapsed times of a given measurement are hidden from the
reader. The primary task does not supply sparse interior data.

## Nomination

* Use the level-aware pilot, with a total of 16 + 59 distinct scalar
  exterior readings, exactly the H22 arrays. A confident thermal route
  uses the other 59 positions from the short geometry. Otherwise use
  the long geometry. Report the neutral pilot and each fixed array
  separately, paying for 75 readings even for a fixed layout. Predictions
  are computed on each of the two potential layouts separately. A
  primary forecast may never use the unselected layout to make a decision.
* Predict the signed increment between +1 and +2 of the central
  four by four cells. Primary is **End** in [judgment](judgment.py).
  It uses the previously registered routing rule, thermal Pool or
  wave Resolved as incumbent, the [observable frame](SHARING.md)
  and a common shrinkage coupling of six with penalty .008.
  Fit a separate joint model on simulated forecasts for each layout
  and seed. Use the full post-fit source split. Corrections are
  learned from signed errors against simulations only. The full
  second-stage propagation head Travel remains a competitor. This
  is a choice motivated by simulator diagnostics. The shared
  frame is learned on both systems. Pure transfer from the opposite
  simulation family is a distinct control, Opposite.
* On a trace accepted by the supplementary homogeneous search use
  the exterior-selected **Infer** clock. A still unresolved homogeneous
  route keeps its best supplemental numerical output. On all other
  cases use the original route. On homogeneous predictions, use the same
  decision in all general controls. Also replace the clock on accepted
  cases by every other convention including Mirror, retaining Center
  elsewhere, and keep all prior homogeneous fits as additional controls.
  Exact ties are not wins. Clock performance is interpreted as numerical
  prior matching, not evidence of general propagation-law learning.
* Preserve the **Center** action for recoverability evaluation, regardless
  of primary corrections. On the two fitted branches predict the strict
  event of beating persistence from **JointProjection**. Each action
  receives five scores for the entire center and its four orthogonal
  parts. Compare to every single-domain comparator, the learned profile
  models and the transfer from the other domain listed in TESTS.
  For a numerical homogeneous fit assign every comparator the same
  score $1/(1+r/0.003)$ with r the relative squared exterior residual
  of the supplemental fit. This is a monotone diagnostic, uncalibrated.
  Include these cases in all panels and report homogeneous results
  separately. No claim of learned discrimination on a constant-label
  panel. Do not label small predicted variance as proof of recovery.
* The primary probability metric is Brier loss of the strict event
  on the whole center. Report AUROC, success, reliability bins, expected
  calibration error, four-sector average Brier and AUROC and skill at
  retained fractions 25%, 50%, 75%, 100% by score. Fractional ties at
  the threshold avoid peeking at case order. Ranking is diagnostic,
  not a way to discard any model failure.

## Comparators and resource accounting

Use every row of PAIR, named by its first column. The second column
defines the control on variable media, the third the thermal control.
Report this map to avoid mistaking a row name for a single architecture.
These independently specified pairings let each family compete with
its own strongest specialist. Other rows include a second unrestricted
stack, a regime-dependent scalar model, a radial basis gate on
observation and profile features, orthogonal scale controls, and all
[registered](SHARING.md) controls on direct and mediated transfer.
The seven [thermal propagators](PAIRED.md) receive an additional
fixed-step comparison, retaining Center on other routes. Thermal
profiles for long and short and both stopping rules are included in
the resource ledger. Retain every zero and misroute.

All common-library estimators, including individual controls, have
access to the very same single-replicate bank of fitted paths,
tangents, all readouts and their evidence. Each is charged for
**the entire batch of computations**, with no discount for caching
or inactive columns. Training and deployment for this comparison
use a single common experiment, followed by selecting the requested
output column. This is equality of available information and executed
bank cost. It does not imply an individual specialist would require
that many operations in isolation. No test-time ensembling of the
eight seeds. Report simulator generation and preparation separately
where available, fixed-update and timed controls separately, as well
as full raw CPU times for the two potential arrays. An isolated mixed
policy can cost a different amount. There is no measured A800 time
for this study.

Additionally include no change, Trace, TraceJ0, Ridge, Nystrom,
FullAKR and Bounded using [these estimators](reference.py) on the
same sensor positions. Fit the latter four on balanced source sets
drawn from stripes, lens, plate and radiant, using the original
validation rules. Prior access and actual compute of conventional
methods differ. Show them separately and include them in the broad
comparison. A win over just these does not establish a result on
matched physical information or against all published methods.
These conventional predictions were computed blindly before this
document and have no access to response labels.

## Statistical decision

Use all 4990 windows and 1411 blocks exactly as [listed](COHORT.md).
For each panel define risk as the mean over eight matched seeds and
windows of the Euclidean center RMSE, divided by the corresponding
mean RMSE of the zero-increment forecast. Also report absolute
RMSE, summed MSE improvement, win fraction, and individual seed
risks. Define skill in points as 100 times one minus risk. Use
weights 1/6 for each of Wave-Layer, Wave-Gauss, DampedVal, Extreme
and 1/3 for Dedalus. These weights assign one third to each physical
family. Keep all four public thermal parts in the primary result and
show sensitivity by part and by cutoff.

Select the lowest risk competitor separately for **each panel**, with
ties retained. Report percentage-point difference and relative error
reduction with respect to that envelope. Also report the best single
global competitor. Bootstrap 10000 times, sampling seeds jointly and
blocks independently within each of the five panels, keeping all
windows of a block, resampling every method in pairs and reselecting
the strongest competitor on every draw. Maintain common draws across
the four policies for policy contrasts. Wave and numerical controls
are often deterministic, so repeating them across seeds introduces
no new physical samples. Report two-sided percentile 95% intervals
and the fraction of seeds with a strict win. For a stable win require
a positive lower bound and every matched seed to beat all alternatives
on that panel. A claim across all systems requires each corresponding
panel and the macro score to pass. No post-hoc replacement of End
or a dropped system. Conditional on the five populations only,
especially 12 Extreme groups and the common thermal initialization.
Report fixed layouts and alternative outcomes as diagnostics without
turning them into additional primary tests.

Record independent propagation diagnostics for the strip paths.
Evaluate a quadrature at each of five depths, endpoint alignment,
near-to-far phase difference, power and coherence at low and high
spatial frequencies and on the full field. Compare the paired thermal
mechanisms at both budgets. These are paths of the underlying library,
not invented off-center outputs for Center or End. Quantify information
about a labeled success event, not an unconditional mathematical lower
bound on recoverability. Results must remain conditional on the priors
and exposure to related source simulations.

## Binding

The training reader and propagator registry is
874b8ac1b66bfbc1fa276c44fe807723518a863036a3a16a784c933fd108dd4c.
The conventional output-list digest is
4369a8755b5f5609db0a563ecdb37893f492e98a7217aa7968d82567782c5124.
The input and front-end receipts are in [receipts.py](receipts.py).
Write all predictions and costs, verify coverage and publish their
digest before opening archive references. A failure during implementation
may be fixed with a documented amendment before unblinding. The
hypothesis, population and criteria remain fixed.
