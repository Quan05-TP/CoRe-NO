# Prospective evaluation of signed dynamics under a finite observation budget

Prospective protocol. Data locked before model selection. There are
separate [launch instructions](RUN.md). This trial will not modify
the decisions or results of [H18](../h18/PROTOCOL.md), [H19](../h19/PROTOCOL.md)
or [H21](../h21/PROTOCOL.md).

## Scientific question

Can a single mapping learn to predict the signed change in an entirely
unmeasured subregion, identify when its prediction will improve on
holding the field fixed, and estimate how much the next batch of
measurements helps? Neither the system identity nor the governing
parameters are inputs. The applications include retrospective
assimilation with a hole in a sensor array. No claim about arbitrary
unseen laws is possible in view of the [acoustic twins](TWINS.md)
and [convection counterexample](THERMAL.md). Average predictive
improvement, recovery of structured responses and identification of
a physical law are distinct claims.

### Observations and target

For each episode take a 20 by 20 grid and withhold its central 10 by 10
patch at all past times. Give 75 exterior scalar readings, all at time
zero or earlier. Both layouts include a common 16-reading pilot at
times 0 and −1. The long layout Twelve uses times 0, −1, −4, −8 and
−12. The short layout Thermal1Now uses times 0 through −4.
[Coordinates and array indices](geometry.json) are exact. Predict the
signed field difference between two future frames (+2 minus +1) on
the central 4 by 4 patch. Hold predicts a zero difference. Report
error on the **change** and never recover a future absolute level by
adding a hidden previous value. Missingness is permanent. The input
is one scalar channel at one location per reading. Time resolution
in seconds, coordinates in physical units, medium, additional fields,
forcing labels and initial conditions are unavailable.

Primary design is the [unchanged pilot policy](../h21/policy.py).
Predict the preferred array from the first 16 readings. Request only
the remaining 59 readings of that array. Use the exact same receipt
for all readers. During evaluation also predict each fixed design
separately. Those extra passes are for counterfactual scoring only.
Never blend the two predictions or access the other readings inside a
reader. Offline acquisition assumes retrievable histories. No real-time
forward sensor placement is claimed.

## Test units

Use the [previously pinned panels](HISTORICAL.md) and
[three additional external sources](OUTGROUP.md), with the global
[permutation and digests](panel.py). Out of 1,231 deployment
queries there are 1,218 main examples and 13 descriptive stress cases.
Resample whole clusters. Never count windows from one trajectory as
independent starts.

|Panel|Clusters|Rows per cluster|Role|
|---|---:|---:|---|
|Wave-Layer|240|1|Main, new initial fields|
|Wave-Gauss|240|1|Main, new initial fields|
|Forced|48|5|Main, new groups of boundary forcing|
|Volume|26|8|Main, new 3D starts|
|Elastic|20|8|Main, unseen elastic surface velocity|
|Turbulent|10|13|Main, new convection source at high Rayleigh number|
|Convection|1|13|Descriptive, high-Prandtl test run|

The first four panels are additional cases of known archive conditions.
They use parts of public training splits kept out of our training and
all earlier evaluations. Elastic and Turbulent provide new archive
tests. The panels are not six statistically independent laws of
physics. Even with non-overlap of data, choice of questions and
development work are informed by earlier tests. The one-run condition
cannot support a replicated performance claim.

## Training and selection

* Use the same 16 populations for every fit. The 132,864 earlier
  simulation windows and the [crossed simulations](CROSSED.md)
  supply 65,536 additional windows from each of two acoustic
  generators, 16,384 from heating, and 12,288 from 3D slab convection.
  In total there are 292,608 fitting windows. The last ten populations
  have dense signed labels on the entire missing patch at five time
  intervals. Conventional methods can ignore labels. Only training
  rows may define the propagation operators. No public deployment
  field is used in supervised fitting. The new simulations have a
  reserved confirmation partition outside the public contest. Apply
  the [registered pilot-only clock adjustment](RESOLVABLE.md) to 34
  of 416 slab starts. Keep all groups intact. The full run uses
  corrected windows throughout, including the confirmation partition.
  The [final inventory](stock.json), SHA-256
  `d15218607ef4fb1e57614f7b186d1b568876d516e5d341918da5a3a0ba336b28`,
  covers all files, the 2,432 confirmation histories, the check on
  all 4,480 probes, the repair receipt and the blind table. There are
  no repeated nonzero pilot vectors within or between folds. The prior
  data have eight all-zero pilots in fitting and one in design. These
  remain unchanged. There is no deployment match.
  Retain the original histories for replay of earlier diagnostics only.
* A shared minibatch contains 20 rows per source. Sample the first
  six sources individually, then five complete quartets per new
  population, then ten time pairs per remaining population. The
  registered sampler and sampling seeds are identical across arms.
  Fit each array separately, using the same two layouts for every
  family. The layout does not reveal which archive is presented.
* Every neural run uses 39 seconds, including model creation, any
  training-fold priors, graph capture, fused AdamW, validation and
  checkpoint copies after loading the common data. Initial learning
  rate .00135, weight decay .001, 320 rows per step. Use a constant
  learning rate up to step 1,024, followed by time-based cosine decay.
  Do not select a checkpoint whose validation did not finish in budget.
  Choose the earliest minimum of mean relative validation risk over
  all 16 populations. Also save the independent fixed-work comparison
  at 1,024 updates, using identical draws for each seed. Save actual
  durations including final-block and restoration overhead, step
  counts, inference times, and auxiliary computation. These controls
  do not imply identical FLOPs. Calibration and unscored diagnostics
  cannot change a primary prediction.
* Use [the multi-host assignment](shards.py) at one or eight devices.
  Every seed uses exactly one device for both arrays and all methods.
  Keep one hardware class within the trial. Reversed array order on
  alternate seeds and seeded method permutations reduce order effects.
  A failed run must be reported, including any retry. Resume only
  verified artifacts. Any failure to reach the common step must be
  resolved before a successful trial is claimed.
* Run the [selection rule](select.py) with seeds 129481 and 951393,
  both layouts and two snapshots. Eligible methods in tie order are
  Sector, FastRate, Balance, NoForce, Crest, Accord, Sharing and
  Polarity. Full-pace-coherent, Arrival.Fixed, Flow.Free and
  Aligned.Joint are monitors, ineligible to become the proposed method.
  For each fit and checkpoint let W, T and P be the mean percentage
  reductions of central vector RMSE over Hold for historical
  Layer/Gauss, Ocean/Heating and Pressure/Maze. Let V be the mean
  percentage reduction on the ten dense simulation validation sources.
  Use $.30(W+T)+.20\min(W,T)+.10(P+V)$. Average over the eight
  fit-checkpoint combinations. Nominate **one** highest-scoring
  eligible method. Publish the receipt before deployment forecasts.
  Neither time budget nor family can have its own nominee.

## Opposition

[Full roster](compare.py). Use eight distinct evaluation seeds
173628, 237917, 336553, 467173, 539121, 628525, 755493, 848239.
Each of the 70 neural entrants receives two fits per seed, one per
layout, for 1,120 main fits plus 48 selection fits. In particular
the 43 prior entrants include the conventional MLP, DeepONet, SHRED,
AdaptiveLinear, FNO, UNet, Attention and Set networks, five direct
variants, three adapted models, 15 older physical or free decoders
and 12 H21 controls. These are the repository implementations on
the same observations, not published scores on full-state tasks.
The other 27 entrants include candidates, simpler alternatives,
[sign](POLARITY.md), [prefix](REVEAL.md), [phase and scale](RELAY.md),
[sharing](SHARING.md), [agreement](ACCORD.md) and
[decision](CONVEX.md) controls.

Compare all 13 non-SGD estimators, namely Hold, Trace, TraceJ0, GP,
Ridge, Nystrom, Neighbors, Adaptive, FullAKR, SupportRidge, SupportKRR,
SupportAKR and BoundedAKR. Share the input receipts, simulation
sources and validation access. Count the support group as one
calculation returning three predictors. Retain these results in
both budget tables. Report the full time and any exceedance separately.
They do not receive fictitious updates or earn a second fit by
repeating the seed axis.

## Primary and stricter criteria

For an episode with 16 signed changes y and estimate a, the loss
is $\sqrt{\operatorname{mean}_j(a_j-y_j)^2}$ in physical data units.
Average losses over episodes within a cluster, then clusters, then
training seeds. No ensembling or removal of cases. Compare the named
nominee to **every other reader** at the same receipt. For a panel
with nominee risk r and minimum competitor risk b use
$100(1-r/b)$. Also report the two same-design fixed layout contests
and the expanded test. The expanded test adds every fixed choice
for every method, including the nominated architecture, to the pilot
opposition. It asks whether the *combination* of reader and acquisition
beats the best available single fixed choice. A primary win need not
imply any gain from pilot routing. Keep Trace, the other kernel
controls and the prior generations visible separately from the full
competition against ablations.

[Resampling](paired_risk.py) uses 10,000 paired draws of whole
clusters with replacement for each main panel. Recompute the best
rival in every draw. Report the 2.5th and 97.5th percentiles with
fixed seeds, then resample the eight training seeds jointly across
all readers and tasks. The macro is the arithmetic mean of the six
main relative gains, giving half the weight to each family. A stable
panel win requires a positive point estimate, strictly positive
lower endpoints under both schemes, and all eight seed comparisons
strictly above zero against the best rival for that seed. A broad
win requires all six, positive macro lower endpoints, and repetition
of this result for both budgets and both the shared and expanded
competitions. This is a demanding empirical rule. It does not
guarantee simultaneous coverage, prevent selection bias over earlier
experiments, or warrant claims on new systems. Report all failures.

Publish a digest of the inventory before any scoring. Only the curator
reads response files. Verify the receipt, episode mapping, masks, inputs,
pilot routing and all prediction hashes. Store the raw risks aggregated
by cluster for [independent replay](tournament.py). Registration and
file verification detect accidental changes. The local file system is
not an independent human custodian.

## Mechanism checks

The table of central errors is primary throughout. Evaluate the
following secondary outcomes on the time-selected forecasts.
No result on these outcomes may change the primary action.

1. On Layer, Gauss and Elastic, use [signed quadratures](channel.py)
   of four consecutive increments and the real and imaginary parts
   of the depth 1 to depth 5 product. Include both signed response
   error and product error, as the latter is invariant to a global
   sign reversal. Also compare the first factor against the full
   second moment where available. Retain all ten depth pairs.
   Evaluate Relay, OnlyPhase, OnlyScale, MuteRelay and FalseRelay
   together. Compare own reuse of the mean and the centered
   [texture](offset.py). Test reflected orientation using the
   three [polarity controls](POLARITY.md).
2. On Forced, Volume, Turbulent and descriptively on Convection,
   report signed area means of nested squares, their orthogonal
   contrasts and central texture, plus the low-to-high and
   high-to-low products across time. Use the same readers and
   the same physical measurements as for the acoustic checks.
   A high product score without the signed changes is inconclusive.
   Compare Accord to BlindAccord, SourceOnly and Discord, and
   Sharing to Confuse. Failure to beat the shuffled control weakens
   the proposed mechanism even when overall risk decreases.
3. Evaluate calibrated usefulness and [decision rules](decisions.py)
   without test-fitted thresholds. Include empirical Brier loss,
   AUC when the event varies, calibration error, gain and fraction
   of releases. Compare accepted and unconditional risk. Abstention
   predicts zero and always contributes to the risk. At a fixed
   layout evaluate Revelation and randomized batch order, predicting
   the value of batches 3–5 and batch 5 respectively, including the
   deepest two-by-two square. Compare against zero predicted benefit.
   The paired prefix study assumes offline availability and cannot
   certify real-time prediction. Compare the predicted force surfaces
   with actual improvement and report the consequences of applying
   the prescribed actions. Estimated bounds are conditional on
   calibration generalizing.
4. Report [directional attribution](direction.py) with separate
   hindsight rescaling for each sample and a common multiplier
   fit to a panel. These upper envelopes use labels and are excluded
   from the contest. Interpret neither thresholding nor the existence
   of a better hindsight direction as evidence of identifiability.

Report implementation and scoring changes with rationale. A claim of
consistent superiority requires the stated comparisons, not a favorable
selection of physics conditions or a single positive theoretical bound.
No publication category follows from passing an experiment.


### Independent perturbation check

Before fitting any selection model, add a [reserved simulation
test](INTERVENTION.md) of the signed response to changing the
excitation, medium and their interaction. Include a reflected wave
source test with the same weights. Use only the fixed layouts and
the timed checkpoint. Count this additional inference separately.
It does not influence the competition, checkpoint or nomination.
The same hashes and publication barrier apply to all predictions.
The zero-response replay uses contiguous float64 arrays on both
sides of the equality check to avoid stride-dependent reductions.


The [finite-sample ambiguity audit](PAIR_BOUND.md) measures the
worst-case risk forced by compatible observations at nine fixed
uncertainty radii and clean confidence conflicts on the closest
10%, 50% and all histories. Restrict pairs to distinct clusters
on the same panel and fixed layout. This additional analysis
cannot alter the nomination or primary score.
