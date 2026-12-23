# Prospective matched transfer on unobserved increments

This supplement is independent of the eight A800 [H18](../h18/PROTOCOL.md)
and [H19](../h19/PROTOCOL.md) runs. Its hardware is a single RTX 4060
Laptop GPU. No fit, prediction or reference from either of those trials
is needed. It has a smaller simulation bank and a shorter budget.
Earlier development results motivated this protocol. Model selection
is fixed before evaluation. The comparison cannot retrospectively
change any earlier nomination.

### Test units

All tasks predict a signed central 4 by 4 increment between the two
future frames from exterior scalar measurements taken no later than
the cutoff. The 10 by 10 central patch is unavailable throughout the
input history, even during selection. Each observation is an archived
value. The time step in seconds, forcing, material, sibling views,
equation, system label, full initial condition and speed or velocity
maps are unavailable.

* [Earlier generators with independent starts](../h20/DATA.md).
  Layer and Gauss each have 60 validation starts. Forced has 120
  trajectories in 24 files, and Volume has 192 plane views in 24 runs.
* [Damped](DAMPED.md) uses a new external archive of 1,200 test
  trajectories under 120 parameter pairs. All transfer settings
  count, including failure on this archive.
* [Paired thermal stress](PAIRED.md) has 66 windows from two runs with
  an identical initial temperature. Measure risk within each run and
  the error of the difference between conditions at matched window
  indices. It is one cluster, with no significance test or win count.

The five main panels represent two families. The two undamped media
share one equation. Do not describe these as five independent laws.
[Hashes](exterior.py) lock the three unlabeled arrays and a common
row permutation. Check the response hash of every individual entry
and the exact source rosters when scoring. No unblinded evaluation
response may inform architecture, calibration, selection or training.

### Inputs, selection, optimization

Use [the common simulation folds](../h20/DEVELOPMENT.md). Every main
fit receives the same input and label sources, including the same
access to dense five-time supervision on the last six simulation
families. Conventional estimators and endpoint networks may ignore
labels. Batches contain 24 rows from each source, with adjacent origins
drawn together from the last six. Drop no test example.

[Selection](select.py) uses seeds 183517 and 363481, both layouts
and eight new contenders. Four older or direct comparators serve
as monitors. Each fit uses 27 seconds and the same 1,024-update
snapshot as in evaluation. For each fit compute mean percent gain
relative to zero change on historical Layer/Gauss (W), Ocean/Heating
(T), Pressure/Maze (P), and the last six simulation validation
conditions (V). Score .30(W+T)+.20 min(W,T)+.10(P+V).
Average the four fit scores equally. Nominate the highest eligible
one with ties in listed order. No separate choice by family.
Publish the nomination digest before the first test forecast.

Train all 70 [neural entrants](matches.py) for both layouts on all
eight seeds from [fit.py](../h20/fit.py), totaling 1,120 fits.
All receive 27 s per fit on the same GPU, 288 examples per step and
the [same optimizer](../h18/optim.py) with a common 1,024-update
snapshot. Model creation including any fitted preconditioners,
graph setup, optimization, validation and checkpointing count.
Start with data loaded on device. No optimizer time is carried over.
Select the lowest mean validation risk ratio across twelve simulators
among checks inside the time cap. If a fit cannot provide the same
early snapshot, report the failure and resolve before scoring.
Preserve both the equal-time and equal-update predictions for all
entrants. Record steps and fit and inference times. Two training
budgets are measurement conventions and do not imply equal FLOPs.
Evaluate all 13 non-SGD estimators in the H19 mixed tournament,
including both versions of Trace and the kernel estimators.
Each uses its standard fitting procedure, with the same data and
observations. Record any times above the neural limit separately.
No ensembling across seeds.

Train each layout separately. The two arrays start with the same
16 pilot readings. One deterministic decision from those 16 values
selects exactly 59 more readings for **all** competitors. Fit this
decision once on simulation design examples from paired long and
short predictions of fixed historical probes, using no public data,
no reference tags and no unmeasured readings in the pilot. The [policy](policy.py) fits one ridge regression to the mean
normalized error difference from twelve [probes](../h20/pilots.py),
with penalty .3 and 128 fixed nonlinear features (seed 481197).
Use the short view for positive predicted gain. Cache both
potential outcomes per reader in isolated passes for both static
controls. Each reported action uses just one of them. Report both
fixed layouts as end-to-end alternatives, at equal scalar count.
The additional multi-stage policy in H20 is exploratory and cannot
replace this policy.

### Outcomes

The risk is mean per-trajectory vector RMSE in the original units,
averaged over eight seeds, retaining individual trajectories, tiles
and cases with zero prediction. At each panel compute gain as
100(1 − nominee risk / minimum competing risk). In the primary
contest include every other method under the shared decision.
In the expanded contest add both fixed choices for all methods,
including the nominee. Recompute at 1,024 steps. Report individual
ranks, raw risks, and comparisons to Hold, Trace and the strongest
rivals. An equal-family macro averages three wave gains and two
thermal gains separately and gives each family half the weight.
Also report the unweighted mean across five panels.

Use 10,000 paired bootstrap resamples with replacement of whole
clusters within panels, once with seeds fixed and once with the same
eight resampled seeds across panels and methods. Each cluster carries
all its members. Select the best rival again for every draw. Require
positive gain, 8/8 wins against the within-seed minimum and both
2.5th percentiles above zero for a stable panel win. A broad win
requires this on every main panel in both contests and positive
macro lower endpoints. Evaluate the same requirements for equal
updates. No multiple-testing guarantee across earlier searches is
claimed. No post-hoc alternative qualifies as the primary nominee.

### Mechanism tests

* Use [phase and scale](../h20/measure.py) diagnostics on factors
  trained for these outcomes. Report real and imaginary cross
  products together, including depths 1 to 5, and both directions
  of low/high cross-time cosine products. These are observables of
  trajectories, without a unique physical propagation interpretation.
  Evaluate signed means of successive nested squares and differences.
* Compare aligned encoders with retrained odd-only, even-only, shuffled,
  phase-only, scale-only, independent-increment, rigid, flat, direct
  and stationary controls. Compare nested propagation to removal of
  cross-scale coupling. A response-only gain cannot establish that
  the improvement came from physical coupling.
* Test the [radial bounds](RAYS.md) and predictability of actual
  improvements using calibrated estimates on simulations alone.
  Report gains, coverage, calibration and failures. The forecast
  in the primary contest is always the registered raw action.
  A separate release rule or mechanistic test cannot improve it.

Publish the hash of a complete file inventory before the curator
scores the predictions. Every deviation, failure or retry must be
distinguishable from a successful fit. The same reference cases
cannot become a new independent test of a later revision.
