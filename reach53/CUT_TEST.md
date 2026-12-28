# Outages and spatial continuation

This follow-up uses a known failure in the original [missing-station
diagnostic](RESERVE.md) to pose a new question. Freeze these conditions
before collecting the new episodes. Keep the failed original test and the
two acquisition studies in the record regardless of the outcome here.

**Hypothesis.** An outage creates a large spurious spatial derivative if
a centered sensor array inserts zeros at unobserved positions. Learn on
paired outages, then test whether marginalizing local correlation length
on the observed part of each cut improves on both zero filling and a
single fixed length. A filled value has no observation status. A whole
unobserved edge stays zero. The decoder can always see the actual mask.

## Comparisons

The nominee is [Stencil](stencil.py), the NoProduct reader with local
ordinary kriging on six-station edges. Use the four squared exponential
lengths 0.7, 1.75, 4.5 and 12 in grid-pitch units, nugget 0.018. For each
length, let K be the observed covariance. Define
\(Q=K^{-1}-K^{-1}11^T K^{-1}/(1^T K^{-1}1)\).
A prediction uses the generalized least squares mean plus the covariance
cross-block times Q applied to observations. Q annihilates constants.
The score for a nonconstant observed channel z removes an unknown level
and integrates an unknown variance with a scale-invariant prior. Up to
common terms, minus twice the log score is

    log det K + log((1' K^-1 1)/n) + (n-1) log(z' Q z / ||z - mean(z)||^2).

Average instead of summing across strongly dependent levels and
increments. Weight extremely flat channels down. With fewer than three
stations use equal weights. This is a regularized composite score.
No physical covariance or exact posterior calibration is assumed.
For fixed observed data and a correct single covariance, the generalized
least squares weights minimize the error variance among unbiased linear
rules on that cut. This fact guarantees neither transfer to a new PDE
nor an improvement of the nonlinear decoder.

All 26 learned arms in [cut_fit](cut_fit.py) receive exactly the same
masked examples. Compare the nominee against all 25 other readers and
[all six](kernel.py) non-neural rules. Include all previously winning
architectures in the H53 primary, far and outage panels, the six application
architectures and the other five versions of the proposed treatment.
SameLength uses 4.5. FlatWeights integrates without using signal. Compare
to inverse squared distance with a small ridge, and likelihoods based only
on levels or only on increments. Contrast Stencil against NoProduct for
the complete feature change. No model sees hidden values for imputation
or for any extra training objective. Training includes both full and
randomly thinned arrays, with the full 25-site layout in 25% of draws,
five missing sites in 50%, and 1–9 uniformly in the remainder. Five-time
source histories have 15 sites. Drop the same stations throughout.

Use exactly the [H53 training settings](RESERVE.md) and unchanged banks,
including the two-seed, three-rate search, eight seeds per final arm and
the two checkpoints from each run. Choose the rate on the same source
validation subset with five stations missing. Optimization includes the
feature construction in each timed forward. Fit no new models on the
test files. Independently replay selected H53 original clean-training
readers on the new masks to isolate the training distribution change.
Since their tuning also used clean validation these are diagnostics only.
The weaker analytical assumptions and the observed inference cost of each
rule must be disclosed. No claim of exact FLOP matching.

## Fresh records

* Wave uses pressure from The Well discontinuous scattering train chunk
  15, all 100 trajectories, frames 44 to 50. Pitches 1, 3, 6 with the
  four quarter centers at 1 and 3, the midpoint at 6. Cluster by trajectory.
* Rolls uses [the thermal solver](THERMAL.md) with Rayleigh numbers
  28,000, 52,000, 80,000, 122,000, 164,000 and 204,000 crossed with
  Prandtl numbers 0.85, 1.6, 2.4 and 3.35. Two starts per pair with
  seeds 7511931 + 1951 times zero-based Cartesian row. Use the same
  doubled 96 mesh, times, physical centers, intervals, pitch 1 and
  convergence checks as for [joint acquisition](ARRAY_TEST.md). Use
  cases 2 and 42 for refinement. Cluster by coefficient pair, 24 groups.
* Plume is scalar smoke on the 19 PDEArena validation files used for the
  two acquisition tests. Use rows 16–23 of each file, frames 25–31.
  Use pitch 1 at four quarter centers and pitch 3 at the midpoint.
  Group by forcing file.
* Gas uses The Well Euler density on the same ten gas files as H53 but
  only rows 24–39 of each. Frames 44–50, pitches 1, 3, 6 at all nine
  Cartesian products of 192, 256 and 320. Group all gases at the same
  row into one of 16 units.
* Report a separate diagnostic on buoyancy from the 35 The Well
  Rayleigh–Bénard files in [the historical study](SPAN_TEST.md),
  rows 34 and 35, frames 94–100. Use pitches 1 and 3, quarter positions
  in each direction if the outer stencil fits there, otherwise midpoint.
  Group by coefficient file. These files have been used in earlier work.
  Never count this as independent evidence for the aggregate decision.

Use only source IDs, hashes and numerical checks to identify overlap and
solver failures. No replacements. Stop a positive claim if any primary
trajectory was previously used. These are new records in previously
studied physical families. This protocol cannot establish transfer to a
new governing equation. Keep all low-energy windows. Keep the targets in
separate files and publish a commitment before sending them for scoring.

## Decision

On each record measure three exterior levels per station at 25 sites
under each [primary layout](geometry.py) at lag 0. All methods receive
the same 20 stations, 60 readings, coordinates and clock after omitting
five whole traces. Use one of 16 fixed random subsets per layout, drawn
with seed 134781 + layout index. Assign a subset to each window with
seed 1347821 + 100 times panel index + layout index, zero based in the
order above. Pair all masks. Rerun intact and with one side's four near
stations and first back station missing. The missing side is sampled
uniformly with a separate seed offset 30000.

Primary measure is the [H53 centered increment risk](RESERVE.md) on
random omissions across all 12 layouts. Divide within each panel then
average the four primary panels equally. Compare against the strongest
other method *separately in each panel* at both clocks. Resample eight
paired seed indices across panels and whole units independently in each
panel with replacement, recomputing ratios and selecting winners again.
Use 10,000 draws, generator seed 8172251. Require the 2.5th percentile of
relative improvement above zero, a win in six or more paired seeds,
full mean risk at most 1% worse than the same selected competitors at
the 97.5th percentile and point gains on the same two or more primary
families under both clocks. Require the far (gap 14) centered gain to
pass the same criteria separately to claim deep recovery. All other
layouts, conditions, per-rival effects and intervals are descriptive.
Record any failure. Never use this new analysis to relabel H53 primary.
