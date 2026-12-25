# H30 prospective comparison

The single primary answer is **Escape.DynamicCouple.raw** in native units.
The executable manifest has SHA-256
`c70265a2b788cb582aa692daa0df35c1960ae24bff933825cf1f74a30799a1f4`.
This nomination precedes H29 scores and H30 training, scoring and
inspection of model outputs. The earlier program through H28, earlier
development sources and separate simulations informed the model.
We used published generator descriptions, file metadata, grids and
times to design the experiment. We did not use H30 answers to fit or
choose algorithms. The claims below concern a class of problems, not
identification of governing equations from one short trajectory.

## Measurement and estimand

Use one shuffled row with exactly 75 exterior scalars through time 0
for every algorithm. Predict the **signed** increment from +1 to +2 at
16 central sites of a hidden 10 by 10 square. No site in this square
is observed. No per-case model type, episode name, parameters, time step,
substrate, wave band or initial state is supplied. A reader may encode
explicit physical priors. The testing task is neither full state recovery
nor prediction from known PDE coefficients. Report the errors at depth,
not interpolation accuracy at the observed sensors.

The reservations fix [all observation sets](RESERVE.md) and the
[geodynamic extension](MANTLE.md). The [source index](sources/local.json)
fixes the hashes. There are 2,046 windows, not 2,046 independent systems.
At the 16 output sites compute RMSE for each case. Average over cases
within each panel and over seeds, without averaging the eight predictions.
Normalize each panel mean by the corresponding mean for zero increment
(Hold). The primary cross-system risk assigns one third to each of
the following groups.

* Devito gets one third. It tests new slices, bands, views and times on
  geological models also represented in H29.
* GeoSim gets one third, split equally across Mantle1 and Mantle2.
  The two parameter groups share one solver.
* Rayleigh–Bénard convection gets one third, split equally across AFiD
  and Cube. Each of these is a single run.

A second comparison assigns half to Devito and a quarter to each
Mantle group, excluding singletons. A third, recurring-family comparison
assigns one third each to Wave-Layer, Wave-Gauss and Periodic.
All three are reported, regardless of performance. Also report each of
the eight panels and the 21 predeclared subgroups, including all age,
stride, aperture and frequency shifts. Report the original and two
affinely re-encoded measurements, correcting units on the way back.
The latter are numerical stress tests. Neither new views nor the two
re-encodings increase the number of independent samples.

## Cost and controls

The [plan](plan.py) has eight paired seeds with 48 independent fits per
seed. There is one AdamW trajectory per fit. Export the last checkpoint
at or below 300 seconds and the checkpoint at 32,768 steps, with
128 quartets in each of three streams per step. Include transformation
fitting, CUDA graph capture, parameter averaging and optimizer updates
in the timed cap. Both endpoints use the precomputed draw order for the
same seed. Neither depends on accuracy. All new fits use the same study
data, new simulations, measurement operator, source support examples,
terminal risk and postprocessing interface. A method with no distribution
head uses its available views, or a point mass. RawDynamicCouple and
RawSymWide remove parameter averaging. They do not change the batch
stream. Previous studies retain their original training conditions.

Every eighth quartet in each study stream uses a simulated shot, rising
anomaly or shear example. A different eighth of the thermal stream uses
a direct numerical integration. The simulated pools are sampled with
reuse and are not additional paid optimizer steps. A disjoint set of
8,192 examples fits the transferred law. Another 40,960 examples fit
source-only event probabilities and adjustment. All close relatives
of one study/calibration group remain in the same partition.

Report the shared simulator and bank costs, source fitting, calibration,
test and adjustment times. For standalone deployment charge the **full**
common setup and test cost to each method that uses it, even though they
are cached across comparisons. Matched optimizer time and matched exposure
are distinct comparisons. They imply neither equal parameter counts nor
equal end-to-end cost. In particular, a very cheap direct reader or Trace
can be preferable under a strict deployment budget. No fit, update or
selection is allowed on any target family.

* The matched refit pool has the 22 readers in BASELINES, with raw,
  source-adjusted and network-only predictions. It also includes the
  raw and adjusted NoNet control. NoNet removes the neural contribution
  to the raw field, retaining the shared physical features, source data
  and implementation cost. Auxiliary probabilities and adjustment can
  still use the network. Report postprocessed only and network only too.
* The primary practical pool adds the 171 earlier readers in both
  conventions, their available network-only entries and Hold, Trace,
  TraceJ0, Ridge, Nystrom and FullAKR. Some prior entries or ablations
  can be numerically identical. Report the best fixed choice as well
  as the per-panel envelope.
* The unrestricted envelope includes every other entry, even new
  variants and source adjustment of the nominee. These are different
  from the primary comparison. In all there are 261 readers with two
  conventions, 88 network outputs and six controls, giving 616 field
  entries. The 42 alternatives reusing the primary checkpoint are not
  new fits. Export 4,176 reader bundles plus three numerical bundles.
  The local references are fixed before reveal.

## Stability and recovery criteria

Use 10,000 paired cluster and seed draws. A recurring trajectory
contributes one start. Eight Devito views stay together within each of
41 geology IDs, and all nine stride/age windows stay together within
each of 12 or 25 Mantle runs. AFiD and Cube only permit inference about
seed sensitivity at fixed evaluation runs. Re-select the best opponent
per panel within each draw, each seed and each budget. The per-panel
envelope can choose different opponents on different systems. It is
deliberately more demanding than choosing one deployable reader.

Record eight of eight seed wins and a positive 2.5th percentile of
the paired Hold-normalized error decrease as the stability rule.
Require both in **both** budget comparisons to call a result stable.
Use the primary practical pool for the main claim and disclose results
of the matched and unrestricted comparisons alongside it. A strong
cross-system result requires stable gains on the primary and nonsingleton
means, Devito, both Mantle groups and the Rayleigh–Bénard runs, with the
singleton limitation stated. Show any recurring regressions. No best seed,
post hoc panel removal or average standing in for an individual win.
Intervals are endpoint-wise, with no correction for the research history.

Measure separately whether a move helps over zero, route-level agreement,
direction and magnitude. Measure Brier score, discrimination and retention
for source-fitted probabilities on targets. Report slope, admissible
contamination, step, optimization residual and realized advantage separately.
A recoverability statement from the [decision theorem](THEORY.md) assumes
a conditional law. The actual unknown law may violate that premise.
Report cases with large predicted margins and negative realized gains.
Evaluate the full region, bands and spatial component as diagnostics.

### Mechanisms to interrogate

1. Compare Before and Ray for refinement, RawPath and Observe for the
   effect on the transferred law, Packet and Ricker for pulse shape,
   Plane and Reverse for curvature and phase. Reverse changes where
   the fitted continuation is evaluated, holding observed data and the
   scalar spread of the forward path approximation fixed. Dephase,
   Points and FlipPeriod perturb the periodic positive control.
2. Compare Profile with Convective, NoJoint with the primary, Symmetry
   without the opposed-face cue, NoCap, NoDrift and Rigid. Use Global
   and Bands to test band transport and report all temporal sampling
   and age effects. NoFlank replaces three flank-dependent decision
   terms with constants and removes flank features from the metric.
3. Compare the direct proposal, squared-error mean, NoTrust,
   Fixed, Rough, DropNorm and NoNet with the primary. Compare
   DynamicCouple.network with same-source direct networks, and repeat
   after the same processing. NoPrior suppresses physical directions
   in the reconstruction. Its metric can still use compatibility
   scores. This is not a physics-free learner. The different controls
   can interact. Only comparisons which hold every other input fixed
   support a claim about the isolated change.

All measurement hashes, reader outputs, timing and seed records, and
the full primary decision witnesses must be committed and checked before
releasing the target archive. The score must be recoverable independently
from the committed experiment.
