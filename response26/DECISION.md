# H26. Predicting which motions can be recovered

This supplement tests a different estimator on the [reserved starts and
conditions](RESERVE.md). The independent H25 decision stands. H25 training
is in progress at registration. We have not scored any of its challenges
or used them for model choice. Model development uses the study and design
simulators, old public challenges, and synthetic changes of sample spacing.
The selected observations, including differences between successive
exterior values, and the reported spread of H26 sampling intervals were
available before this registration. Neither the recorded time steps nor
metadata enter a forecast. The test is blind with respect to internal
targets and final scores, not a claim of a blind choice of domain.

## One estimator and one acquisition rule

Use **Observer.Flow.raw**, including its learned full-interval estimate
and short-interval estimate as specified in [the mechanism](MECHANISM.md).
No calibration factor multiplies the primary field. No reselection, soft
ensemble across seeds or runs, choice of checkpoint by challenge, choice
of method by wave family, or modification after observing H25 scores.
The pilot is the existing fixed rule. Collect 16 scalar measurements,
then finish Thermal1Now if their mean exceeds .244, otherwise Twelve.
Either action completes 75 distinct exterior samples including the pilot.
For every reader also show each layout alone. Only the pilot is primary.
The deployed predictor has no second layout or paired sibling. The label
is the central 4 by 4 scalar increment from +1 to +2, with the surrounding
10 by 10 block unobserved at all times.

[plan.py](plan.py) fixes 16 new arms. Fifteen variants are controls,
including lower weight on the innovation loss and smaller networks.
They cannot replace the nominee. Reuse all 44 [H25 fits per layout and
seed](../continuum25/TRAIN.md) from code packet
`df5cbc4f50cb2955694d23729b47727b6d45de2f254e2017514894355be9e00a`.
Each new fit uses its matched source, optimizer, minibatch stream and
meter. Eight paired seeds, two layouts, 256 new fits. Both 300 metered
seconds on one A800 and 32,768 updates are saved from the same fit.
The former is primary. The latter must corroborate it. A fixed number of
updates controls exposure, not FLOPs. A fixed training clock does not
equalize preprocessing or evaluation time. Record these separately.
The two checkpoints and any seeds from a shared study bank are not new
physical samples.

The deployment uses 60 fitted models, two layouts, eight seeds and two
budgets, totaling 1,920 forecast jobs. Both raw and the common adjustment
are scored from each, plus Hold, Trace, TraceJ0, Ridge, Nystrom and the
full adaptive kernel. Predictions for the six classical methods need not
be refitted by seed. An additional 43 historical comparisons on the external
panels have different training resources. They inform practical comparisons
only. Give corresponding strongest baselines, not just a weak reference.

## Main claims

For each test panel, compute a risk divided by Hold's risk using the same
rows and the same replicate weights. Lower is better. Report both the
difference in skill points (100 times rival minus nominee, after dividing
each by Hold) and the fractional reduction relative to the rival.

* **External fields.** Average the 16-component RMSE over windows and
  training replicates. Use 384 new starts per wave archive and all 176
  temperature windows of Square. The macro risk weights Layer and Gauss
  at 1/4 each and Square at 1/2. These are two physical systems.
* **Signed response.** Simulate no new measurements at inference. The
  held-out common source files give 21,504 rows in three families. Apply
  the first signed quartet contrast to the *errors*, sum squared norms
  over all quartets, then normalize against the same sum for Hold. Each
  family gets 1/3. Both ages count for plume. Second and interaction
  contrasts, resolution and age slices are secondary. This tests
  response to a known perturbation in the simulator, not a causal
  intervention in a public archive.

Use 10,000 paired bootstrap draws. Resample seeds jointly across methods
and panels and resample starts within wave panels or entire files within
each signed family. Keep all repeated values of a file together. Retain
all 22 Square conditions with all eight windows on every draw. The interval
for Square measures only training-seed variation on this fixed grid. Report
all condition risks, time sensitivity and leave-one-level-out sensitivity
to Rayleigh and Prandtl numbers. Do not infer a new population of flows
from these intervals.

A stable advantage requires **eight strict wins in eight paired seeds**
and a strictly positive lower endpoint of the central 95% paired interval
for skill gain. Compare with the minimum risk among eligible methods
anew for each panel, seed and draw. For the primary macro allow a different
rival per panel on every draw. Also give a single-best-reader macro. Do
not interpret either idealized rival as an available routing rule.

Require this criterion on all three panels **and** the per-panel macro,
for both endpoints and at both budgets, for the joint generality claim.
The reference set for superiority under matched training is `matched`
(118 fitted alternatives). Require `current` as well (adds the six
classical methods) for the strong overall claim. Neither includes the
nominee's own adjustment. Report it separately. `previous` has the
88 previously fitted readers. `outside` adds the six analytic readers.
`broad` also includes historical methods when available. A win over
`strong`, `trace` or a single arm does not substitute for these tests.
Report the outcome even when this strict joint rule fails.

## Mechanism and recoverability tests

Use the pilot and paired seeds throughout. Keep these questions separate
from field accuracy. For directional evidence require eight positive
replicates and a positive lower endpoint at both budgets. Report all
variants. These are conjunctions of predeclared diagnostics. No separate
discovery claims from searching individual secondary intervals.

1. For waves compare full native error likelihood to suppressed phase and
   reversed phase in the two deep complex layers (`transport.csv`,
   deepComplex, noPhase and conjugate). Also require higher deep path
   phase agreement on both archives than the refitted Observer.NoPhase
   (`physics.csv`, phase, all). The circular score here tests the
   registered quadrature frame. It cannot identify a unique wave speed.
2. For Square compare the same likelihood with and without inter-band
   paths (deepFine, noBand) and require higher last-interval deep residual
   skill than the refitted Observer.NoBand (last, residual). Also disclose
   native versus deployed mean, by inferred clock range. Success due to
   shrinking a forecast at a short interval alone would not validate the
   proposed transfer across scales.
3. For the strict event that the delivered raw field reduces squared
   error relative to Hold, compare combined probability Brier risk for
   the central region against all of calibrated, head, source and half
   (`value.csv`) on each external panel. Separately report the uncalibrated
   Gaussian law, removal of paths, calibration, retention and four local
   regions. This is a test of decision value for a particular action,
   not proof of structural identifiability of an unknown PDE.

## Evidence order

1. Commit this document, implementation, screening provenance and score code.
   Freeze the exact execution packet and both observation receipts before
   reading H25 challenge scores. See the [protocol](RESERVE.md) and
   [mechanism](MECHANISM.md).
2. Save immutable train records, weights and per-forecast commitments.
   Verify complete job keys, paired exposure and the per-case transported
   probability law on the storage host. Independently check the inventory
   locally and publish its hash before releasing the H26 label packet.
3. Only then supply targets and historical comparisons to the scoring
   host. Retain the full regional, budget and ablation tables. Verify
   returned archives and independently recompute the reader and envelope
   comparisons. Disclose deviations and invalid panels. Never fill a
   failed forecast with a different arm's result.

External observation manifest `e95ff5ca5fc94a18ffea4bc9fb550a54be822767cd679bbbd1238d4f32c2c355`.

Signed observation manifest `097c6d89085cf8f2744b5048024cbb34b60f1786de75165efdafa06f93add4d6`.

Local external reference manifest `23297ce628e110248c89232668200e70bdb3b79beccbb04c0ca461d6159ea157`.
