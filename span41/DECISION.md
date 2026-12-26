# H41 transfer and recovery test

[Reservation](RESERVE.md) · [Inputs](INVENTORY.md) · [Development](PILOTS.md)
· [Protocol](protocol.py) · [Training](deploy.py) · [Predictions](forward.py)
· [Ambiguity](AMBIGUITY.md)

This comparison follows the disclosed H36 failure. H38 is training.
The primary, comparison groups, scoring rules and packet below are
fixed before releasing either the H41 inputs or answers and before
any H38 scores. The same investigator implements the curator and
prediction programs. This is an internal prospective comparison.

## Question

Can one learned map of exterior contrasts predict the next central
change across two types of flow of information, after accounting for
a simple wavefront that an analytic competitor can fit? Does a score
derived from other physical simulations predict whether the update
helps? We distinguish predicting a change, ranking the risk of the
prediction and learning the governing physics. Only the first two
are tested quantitatively here.

Every estimate receives 75 exterior scalar reports through frame 4.
Predict the signed increment from frame 5 to 6 on the central 4 by 4
within an unmeasured 10 by 10 square. Retain 160 changes for native
strip diagnostics. The standard reports have exactly the same
addresses for everyone. No test-case metadata, other test cases,
source coordinates, control parameters, elapsed physical time or
interior sensors enter the estimates. In acoustics a report is one
causally filtered scalar, not a single raw time sample. Knowledge
of plausible spacings, instrumental response, report clocks and
physical regimes is provided to all methods. Training on newly
generated rolls of the same physics prevents a claim of discovery
of unseen PDEs. The offsets and instrument were explored on older
data. The independent unit is a room or an initial state, never a
window or a sensor.

**OrderDense.Combined** is the one primary prediction for both
budgets. No switch to another method, projection or score after
seeing the held signals.

## Method and counterfactuals

1. [OrderDense](order.py) uses separate orthogonal polynomial contrasts
   of the two opposed observation strips, with temporal orders above
   zero computed from increments. It normalizes each quartet separately.
   Retain signed products across adjacent time and space orders,
   between faces and between normal contrasts. Scales and ratios of
   local energy condition the propagation of signed responses.
   For each reflected view let c be the inferred source, a and d
   the signed control fields predicted from invariants, and M and L
   trainable matrices. The latent transport uses

       u = (a + 0.24) ⊙ c
       v = u + 0.54 d ⊙ M u
       w = v + 0.38 a ⊙ L v.

   Emit coefficients in a depth, time and lateral basis plus a free
   correction. The latent coordinates are learned. They are not
   identified eigenmodes. Supervise the center, strip, views, main
   branch and orthogonal coefficients. Report direct estimates
   separately. Apply frozen interventions to isolate the signatures
   and branches. Rewind and ReverseDepth reverse the corresponding
   polynomial orders of the main branch. OrderNoCycle removes the M
   term, retaining the L term in OrderDense. NoPhase changes the sign
   information in the explicit agreements. Other features may encode
   phase. Retrained variants differ in width or loss where specified
   in the implementation.
2. [Combined](policy.py) applies exactly the same instrument-aware
   projection to all readers. Fit a spherical arrival on the exterior
   at one of two candidate report clocks. Use both a quadratic
   background removed by projection and a model with a broad component.
   The [first fit](rays.py) uses 16,384 hypotheses per clock and delay,
   ridge 10⁻⁸. The [second](pedestal.py) uses 8,192 and ridge 10⁻⁹,
   initial coefficient .0109 and decay .004. Retain six starts
   per group, up to 15 monotone steps. Both models use a 25-tap
   low-pass approximation, positive gain and a pitch of three time
   samples. The fractional delay can move by .51 around candidate
   cutoffs. The clock and delay lattice are known design priors.
3. For the primary projection, use the two geometries and exchanged
   clocks as starts. [Refit](slowfit.py) offset, amplitude, curvature,
   incidence, delay and a signed slowly varying component of unknown
   strength (ratio between −.04 and .04, no regularization toward a
   specific response, eight geometry updates, amplitude ridge 10⁻⁹).
   Use only the 75 observations. Require fit above .999, predicted RMS
   below 72 times centered observation RMS and sharp fit above .94.
   Use the refitted response on acceptance and otherwise retain the
   reader. This rule can exploit a simulator-specific low-frequency
   effect. Report Sharp without the slow component, Pedestal at fixed
   strength, Loose, direct Native, the projection alone (Free.ExactFront)
   and all versions of the non-neural reader. Repeating the same prior
   for the controls tests the incremental neural contribution.
4. Use the Verify simulation fold for a prediction of strict improvement
   over Hold. Retrieve 128 neighbors with descriptors of exterior
   changes, fit, projection spread, proposed field and two exterior
   consistency checks. Estimate actual spatial RMS gains for seven
   amplitude multipliers. In Caution choose the multiplier with best
   mean minus a fixed distance- and spread-dependent penalty. Include
   zero. Select keeps the unscaled forecast only for positive penalized
   gain and win probability above .56. Report calibration, discrimination,
   coverage, gains, damage and the upper half with fractional ties.
   These are empirical decisions. The earlier local observability
   [bound](AMBIGUITY.md) is conditional on a specific state and is
   not a statistical guarantee for any new trajectory.

## Information, budgets and rivals

Use 48 models × 8 seeds in a cyclic order. Same optimizer, step size
.00041, averaging, seed-specific draws checked by hash and batch of
128 quartets per training family. All models draw from the same
118,784, 190,464 and 270,336 quartets. In [stream](stream.py) merge
73,728 additional acoustic quartets and 73,728 additional convective
quartets with the preceding bank in their respective families before
subsampling to unchanged sizes. The simulated no-slip system uses a
64 by 96 Galerkin basis at .005 with random initial conditions. Its
training, Law, Tune and Verify seeds differ. No archived checkpoint
or H36 answer enters training. Each control fold contains 86 strata
of 192 examples. The same previous training bank and statistical
libraries are accessible to all competitors.

Report both 32,768 updates and the last 512-step checkpoint within
300 training seconds including construction, sampling, training
and averaging. Require an observed overrun. The clocks come from a
single trajectory. Report setup, parameter counts, library generation,
extra inference including shared fits, training and memory separately.
Equal training caps and matched inference rules do not imply equality
of full lifetime compute, model sizes or per-case latency.

* Matched is the minimum risk over all 34 earlier readers with the
  same Combined projection. Bare uses these readers alone against
  OrderDense.Native. They include March, Chart, Flight, Cone, Window,
  Ports, Conv, Fourier, DeepONet, Attention, Recurrent and others.
  These are local implementations.
* Practical compares 793 options, including 20 versions for each
  reference reader, standalone controls, linear and kernel solutions,
  Hold, Trace, TraceJ0, GappyPOD, LSE, Localized, Circular, Spherical,
  Directed and Drift. The 793 count includes inference variants.
  Analytical controls may be cheaper and serve as additional tests.
* Current uses 1,162 other choices including new families and
  alternate decisions on the same reader. All includes every other
  column, including diagnostic interventions. Inspect the [exact
  rosters](protocol.py). Also report the non-neural and static
  references, Trace, Hold and FullAKR.Native separately.

## Decision

Keep all 15,480 records under both budgets. Mean spatial RMS on the
16 central cells, averaged within a panel and divided by the mean
error of Hold (predict zero change). Skill is 100 times one minus this
ratio. Gain relative to any comparator is 100 times one minus the
ratio of the two risks. Zero denominators are undefined. Report raw
errors, estimates, seeds, 53 strata by clock, width and arrival period,
and omissions. No trimming. Define transfer as 1/2 Room and 1/6 each
of the three thermal conditions. Heat is their equal-weight mean.
These three conditions use one physical system.

Draw 10,000 paired bootstrap replicates with seed 41120371. Resample
36 complete room clusters, 24 initialization suffixes jointly across
Ra and eight seed indices jointly across tasks. Recompute the lowest
risk within a pool for each panel in every draw and for each seed.
For compound scores use the separately best reference on each panel.
Also give the result against one fixed choice across panels. Require
strictly positive pointwise 95% paired lower endpoint and eight
strictly positive seed gains for a stable cell. The primary transfer
claim requires Room, all three thermal panels, heat and transfer to
pass against both practical and matched under both budgets. Report
failures and competing in-study choices. Strongest-in-study requires
current as well. Report depth, phases, real and conjugate bands,
scale-specific alignment and confidence as diagnostic results only.

## Custody

The source archive, separated inventories, candidate set and signature
below precede H41 observation release. Verify the previous run has
finished on each card and acquire its lock. Start training only then.
Use a separate directory and no past or future evaluation values.
Collect receipts for 384 fits, 772 GPU output files and ten local
forecasts. Publish one combined hash before opening answers. A
different decision, model, cohort or estimand requires a fresh test.
Report operational repairs. The additional 67 + 8 sensor experiment
uses separate simulations and is excluded from this comparison.

|Artifact|SHA-256|
|---|---|
|Prediction manifest|496096568fbc5fcddb23caf0f08e842412df971e6643f885d19a98fce6e28f14|
|Prediction ZIP, 257 entries|3b2755cc8c395aee2668e602d56cdfa52eb3c09f6e67a8ab5fcbd01a81c38405|
|Protocol|a5ddd2481132a6c140b9567f5ce160a7daf2bdf3575c4e752477c666ab1de864|
