# H36 prospective decision

H29, H30 and local development scores are known. H31 remains in training.
No H31 outcomes inform this choice. H32–H35 are reservations combined
for this one comparison, with no outcome read for method selection.
They do not denote four successful experiments. This is an internal
prospective exercise. The same investigators control both sides.

[Archive selection](../aperture32/RESERVE.md) ·
[header amendment](../aperture32/HEADER.md) ·
[CBL](../reach33/RESERVE.md) · [rooms](../reach33/ROOMS.md) ·
[inventories](../relay34/RECORDS.md) · [Nek](../relay35/NEK.md) ·
[method development](MECHANISM.md) · [protocol](protocol.py)

## Question and prediction

For each window transmit exactly 75 scalar reports at the common
Thermal1Now sites through frame 4. The central ten by ten square of a
twenty by twenty grid is unobserved. Estimate the signed change
between frames 5 and 6 on its central four by four. Coordinates in
grid cells and time in sample indices are common. No time step,
metadata, other test window, sensor adaptation, system label or
interior measurement may inform the prediction. The room signals
are the reserved causal instrument outputs. Normalization is per
window. This is a fixed-instrument forecast. It does not evaluate a
choice of sensors, recover an absolute interior offset or identify
a unique PDE.

**Chart.Margin** is the sole primary. Predict the distribution of
the final eight inner-edge reports given the other 67. Use their actual
whitened innovations to update an early forecast. Combine its field
with shared simulated physics predictions via a local Gram table.
Use the signed four-projection rule and its exact estimated gain check
in [margin](margin.py) with the default uncertainty radius. There is
no substitution of another arm after seeing results. Report raw
Chart.Native and the no-neural decision Free.Margin, direct and
imputed, stricter, scalar-only, reverse and analytic alternatives
even if the primary fails.

## Budgets and rivals

* Eight seeds, 48 designs and 384 fits. Rotate training order by seven
  positions per seed. All trained models use the same simulated
  families of 118,784, 135,168 and 215,040 quartets. Train on 128
  quartets per family per update at the same schedule and base
  learning rate .00041. Within each seed require one common sampler
  digest. Fit 56 simulated strata with 192 rows each in **each** of
  three disjoint roles, grouped before selection. The roles are law
  fit, decision fit and factual verification. Do not adapt the
  simulation law or train on the evaluation corpus.
* Use two dependent clocks, 32,768 steps and the last measured
  512-step checkpoint within 300 training seconds. Require an overrun
  checkpoint and verify the clock for both. Record setup, source
  generation, peak allocation, memory construction, calibration,
  loading and inference times separately. Equal training budget and
  common calibration need not imply equal lifetime FLOPs or latency.
  Give model sizes and native direct results as well.
* The same measurement file, action tools, simulation partitions and
  verification are available to the 28 reference readers including
  March, Transport, TravelTrim, Conv, Fourier, DeepONet, Recurrent,
  Attention and NoStatic. These are in-repository implementations.
  Matched compares their 28 Margin results. Bare compares their
  direct native fields against Chart.Native as an architecture
  check and against the full decision as a descriptive contrast.
* Practical includes nine versions of each reference reader plus
  52 supplemental comparisons. These include Hold, Trace, TraceJ0,
  source-only Gappy POD, LSE and localization, four analytic wave
  kernels, no-network rules, Ridge, Nystrom and FullAKR. The POD
  fits predate the shear and interface extension and are supplemental.
  The numerical rules have their own fitting costs. Current includes
  548 controls, including new designs, computational ablations and
  static variants. The full sensitivity pool has all 761 other
  predictions, including input perturbations. These arms often share
  weights. Only the eight trained seeds count for fit variability.
  No claim against every published architecture is licensed.

## Population, risk and inference

* Keep all 10,620 windows. The primary transfer
  summary weights PDEArena fixed Smoke .50, TIDE tracer .25 and
  TIDE buoyancy .25. A different Smoke archive was used earlier.
  TIDE is one provider with two related configurations. Report
  the equal TIDE average, both recurring PDEGym pressure archives
  separately and equally averaged, and an additional diagnostic
  across Room, Smoke and TIDE with weight one third each. This
  diagnostic cannot rescue a failed primary. Keep recorded Mesh and
  simulated Room separate. Do not rank single-run Star, CBL or Mesh
  as replicated systems. Nek is a fixed five-condition design of
  one solver. Never infer a population interval from its views.
* Compute spatial RMS over 16 cells per window, then take the
  arithmetic mean by panel, divide by that panel's mean Hold RMS
  and average normalized risks with the fixed weights. Report raw
  risk, skill against Hold, and 100 times one minus the risk ratio
  against a comparator. Flag an exactly zero denominator as undefined.
  Never discard low-amplitude cases or clip negative skill.
* At both clocks draw 10,000 paired seed and physical-cluster
  bootstraps using seed 36120371. Use 308 trajectory clusters per
  pressure archive, eight file clusters for Smoke, 32 whole simulated
  rooms, and eight TIDE clusters per configuration. Couple the seven
  shared TIDE starts. Pair the unmatched clusters as the eighth
  block for the joint resampling, also give separate sensitivity
  dropping each shared cluster. Keep all views of each cluster
  together. Share seed indices across panels. For single-run and
  fixed-design panels only show descriptive and seed variability.
* For each pool recompute the minimum risk comparator for the point
  estimate, each seed and every draw. Include both one common
  comparator and the per-panel minimum for summaries. The decision
  uses the latter. A cell passes if its paired two-sided percentile
  95% lower gain bound exceeds zero and all eight seed gains are
  positive. A stable primary transfer claim requires Smoke, both
  TIDE configurations and transfer to pass against practical and
  matched at both clocks. Broad acoustic and thermal superiority
  also requires the two pressure panels and Room to pass, and
  positive Nek, CBL and Mesh descriptive gains. For strongest-control
  wording require current as well. Report pointwise intervals,
  leave-one-cluster checks and all failures. No selection by
  shrinking the test set.

## Mechanisms

Report the RMS skill, nonzero fraction, win frequency, Brier score,
ranking, and selective performance on the upper half by predicted
probability for the main decision. Zero change cannot strictly beat
itself. Give active-only calibration as well. A low error achieved by
abstention does not establish recovery. Test the value of the last
eight measurements using actual versus physically imputed and
reflected measurements with weights fixed. Separate these from the
early forecast. Compare no neural input, reversal, no wave, no
flow and the free response. Report temporal DC, first Fourier mode,
residual Nyquist and relative phase metrics by depth on the 160
native changes. At zero support mark phase unavailable. Compare
the four Flight models with a frozen phase reversal, a half-frame
delay and advance. Do not infer physical propagation from direction
sensitivity alone.

Break out TIDE by width and axis, CBL by the six level-width pairs,
Nek by condition, orientation and width, Room and Mesh by stride
and predeclared earlier versus later ranges. The acoustic index
ranges do not isolate incident and reflected energy. No selection
by window time or unit convention. All diagnostics use the single
frozen method roster.

## Custody

Build the 223-file prediction bundle with [package](package.py).
Check digests before launching. Release only the common exterior file
and hash it. Verify every fit, physical source file, complete forecast
and local reference. Publish the combined prediction commitment before
opening or sending targets for scoring. Record operational repairs.
Changes affecting data, model or estimand require a new experiment.

|Digest|SHA-256|
|---|---|
|Runtime manifest|793a641a529ff77463c789f18d5accd564aa5119f8bd610b3ba9895812e65593|
|Runtime archive|d946f311b1564c1b52666d6e2304d94b75821d023f283123d3b081cd5d3bbb36|
|Protocol manifest|e5a683ca550667c32d91dfe56f30d3c0ec9448f3f0e98e68523e768fc7567636|
