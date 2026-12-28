# Frozen transfer test for the older-record policy

This is a separate experiment from the six-panel H53 purchase of spatial
traces. The motivation and all fitted alternatives are in [SPAN](SPAN.md).
Freeze the test before fetching numerical fields. Readers and selectors
are trained exclusively on synthetic episodes. Previously inspected
pressure and smoke runs are development evidence only. No new time
policy can be substituted after opening these targets.

|Panel|Record IDs|Zero-based times, inclusive|Status and resampling unit|
|---|---|---|---|
|Jump|The Well acoustic scattering discontinuous, train chunk 13, all 100 records|44–50|Held out from this study, trajectory|
|Smoke|PDEArena conditioned 2-D Navier–Stokes valid, 19 files, first eight records per file|25–31|Held out, buoyancy file|
|Shear|The Well shear flow, test, all 48 remaining (parameter, row) pairs after excluding the 64 [old IDs](../subspace/external.py)|50–56|Diagnostic, parameter file|
|Thermal|The Well Rayleigh–Bénard train, 35 files, first two records per file|94–100|Previously used archive, parameter file|

Pin file revisions and IDs in the collector. Check Jump and Smoke first-frame
hashes against historical proofs and the six-panel archive. Check seven-frame
Shear byte hashes against prior test windows. Report any collisions without
replacing rows. Never count Shear as independent of development, given the
[version history](https://polymathic-ai.org/the_well/datasets/shear_flow/).
Smoke is a buoyancy-driven tracer. It cannot establish performance on
thermal convection. Thermal and the separate H53 Layer simulation address
that question with different levels of evidence.

Use pitches 1 and 3, all six geometries, Cartesian centers at one quarter
and three quarters of each dimension. Where 18 pitches exceed a quarter
of an axis, use its midpoint alone. The target is the last signed change
at the 16 central points. Keep every sample including flat patches.
Public data consist of the 50 exterior measurements and timestamps.
Commit all orders before exposing candidate measurements. Freeze all
predictions before opening answers. A bought window uses 75 readings,
a single delay and one reader pass. Enumerating alternatives is for audit
and off-policy scoring only. Recent deliberately sees only 50.

## Decision rule and uncertainty

Use the two budgets and eight seeds in [SPAN](SPAN.md). Primary strata
are Jump and Smoke, gap 14 pooled over both spacings and pitches.
For each condition sum window losses and divide by the sum of zero-change
losses. Pool seeds with equal weight. The loss combines 80% centered
and 20% raw root mean square. Report both components separately.
The primary contrast holds History fixed and compares Value to the best
aggregate of the other six learned choices, Fixed, each of the five
constant delays and exact uniform randomization. Report Fixed separately.
Also compare History with each other reader under the identical Value
choices and under Fixed. Swapping selectors into readers they did not
optimize is a diagnostic. Include the minimum loss using true targets
only as an unattainable bound. Report the other gaps, pitches and both
diagnostic datasets regardless of outcome. Do not transfer a win here
to the spatial purchase experiment.

Resample whole indicated units paired between methods with 10,000 draws
per panel. Compute the maximum paired excess over the comparator family
inside each draw. Require its 97.5th percentile below zero in **both**
primary systems on **both** clocks, and strictly positive improvement in
at least six of eight seeds per stratum against the strongest aggregate
alternative before claiming a consistent policy gain. This conjunction
has no best-panel exception. Report seeds and trajectories as different
sources of variation. A time-budget statement requires reporting inference
and training costs too. This protocol is an internal timestamped commitment,
not external preregistration.
