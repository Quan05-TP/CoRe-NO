# Inferring motion and using it are different tests

The [two analytic generators](../regimes.py) add 36,864 independent
draws each with four linked spatial and temporal samplings. Pulse uses
delayed paths from three-dimensional sources. Plume solves an
advection–diffusion equation with unobserved transverse velocity and a
possible static measurement profile. The primary path can be weak.
Only the exterior and the training response enter each fit.

## Do motion estimates track the planted directions?

[Code](../motion_test.py) · [All combinations](motion.csv)

On one flank with two measured rows, four transverse points and four
times, take derivatives at nine cell centers. At 11 pooling scales and
locations estimate velocity by minimizing the energy of
∂t f + u ∂x f + v ∂y f with a ridge penalty. The six entries of the
space-time structure tensor specify the unregularized energy as a
quadratic function of u and v. They retain information that is lost
when a single velocity is selected along a nearly flat valley.
The auxiliary scalar power describes explained variation on this flank.

The following means cover the six simulator settings, four readings of
scale and clock and 768 independent fields per setting. The 4,608
fields per law are disjoint from Study and Cal. Evaluate the whole
negative-y flank. Compare to the incident direction of the first
pulse or the projected advection. Zero estimates count as unaligned.
The columns show mean cosine, fraction with positive cosine, and mean
cosine among the half with highest explained power within setting.

|Method|Pulse cosine|Aligned|High|Plume cosine|Aligned|High|
|---|---:|---:|---:|---:|---:|---:|
|Travel|.310|.683|.441|.546|.816|.697|
|Scramble derivative pairing|.035|.522|.088|.011|.507|.119|
|Reverse normal derivative|.079|.551|.100|.112|.570|.102|
|Use fluctuations|.257|.665|.357|.341|.707|.435|

These are projected directions. In particular a tangential wave
slowness cannot identify the 3D direction or speed. The local fit uses
the initial source direction as a diagnostic even when other pulses
dominate the trace.

## What reaches the interior?

[Reader](../jets.py) · [24 variants](jets/scores.csv) ·
[12 controls](expanded/scores.csv) · [Costs](jets/clocks.csv) ·
[Phase](jets/phase.csv) · [Intervention code](../intervene.py) ·
[Replays](perturb.csv)

This is development on H29 and 44 independent simulator settings.
Use the expanded training bank and the same fixed-step draw in all 36
fits. Each member only sees its own exterior row. One seed, 8,192
updates, skill percentage over predicting zero increment. The
40-second endpoint uses the same trajectory. The seven historical
panels are reused throughout development.

|Reader|Layer|Gauss|Periodic|Devito in|Devito out|Roll H|Roll V|
|---|---:|---:|---:|---:|---:|---:|---:|
|TravelTrim|23.88|23.09|13.48|45.33|51.04|−.70|13.48|
|JetOnly|23.21|22.98|13.43|44.08|49.00|−1.01|12.15|
|NoVector|23.03|22.73|12.73|44.51|49.92|−.96|12.51|
|Cues|22.54|22.57|13.28|43.13|47.30|−.80|11.74|
|Transport|24.86|23.92|16.02|45.35|49.68|−.45|12.29|
|NativeWide|23.95|22.80|13.49|44.88|49.42|−.59|10.92|
|March|23.03|22.24|13.24|43.80|47.29|−1.27|9.19|

NoJet and Cues agree at fixed updates. TravelTrim also changes the
objective, so its difference to Cues cannot isolate motion features.
The fitted loss replaces the amplitude weighting by the reciprocal
of .33 plus 40 times the RMS of the measured same-site increments.

Reversing the measured normal derivative **during training** need
not hurt because a reader can undo that convention. Instead repeat
the forward pass at fixed weights with only this change. CPU replay,
same steps, no tensor core products. Compare original and reversed
skill in the two Devito cases and the two convection orientations.

|Reader|Devito in|Devito out|Horizontal|Vertical|
|---|---:|---:|---:|---:|
|TravelTrim|45.34 → 18.13|51.04 → 35.84|−.70 → −.57|13.49 → 12.06|
|Travel|44.38 → 16.02|49.54 → 35.72|−.76 → −.55|12.79 → 11.89|
|TravelBig|46.05 → 20.24|53.57 → 38.82|−1.17 → −.85|11.69 → 10.98|
|JetOnly|44.09 → 10.84|49.01 → 29.01|−1.02 → −.80|12.16 → 10.14|

The fitted predictors rely strongly on this feature in Devito. The
intervention can produce a feature combination outside the study
support. It tests sensitivity, and cannot establish a unique
physical law. All 36 readers lose to no change on Roll H on both
clocks. At fixed steps, TravelTrim has .091 predicted-to-true mean
amplitude and −.001 pooled cosine there. Its fifth-depth signed
turning correlation is .03 versus .42 in Roll V. Under this geometry
the data do not support a story of simply scaling up predicted
amplitudes.

## Linear reference fits

[Code](../pod.py) · [Selections](pod/sweep.csv) · [Outcomes](pod/scores.csv)
· [Timing](pod/clocks.csv)

Use moments of the same training examples with equal mass for each
of the three streams. The streaming implementation omits shuffling.
For Shot, the common training amplitude is computed by NumPy, so
floating-point summation can differ from the torch implementation.
Remove the sample offset and choose the observed change or level
as a reference scale. Gappy POD fits truncated joint modes using
ridge inversion on the measured coordinates. LSE is linear stochastic
estimation with diagonal loading. Localized uses an additional Gaussian
space-time covariance taper, equivalent to a single offline ensemble
analysis. No simulator is advanced at test time. Select variants by
the average relative risk on 44 separate Cal settings. The three
fits including selection took 20.93 seconds together on CPU. Their
best Roll H skill was −.18 and their best Roll V skill was −.79.
These global linear estimators are complementary checks alongside
the nonlinear readers and physical priors.
