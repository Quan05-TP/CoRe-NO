# What reaches the centre?

These are exploratory tests after H29, with local fits using the plate
curriculum, 8,192 updates and a reduced decision bank. The development
runs share generators, designs and parameter searches. All scores use
100 times one minus the ratio of mean per-window RMSE to that of a zero
change. A negative score is a loss. The sealed H30 and H31 targets
are excluded.

## Four increments across five distances

[Direct network outputs](depth.csv) are evaluated on released H29
fields using [the depth diagnostic](../propagation.py). Distance 1
is the first unobserved column on each side, distance 5 the two
middle columns. The central task is only one of these times and
uses four columns. Thus these scores differ from the primary endpoint.
The table averages the indicated panels and three local seed values
equally. Relative phase is the cosine alignment of deep versus first
layer changes in the first complex Fourier mode, amplitude weighted
inside each panel. A short signal yields only one such frequency.
Inspect its power and the reported turning component before attributing
a change to accurate transport.

|Development panel|Model|First|Deep|Deep amplitude ratio|Relative phase|
|---|---|---:|---:|---:|---:|
|Wave Layer and Gauss|March|53.80|19.03|0.567|0.434|
|Wave Layer and Gauss|No depth phase|53.72|19.46|0.570|0.439|
|Wave Layer and Gauss|No time phase|53.73|18.98|0.572|0.432|
|Wave Layer and Gauss|LiftNative|54.81|19.91|0.568|0.444|
|Devito In and Out|March|56.98|38.99|0.734|0.682|
|Devito In and Out|No depth phase|58.26|39.32|0.730|0.678|
|Devito In and Out|No time phase|58.03|38.05|0.727|0.685|
|Devito In and Out|LiftNative|58.62|39.00|0.740|0.685|
|Roll|March|23.35|−3.20|0.376|0.091|
|Roll|No depth phase|22.90|−3.50|0.381|0.053|
|Roll|No time phase|22.60|−3.60|0.377|0.079|
|Roll|LiftNative|24.65|−3.35|0.396|0.109|

A large difference between shallow and deep accuracy coexists with
a much smaller difference between mechanisms. The measured phase on
Roll is weak, the predicted amplitude small and the error worse than
holding. Merely raising amplitude without improving direction can make
this worse. On the recurring sound tests, suppressing the depth phase
slightly improves deep skill. There is no broad mechanism win here.

[End-to-end development results](propagation.csv) give the central task
for the network and conditional action. March, MarchFrozen and
MarchInstant have three seeds each. Other entries have only one.
The March decision scores 15.71 and 16.28 on the recurring wave panels,
versus 16.02 and 16.44 with depth phase disabled, and 15.73 and 16.70
with time phase disabled. The corresponding Roll results are 1.51,
1.36 and 1.24. These small differences are exploratory. The [new
trial](../DECISION.md) explicitly tests a mechanistic hypothesis that
could fail.

## When the same exterior permits two futures

The [paired solutions](twins.csv) are constructed by [reflecting
unobservable coefficients](../OBSERVABILITY.md). Each table row covers
64 pairs of exact periodic solutions. Five methods, three training seeds,
two laws, four spectral cutoffs and three sampling intervals give 360
rows. Across the 24 settings and three seeds equally, March predicts
roughly 73.5% wins over holding and wins 56.3%. Its mean Brier score is
0.273 versus 0.278 for the source rate. This average hides substantial
overconfidence. Its skill is 6.71 versus 0.72 from its direct network.
At radius 2, spacing 1, sound is injective within the specified class.
March recovers little of the available improvement. At radius 8 in
the same setup, roughly 78% of target squared energy is invisible.
These are different failure modes.

## A deliberately restricted alternative

[Dispersion inference](../dispersion.py) integrates linear Gaussian
latent amplitudes separately for waves and drift with diffusion.
A free constant datum is removed by projection. The amplitude scale
is integrated with a log-uniform prior. Discrete alternatives are
combined using tempered profile evidence. The nominal uncertainty and
one-sided bound are conditional on this constructed distribution.
Whole-flank cross-prediction error uses weights fitted on all readings,
so it is a compatibility diagnostic. It is not fresh validation.

The [stress test](../stress.py) and [complete results](stress.csv) probes different velocities, angle,
diffusivity, spectral width, domain length and noise. The tests use
the same forward family as the solver. After seeing a failure on drift,
we deliberately increased directional resolution. The initial 1,210
proposals use two lengths. The denser 2,068 proposals use one length
and also change cutoffs and speed grids. No causal attribution to
angular resolution alone is justified.

With test length 20, no measurement noise, cutoff 2 and model noise
0.017, mean drift skill moves from −5.37 to 71.78, while wave skill
moves from 96.90 to 94.03. At the highest cutoff and input noise
0.05, the denser model at noise 0.017 still loses on drift (−4.76).
Increasing assumed noise to 0.08 gives 15.78. Changing the length
to 22.6 reduces low-cutoff, noiseless wave skill for this last setting
from 79.79 to 65.80.

Outside this assumed family the failure is larger. The initial and
dense 0.08 settings on Wave Layer score −21.42 and −15.74, on
Wave Gauss −50.57 and −35.74, and on Roll −25.98 and −6.09.
Coverage and calibrated model mismatch are central problems.
These exploratory solvers have no role in the primary forecast.
