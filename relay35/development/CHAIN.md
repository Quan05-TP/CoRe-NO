# Propagation from two measured depths

All scores here use simulator checks or the released H29 panels.
The ten post-H31 panels remain unavailable for selection. Scores are
100 times one minus the ratio of the mean of the per-window spatial
RMSEs to that of no change. The aperture has 75 exterior values, none
inside the central ten by ten. The primary output is a signed change
on the four by four center from the first to the second future frame.

## Method and control

For fixed along-flank and temporal modes let a and b be the observed
complex coefficients on near and far layers, facing the unmeasured
region. If b is nonzero and a single multiplier maps b to a, the phase
of a times conjugate b identifies its angle. The proxy

    2 a conjugate(b) / (|a|² + |b|² + epsilon)

has magnitude at most one by the arithmetic-geometric mean inequality.
For coherent input with equal layer magnitudes it tends to the unit
increment as epsilon tends to zero. A common phase shift cancels.
Amplitude imbalance and opposing waves defeat this interpretation.
[Chain](../chain.py) uses fitted real sine and cosine amplitudes over
four samples after removing the site mean. It adds a learned correction
and damps the multiplier. It evaluates all ten powers at once and
synthesizes time increments using the original frequencies. A flexible
residual remains. The Cues control gives the cross spectra to the
network without this constrained decoder. Misalign permutes the paired
modes. Backwards conjugates the measured step in the decoder alone.

[Screen one](pilot/scores.csv) and [screen two](chain/scores.csv) both
use one seed, the same simulations and 8,192 AdamW steps or a 40 s
optimization cap. Common draw hashes are in the [first](pilot/clocks.csv)
and [second](chain/clocks.csv) receipts. A single laptop RTX 4060 runs
each fit in sequence. The matched cap includes initialization, fitting
input transforms and graph capture. The two screens are sequential
software experiments, **not** independent replications. Mirror and
NoChain produce the same fixed-step forecasts to reported precision.
The same holds for Wider and NativeWide. Do not count these twice.

|Model, 8,192|Layer|Gauss|Devito in|Devito out|Roll H|Roll V|
|---|---:|---:|---:|---:|---:|---:|
|Mirror|23.58|22.80|46.02|51.15|−1.05|11.01|
|Flux|22.48|22.57|46.16|47.56|−1.02|10.60|
|Chain|23.32|23.20|44.82|45.34|−0.82|11.91|
|Pure, no free output|17.27|18.85|41.31|39.22|−0.98|9.71|
|Misalign|23.26|23.11|44.47|46.69|−1.05|12.60|
|Cues|22.16|22.96|46.19|50.96|−0.76|12.70|
|Wider|23.29|23.62|47.09|52.30|−1.08|12.72|
|Transport|25.96|23.61|46.91|51.58|−0.77|12.32|
|FullAKR|3.52|5.27|0.84|2.96|−2.90|1.23|

FullAKR fits its original grid using the same simulator bank and 384
calibration samples per simulator condition. Its runtime here was
4.47 seconds plus inference, and it uses no Adam steps. See [all three
numerical methods](numerical.csv). The neural comparisons use equal
updates and equal times separately. The historical [Trace references](../../reach33/development/historical.csv)
use this exact observation design. Success relative to a weak reference
does not establish superiority over the best model.

At the fifth depth the [signed lag quadrature](chain/phase.csv) for
vertical Roll changes from .286 under Misalign and .220 under NoAlign
to .469 under Chain. Horizontal Roll gives .060, .046 and .064
respectively. The near-vs-far relative phase scores on Layer/Gauss
change from .489/.461 for Misalign to .515/.463 for Chain. Even an
improvement in signed turning can coexist with worse center errors.

## Longer follow-up

[Repeat nine models](clock/scores.csv) with a different initialization
and draw schedule, at 16,384 steps and 74 seconds. A change from the
first screen cannot identify a training-duration effect alone. At equal
steps Transport leads on four of the seven historical panels, Wider
on DevitoOut and Chain on Roll V. The best H figure, −.78, still loses
to zero. Under equal training time Cues scores 25.60, 25.11, 49.77,
55.29, −1.07 and 12.47 in table order. Transport gives 24.71, 22.91,
47.27, 50.20, −.46 and 12.72. [Clock](clock/clocks.csv) and
[depth](clock/phase.csv) receipts include all entries. These experiments
fail to show a stable advantage from explicitly raising fitted steps
to powers across the gap. Keep the less expensive cue version and test
for actual value of observations.
