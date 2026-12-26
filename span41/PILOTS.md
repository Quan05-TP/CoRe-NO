# Longer local checks before H41

[Earlier checks](DEVELOPMENT.md) · [All development fits](history.csv)
· [Final routing](screen.csv) · [Reproduction](screen.py)
· [Prospective comparison](DECISION.md)

No new evaluation inputs enter these checks. H36 Room has 5,120
windows under 32 old room IDs. Each of three thermal settings has
900 overlapping views of a **single** public start numbered 42.
Every choice here was made after examining development outcomes.

## What is worth carrying forward

We used seed 417375, 32 quartets from each family per step, a local
RTX 4060, one 100-second cap and one 24,576-step checkpoint. The
same trajectories and simulator bank are used for both endpoints.
The [pilot driver](pilot.py) calls the previous bank, then
`modify=stream.paired` inserts the new sources. The short group
called orders uses seed 412243, 34 seconds and 8,192 steps as in
[the first screen](DEVELOPMENT.md). The short Fast and Cheap
settings are identical. Do not count them twice as evidence.

All columns except Risk are percentage improvements in mean
spatial RMS from predicting no change. Risk is 100 times the
equal-family risk remaining, with equal conditional weights
inside heat. Smaller Risk is better.

|Reader|Clock|Room native|Room shared route|10⁴|10⁵|10⁶|Risk|
|---|---|---:|---:|---:|---:|---:|---:|
|Cone|steps|69.01|89.85|90.04|84.91|35.03|20.08|
|Window|steps|69.33|89.97|88.95|84.43|33.91|20.47|
|OrderHybrid|steps|70.04|89.92|92.39|86.66|36.32|19.14|
|OrderDense|steps|69.85|89.98|92.39|87.86|36.78|18.84|
|Cone|seconds|67.01|89.59|89.42|83.26|32.56|21.00|
|Window|seconds|66.63|89.69|88.88|82.24|30.82|21.50|
|OrderHybrid|seconds|69.87|89.94|92.44|86.70|36.23|19.14|
|OrderDense|seconds|66.36|89.69|91.98|86.00|35.69|19.54|

OrderDense has the lowest fixed-step aggregate of the eight longer
runs. Relative to Cone the aggregate error is 6.19% lower at fixed
steps and 6.93% lower on the training clock. OrderHybrid wins on the
shorter clock. OrderDense takes 15,360 steps and Cone 16,128 at this
cap. In that comparison Cone has better direct room predictions.
OrderDense has large negative skills on previous smoke and tracer
histories, as recorded in the full CSV. We nominate OrderDense for
the fixed-order representation and explicit scale diagnostics, keeping
the stronger short-clock rival visible in the wider comparison.

## What the wave fit contributes

In the old room panel, two of the 16 predefined time offsets account
for 83.58% of the total Hold error. Using actual distance and direction
in retrospective diagnostics revealed large sensitivity to delay,
curvature, sensor bandwidth and smooth variation before a large peak.
The filters are causal. The weak precursory component may reflect how
the simulation was produced. A learned law of propagation cannot be
inferred merely by fitting this instrument.

We screened constant, affine and quadratic backgrounds, candidate
spreads, amplitude regularization, both clocks, 6 or 7 starts, 9 to
15 refinement steps and thresholds between .978 and .99999. A smooth
term of nominal amplitude .0109 and decay .004 is one starting
hypothesis. Also fit the amplitude freely within ±.04 and permit
both signs. This choice did not give the largest apparent gain on
the old set. The first screen's `combined` column in history.csv
uses the former .978 hybrid. Only screen.csv uses the final protocol.

The profiled fit accepts 1,298 of 5,120 room windows and none of the
2,700 development temperature windows. On these rooms the analytic
route alone, defaulting to zero elsewhere, achieves 82.59% skill.
OrderDense at fixed updates reaches 87.83% with the sharp-only
route, 89.54% with a fixed broad component and 89.98% with the
refitted component. Its early and late values are 93.77% and 66.16%.
The shared route brings the methods much closer together. It is an
important comparator, not evidence of a new universal neural law.

To reproduce the final table run `pilot.run` with folder longer,
the eight models in screen.csv, seed 417375, steps 24576, limit 100,
batch 32, default quantum 256, save enabled and `stream.paired` as
the modification. Use the same inputs as in DEVELOPMENT.md. Then
run `screen.screen(directory, inputs, Path("screen.csv"))`.
No H38 or H41 outcome is needed. Clock endpoints can change across
computers and competing loads.
