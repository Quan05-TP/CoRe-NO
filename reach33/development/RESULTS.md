# A withheld front does not yet identify a useful propagation law

The fixed-budget primary comparisons are unfavorable. **Transport and
Pencil each rank first in 0 of 7 development panels under either clock**
when compared with the other 16 repeated readers. The deep horizontal
flow defeats every repeated learned reader in this trial. This is a
development study on the already released H29 histories, not a result
on the [new reserve](../../aperture32/RESERVE.md), H30 or H31.

### Design

Every method has the same 75 readings of a single window. Predict
the signed change on 16 cells in the middle of a completely missing
10 × 10 square. No training across target histories. [Transport](../innovation.py)
predicts eight flank values from the other 67, learns the precision
of that prediction, then propagates the eight observed innovations
through complex spatial and temporal factors and a learned residual.
[Direct](../innovation.py) sees all values at once. [Pencil](../pencil.py)
factors the update through a fixed dictionary of 512 real columns.
The [unit tests](../checks.py) enforce independence of the withheld
eight for the first stage and check the gradients. The eight belong
to the 75-scalar budget. All supervised fields are synthetic.

One local RTX 4060 Laptop GPU. H31 names refer to backbones retrained
here without their production decision layers. [All clocks](clocks.csv)
include network-specific preprocessing, training and averaging in
the optimizer. Training rows are preloaded for everyone. Common
simulations, scoring and policy fits are separate. Use AdamW, LR
0.00041, 32 blocks of four simultaneous examples per source stream,
three streams per update, with a moving parameter average. All models
at a seed share the same sampled index digest. Read both 8,192 updates
and the last 256-step boundary within 32 seconds from the same fit.
Do not equate a local 32-second result with an A800 result. Resource
contention and model order can affect the time endpoint.

The initial 18 fits plus 13 fast variants used one seed. Repeat 17
of these with two further seeds after seeing their initial results.
The tables below average scores over three seeds. Comparisons are
exploratory. The seven panels include two sections from the same six
convection runs, two geology panels with one shared simulator, and
two media of one wave benchmark. They are not seven independent laws.

### Skill on released data

Report 100 times one minus the mean window RMSE divided by that of
predicting no change. Zero means a tie with no change. Higher is better.
The first four rows use 8,192 updates. The next four use 32 seconds.
See [6,370 entries](scores.csv) for the full grid including the 42
simulation panels and [numerical controls](numerics.csv) for the same
simulation banks. [Trace references](historical.csv) have matching
observations and retain their original computation.

|Budget|Reader|Layer|Gauss|Periodic|Devito in|Devito out|Roll H|Roll V|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Steps|Transport|24.35|22.85|4.41|53.59|58.48|−1.00|10.52|
|Steps|Direct|23.14|22.04|3.56|53.58|57.93|−0.64|9.89|
|Steps|Pencil|21.82|21.36|4.09|52.35|57.69|−0.72|10.67|
|Steps|Skip|22.08|21.61|3.98|51.95|57.53|−0.59|10.83|
|Time|Transport|18.47|19.01|4.02|48.71|53.62|−1.03|8.82|
|Time|Direct|22.48|21.61|4.52|52.87|58.06|−0.63|10.67|
|Time|Pencil|21.40|21.01|4.06|52.13|57.62|−0.78|10.53|
|Time|Skip|21.71|21.27|4.01|51.79|57.22|−0.60|10.86|

At fixed steps Transport uses 75.99 s on average vs 39.31 for Direct.
Relative error reduction compared to Direct on Layer and Gauss is
1.58% [−0.43, 3.52] and 1.04% [−0.44, 2.59]. At the fixed time it
becomes −5.17% [−7.67, −2.97] and −3.32% [−5.07, −1.61].
Pencil averages 34.20 s but loses against Skip on four of seven
panels at fixed steps. Speed alone does not recover the missing gain.
[Paired intervals](paired.csv) use 10,000 pointwise paired draws
over run groups and seeds, reselecting the best other repeated
model inside each draw. DevitoOut is a single geology so its
resampling uncertainty only varies fits. No multiple-testing claim.

### Does the estimated wave actually move correctly?

[Phase records](phase.csv) compare depth five with the first missing
cell of the same inward path using the single complex Fourier component
of four time increments. Relative phase agreement weights by actual
support. Quadrature is the cosine of the signed imaginary products.
Absolute and relative phase and energy probes use complete strip
forecasts. The first seed is replayed on CPU and the two repeats
on CUDA. These diagnostics have different precision and loss from
the committed center measurements. Positive phase agreement alone
does not show that the added propagation operator was responsible.

|Fixed steps|Layer relative|Layer quadrature|Gauss relative|Gauss quadrature|Roll H relative|Roll V relative|
|---|---:|---:|---:|---:|---:|---:|
|Transport|.494|.472|.473|.425|−.003|.411|
|Remove spatial phase|.487|.473|.460|.408|−.004|.426|
|Remove temporal phase|.485|.464|.462|.417|.015|.400|
|Direct|.470|.447|.437|.393|−.021|.379|
|Pencil|.443|.418|.414|.403|−.027|.379|
|Permute dictionary outputs|.449|.439|.411|.385|.024|.385|

Removing spatial phase still permits distance-dependent attenuation.
Transport against that removal yields −0.26% [−1.84, 1.12] on Layer
and +0.85% [−0.24, 1.96] on Gauss at fixed updates. Neither interval
excludes a tie. The [aperture sweep](crops.csv) keeps the clocks fixed.
For horizontal Roll, Transport goes from −0.95 at width 64 to 2.28 at
width 20, while Regress goes from −0.76 to 3.20. A smaller field of view
helps both. See [distance](DISTANCE.md) for the stronger near-site effect.

### Does the decision rule know when a forecast helps?

Fit [48-tree calibrators](../value.py) on the synthetic calibration
groups with equal mass for the combined pressure, original flow and
varied-width flow sets. Consider seven scales of a fixed forecast.
[One-seed diagnostics](value.csv) find that Transport's Roll H
prediction beats Hold in 49.48% of examples. The estimated win probability
is 51.56%, but the gain-based policy still uses a nonzero prediction in
98.96%. Skill moves from −0.93 to −0.65. On Periodic the predicted
81.30% probability compares with 58.33% realized and the Brier score is
worse than a constant. Success on DevitoIn (88.56% vs 88.50%) does not
establish portable calibration. A win frequency and an expected saving
are distinct quantities. Neither establishes structural observability.
