# What disappears as the sensors move away?

Post-test accounting on the unchanged H53 predictions, derived from
[the recorded moments](report/time/modes.csv). Run
`python -m reach53.distance reach53/report OUTPUT`. The computations
check the upstream record and individual inputs. They have no effect on
the [registered test](RESULTS.md).

## Low modes drive the distance penalty

Let the numerator and denominator here be **pooled squares**, so that the
two lowest nonconstant DCT modes and the other 13 contribute additively.
The registered loss uses summed RMS instead. For a band with total target
energy T, predicted energy F and inner product D, the residual energy is
T + F − 2D. A single signed scalar applied to all predictions for this
band, panel and distance gives a minimum of T − D²/F when F is positive.
A vanishing prediction leaves T unchanged. Divide every band's energy by
the **total** contrast energy in the panel for this distance, including both
bands. That denominator is identical at gaps 4, 8 and 14. Residuals pool
all seeds, both lateral spacings, both time steps and every target window.

The table shows the share of the **increase** in normalized residual energy
from gap 4 to 14 due to the two lowest spatial modes. The last columns are
the maximum possible reduction *at gap 14* from two post-hoc scalars, in
percentage points of target spatial energy. They use the answers and are
unavailable at deployment. [All 48 readers](report/distance/components.csv)
and [independent least-squares checks](test_distance.py) are included.

|RelayPlain|Low share of target|Low share of increase, time|Low share of increase, updates|Two gains, time|Two gains, updates|
|---|---:|---:|---:|---:|---:|
|Inclusions|63.2%|82.3%|84.9%|0.0399|0.0516|
|Interfaces|65.0%|81.3%|82.2%|0.0060|0.0247|
|Smoke|36.2%|79.5%|82.3%|0.0187|0.0234|
|Thermal layer|93.5%|94.2%|94.4%|0.1747|0.0571|
|Euler|34.1%|88.8%|91.1%|0.0083|0.0258|
|Planetary height|80.2%|94.5%|94.8%|0.3319|0.0761|

The first two modes account for much of what was recoverable at short
range. The residual at long range is a different question. On smoke and
Euler the higher modes still account for about 64% and 66% of target
energy in the residual after both optimal gains at equal time. The lower
modes alone account for 83% of the thermal target energy in the residual.
A single pair of gains offers little improvement in either setting.
This does not rule out conditional gain changes or a better spatial
predictor. It cannot certify information loss in the data-generating law.

## Duration changes have different signs

Averaging two lateral spacings, keep all sites and targets fixed and compare
three times (−2, −1, 0) with (−4, −2, 0). Here and below the measurement
model uses the actual intervals around these frame indices. The numbers
are the original summed RMS risks of RelayPlain at gap 14. The two designs
can differ despite having the same **count** of 75. In particular, the
earlier design does not have a direct −1 to 0 exterior secant.

|Panel|Middle frame, time|Earlier frame, time|Middle frame, updates|Earlier frame, updates|
|---|---:|---:|---:|---:|
|Inclusions|0.94664|0.94386|0.95548|0.95425|
|Interfaces|0.92562|0.92200|0.93941|0.93733|
|Smoke|0.99996|0.99987|0.99993|0.99965|
|Thermal layer|0.89543|0.92821|0.90396|0.93402|
|Euler|0.99310|0.99440|0.99647|0.99675|
|Planetary height|0.91650|0.90682|0.91370|0.90648|

[All contrasts](report/distance/design.csv) include the difference between
lateral spacings and the spacing by time interaction. A policy could win by
identifying the easier schedule by archive, without learning which trajectory
needs extra information. This motivates the frequency-matched assignment
and the separate acquisition cohorts in [Fork](FORK_TEST.md).

## Confidence transfer

At gap 14 the nominal 90% radius for the high band covered only 35.1% of
planetary cases and 67.0% of smoke cases at equal time. At fixed updates
the coverage was 34.9% and 67.7%. The low-band win AUC for smoke was 0.493
and 0.502. The low-band win AUC for inclusions was 0.681 and 0.666. Rank,
absolute calibration and spatial risk are distinct. A target-prevalence
constant is a diagnostic with access to outcomes. It cannot be deployed.
[Confidence table](report/distance/confidence.csv) averages over eight
seeds and keeps all four distance groups and both estimators.
