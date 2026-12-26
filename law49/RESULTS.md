# H49. A better proposal and a costly final correction

[Commitment](PROTOCOL.md) · [Source](SOURCE.md) · [Receipts and results](report)

**The nominated OrbitFlow does not meet the replication rule.**
At the 135 s clock, its average error is lower than the strongest
of 27 matched controls on 7 of 13 panels at zero delay. At equal
steps it wins 4 of 13. None meets the two-clock criterion for replicated
improvement. Including the other actions and refits yields zero mean
wins at either clock. The same windows have previously been scored.
All results here are developmental.

## Matched endpoints

All readers see the same 25 exterior sites at three sample times.
The metric is mean per-window RMS at the 16 central sites divided by
the mean RMS of zero change. Positive percentages favor OrbitFlow.
Room sound and the two C planes have weights ½, ¼ and ¼ respectively
for Combined. Movies averages the two A stages from ten other
simulation IDs in the same porous convection family.

|Panel|135 s risk|Strongest at 135 s|Gain %|Gain % at 16,384 steps|
|---|---:|---|---:|---:|
|[Sound](report/Archive/leaders.csv)|0.9800|Plain|+0.31|−0.41|
|C center|0.4996|GroupDeep|−0.99|−0.22|
|C boundary|0.5910|Plain|+0.04|−0.38|
|[Raw room](report/Room/leaders.csv)|1.0063|Hold|−0.63|−0.57|
|[Plate](report/Plate/leaders.csv)|0.7142|Vector|−1.18|−1.48|
|[Solar energy](report/Solar/leaders.csv)|0.5549|Witness|+0.41|−1.48|
|Solar vertical|0.5384|DirectMix|+0.16|−0.89|
|[Single 0](report/Single/leaders.csv)|0.9808|Vector|+0.29|+0.28|
|Single 1|0.9702|Vector|+0.33|+0.45|
|[Diffuse 0](report/Diffuse/leaders.csv)|0.9978|Vector|−0.02|−0.04|
|Diffuse 1|0.9982|DirectMix|+0.05|−0.03|
|[A early](report/Stages/leaders.csv)|0.6847|Vector|−0.29|+0.49|
|A late|0.5408|Plain|−1.02|+0.63|

The dynamic 27-reader per-panel leader yields +0.048% [−0.711, 0.425]
on Combined at 135 s (2/8 seed wins) and −0.371% [−0.886, 0.077]
at fixed steps (0/8). Movies gives −0.61% [−2.14, 0.70] at 135 s
and +0.55% [−1.01, 1.27] at fixed steps. Reselecting a single common
reader for the entire Combined score gives +0.34% and −0.18%.
These are paired, pointwise intervals using 10,000 draws. Training
seeds and physical units are sampled jointly, with repeated measurements
kept together and the two C planes paired. Patches in a single scene
do not supply physical replication.

|Fixed comparator on Combined|Gain at 135 s|Gain at 16,384 updates|
|---|---:|---:|
|Trace|+34.24%|+34.03%|
|TraceJ0|+18.10%|+17.84%|
|FullAKR|+16.86%|+16.60%|
|DeltaAKR|+14.23%|+13.95%|
|Vector|+0.66%|−0.18%|
|GroupDeep|+0.34%|+1.45%|

At 135 s the per-panel Combined gains at delays 1 and 2 are −0.83% and
−0.99%. At fixed steps they are −1.15% and −1.35%. At 135 s C center
alone loses by 4.78% and 4.61% against zero change. The A aggregate at
delay 1 leads by 1.64% [−0.80, 2.29] at 135 s. These are separate tests
from simultaneous recovery.

## Diagnostic intervention

The [identical-weight replay](report/replay.csv) Unblocked sets the
final gain to one. Its time-capped gains over the same 27 controls are
+0.78% [0.03, 1.21] on sound and +0.73% [0.05, 1.10] on Combined,
eight positive seeds each. Step-matched gains are −0.10% and +0.09%
with both intervals crossing zero. Movies loses by 0.32% at 135 s.
These comparisons were examined after seeing the primary scores.
Do not substitute this replay for the nominee.

* **Gain and direction.** On [sound](report/Archive/direction.csv) the
  replay's mean output RMS is 15.49% of the true change. The final
  correction raises it to 17.59%. The pooled post hoc least-squares
  multiplier falls from 0.819 to 0.717 while pooled cosine barely
  changes, 0.2612 to 0.2605. On C center, the multiplier moves from
  0.963 to 0.905 and cosine from 0.782 to 0.775. These diagnostics
  use second moments. They cannot select an RMS-optimal gain for a new
  query. Reweighting a different query by a different positive factor
  can change pooled cosine even though it preserves each nonzero
  direction. A zero can erase a proposed direction.
* **Where the correction hurts.** On the same fitted states, the
  [nominated reader](report/Archive/pairs.csv) has higher mean RMS
  than Unblocked by 0.69% [0.38, 1.00] on Combined and by 0.48%
  [0.25, 0.75] on sound at 135 s. All eight differences are adverse.
  A separate NoCurve fit also beats the nominee on Combined by 0.36%
  [0.02, 0.72] at this budget. The fixed step comparison to NoCurve
  is inconclusive. Excess risk along a ray can arise from errors in
  the conditional slope under transfer. A shallow slope near a root
  can make its location sensitive to small estimation errors.
* **What to retain.** The two contributions of the proposal are
  complementary in the fitted solution. At 135 s, dropping the learned
  term or the analytic term at inference loses 17.42% or 6.96% on the
  gain scale relative to those individual actions. Refitting NoBank,
  however, gives a difference of just +0.06% [−0.21, 0.34] on Combined.
  Its [paired A difference](report/Stages/pairs.csv) is +1.39%
  [0.38, 2.43] in favor of the nominee. The model can compensate for
  a missing branch when trained that way. A destructive ablation can
  overstate necessity.
* **Recoverability.** On sound the [predicted frequency](report/Archive/calibration.csv)
  of outperforming persistence is 52.96%, near the realized 52.04%,
  yet its ranking AUC is only 0.559. The corresponding C center AUC
  is 0.817. A calibrated marginal rate does not resolve the ambiguity
  of an individual field. The source and model changed jointly from
  [H48](../orbit48/RESULTS.md). No causal attribution to the source
  from the headline gain is warranted.

## Reproduce

The seven checksummed archives contain 35,130 queries. The scorer verified
168 fits, 8 distinct A800s, 341 files per archive and 2,387 files total.
OrbitFlow and GroupDeep take 50.73 s and 9.78 s respectively for 16,384
updates. Their selected median step counts at the time limit are 43,520
and 227,968. The time-capped endpoint is the last eligible snapshot.
The audit and extra update needed to detect crossing the cap are separate.
No static fit exceeded the cap. The [timing table](report/Archive/timing.csv)
includes diagnostic work for the nominee. Inference latency differs.

For each KEY and DIGEST recorded in the manifest, run
`python -B -m law49.analysis Summary49KEY.zip DIGEST law49/report`.
Run `python -B -m law49.diagnose RETURNS law49/report` to reproduce
the additional fixed-action comparisons. No test data are in Git.
