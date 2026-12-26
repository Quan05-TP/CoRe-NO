# H46. A full exterior displacement table did not win

[Plan](PROTOCOL.md) · [Measurement commitments](FIELD.md) · [Theory](THEORY.md) · [Scores](report)

The experiment is complete. The nominated reader **Witness** on layout
**Cover** does not beat the strongest reference under the same observations
or the strongest allowed layout. There is a distinction between making a
covariance theoretically measurable and recovering a change from one
short recording. These data favor the short, opposed sensor lines on Cross.

## What was compared

Every test input is 75 exterior scalars, 25 locations on each of three
frames. The response is a signed change at 16 central sites inside the
unobserved 10 by 10 region. Changing the delay shifts only the exterior
clock relative to the same physical target. Delay zero is reconstruction.
Neither a reconstruction win nor a different layout is a matched improvement
on H44's original forecast. H46 used a different source, schedule and budget.

Risk is the mean spatial RMS error divided by that of zero change (Hold)
in the same panel. A positive gain is 100 × (1 − risk / reference risk).
Each reference uses the same geometry (19 entries in the same pool) or
one of three allowed geometries (57 in the layout pool). The two-system
summary uses weights 1/2, 1/4, 1/4 on Sound, Center, Boundary. Select a
minimum separately for each panel before computing this summary and again
in each resample. This is an oracle comparison across evaluated methods.
A second comparison keeps one model and layout across all panels.

The first three panels form the open H44 development archive. The 12 runs
are paired across the two porous planes in the [10,000 resamples](analysis.py).
The acoustic panel has four rooms. The three additional archives were
reserved in [FIELD.md](FIELD.md). RawRoom repeats a room previously studied.
Plate is one specimen and both solar fields come from one run. These four
additional panels have no independent replication. No patch-level intervals.

## Reconstruction, same measurements and same budget

| Panel | 135 s risk | Best on Cover | Gain % | 95% interval | Gain at 16,384 updates % | Gain vs best allowed layout at 135 s % |
|---|---:|---|---:|---:|---:|---:|
| Sound | 1.0004 | Conservative | −0.16 | −0.62 to 0.25 | −0.07 | −0.73 |
| Center | 0.6218 | Marginal | +1.49 | −3.94 to 4.83 | +1.17 | −19.11 |
| Boundary | 0.8508 | DeepONet | −10.06 | −14.31 to −4.86 | −15.15 | −26.68 |
| Two-system average | 0.8683 | per panel | −2.10 | −3.65 to −0.60 | −3.15 | −9.23 |
| RawRoom | 1.0055 | Hold | −0.55 | — | −0.54 | −0.55 |
| Plate | 0.8547 | DeepONet | −2.41 | — | −6.03 | −7.43 |
| Solar internal energy | 0.6061 | DeltaAKR | −0.05 | — | +1.01 | −8.61 |
| Solar vertical velocity | 0.5873 | DeltaAKR | +2.38 | — | +2.68 | −8.63 |

Two of seven panel means beat the same-layout reference under both
budgets with eight positive signs. Neither meets the replication rule.
Zero of seven beat the best allowed layout. The four new descriptive
comparisons use [the room](report/Room/leaders.csv),
[the plate](report/Plate/leaders.csv) and [both solar fields](report/Solar/leaders.csv).
All eight seeds and every lag are included. Adding the separate refits
and ablations does not reverse the negative decision. Exact is identical
to Witness on Cover by construction. The all pool retains this duplicate.
The alternative pool omits that duplicate, includes every other layout
and refit, and costs Witness 9.37% on the two-system primary comparison.

## Forecasting and ablation

| Delay | Two-system risk at 135 s | Gain vs same % | Gain vs any layout % | Gain vs Hold % | Gain vs TraceJ0 % |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.8683 | −2.10 | −9.23 | +13.17 | +10.62 |
| 1 | 1.0383 | −4.40 | −5.45 | −3.83 | −1.47 |
| 2 | 1.0139 | −1.74 | −2.25 | −1.39 | +2.18 |

* On the [two-system archive](report/Archive/pairs.csv), gains at the
  time endpoint against FullAKR and DeltaAKR are 5.84% and 3.02% for
  reconstruction. Against the best **common** Cover reader the gain is
  0.41% (interval −0.60 to 1.49). At the update endpoint it becomes
  −2.21%. The original finite-angle Trace on Cover is numerically
  unstable here. Its nominal 99% improvement is uninformative. The J0
  comparison uses the exact circular average. Keep both in all tables.
* Switching the **same model** from Cover to Cross lowers its
  [reconstruction risk](report/Archive/layouts.csv) from 0.8683 to
  0.8211 at the time endpoint. This comparison includes training on
  the new layout. Cover matches all requested cross displacements
  but 339 of the 400 have just one exterior pair. Cross has none
  under the oriented stationary model. Geometry, noise and useful
  signal strength matter in addition to population identification.
* On Cover at delay zero the gain over Open is −0.006% (interval
  −0.116 to 0.106), over a NoWitness refit −0.078% (−0.217 to 0.079)
  and over NoProbe +0.064% (−0.165 to 0.268). The guard helps by 0.50%.
  The [plate](report/Plate/pairs.csv) has an isolated 2.09% gain over
  Open, yet DirectMix reduces its risk to 0.8048 versus 0.8547 for
  Witness. Open also changes the input Gram matrix. At h=2 its
  residual action vanishes, but gate inputs for shorter lags still
  affect this prediction.
* On the [boundary](report/Archive/strata.csv) the Cover penalty
  against DeepONet is 32.5% and 22.6% at the two smallest crop widths.
  Cross time-budget DeepONet has a pooled prediction cosine of 0.704
  versus 0.590 for Witness. Both have pooled squared-error optimal
  multipliers near 0.9. A scalar amplitude adjustment cannot explain
  the loss of directional agreement. These are diagnostic multipliers.
  Neither predictor is rescaled from the test answers.
* On the [delayed center](report/Archive/calibration.csv) at h=1 the
  estimated chance of improving Hold is 75.6%, versus an observed
  47.0% and AUC of 0.531. Sound reconstruction has AUC 0.511.
  No general recovery or abstention guarantee follows. The clock gap
  is material for the largest networks. For example at the time
  endpoint DeepONet received about 288k updates and Witness about 70k.
  Training longer did not resolve the loss to the best-per-panel rule.

## Audit and costs

[Audit](audit.py) verified all 240 distinct fitted readers including
the 48 replacement control fits. Each archive has 495 prediction packets,
1,980 total, with the same training inventory. They contain outputs for
28 methods on every layout and delay. The three solar windows share a
trajectory. The three plate treatments share one object. Eight seeds
measure training variability only. The numbers in the training table
repeat across archives. Each full refit is counted once. Each primary
inference time includes seven diagnostic replays that use the same
weights. Simple bundles include all seven CPU references. The static
kernel training totals for all three delays were below 1.3 seconds per
reader and layout in each invocation. The frozen 135 s and 16,384-update
budgets concern learned fits. Inference costs differ. This is not a
matched inference-latency claim.

* [Fitting costs](report/Archive/training.csv) · [Inference](report/Archive/timing.csv)
  · [Directions](report/Archive/direction.csv) · [Selective risk](report/Archive/selective.csv)
* [Archive manifest](report/Archive/manifest.json) · [RawRoom](report/Room/manifest.json)
  · [Plate](report/Plate/manifest.json) · [Solar](report/Solar/manifest.json)
* Source pins are listed in [PROTOCOL.md](PROTOCOL.md) and [FIELD.md](FIELD.md).
  Forecast manifest `b8412d258050eb1cb4a31230ad982dee223bd363922a95a9b35539e9ee6e9aa7`.
  Scoring manifest `4f74b2a30c8f538a150ed32256f7b42eb85c3d1f48bd1527f1c6b95f640d03f7`.
  The first inference attempt imported a dependency absent from the
  compute image. No predictions from that attempt are in these returns.
  The two functions required by Trace are distributed in [trace_bank.py](trace_bank.py).
  For each returned archive execute
  `python -B -m interval46.analysis Summary46KEY.zip DIGEST interval46/report`,
  replacing KEY and DIGEST from its manifest. The reducer verifies the
  receipts and array checksums before writing the tables.
