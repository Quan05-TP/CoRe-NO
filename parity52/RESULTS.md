# H52 · How close is Lift to the best alternative?

[Reservation](RESERVE.md) · [Ranks](report/ranking.csv) · [Weighted results](report/macro.csv) · [Controls](controls.py)

**The primary replication criterion failed.** Frozen Lift is in the top
three on all four new panels at both budgets. The best alternative in
each panel belongs to the same design family. Neither dropping the
leader nor switching to a single shared comparator establishes a
repeatable gain over these close relatives. In a separate comparison,
Lift improves on the original 31 procedures and the six capacity
controls on every new panel under both training budgets.

## Individual panels

Predict a signed increment at 16 hidden sites from the same 25 exterior
sites at three times, without fitting on the target fields. Risk is mean
16-site RMS error divided by the mean RMS of the true increment. The zero
increment has risk 1. Gain is 100 × (1 − risk / reference risk).
The reference is the lowest-risk competitor per panel. The runner-up
is the second-lowest-risk **competitor**, excluding Lift before ordering.
An entry gives 135 s first and 16,384 updates second. Ranks include Lift.

|Panel and sampling units|Rank of 44|Gain vs best %|Gain vs second %|Gain vs median %|
|---|---:|---:|---:|---:|
|[Inclusions](report/Inclusion/leaders.csv), 99 trajectories|3 / 2|−0.25 / −0.01|−0.07 / +0.07|4.94 / 5.13|
|[Discontinuous interfaces](report/Interface/leaders.csv), 100 trajectories|2 / 1|−0.23 / +0.10|+0.03 / +0.24|11.83 / 13.93|
|[Buoyant smoke](report/Buoyant/leaders.csv), 19 forcing files|2 / 2|−0.02 / −0.04|+0.06 / +0.15|2.75 / 3.70|
|[Thermal DNS](report/LayerDNS/leaders.csv), 12 parameter pairs|2 / 2|−0.45 / −0.01|+0.14 / +0.89|15.50 / 16.79|

The first three use NoProduct as the best reference and EnergyOnly as
runner-up. The last reverses their order. The time-budget 95% pointwise
intervals for gains over the runner-up are [−0.44, 0.38], [−0.41, 0.56],
[−0.14, 0.29] and [−0.93, 1.45] percent. Only the fixed-update thermal
comparison with the runner-up clears the single-clock test. There is no
evidence here that every model in a small interval is equivalent.

The 43 references include six targeted changes to Lift. With all ten
earlier retrainings and output replays added, the time ranks are
3, 2, 3, 2 out of 54. Treating every variant as an independent method
would overstate the breadth of the evidence. The four panels come from
**three sources**. Two of the panels use The Well, one uses PDEArena
smoke density, and one is our numerical thermal simulation. These are
custom sparse reconstruction tests on held records. See the
[selection and attribution](RESERVE.md).

## What survives comparison to conventional networks?

We report the original 31, the six new networks within 3% of Lift's
parameter count, and their union. The 37-way union and the runner-up
comparison are **post hoc**. The designated 43-way result above remains
primary. Every union comparison below has eight favorable seed signs
and a positive lower endpoint under both budgets.

|Panel|Original 31, time gain %|Six capacity, time gain %|Union, time gain % [95%]|Union, fixed gain % [95%]|
|---|---:|---:|---:|---:|
|Inclusions|2.48|2.28|2.28 [1.34, 3.00]|2.67 [1.63, 3.34]|
|Interfaces|5.01|4.73|4.73 [3.77, 5.57]|7.23 [6.08, 8.41]|
|Buoyant smoke|1.19|1.19|1.19 [0.90, 1.39]|1.70 [1.37, 1.99]|
|Thermal DNS|8.47|9.14|8.47 [6.71, 10.17]|11.40 [8.60, 13.97]|

On the two media averaged as one source, smoke and thermal DNS with
equal source weights, the risks at 135 s are 0.58821 for Lift and
0.58731 for the per-panel best of 43. The paired gain is −0.154%
[−0.392, 0.023], with 1/8 favorable seeds. At fixed updates the gain
is −0.007% [−0.199, 0.138], with 2/8 favorable seeds. Pairing the two
acoustic media by the first 99 indices gives −0.153% and −0.007%.
Requiring a single common reference instead gives −0.065% and +0.125%.
Against the larger 53-way envelope the time gain is −0.170%
[−0.421, −0.023], with 0/8 favorable seeds. This sensitivity matters.

Against the union of 37, gains are **3.06% [2.61, 3.32]** at equal
time and **4.35% [3.70, 4.75]** at fixed updates. Gains versus individual
adaptations under the time cap include 47.76% against Trace, 32.84%
against TraceJ0, 27.59% against DeltaAKR, 9.00% against DeepONet, 7.49%
against Fourier and 5.01% against Conv. These numbers only apply to this
learning setup. Each reader gets the same measurements. Published
full-field benchmarks have different training regimes and targets.

To browse all 21 H50 and H52 panels with a **fixed** reference, run
`python -B -m parity52.review comparison.html` from the repository root
and open the resulting self-contained page locally. The Chinese reader
uses the released CSV files. The top selector also covers H51 and the
forecast tasks. The fixed-reference selector always compares H50 and H52
at zero delay. Lift beats Trace, TraceJ0, FullAKR, DeltaAKR and Conv in
21/21 mean comparisons at both clocks. Against DeepONet and Fourier the
counts are 21/21 at equal time and 20/21 at equal steps. Eight conditions
have one physical unit. The remaining 13 pass both clocks against each
of these seven fixed procedures. The panels share sources and do not
represent 21 independent systems.

## Distance, time and recoverability

Increasing grid spacing simultaneously increases the hole's physical
size and changes the band of resolved scales. The following strata use
the smaller gain against the two comparator pools. They are descriptive,
without independent intervals within each stratum.

|Strata at 135 s, from finest to coarsest|Lift risk|Gain vs 37 %|
|---|---|---|
|[Inclusions](report/Inclusion/strata.csv), strides 1, 3, 6|0.163, 0.715, 0.993|8.95, 3.34, −0.33|
|[Interfaces](report/Interface/strata.csv), strides 1, 3, 6|0.087, 0.442, 0.888|13.68, 8.32, 1.85|
|[Smoke](report/Buoyant/strata.csv), strides 1, 2, 3|0.797, 0.979, 0.997|3.76, 0.31, −0.22|
|[Thermal DNS](report/LayerDNS/strata.csv), strides 1, 2|0.068, 0.453|17.55, 6.62|

At the largest gap for inclusions and smoke the model barely improves
on zero change. This could reflect missing observations, poor transfer
or both. Low skill on a finite set of readers cannot prove that the
latent response is unidentifiable. A direct test would vary the
measurement geometry at fixed gap and noise and compare conditional
spread across independent solutions, including near-matched exteriors.

For forecasting one and two steps ahead, the time gains are +0.009%
and −0.034% against the 43 and +1.95% and +1.80% against the union of
37. Seven of eight panel-by-horizon comparisons against 37 pass both
budgets. Thermal DNS at two steps and fixed updates gives +1.25%
[−0.33, 2.58]. The aggregate is insufficient evidence of a universal
evolution law.

The probability head estimates whether the model beats zero change.
At 135 s, the AUROCs for this event in table order are 0.848, 0.890,
0.598 and 0.905. Inclusions show 72.5% predicted versus 67.5% observed
success. Smoke has only 59.2% observed wins. Neither the predicted score
nor the AUROC certifies physical identifiability. See the calibration
and selective tables under each panel.

## Which mechanisms are supported?

The [paired intervention table](report/macro.csv) uses the same
training bank for refits. Gains over SingleChart, NoFrames and Additive
are +3.97%, +4.38% and +2.81% at 135 s and +4.60%, +3.63% and +3.21%
at fixed updates. The data favor combining orientations, retaining the
normalized frame channels alongside their temporal differences, and
conditioning the signed updates. Gains over NoStencil, NoCascade and
NoAgreement are smaller (+0.91%, +0.65%, +0.45% at equal time).
Equalizing orientation weights at inference costs 4.92% relative to
that replay. It does not simulate refitting the reader.

The [NoProduct intervention](controls.py) zeros only the within-layer
bilinear feature. It **retains** input interactions and multiplicative
gates. EnergyOnly replaces signed product features with squared features
but still propagates signed channels. Lift gains −0.065% and −0.043%
against these two respective readers under the time cap and +0.136% and
+0.125% at fixed steps. All four intervals cross zero. These data support
the shared design more strongly than a specific product term. The
[temporal classifier experiment](../chrono51/RESULTS.md) also failed
to convert high ordering accuracy into better spatial estimates.

## Cost and verification

The [training](report/Inclusion/training.csv) and
[timing](report/Inclusion/timing.csv) records cover the same 192 frozen
H50 models and 96 new fits on eight A800s. Each of four manifests checks
581 prediction bundles before scoring. The [deployment probe](forward.py)
uses the first 1,024 records of the first archive with eight warmups
and five groups of 16 forward passes. One timing is attached to all
four archive receipts, so it only counts once for each seed and clock.

|Model|Parameters|Median updates in 135 s|Median time for 16,384 updates, s|Median time for 1,024 queries, ms|
|---|---:|---:|---:|---:|
|Lift|712156|80512|27.53|1.842|
|NoProduct|712156|78720|28.18|1.850|
|EnergyOnly|712156|78208|28.38|2.139|
|GatedOdd|694168|121600|18.30|1.937|
|Plain|190988|168192|13.23|1.106|
|Conv|571696|107136|20.85|0.909|

These are matched training limits. Neither FLOPs nor inference cost
is identical. The [simulator record](report/LayerDNS/manifest.json)
includes 24 starts and two refinement tests at Pr=1. At time 20 the
coarse-to-fine RMS discrepancy divided by fine thermal anomaly RMS is
1.35e−7 at Ra=20000 and 0.00433 at Ra=200000. Maximum recorded CFL is
0.290, boundary residual below 2e−16. Two checks cannot validate every
trajectory or establish fidelity to a laboratory flow.

## Reproduction

See [package builder](package.py), [curation](curate.py),
[DNS](layer.py), [runner](runner.py), [inference](forward.py),
[audit](audit.py) and [reduction](release.py). Overlay the following
modules on the H50 dependencies. The independent source, inference
and scoring bundles were checked against the local source byte for byte
after LF normalization. Weight files and raw field data stay outside Git.

|Manifest|SHA-256|
|---|---|
|Base52|8cf9ffbbc174bfa2c1e55d19e325f2bbb0ac43ef9908b58d98d45ef9a6ecf42f|
|Layer52|35ea9c74409f1fecac4605d5262e2562f9ae07d6f67097816c75b778b4392f78|
|Infer52|3faefd45390e38be728488effba73332ee8d1a345ac8941df5e236633b8c43f3|
|Score52|f75d72620e58b6419b93434664b0f86ebecbeb90c915014a71f8c2fb22af2a55|
|Collect52.zip|7e4a8c81975ed51a7fc6f75bc639028d6c0452b40bb8fd0cf8ab1bb8e562299b|

Unpack the four Summary52 files into RETURNS. Run the first command
once per key with its digest from the matching report manifest. The
last command requires only source and the released CSV files.

```sh
python -B -m parity52.analysis RETURNS/Summary52KEY.zip DIGEST parity52/report
python -B -m parity52.paired RETURNS parity52/report
python -B -m parity52.ranks RETURNS 52
python -B -m unittest parity52.test_ranks parity52.test_controls chrono51.test_order
```

The rank script accepts additional study numbers 50 and 51 with their
corresponding receipts. Pointwise intervals use 10,000 paired draws
of physical units and training seeds, reselecting both leaders each
time. A pass requires eight favorable seed signs and a strictly positive
lower endpoint in both budgets. A single physical record cannot pass.
No simultaneous coverage guarantee is claimed.
