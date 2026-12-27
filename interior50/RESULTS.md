# H50 · Signed transfer passes both reserved family comparisons

[Commitment](PLAN.md) · [Reservation](RESERVE.md) · [Code](lift.py) · [Tables](report)

**Follow-up on ranking.** The [ranking audit](report/ranking.csv) reselects
the best and runner-up among the 31 designated references within every
paired draw. At 135 s Lift beats their median in 17/17 panels and the
runner-up in 15/17. At fixed steps these counts are 17/17 and 13/17.
The same eight panels pass both budgets against the runner-up as against
the leader. The plate result is large but comes from one physical unit.
The four-room gain is small but repeatable. With all 41 alternatives
the corresponding runner-up wins are 9/17 and 10/17, with no panel
passing both budgets. See [H51](../chrono51/RESULTS.md) for a refit and
[H52](../parity52/RESULTS.md) for a test on new trajectories.

With 25 exterior locations and three observations at each, **Lift**
reduces simultaneous reconstruction error on both reserved families
under both training budgets. This conclusion is relative to the 31
prespecified reference procedures. The strongest among Lift's own
ablations and replays remains competitive. The study determines neither
a unique architecture nor the unknown equations of the test systems.

## Reserved measurements

Each panel uses the mean 16-site RMS error of the predicted increment
divided by the mean RMS of the true increment. A constant prediction of
zero change has risk 1. Each family averages its two normalized panel
risks. The summary weights the two families equally. Gains compare that
risk with the risk of selecting the best reference **separately on each
panel**. Positive favors Lift. Brackets give paired pointwise 95%
bootstrap intervals (10,000 draws).

|Panel or aggregate|135 s risk|Leader at 135 s|135 s gain %|16,384 steps gain %|
|---|---:|---|---:|---:|
|[Wave-Layer](report/Pressure/leaders.csv)|0.3368|Plain|8.66 [7.26, 10.04]|8.53 [6.63, 10.22]|
|Wave-Gauss|0.2993|Plain|9.95 [8.19, 11.63]|13.34 [11.57, 15.11]|
|Waves|0.3180|per panel|9.27 [8.09, 10.36]|10.85 [9.56, 12.04]|
|[Thermal interior](report/Porous/leaders.csv)|0.0889|Plain|6.24 [2.68, 16.54]|14.21 [8.27, 29.16]|
|Thermal wall|0.5258|Conv|5.71 [3.69, 7.98]|5.73 [2.02, 10.40]|
|Thermal|0.3073|per panel|5.79 [3.94, 7.87]|7.06 [3.60, 11.11]|
|[Equal family weights](report/combined.csv)|0.3127|per panel|7.59 [6.44, 8.79]|9.05 [7.19, 11.04]|

All eight seed comparisons have the favorable sign on every line at
both clocks. The resampling keeps both media paired across the 128 new
trajectory indices. Both thermal planes share the same six high-resolution
simulation identifiers. Repeated time windows, spatial samples and views
of the same solution are dependent. Six thermal simulations give limited
evidence about other physical regimes. No multiplicity correction is
claimed. This is within-family transfer on previously reserved inputs.
The task differs from full-field supervised forecasting.

The [wave stride table](report/Pressure/strata.csv) gives 135 s gains
of 11.23 and 8.49% on Layer and 19.17 and 8.95% on Gauss for strides 1
and 3. For the four increasing [thermal widths](report/Porous/strata.csv)
gains are 15.39, 12.71, 7.06, 4.28% inside and 19.17, 8.76, 3.50,
2.40% at the wall. These are descriptive means. Spatial coarsening is
still consequential.

## What actually changes the error?

|Fixed method at 135 s|Gain over method on [Waves](report/Pressure/pairs.csv) %|Gain on [Thermal](report/Porous/pairs.csv) %|
|---|---:|---:|
|TraceJ0|52.10|61.00|
|DeltaAKR|50.16|43.23|
|DeepONet adaptation|23.21|15.62|
|Fourier adaptation|18.75|12.12|
|Plain|9.27|6.72|
|Conv|12.22|7.98|
|NoCascade|2.96|1.59|
|NoAgreement|1.70|1.26|
|NoStencil|1.74|1.82|
|NoLinear|0.77|−0.03|
|NoReadout|0.78|1.14|
|Uniform replay|7.95|12.06|

* **Retraining matters.** Forcing uniform orientation weights on trained
  Lift does substantial damage. Retraining with uniform weights closes
  most of that gap. NoLinear nearly matches the full method. Removing
  the second conditional update hurts both families under both clocks.
  At the time cap the Layer pooled cosine rises from 0.8451 with Plain
  to 0.8673 with Lift. At the wall it rises from 0.7545 to 0.7772.
  These direction statistics are explanatory and do not determine
  mean RMS. Expanding the comparator set to 41 by including the six
  retrainings and four replays yields a summary gain of 0.27%
  [−0.49, 0.69] at 135 s and 0.63% [0.005, 0.83] at fixed steps,
  with 3/8 and 6/8 seed wins. The two-clock rule fails.
* **Forecasts differ.** For delays one and two, the equal-family
  135 s gains over 31 references are −0.20% [−3.49, 2.85] and
  +2.05% [0.51, 2.75]. The fixed-step gains are +1.57%
  [−1.04, 4.32] and +2.92% [1.16, 3.87]. In particular the interior
  thermal forecast at delay one loses 9.45% against DeltaAKR at 135 s.
  A simultaneous interpolation gain cannot establish learned evolution.
* **Capacity and data.** The [fit table](report/Archive/training.csv)
  gives 712,156 parameters for Lift, 190,988 for Plain, and 571,696
  for Conv. Their median times for the fixed updates are 27.53, 13.23
  and 20.85 seconds. Their median counts at the time limit are 80,512,
  168,192 and 107,136 updates. All use the same source draws up to the
  shared prefix. The source bank grew tenfold from H49. Cross-round
  differences do not isolate a causal effect of source size or architecture.
  These comparisons match training budgets. See [timing](report/Pressure/timing.csv)
  for setup and inference. Lift timing includes diagnostic replays.

## All panels and receipts

At 135 s, 14 of 17 panels beat their strongest matched reference in
mean and 12 at equal steps. Eight meet the full two-clock rule, including
the four reserved panels. The other four are [room sound and C
boundary](report/Archive/decision.csv) and [both A stages](report/Stages/decision.csv).
The earlier acoustic and C composite improves by 1.99% [1.33, 2.51]
and 3.16% [2.23, 4.02]. On the original four rooms alone the gains are
0.73% and 1.54%. The A-stage gains are 7.94% and 10.11%. The C center
interval crosses zero. No individual panel passes both clocks against
all 41 alternatives. See [room](report/Room/leaders.csv),
[plate](report/Plate/leaders.csv), [solar](report/Solar/leaders.csv),
[single](report/Single/leaders.csv) and [diffuse](report/Diffuse/leaders.csv).
The two solar channels and Diffuse1 lose on average at 135 s.
Panels based on only one physical recording cannot supply replication.

Nine receipts cover 43,834 queries, 192 unique fitted models on eight
A800 devices, and 3,501 prediction files. The transport ZIP SHA-256 is
`0cff9952d7e2a3ea698aa5fcd125dddacdb44190524842902dc0b1d6f9ac6e91`.
Use each archived digest in the corresponding report manifest with
`python -B -m interior50.analysis Summary50KEY.zip DIGEST interior50/report`,
then run `python -B -m interior50.paired RETURNS interior50/report` and
`python -B -m interior50.diagnose RETURNS interior50/report`. The public
repository contains code and audit tables. Raw fields and checkpoints
remain outside version control.
