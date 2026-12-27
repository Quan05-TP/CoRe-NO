# H51 · Detecting the middle frame does not identify the center

[Plan](PLAN.md) · [Training code](order.py) · [Ranking](report/ranking.csv) · [Paired results](report/combined.csv)

Chrono was the nominated estimator. It fails the joint transfer test.
The same four panels used by H50 are reused here, so this is a second
hypothesis on the same measurements. All methods in H51 saw the same
new training bank. The reference called Lift here was refitted on this
bank. It is distinct from the frozen H50 weights subsequently tested in
[H52](../parity52/RESULTS.md).

## Measured change

The gain is 100 times one minus the ratio of normalized mean RMS errors.
Positive values favor Chrono. The reference is reselected by panel,
seed and paired bootstrap draw among 33 prespecified competitors.

|Delay|Time cap, gain % [95%]|Fixed updates, gain % [95%]|
|---|---:|---:|
|Simultaneous|−10.00 [−12.84, −7.29]|−9.49 [−12.65, −6.46]|
|One|−14.88 [−23.26, −11.64]|−14.62 [−21.80, −11.26]|
|Two|−6.23 [−8.03, −5.56]|−4.98 [−6.52, −4.32]|

The two families receive equal weight. On simultaneous reconstruction
the leader on all four panels was Lift under both budgets. Chrono loses
all eight seed comparisons in every row of the table. Even against the
original 31 procedures alone, the simultaneous gains are −1.78% and
−0.21%. Of 17 individual panels only [late porous A](report/Stages/leaders.csv)
has the best mean at both budgets (+3.16% and +2.78%). Both intervals
cross zero. No individual panel clears the two-budget rule.

## Why the auxiliary task can succeed

Chrono [scores the middle](report/Pressure/ordering.csv) at 99.72% on
Layer and 98.86% on Gauss at 135 seconds. The corresponding reconstruction
losses relative to Lift are 14.25% and 20.38%. The four rooms show the
same discrepancy, with 98.17% accuracy and a 1.79% loss. In contrast,
the one panel with a better mean, Movie2, scores 46.33% on ordering.
These descriptive comparisons do not establish a correlation.

If two systems can produce the same ordered exterior triple but opposite
central changes, the middle index is identical in both. Under equal
conditional probabilities the triangle inequality gives expected
RMS error at least the RMS of either change for every estimator of that
triple. Predicting zero attains this bound. Correct ordering alone
therefore provides no guarantee of recoverability. These experiments
do not establish how frequently this exact ambiguity occurs in nature.

The [replays](report/replay.csv) distinguish several explanations. Training
without the ordering loss and allowing gradients through the gate changes
the 135 s wave gain from −17.14% to −20.16%. Fixing the gate at one gives
−16.35%. Both are far from closing
the gap. On thermal fields the corresponding gains are −2.60%, −6.86%
and −0.92%. The score is informative but its use for controlling a
spatial correction is insufficient. Model capacity, the choice of
spatial basis and optimization remain entangled.

## Secondary checks

Using the refitted Lift as a diagnostic, it beats all 33 other procedures
in 14/17 panels at either clock and the runner-up in 17/17 at equal
time and 16/17 at fixed steps. Six meet the two-budget rule against
the leader. This comparison exchanges Lift and Chrono in the roster
and cannot replace the nominated result. The two solar variables each
miss first place by less than 0.10% at one endpoint and win at the other.
Each has only one physical record. Their ranking is sensitive to the
training distribution and clock.

See [analysis](analysis.py), [paired reduction](paired.py) and
[reproduction instructions](PLAN.md). Local replay batches the paired
resampling weights in blocks of 128 to bound memory. The seed stream,
physical clusters and 10,000 draws are unchanged.
