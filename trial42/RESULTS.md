# H42 • Cold transfer to five measured settings

[Decision](DECISION.md) · [Cohort and licensing](RESERVE.md) · [Frozen predictions](commitment/archive.json) · [Verified return](return.json) · [All tables](TABLES.md)

**Zero of five panels beat their strongest practical references
under both budgets.** The H41 estimator is unchanged. All 384
pre-existing fits were reused with no additional fitting or choice
of output rule. An advantage over Trace in every setting did not
predict success against stronger alternatives.

The task takes 75 exterior readings up through the fifth clock
and estimates the central 4 by 4 change between clocks six and
seven. It differs from the [source benchmark](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/171ca0ef05e3ea13047f0c6d1fe31ec8fb561a38)
of Hu et al. The data are real flame intensity and vertical velocity,
with no claim to have measured temperature or pressure. Overlapping
windows contribute to the mean. Uncertainty resamples the 30, 20,
20, 4 and 20 underlying groups within panels and all eight seeds
jointly. The FSI interval is particularly weak with four groups.

## Registered estimator

Positive numbers denote a reduction in error. Practical reselects
the best of 793 alternatives within each panel. The two summary
rows group the cylinders together. See [the raw comparisons](report/envelopes.csv).

|Scenario or weighted summary|Windows|vs zero, 300 s|vs practical, 300 s|vs practical, fixed|
|---|---:|---:|---:|---:|
|Flame intensity|5,400|−92.97%|−93.49%|−80.28%|
|Cylinder|3,600|6.39%|−0.94%|−0.30%|
|Controlled cylinder|3,600|8.97%|−0.65%|−0.17%|
|Fluid-structure interaction|2,160|0.35%|−0.74%|−0.12%|
|Foil|3,600|21.21%|−2.09%|−1.53%|
|Velocity|12,960|9.75%|−1.15%|−0.56%|
|Overall|18,360|−15.93%|−26.21%|−22.26%|

At 300 training seconds the velocity gain over FullAKR.Native is
10.06%. The deficit against practical readers is 1.15% with 95%
interval [0.80, 1.89]%. Even the best single practical alternative
wins by 0.88% on velocity. With flame included, the overall deficit
is 26.21% [21.15, 31.88] against panel leaders, 22.37% against
one common practical model and 15.12% against same-rule panel
leaders. The clock-limited arm generally worsens the shortfalls.
These are shared training caps and shared input locations. The
inference times differ.

## Exploratory accounting after the registered return

The subsequent [separate reducer](attribution.py) reads only
committed estimates and the released target packet. It partitions
each window by exterior variation, zero response and the sign of
the inner product with the future change. For each subset, sum the
difference of prediction error and zero-change error, then divide by
the **whole** panel's zero-change error. Positive values here mean
excess error. These contributions add, even when the subset's own
zero-change baseline is exactly zero. All 60 combinations of
budget, setting and output rule reproduce the registered scores.
See [2,400 rows](posthoc.csv). The partitions were chosen after
seeing the scores and cannot be used to screen future targets.

|Flame excess in percentage points, 300 s|Native|Full|Combined|
|---|---:|---:|---:|
|Constant exterior, any response|0.00|0.00|0.00|
|Varying exterior, no central change|4.13|4.09|20.32|
|Varying exterior, central change, nonpositive inner product|36.10|19.72|39.38|
|Varying exterior, central change, positive inner product|28.43|11.17|33.27|
|Sum|68.66|34.98|92.97|

Of 5,400 flame windows, 1,859 have constant exterior and zero
central change, 52 have constant exterior yet change inside, 984
have varying exterior without a central change, and 2,505 vary
both ways. Variation refers to the range of all 75 readings.
It can be spatial or temporal. Constant inputs give no net gain.
The 52 windows still incur absolute error. The nonpositive group
includes zero output. Group membership changes between estimators.

Three observations matter for the next experiment.

1. The direct estimator overpredicts even before front fitting.
   Moving to Combined adds 24.31 points. About 16.19 of those points
   occur on nonconstant inputs with zero interior change. Broad-front
   fitting that helped the [room case](../span41/RESULTS.md) can
   predict an arrival in the wrong physical regime.
2. A positive inner product alone gives no guarantee. For prediction
   p and change y, a strict improvement over zero requires
   2〈p,y〉 > ‖p‖². The positive group contributes excess loss on
   flame, while on foil it removes 23.99 points of error. A method
   needs control of response size and orientation.
3. In flame the expected fraction of wins over zero is 54.7% and
   the empirical fraction is 15.4%. Retaining the more confident
   half still gives −86.09% skill. Narrower sampling gaps help but
   all three gap strata lose to zero. These [strata](report/strata_pool.csv)
   are descriptive. Keep the failure in the full test.

The archive digest for the registered 19,674 forecasts is
`2926c8d34ab53c6e564c5d8d9c512aa2bc9f6aec88599896c1be4454934a6d79`.
The separate diagnostic ZIP digest is
`776a991f7eff7c5f44f656e56ea0f3a885f34a877ed23d74ca2c7671b37e7b83`. It has no role in defining
the H42 result. The H43 protocol had already been fixed.
