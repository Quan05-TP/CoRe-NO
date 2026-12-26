# H38 • A useful common predictor with a large regime-specific deficit

[Decision](DECISION.md) · [Sealed receipt](commitment/archive.json) · [Verified scoring](return.json) · [Results and controls](TABLES.md)

**The primary criterion failed.** Cone.Supported beat Trace and Hold in all four replicated conditions at both budgets. It did not pass the registered stability test against the matched or practical leaders in any of those four. In particular the strong average gain over Trace is a poor guide to the remaining gap.

We verified 384 fits, 772 GPU files and ten local references. The prediction receipt was [published](https://github.com/Quan05-TP/CoRe-NO/tree/4c88544/pulse38/commitment) before target scoring. The scoring return has 14,605 entries over 16,298 windows. These entries include many rules operating on the same weights. We checked the two clock summaries against the returned risks. The reported 95% intervals are pointwise paired resampling intervals. The four panels represent simulated rooms and three control settings of one convection model. The physical grouping and the common suffix resampling across the temperature panels matter.

## What changes when deployment cannot choose by system?

The target is the **signed future change** at the central 16 sites, after a gap, given 75 earlier exterior readings. Each panel risk divides mean per-window spatial RMS by the corresponding zero-change risk. Transfer averages Room and heat equally. Heat weights each control equally. Positive numbers below mean lower error for the one predeclared proposal.

|Comparator on transfer|300 s|32,768 updates|
|---|---:|---:|
|Zero change|33.32%|34.00%|
|Trace|68.59%|68.91%|
|FullAKR.Native|49.81%|50.32%|
|Same rule without neural predictions|20.68%|21.49%|
|Best single rule across 34 matched readers|2.32% [0.58, 4.00]|3.29% [1.75, 4.67]|
|Best single rule across 560 practical controls|2.32% [0.18, 3.67]|3.29% [1.41, 4.41]|
|Best matched reader per panel|1.70% [−0.19, 3.28]|2.82% [1.04, 3.93]|
|Best practical control per panel|−4.68% [−6.87, −3.10]|−3.60% [−5.69, −2.34]|
|Best single including current ablations|−0.43% [−2.23, −0.31]|−0.33% [−1.99, −0.26]|

The single practical comparator is March.NoWitness under the time cap and March.Supported at fixed steps. Allowing different winners by panel gives the comparator knowledge of the evaluation partition and a hindsight choice. We report that demanding comparison exactly as planned. With the broader pool a single variant, Cone.OneBand, already eliminates our smaller edge. Substituting that variant now would be exploratory. See [envelopes](report/envelopes.csv) and [seed risks](report/seed_risk.csv).

## Three failures that the average hides

1. **Acoustic spacing.** At 300 s the simulated room gain against the practical leader is 0.17% [−3.48, 3.41], four winning seeds of eight. At stride 3 the gain is 7.64% (7/8), at stride 5 it is −4.34% (0/8). The first harmonic coherence of the native forecast drops from 0.795 to 0.536 between depths 1 and 5. Its corresponding relative phase score at depth 5 is 0.580. These are temporal diagnostics on a short sampled signal. They cannot identify a unique wave speed. The single measured room is 1.13% worse than its practical winner.
2. **Slow, smooth changes.** At Ra 10,000 the native forecast beats zero change by 49.13%. The common action increases this to 50.98%, then support weighting reduces it to 47.65%. Free.Edge reaches 61.49%. Our final error is **35.96% higher** than that of Free.Edge and loses in all eight seeds. The highest support bin already wins 93.8% of its windows with final skill 59.95% versus 63.35% before weighting. On this subset reducing the correction is costly. At depth 5 native temporal mean skill is 47.08%, with first harmonic skill −44.13%. A useful mean can coexist with exaggerated oscillations.
3. **Wide gaps in fast convection.** At Ra 100,000 and 1,000,000 the respective deficits against practical leaders are 3.23% and 2.06%. At width 20 their skills over zero change are 61.4% and 20.6%. At width 60 both are about −0.8%. At the highest Ra the final interaction component barely improves on zero (0.27%) compared with 10.06% on the spatial mean. The active forecasts predict 69.9% wins, attain 60.2%, and have ranking area 0.531. A separate Level refinement improves its exterior criterion in all cases but fails to beat Hold inside in 77.7%. Good exterior fit alone is insufficient evidence of a recoverable interior.

See [spacing and clocks](report/strata_pool.csv), [depth](report/depth.csv), [component scores](report/projection.csv), [support](report/support.csv) and [exterior checks](report/external.csv). Strata are explanatory and receive no independent replication credit.

## Which parts earned further tests?

* Neural information helps. Removing it under the same rule costs substantial skill in Room and a much smaller amount in heat. The gains against the non-neural control are 35.34% and 3.69%. A direct comparison with the strongest native reader yields 3.16% [−2.38, 6.62] in Room and −1.17% [−2.75, −0.13] in heat.
* The network uses phase information. Removing the signed term at inference gives the intact native model a 12.57% advantage in Room. Against a **retrained** variant lacking this feature the native advantage is −1.32% [−5.02, 1.64]. Other features can carry phase. Similarly the transfer comparison to retrained ConeFree and ConePrior is inconclusive. These [contrasts](report/contrasts.csv) provide no evidence that this parameterization is necessary.
* The last decision reduces Room error by 5.85% compared with Cone.Full while increasing heat error by 1.81%. Removing the witness alone changes the aggregate by just 0.13% [−0.20, 0.46]. The single-band alternative and these opposite signs motivate direct tests of whether an observation or a component lowers **target** risk.
* Descriptive PIV and Mantle skills are −0.82% and −11.73% against Hold. Their active-only ranking areas fall below 0.5. The single measured acoustic room supplies much of the descriptive aggregate gain. No broad experimental generalization follows.

The checkpoints share training paths. Cone used 60,416–63,488 updates at 300 s versus 29,696–30,208 for March. At 32,768 updates Cone used roughly 155–162 s and March 320–331 s. The two budgets constrain training in complementary ways. Setup, shared training and inference are [recorded separately](TABLES.md). Total computation is unequal. The persistence of all three practical heat deficits at both budgets is evidence against relying on step count alone. This comparison cannot rule out a different training distribution, learning curve or optimizer.
