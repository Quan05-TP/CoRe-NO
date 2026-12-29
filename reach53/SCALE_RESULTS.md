# Exterior scale test results

**[History correction](LINEAGE.md).** Inclusions validation chunk 34 was in the earlier trajectory ledger.

**Negative.** The frozen Wavelength reader fails against the prior 70 and all 77 alternatives. The proposed mechanism is unsupported. Keep all five panels for description. Starting fields repeat in Reaction (100 distinct among 120 records) and Active (4 among 24), as identified [before scoring](SCALE_RUN.md). The 452 records yield 5,972 windows. Counting all 71,664 layout comparisons as independent observations would substantially understate uncertainty.

The [prediction commitment](PREDICTIONS.md) precedes scoring. Positive numbers denote lower normalized centered RMS error. The panel envelope chooses its best alternative separately for each panel in each of 10,000 paired draws. It is a demanding comparison, unavailable as a single deployed predictor. The intervals below use the primary file clusters. [All contrasts](report/scaleheld/contrasts.csv) include the row sensitivity analysis.

| Subset | A800 time budget, gain % [95%] | Fixed updates, gain % [95%] | Seed wins |
|---|---:|---:|---:|
| All layouts vs 77 | −0.642 [−1.140, −0.372] | −0.55 [−0.92, −0.36] | 0/8, 0/8 |
| Distance 14 vs 77 | −0.599 [−1.075, −0.472] | −0.447 [−0.868, −0.297] | 0/8, 0/8 |
| Distance 14 vs prior 70 | −0.355 [−0.894, −0.182] | −0.219 [−0.730, 0.087] | 0/8, 0/8 |
| Distance 14 vs DeepONet | +0.669 [0.157, 1.137] | +1.208 [0.668, 1.746] | 8/8, 8/8 |
| Distance 14 vs AKR | +2.765 [2.140, 3.400] | +2.622 [2.055, 3.178] | 8/8, 8/8 |

At distance 14, the upper 95% endpoints for the uncentered error ratio relative to the best alternatives are 1.01215 and 1.01487. Both exceed the 1.01 limit. Wavelength loses on every panel in point estimates. The largest time-budget deficit is on Rolls (−1.24% against DeepHead). At fixed updates, the zero-increment predictor is the best alternative for Reaction. In weak-signal regions, fitting more variation can hurt. Removing the contrast feature actually improves point estimates at distance 14 by both clocks. This comparison provides no support for retaining that feature as a default.

The advantages over two individual baselines concern these implementations and window distributions. They establish no uniform superiority or generalization to new laws. See [timings](report/scaleheld/costs.csv), [per-pitch results](report/scaleheld/scales.csv), [decision](report/scaleheld/decision.json) and [prediction hashes](report/evidence/scaleheld.json).
