# H135 · Can the new predictor distinguish histories with the same current readings?

[Earlier pair design](RECOVERY90.md) · [Frozen H106 test](RUN108.md) · [Replay](replay135.py) · [All scores](probes135/replay.csv) · [Contrast intervals](probes135/intervals.csv) · [Hashes](probes135/manifest.json)

This is an exploratory replay on a previously opened analytic test, separate from the H132 public result. All new weights are frozen at the time clock. The original sealed state fits, calibration histories and current measurements are reused, with an assertion that all seven older reference columns agree exactly in the reduced statistics. No test observation or target enters parameter selection. The 24 panels contain 3,072 pairs in total. They cross four analytic generators with three interventions and two distances. Members of a pair have identical current measurements. The hidden forcing intervention has identical histories too. Eight training replicates are kept separate. Aggregate each of the four laws equally. Percentile intervals below use 10,000 stratified resamples of paired draws and of replicas. They are exploratory marginal intervals.

| Gap | Intervention | Q130 | Same-current lower bound | Bound minus error, 95% | H106 minus Q130 | OmitLaw minus Q130 | OmitRead minus Q130 |
|---|---|---:|---:|---:|---:|---:|---:|
| 14 | Reverse | .48456 | .70449 | .21993 [.17034, .27288] | .05271 | .50991 | −.02170 |
| 14 | Twin state | .48937 | .70037 | .21101 [.16313, .26227] | .05768 | .50528 | −.01835 |
| 14 | Hidden forcing | .72669 | .53493 | −.19176 [−.21938, −.16508] | .00529 | .26731 | −.01320 |
| 4 | Reverse | .31271 | .79215 | .47944 [.42556, .53042] | .23229 | .53657 | .05578 |
| 4 | Twin state | .33916 | .77763 | .43847 [.38503, .49135] | .21962 | .49484 | .04803 |
| 4 | Hidden forcing | .60449 | .55251 | −.05198 [−.06542, −.04] | .03408 | .17080 | −.00442 |

The shared-current lower bound is the sum of distances between the two hidden responses divided by the sum of their centered norms, by the triangle inequality. A procedure with history can beat it on the first two interventions. With identical complete inputs it cannot. The model can infer some of the unforced response in that control, but it cannot identify which unobserved forcing occurred. For identical inputs we evaluate a common forecast averaged over the two replicas of the observation, keeping the raw floating-point discrepancies in the table. This correction has no role in public scoring. The largest absolute difference in Q130 forecasts is below .000005. Full_Ridge118 reaches .0003343, which warrants care with tiny estimated gains.

Disabling the propagation fit increases long-gap errors on both informative pairs by about .51. Reversing the learned window-order component instead changes them by .00101 [−.00066, .00268] and .00006 [−.00179, .00183]. Removing the entire neural readout improves these two cases. The useful mechanism here is consistent with explicit state fitting in a compatible family. This test provides no evidence for the claimed advantage of learned chronological orientation. No comparison establishes that the fitted law is the unique physical law.

The first replay invocation failed before any case could run due to a variable name shadowing a path function. The revised run verified every seed and panel. Cluster archive SHA-256 `e38c1f357f1b277b2ceb17256c82781dcc87280956c0be18c7990054529c4593`.
