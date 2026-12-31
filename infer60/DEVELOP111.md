# H111 · A time-lag fit fails the directional test

[Moment restriction and assumptions](RECOVERY111.md) · [Training record](probes111/fits.csv) · [Source selection](probes111/selected.csv) · [All old-system results](probes111/neural.csv) · [Macro scores](probes111/macro.csv) · [Negative controls](review111.py)

These are development results on the twelve already opened panels. Neither the H106 reserve nor the H110 reserve enters these estimates. The [geometry and dependence limitations](DEVELOP107.md) still apply. Evaluate one paid exterior packet at a time under the same Dense layout. Average each episode-bank ratio of summed patch RMS errors to summed target RMS after spatial centering. Average the twelve ratios and the eight separate training replicates equally. Zero change has score one.

| Estimator | Far 162 s | Far 24,576 updates | Far early | Near 162 s |
|---|---:|---:|---:|---:|
| Moment111 | .97291 | .93462 | .91454 | .41879 |
| Trained with contemporaneous moments | .95493 | .92227 | .90303 | .41191 |
| Trained with reversed moments | .96972 | .93204 | .91343 | .41854 |
| Trained with permuted history | .97154 | .93687 | .91533 | .41798 |
| Attention | .94618 | .91643 | .89735 | .41472 |
| Without pair loss | .95852 | .92475 | .90591 | .41257 |
| Same weights, propagation bypassed | .87842 | .86977 | .86539 | .43424 |
| Same weights, time shuffled | .97300 | .93546 | .91714 | .41842 |
| Same weights, time reversed | .97195 | .93888 | .91608 | .41891 |
| Same weights, contemporaneous | .93917 | .91814 | .90096 | .41589 |
| Same weights, first lag | .91865 | .90416 | .89380 | .41849 |
| Same weights, second lag | .91616 | .90707 | .89833 | .41654 |

The 144 source paths share the eight seeds, paired stream, 64-pair batches, three rates, update schedule, cutoffs and parameter count of 179,342 per arm. Six separate interventions reuse the weights of Moment111. A smaller source loss for attention (.55251) than Moment111 (.56347) at the optimizer time limit is consistent with the old-system result. The primary timed runs averaged 43,984 steps and 161.85 seconds for Moment111. The fixed-step run used about 90.60 seconds. Both checkpoints come from the same training paths.

**Decision.** The learned lag fit has no credible claim to the primary role. Its task error gets worse with longer fitting on the far panel aggregate. Even the source-selected early endpoint loses to the bypass applied to those same weights. The bypass loses on the near aggregate. A time permutation can preserve useful stationary information, and similar errors on a permutation do not prove pointwise invariance. Together the comparisons offer little support for a useful signed propagation effect here. A localized correction or a known transferable dynamics class requires its own checks.

Source selection digest `ca8f86fefbc89558295900e708ee2253a4a93c6d1d2850ae72bfc1d21726eb06`. [Summary manifest](probes111/manifest.json) and archive SHA-256 `900338771f5206dfe76d6aa3fe3fb4765937668de558789b2533718e3b001bde`. The raw data, per-request predictions and weights remain on the cluster.
