# Path | Do signed spatial corrections transfer?

[Data commitment](PATH.md) · [Method](PATH_METHOD.md) · [Run guide](PATH_RUN.md) · [Full decision](report/path/decision.json) · [Sealed forecasts](report/path/proof/sealed.json)

**The cohort was eligible and the joint test failed.** FieldStep improved on Trace, adaptive kernel regression and the prelisted external and kernel reference group under both budgets. It failed against the full pool. CrossGain did not show reliable benefits over Even or frequency-matched selection. The new directional model is competitive at short distance. The deep spatial signal in Maze and Plume is still largely missing.

### Data and budgets

All 313 records and 8,736 windows per distance passed the specified row, initial-frame and block checks against the available history. Thermal refinement discrepancies were at most 0.379%. These are new records in previously studied physical families. The 100 acoustic episodes and 20 public smoke files are the public primary clusters. The 24 controlled thermal parameter pairs share a simulation family with training. The five additional viscoelastic files are descriptive. The internal ledger links [split](report/path/proof/manifest.json), [orders](report/path/proof/locked.json), [predictions](report/path/proof/sealed.json) and [training](report/path/proof/costs.csv). The 352 reader fits include 288 reused checkpoints on identical seeds, data and ordering. Each of the 24 learned policies was fitted for both reader clocks on eight seeds, giving 384 policy fits. All 2,872 forecast files passed validation.

### Where FieldStep ranks

Use identical CrossGain purchases for all 58 readers. The score is summed centered RMS loss relative to a flat response in each panel, averaged across seeds. Lower is better. The first three panels have equal weight in the macro. Each entry includes score, rank and strongest alternative at gap 14.

| Panel | 78 A800 seconds | 16,384 updates |
| --- | --- | --- |
| Maze | 1.00437 · 19 · Zero | 1.00428 · 20 · Zero |
| Plume | 0.99890 · 42 · Short | 0.99865 · 26 · Short |
| Rolls | 0.92067 · 11 · NoIterate | 0.93216 · 5 · NoIterate |
| Elastic, descriptive | 0.17698 · 9 · SelfScale | 0.18789 · 6 · NoSkips |
| Macro | 0.97465 · 4 · FixedPoint | 0.97837 · 7 · FixedPoint |
| Public primary | 1.00163 · 20 · KernelGraph | 1.00147 · 18 · KernelGraph |
| Four families | 0.77523 · 6 · FixedPoint | 0.78075 · 4 · NoSkips |

At gap 4 the shared macro ranks were 2 and 1. At gap 8 they were 2 and 2. Pooled over distances the ranks were 3 and 1. The fixed-update pooled gap to NoSpread was just 0.000067% and cannot support a superiority claim. These secondary views do not replace the distance-14 gate. [All shared rankings](report/path/shared.csv)

Relative reductions in macro error, in percent. Each bracket is a paired 95% percentile interval over 10,000 draws. The per-panel envelope can switch comparator across panels and resamples. Individual contrasts do not adjust for multiple testing.

| Reference | Time | Fixed updates |
| --- | ---: | ---: |
| Trace | +3.590 [2.470, 4.972] | +3.763 [2.609, 5.111] |
| AKR | +1.728 [1.161, 2.377] | +1.394 [0.894, 1.946] |
| DeepONet | +1.161 [0.875, 1.502] | +0.836 [0.561, 1.144] |
| Best external or kernel method per panel | +0.557 [0.294, 0.815] | +0.372 [0.110, 0.635] |
| SelfScale | +0.213 [0.008, 0.428] | +0.432 [0.247, 0.638] |
| PlainVector | +0.537 [0.346, 0.758] | +0.428 [0.247, 0.631] |
| NoSignFit | +0.224 [0.074, 0.390] | +0.134 [−0.026, 0.287] |
| ScalarOnly | +0.062 [−0.118, 0.236] | +0.110 [−0.026, 0.257] |
| Census | +0.049 [−0.156, 0.252] | −0.021 [−0.206, 0.184] |
| All previous readers, best per panel | −0.373 [−0.638, −0.205] | −0.142 [−0.396, −0.024] |
| All 57 alternatives, best per panel | −0.418 [−0.669, −0.263] | −0.295 [−0.472, −0.194] |
| All 57, fixed Even purchases | −0.395 [−0.770, −0.232] | −0.345 [−0.579, −0.224] |

[Time comparisons](report/path/time/gap14/comparisons.csv) · [Update comparisons](report/path/fixed/gap14/comparisons.csv)

Against the best of 57 by panel the primary model won 0/8 seeds on each clock. It also lost against the strongest prior reader per panel, excluding the new ablations. Relative to Census on the very same input, the direction of the macro change flips with the training clock. Under equal time it improves on Rolls by 0.566% and loses by 0.288% on Maze and 0.094% on Plume. The results support the value of training a correction relative to the uncorrected reader. They do not establish that the learned spatial directions, three iterations or the auxiliary sign loss are all needed. Removing iteration altogether gives the best Rolls score.


### Geometry after revealing the answers

[Audit design](PATH_AUDIT.md) · [Replay](report/path/audit/span.csv) · [Decomposition](report/path/audit/scores.csv)

| Primary error term | Time | Fixed updates |
| --- | ---: | ---: |
| Residual outside the signed span | 0.630459 | 0.656189 |
| Cost of restricting to the convex hull | 0.266070 | 0.247617 |
| Cost of picking within the hull | 0.078116 | 0.074560 |
| Actual error | 0.974645 | 0.978366 |

All costs are normalized by the same target sum in each panel. With full knowledge of the target, the best point on the initial signed line would give 0.78925 and 0.79198. Expanding that opportunity to the trained span reduces residual norm, while imposing the actual convex constraints raises it to 0.89653 and 0.90381. The span has almost four dimensions. Extra directions alone can improve an oracle by chance. Neither projection is available to the learner. The observed gain over the starting point of these same fitted models is only 0.00335 and 0.00274. The descent guarantee for the network's predicted objective does not guarantee descent on a new physical system.

The time-budget gap-14 cosine for the two lowest nonconstant modes is 0.028 for Maze, 0.076 for Plume and 0.367 for Rolls. Restricting to the quarter with lowest predicted risk gives errors 1.021, 0.998 and 0.837. On Maze the risk rank correlation is −0.152. This ranking is unsafe for declaring that previously unseen responses are recoverable. [Geometry](report/path/geometry.csv) · [Coverage](report/path/coverage.csv)

### Measurement choice

Freeze FieldStep. Among the 45 available policies CrossGain ranks 22 and 13. It is behind the best alternative per panel by 0.270% and 0.207%, with no seed wins. Against Even its gains are 0.043% [−0.166, 0.255] and 0.062% [−0.139, 0.260]. Against matched frequencies they are 0.023% [−0.106, 0.156] and 0.089% [−0.041, 0.238]. The gain beyond choosing a good fixed layout remains uncertain.

[Full purchase effects](report/path/audit/values.csv). In absolute normalized units the conditional matching contributions are 0.000224 and 0.000866. Changes from acquisition frequencies alone give 0.000192 and −0.000265. Knowing all hidden answers would permit gains of 0.05754 and 0.05239 over Even. This hindsight gap combines lack of information and errors in the learned pilot policy. It is not a forecast of potential real-world improvement. The public primary mean error above one on both clocks limits the claims more directly than the global rank.
