# H41 • A thermal signal with a remaining acoustic deficit

[Prior decision](DECISION.md) · [Frozen predictions](commitment/archive.json) · [Scored receipt](return.json) · [All tables](TABLES.md) · [Raw comparisons](report/envelopes.csv)

**The registered transfer test failed.** OrderDense.Combined improved
over the strongest practical controls at two Rayleigh numbers under
both budgets, with 8 of 8 positive seed contrasts and positive lower
95% bounds. Both conditions belong to one physical family. The room
result goes the opposite way in every seed. The highest Rayleigh
number is inconclusive. Keeping a single predictor across both
families is promising on average, with no evidence of uniform dominance.

The 384 fits, 772 GPU files and 19,674 forecasts cover 5,760 windows
from 36 rooms and 9,720 from 24 initial states paired across three
Rayleigh numbers. All methods receive 75 common exterior scalars,
none at a target site. Each estimate concerns the future central
4 by 4 **increment**, not the absolute state or a rollout.
These are new rooms and starts in familiar physical families.

## Relative error reduction against panel-specific practical controls

|Panel|300 s|Seeds|32,768 updates|Interpretation|
|---|---:|---:|---:|---|
|Room|−1.76% [−4.89, −0.09]|0/8|−1.61%|Loses both|
|Ra 10⁴|25.58% [22.51, 27.62]|8/8|25.81%|Pass|
|Ra 10⁵|12.63% [10.53, 14.70]|8/8|13.12%|Pass|
|Ra 10⁶|−0.13% [−3.28, 1.56]|2/8|0.59%|No reliable gain|
|Thermal|3.51% [0.81, 5.02]|8/8|4.22%|Pass|
|Half room, half thermal|2.25% [0.12, 3.47]|7/8|2.83%|Fails the seed rule|

Seeds in this table refer to the timed arm. The fixed-step aggregate
wins 8/8 with interval [0.93, 3.80]%. Intervals are pointwise, with
10,000 paired draws over rooms, joint thermal starts and training
seeds. Each draw reselects its rivals. Percentages use a ratio of
weighted normalized risks. An arithmetic mean of the listed gains
would inflate the contribution from the easiest cases.

* Against the 34 same-decision readers the timed aggregate gains
  3.28% [1.83, 4.30], 8/8. Against one common practical alternative,
  Cone.Combined, it gains 4.17% [2.84, 5.38]. Trace and FullAKR.Native
  trail by 91.13% and 82.98% in our metric. These large margins say
  little about the remaining gap to the strongest competitors.
* Counting the new variants, the nominated model trails the
  per-panel envelope by 2.40% [1.82, 3.69] at 300 s and 1.81% at
  fixed steps. The best single alternative across panels,
  OrderHybrid.Combined, is very close under both budgets.
  No variant has been substituted for the nominee.
* The time limit gives OrderDense 64,000 to 67,072 updates, about
  twice the fixed count. The performance pattern persists.
  This weakens a simple undertraining explanation on this range.
  The two checkpoints share a path. There is no claim about longer
  training or equal end-to-end cost. See [training](report/training.csv)
  and [inference](report/inference.csv).

## What to retain

The direct neural field already provides the reported thermal gains.
The analytic front has zero thermal skill with zero fallback.
OrderHybrid.Native and OrderHybrid.Contrast beat the nominee in the
lower regimes. At the strongest convection, OrderDense.NetOnly reaches
33.30% skill against zero versus 31.76% for the nominee. This makes
the interaction between the propagation estimate and the decision
rule a testable failure mode. It does not identify a unique physical law.

In rooms, direct OrderDense has 77.31% skill. The free fitted front
with zero fallback reaches 84.97%, the narrow front plus network
87.47%, and the broad fitted response plus network 90.71%. Thus the
instrument treatment contributes considerably. WindowFree.Combined
still reaches 90.87%. Recovering fine residual phase beyond the fitted
front is a harder target than outperforming Trace.

The probability head ranks wins over zero with AUC 0.771 in rooms
and 0.632 at the highest Ra. At that Ra the top half improves skill
from 31.76% to 38.60%. This is selective prediction relative to zero.
It provides no guarantee of identifiability or superiority to a
strong rival on a given observation.

## Integrity and limits

The independently returned ZIP digest is
`794e2bf7600d0ae309a1902db9e518904f7c4a2d40a3986fe68586166ede1f5c`.
The local audit verified the prediction commitment, scoring and
target hashes, all panel and cost identities and the local scalar
errors. A separate pass over the returned error blocks reproduced
all primary panel and compound gains for eight comparison pools.
See [H42](../trial42/DECISION.md) for the separate real-data challenge
with the very same weights. The two experiments use different test
distributions. Historical H38 versus H41 differences do not estimate
the causal effect of this architecture.
