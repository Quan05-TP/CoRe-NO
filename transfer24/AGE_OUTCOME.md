# Predictability weighting after thermal impulses

**Result.** Zero of four stable wins for Learn. The
[registration](AGE.md), [training receipt](AGE_WEIGHTS_SHA256.txt),
[forecast receipt](AGE_FORECAST_SHA256.txt) and [primary decision table](results/age/main.csv)
cover all 512 held-out simulation blocks. Every score in the table is
percentage reduction in mean squared signed-response error versus a
zero change in the response to the pulse. Ordinary accuracy is a
different endpoint. A positive gap would favor Learn.

|Layout|Budget|Learn|Best other single reader|Gap [95%] in points|Seeds ahead|
|---|---|---:|---|---:|---:|
|Long|8,192 updates|6.078|Simple 6.255|−0.177 [−0.534, 0.024]|1/8|
|Long|96 CPU s|6.083|Diagonal 6.236|−0.152 [−0.511, 0.022]|2/8|
|Short|8,192 updates|5.946|Balanced 6.235|−0.290 [−0.901, −0.017]|0/8|
|Short|96 CPU s|5.966|Balanced 6.367|−0.401 [−1.066, −0.064]|0/8|

The 10,000 paired bootstrap draws retain meshes, lags, signs and widths
within a block. Each draw reselects the maximum over all 11 competitors.
This is a stringent success test. Re-selection favors the envelope.
In particular the short timed comparison against **fixed** Balanced
has a simultaneous interval [−1.079, 0.277]. The [pairwise
analysis](results/age/comparisons.csv) does not resolve that difference.

## Mechanism

At the timed cap, signed skill on Long fell from 12.01 to 3.23 points
from lag 3 to lag 7. The cosine between the response vectors fell
from .347 to .180, while the predicted to true norm ratio fell from
.334 to .184. At lag 7, changing a global amplitude alone has little
room to help. For a given direction with positive cosine c, optimizing
the scalar multiplier gives at most 100 c² points on that vector. The
pooled values in [the slice table](results/age/slices.csv) average
these diagnostics over seeds. Squaring their mean is illustrative,
not a bound on the mean of squares. Ordinary RMSE skill was 9.28 and
9.15 points at these two lags, almost unchanged.

On Short the corresponding signed scores were 10.99 and 3.55, cosines
.374 and .190, norm ratios .547 and .212. At the earlier lag the model
also overstates the amplitude along its predicted direction. In
aggregate, Learn improved ordinary RMSE reduction from Balanced's
10.24 to 10.75 while losing on the signed outcome and slipping from
6.90 to 6.77 on the difference of the two widths. A geometry-wide
predictability weight does not establish that the evidence in an
individual trajectory supports a particular distant response.

## Audit

[Charges](results/age/charges.csv) report 8,192 updates per fixed fit.
At equal CPU time the last eligible checkpoints cost 92.33–95.90 seconds.
The clock includes metric construction and internal checkpoint assessments.
The same trajectory of optimization can continue to determine the
second budget. A later checkpoint never replaces an earlier eligible
one. Concurrent workloads changed throughput during the trial. After
local memory pressure, the worker scheduling priority was restored
from below normal to normal. Final short batches had fewer concurrent
workers. The fixed-update view protects against this source of variation.
[Individual seed results](results/age/seeds.csv) retain earlier methods
and expensive combined readers separately. Neither the internal
simulation nor repeated seeds establish transfer to real convection.

The four NPZs in [results/age](results/age) contain per-block signed
sums after pooling the two ages and grids, indexed by seed and reader.
Run [age_score.bootstrap](age_score.py) on the blocks to repeat the
registered primary inference.
