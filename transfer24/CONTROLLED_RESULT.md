# Can the response to a controlled pulse be recovered?

[Registration](TRIAL.md), [prediction receipt](PULSE_PREDICTIONS_SHA256.txt),
[paired results](results/response/test.csv), [fine-grained comparison](results/response/skill.csv),
[costs](results/response/cost.csv). The nominated model is Front.
All 224 training runs and all four forecast files passed validation.
Each condition uses eight seeds and 256 new simulated starts. The
four evaluations below are **dependent**. This experiment tests
interventions in a known family and has no public archive outcomes.

## Main comparison

Percentage decrease of signed response MSE relative to zero using
reflections. Parentheses enclose paired bootstrap 95% intervals.
The gap is a difference in percentage points against the strongest
alternative, selected afresh for each draw. The final column counts
seeds that beat every alternative on their own matched seed.

|Layout and budget|Front|Against|Gap|Wins / 8|
|---|---:|---|---:|---:|
|Long 8192 steps|9.27 (6.06, 12.02)|Flat|+0.20 (−0.62, +0.45)|2|
|Long 82 s|9.22 (6.05, 11.95)|Flat|+0.09 (−0.67, +0.39)|1|
|Short 8192 steps|7.62 (2.52, 11.75)|Balanced|−0.78 (−2.58, −0.01)|0|
|Short 82 s|7.62 (2.60, 11.76)|Balanced|−0.70 (−2.54, −0.02)|0|

The absolute improvement over **zero** is positive for 8/8 seeds on
all four comparisons, including each scale interaction. Timed
interaction gains are 6.65 and 7.13 points, trailing Balanced by
0.37 and 1.14 points. Timed ordinary center RMSE gains are 9.35 and
10.94 points. Their gaps against the strongest controls are +0.09
(−0.38, +0.22) and +0.08 (−0.51, +0.32). No stable superiority under
[the planned decision](TRIAL.md). The original untargeted study had
negative signed skill, but cohort, training and resolution changed.
The valid comparisons are on the new paired samples. For example,
Direct, Anchor and Flat achieve 7.61, 8.33 and 9.13 on the timed
long response and 2.52, 2.70 and 7.45 on the timed short one.

## What went wrong?

This section is exploratory. Let $c$ be the cosine between the
concatenated forecast and response vectors and $r$ the ratio of their
norms, aggregated over blocks and seeds. Improvement is exactly
$2cr-r^2=c^2-(r-c)^2$. The best common nonnegative amplitude could
attain $c^2$ where $c$ is positive. Computing that amplitude on these
data is **not** a legitimate forecast. The [decomposition](results/response/geometry.csv)
checks the identity at each lag, grid and width.

|Timed comparison|Cosine|Norm ratio|Gain|Loss from scale, points|
|---|---:|---:|---:|---:|
|Long Front|.305|.278|9.22|.07|
|Long Flat|.305|.265|9.13|.16|
|Short Front|.309|.447|7.62|1.92|
|Short Balanced|.310|.424|8.32|1.30|
|Short Front lag 3|.316|.538|5.08|4.92|
|Short Front lag 7|.323|.319|10.43|.002|

About 0.62 of the short-layout deficit of 0.70 points is explained
by the estimated amplitude term. A constant gain cannot repair both
lags at once. The short array has an early excess, even though it
appears better aligned than the long one. This motivates learning
a response to *observable history* rather than using the unknown
intervention age. Low alignment still accounts for most of the large
remaining squared error. Stable performance cannot be inferred from
a post-hoc rescaling.

## Reproduction

Training simulations, development, exploration and reserve generation
took 2301, 303, 265 and 1180 process seconds. Actual training including
overshoot took 18627 process seconds across 224 fits, producing both
checkpoints in a single run per fit. Timed eligible checkpoints cost
79.31 to 81.98 s and fixed-update endpoints 53.22 to 84.11 s.
Both forecast views together took 52.8 seconds of timed inference
excluding verification and disk work. These are CPU seconds, not A800
timings. All 19800 fine-grained entries, 96 tests and 480 cost entries
were replayed locally. The compact output contains all clustered losses
needed to replay the tests and aggregate scale diagnostics without raw
response fields.

~~~sh
python -Bm transfer24.seal_response OUT edc7806b1ecf914c6b83ff6fa51db9dbcaff464aa477dcf3e153aabec32fbe58
python -Bm transfer24.score_response OUT 17127104b3d803444cac51493b57afd95440acd8499f5ad6beab08cedbc6e113 FRESH_RESULTS
python -Bm transfer24.score_response replay FRESH_RESULTS
python -Bm transfer24.analysis_response FRESH_RESULTS compact
python -Bm transfer24.analysis_response transfer24/results/response
~~~

The first two commands refer to this run. A retraining with different
timings needs fresh weight and prediction receipts.
