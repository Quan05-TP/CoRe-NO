# Separating the distance effect from a change of resolution

We use the six already studied simulation chains in [H29 Roll](../../inverse29/RESERVE.md).
No new reserved responses enter this analysis. At each of 96 disjoint
seven-frame windows, verify all seven original temperature volume
checksums. At the original center and original width, the regenerated
333 readings and 160 hidden increments agree exactly with the H29 files,
including the order of the planes. Each run contributes 16 windows,
eight cyclic translations and two cuts per orientation. Treat these
256 views as one group, even when they have no cells in common.

The response is the signed temperature increment from +1 to +2 on the
center four by four. Skill is 100 times one minus the ratio of mean
per-window RMS error to the corresponding zero-change error. Positive
values favor reconstruction. The fitted method here is a diagnostic
linear regression. For each width, orientation and placement fit ridge
regression on the **five other runs**. Use centered measured levels and
one-step increments standardized by the RMS of each block. Regress the
target in units of the RMS measured increment and restore units at
inference. The model gets in-domain labels unavailable to transfer
methods. No row in the tables constitutes a zero-shot comparison.

## Change only the separation

Move all 75 readings with their own flank perpendicularly in or out by
the given offset. The clock, tangential spacing, sampling resolution,
center, target, normalization and training folds do not change.
Negative offsets allow measurements inside the original missing
region and therefore are excluded from practical performance claims.
The central four by four is always hidden. Table uses penalty 1 in
the mean square objective. See [all penalties and runs](distance.csv)
and [code](../distance.py). Width describes horizontal coverage in the
64 by 64 periodic plane. Vertical sections span the full plate separation.

|Section and width|−3|−2|−1|Original|+1|+2|+3|
|---|---:|---:|---:|---:|---:|---:|---:|
|Horizontal 64|3.17|−0.62|−1.08|−1.11|−1.02|−1.14|−1.29|
|Horizontal 48|5.54|0.46|−0.75|−1.18|−1.51|−1.44|−1.17|
|Horizontal 32|10.01|3.64|0.61|−0.83|−1.13|−1.20|−1.54|
|Horizontal 20|12.88|8.41|4.32|1.49|−0.17|−1.05|−1.35|
|Vertical 64|14.17|10.47|7.03|2.91|0.55|0.20|−0.32|
|Vertical 48|14.71|11.41|7.32|3.00|0.34|−0.05|−0.42|
|Vertical 32|15.04|12.32|7.99|2.70|−0.36|−0.54|−0.47|
|Vertical 20|15.58|13.33|9.45|4.00|0.20|−0.31|−0.23|

At full width, moving three cells closer helps all six runs in both
orientations. For the horizontal view the run-wise gains range from
3.54 to 5.16 points. Yet moving only two cells closer leaves all six
below zero. At full width the cosine between the flattened observed
target and prediction changes from 0.022 to 0.253 with the closest
placement. Thus simple post-hoc rescaling is unlikely to resolve the
loss of directional information in this particular estimator.

## Change coverage or the input set

[Other controls](contrast.csv) change the observed width at fixed
20 by 20 projection, or allow extra readings. A narrower crop changes
resolution, support of the target and physical distance simultaneously.
At original placement, shrinking the horizontal view from 64 to 20
raises the number of positive runs from zero to five of six. Using all
333 eligible values instead gives −2.72 and +0.99 at those two widths,
again for penalty 1. This measures finite-sample estimation error and
regularization as well as signal. A superset of readings cannot make
optimal population risk worse since a reader can ignore them.

Even copying the last observed interior increment, an inadmissible
persistence control, gives −25.12 on the full horizontal view. The
task includes temporal evolution as well as continuation across space.
These results do not prove that the deep response is unidentifiable.
For a different kind of evidence see the [adversarial pairs](../../resolve31/development/PAIR_RESULTS.md).
