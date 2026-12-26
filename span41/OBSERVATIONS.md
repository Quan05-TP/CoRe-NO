# When do eight more readings remove ambiguity?

[Plan](PLACEMENT.md) · [Validation](placement_validation.csv) · [Held](placement_held.csv) · [All paired comparisons](placement_pairs.csv) · [Summary code](place_table.py)

**Decision failed.** On the held fold at σ = .001, adaptive selection left 57.18% of the original local response sensitivity, compared with 81.41% for random placement and **56.41% for a single design** based on the pooled training response derivatives. Only three underlying states enter each fold. Widths and sampling intervals give nine repeated views of each. The endpoint describes the linearized simulation near a known scoring state. It does not measure forecast accuracy on unknown real systems.

|Strategy|Validation ratio|Held ratio|Held worst direction ratio|Settings won by Adaptive of 27|
|---|---:|---:|---:|---:|
|Adaptive|0.53991|0.57179|0.58164|—|
|Pooled|0.54009|0.56413|0.57711|11|
|Prior|0.52779|0.57957|0.59122|15|
|Inner|0.84901|0.85429|0.87598|26|
|Spread|0.83728|0.87781|0.87681|25|
|Volume|0.85836|0.88393|0.88209|25|
|ConditionalVolume|0.84290|0.88014|0.87310|25|
|Uniform (100 layouts)|0.76741|0.81411|0.82524|25|
|Spectral|0.53729|0.56930|0.57880|6|
|Oracle (privileged)|0.34677|0.41127|0.39536|0|

Ratios below one are improvements over the first 67 reports. The final eight have unit cost, with an allowance of eight new locations. Under a cap of four new locations Adaptive4 and Pooled4 leave 0.67759 and 0.66508 on the held fold, with 12 wins for Adaptive4. With no new locations there is only one possible set and the ratio is 0.90784. Ground-truth response derivatives for the held observations are restricted to scoring and a privileged greedy design. Oracle is a diagnostic with more information and supplies no certified optimum.

At σ = .001 the relative improvement over Pooled by initial state is −0.58%, −6.67%, +4.66% at Ra 13,000, 140,000, 800,000, respectively. One state per control precludes attributing the differences to Ra alone. At widths 20, 40, 60 the gains are −0.08%, −0.14%, −3.81%. At intervals 6, 15, 30 they are −5.64%, +1.51%, −0.93%. At σ = 0 the Adaptive / Pooled ratios are 0.44444 / 0.42699. At σ = .03 they are 0.67290 / 0.68372 and Prior reaches 0.66980. All strata, both norms and counts, including ties, are in the paired table.

This isolates a useful idea and a remaining obstacle. Planning for the response reduces ambiguity relative to planning for sensor volume. Reweighting local models across eight acquisitions failed to establish consistent incremental value. A natural next check measures realized internal forecast changes after each query and trains against that endpoint. Reproduce the summaries with `python -m span41.place_table` after the procedures in [the plan](PLACEMENT.md).
