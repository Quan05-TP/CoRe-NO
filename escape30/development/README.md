# Development stress test after the H30 freeze

These numbers **do not use any blind H29/H30 outcomes**. They do not
select or change either registered forecast. Results are exploratory.
[Run](../localcheck.py) on a CUDA laptop with the pre-existing H26
source archive and an empty output directory. Use the following commands
from the repository root with local paths substituted for the variables.

```sh
python -Bm escape30.localcheck "$archive" "$dir"
python -Bm escape30.localread "$dir" escape30/development
python -Bm escape30.localgeometry "$dir" escape30/development
python -Bm escape30.test_coordinates
```

There are 240 new heterogeneous scalar wave media × two apertures ×
two cutoffs (960 windows). The simulator integrates with finite
differences, using the same *family* of band-limited pulses as the
inference prior. The 2,048 thermal initial states each have four
matched settings of the observation clock and buoyancy, at two grid
sizes across the collection (8,192 windows). These use the same solver
family as the expanded training distribution, with new random states
and burn-in lengths. Numerical states at 80 × 64 were not used in the
small training set. Neither constitutes a new external physical system.
No medium label, PDE parameter or window label is supplied to the model.

Each network had the same 8,192 updates, batch 20, three paired seeds
and a common 7,424-item transfer library. DynamicCouple has 5,688,774
parameters and SymWide 5,153,478. Wall times differ. These are smaller
experiments than the registered matched-step and time-capped comparisons.
The first two tables have 10,000 unadjusted paired resamples over
initial conditions and seeds. With just three seeds, intervals are
descriptive. Columns are 100 times one minus a ratio of means of
per-window spatial RMSE on the final, signed, deep 4 × 4 change.
Zero change is the reference for the first table. Positive is better.

|Panel|Full|NoNet|Network alone|Local comparator|Comparator|
|---|---:|---:|---:|---:|---|
|Sound|55.16|55.11|13.83|56.16|Ray|
|120 cells|69.24|69.16|22.80|70.69|Ray|
|200 cells|36.95|36.93|2.21|37.36|Ray|
|Heat|0.58|0.03|−7.03|2.59|NoDrift|
|64 × 48|0.60|0.15|−7.94|2.47|NoDrift|
|80 × 64|0.56|−0.07|−6.22|2.69|NoDrift|

|Paired loss reduction against specified comparator|Estimate|95% interval|
|---|---:|---:|
|Sound, full vs zero change|55.16|50.77 to 59.48|
|Sound, Ray vs Before|20.43|15.94 to 24.84|
|Sound, full vs Ray|−2.27|−4.02 to −0.73|
|Sound, full vs NoNet|0.11|−0.02 to 0.24|
|Heat, full vs zero change|0.58|−0.24 to 1.41|
|Heat, full vs NoNet|0.55|0.39 to 0.72|
|Heat, full vs NoDrift|−2.06|−2.79 to −1.36|
|Heat, full vs Direct|6.19|5.03 to 7.38|

The single refined path fit explains most of the sound result. Reversing
its continuation changes full skill to −44.85. At the widest passband
the full score falls to 31.31 and the network alone to −5.01. Higher
frequencies and a wider spatial aperture are still difficult. On heat
the full method fails to establish a positive effect relative to zero
change. Removing the combined drift logic improves both grids. That
ablation changes both representation and prediction. It does not
identify a single bad coefficient.

## What can a rescaling fix?

Let v be a predicted change, m=‖y‖, n=‖v‖ and d=⟨v,y⟩/n for n>0
(else d=0). For this sample a nonzero update improves on zero exactly
when n<2d. The average improvement decomposes **exactly** into benefits
on such events minus cost at d≤0 and cost at 0<2d<n. Divide all three
totals by the sum of m. Values below average the seeds, in percentage
points. Rounding can affect the last digit.

|Panel and rule|Benefit|Wrong direction cost|Excess magnitude cost|Skill|One scale on other split|Best per-case positive scale|
|---|---:|---:|---:|---:|---:|---:|
|Sound, full|59.31|3.18|0.96|55.16|55.21|64.01|
|Sound, Ray|60.50|3.36|0.98|56.16|56.15|64.80|
|Heat, network|7.50|9.36|5.17|−7.03|2.80|10.55|
|Heat, full|3.28|2.18|0.52|0.58|1.14|6.33|
|Heat, NoDrift|3.87|1.06|0.23|2.59|2.53|7.67|

Both columns on the right are **diagnostics using development labels**.
For one scale fit a nonnegative coefficient up to 4 on one heat grid
or one parity of independent media and apply to the other. The final
column takes the impossible oracle step d₊ on each predicted unit
direction, residual √(m²−d₊²). A signed oracle is also in the CSV.
Neither is an admissible test forecast. A one-factor shrinkage around
0.32–0.36 recovers some direct thermal network skill. The full model
already shrinks aggressively and issues nonzero actions on about 63%
of thermal windows, losing part of the useful directional signal.
The sound gap is largely unchanged by global rescaling.

[Predictions](local_prediction.csv) · [Paired contrasts](local_paired.csv) ·
[Geometry](local_geometry.csv) · [Distance and robustness proof](../THEORY.md)
