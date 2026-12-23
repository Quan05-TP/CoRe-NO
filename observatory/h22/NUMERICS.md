# Numerical preflight and scoring receipts

[Full synthetic example](tests_scoring.py) creates all 1,231 rows with
random fields in a fresh temporary directory. No paths to any of the
actual responses are accepted. It tests every permutation, the cut at
six increments, all seven cluster shapes, both timing budgets,
three information designs, the expanded comparison, the core 19 tabulations and seven further tables on perturbations and paired ambiguity,
replay, and rejection of a wrong or tampered receipt. It uses 32
resamples and two nominal seeds for speed. Synthetic outcomes are
manufactured precisely to win the timed contest and fail the fixed-step
one. The test also forces both static layouts to be worse than a
routed prediction. The first version used a constant error distribution
over layouts and did **not** guarantee this property. The initial
expanded failure was correct. No synthetic value is a benchmark score.

### A strict identity on Hold

A zero prediction has the same RMSE as the target vector norm. The
array of center targets produced by integer column indexing in NumPy
is column contiguous. Subtracting it from a stack of zero predictions
normally makes row-contiguous arrays. The resulting float64 reduction
may differ in the last bit. The synthetic test failed at 1,536 of 14,772
entries, with maximum absolute difference 4.45e−16 or smaller.
[The tournament](tournament.py) explicitly makes the target array row contiguous before the reduction.
The bitwise Hold check stays in force.

H21 shares that code pattern and was already in progress when this
was identified. The [H21 scoring entry point](h21_contiguous.py)
leaves the original source tree, predictions, unblinding gate, exact
Hold assertion and every scorer function intact. The only adjustment
is to pass a row-contiguous **copy of identical values** to gather.
This change is published in advance of the H21 prediction receipt.
Use this command for the first tournament invocation. Keep the original
[replay and auxiliary commands](../h21/SCORING.md).

~~~sh
python -Bm observatory.h22.h21_contiguous
python -Bm observatory.h22.h21_contiguous TRIAL PIN OUT WORK
python -Bm observatory.h21.tournament replay OUT
python -Bm observatory.h22.tests_scoring
~~~

### Precision when the error is small

At near-perfect predictions, evaluating the squared orthogonal
residual as a difference of two large squares can lose precision.
The synthetic diagnostic exposed an absolute difference of 3.86e−15.
H22 [direction diagnostics](direction.py) evaluate the residual vector
directly, then take its norm and check the same decomposition to the
original tolerance. This only concerns post-hoc attribution.
