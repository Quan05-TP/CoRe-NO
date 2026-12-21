# H10 supplementary allocation diagnostic

This separate experiment asks whether extra exterior stations or a longer
history better use a budget of 75 scalar readings. It leaves every primary
H10 test, model and decision unchanged. It uses the same 256 trajectory
identifiers, so any result is supplementary evidence on those samples.
Only the three source families, the four unlabeled query archives and the
frozen layouts are available to the prediction entry point. No historical
interior measurement is present. The private unmasked data are excluded.
No extra-interior-point upper bound is claimed.

## Fixed geometry and measurement accounting

A station is one pooled exterior cell in the [H10 grid](DATA.md). Time
indices below are relative to the latest observation at zero. Every
forecast covers the same interior response leads +1 and +2.

| Design | Locations | Observed indices | Scalars | Interpretation |
|---|---:|---|---:|---|
| 15x5 | 15 | −4, −3, −2, −1, 0 | 75 | Longer history |
| 25x3 | 25 | −2, −1, 0 | 75 | More locations |
| 15x3 | 15 | −2, −1, 0 | 45 | Common observations |

The two 75-reading designs share the 45 observations of the third design.
The comparison exchanges 30 older readings for 30 additional sites-at-time
readings. Equal scalar counts leave installation effort, latency and the
information supplied by each set different. The 45-reading group measures
the marginal effects of each addition.

Two geometric conditions are fixed before fitting.

* H9 uses the old 15 stations around the center.
* Shift moves (4,4) to (4,5). This is the exact move in the older [wave
  counterexample](../transit/alias.py). The two-phase spatial design rank
  increases from one to two for that specific construction.

To obtain the 25-site supersets, initialize an active set with the union
of both 15-site layouts. Add the exterior site with the largest minimum
squared Euclidean distance from the active set, in row-major order for
ties. Repeat ten times. Append the same ten new stations to each 15-site
layout, then sort rows. This leaves just the same one-site swap between
the two 25-site sets. Both have rank two for the example, so any benefit
of Shift at 25 sites could reflect other geometric changes. Geometry is
fixed independently of all source and target field values.

## Fitting

Each fold fits to 384 source histories and the following two center-patch
responses. The first 24 validation IDs per source family in SHA-256 order
give the same 48 selection examples as the main study. Neither calibration
samples nor query statistics enter selection. Maze reuses the Acoustic fold.
Use the mean of the final observed frame and the RMS about that mean over
the selected values only, floor 1e−8. Undo this per-trajectory transform when
writing predictions. All measurements come from the preassigned sites.

* Ridge uses an intercept and a regularization multiplier in 0.01, 0.1, 1,
  10 times the average diagonal of the centered feature Gram matrix.
* KRR uses the Gaussian kernel on normalized flattened readings, with squared
  bandwidth equal to the median pairwise squared training distance times the
  square of 0.5, 1 or 2. It tests the same four numerical regularization
  multipliers on its unit-diagonal Gram matrix. Each layout has the same
  grid. Both fitted methods choose the first strict minimum on source
  validation, with the main relative objective weighting central change,
  whole change, central field and whole field by 0.4, 0.2, 0.2, 0.2.
* Spectral generalizes the fixed [Physics covariance bank](../candidate/physics.py)
  to arbitrary eligible time-space coordinates. Its 72 laws, temperature and
  shrinkage are unchanged. Restricted likelihood uses the actual number of
  observations minus one. The reference implementation is recovered on H9
  15x5. These laws reflect historical development on the benchmark families.
* Hold repeats the Spectral midpoint. This guarantees a zero change forecast
  on each design. Hold is tabulated as a reference only.

## Analyses

For each of Ridge, KRR and Spectral, compare 25x3 to 15x5 in each geometry.
Compare both to 15x3 and compare Shift to H9 at each fixed allocation. This
gives nine design contrasts per predictor. The main descriptive quantity is
the mean trajectory RMSE for the signed change between leads +1 and +2 at
the central 4×4 cells. Also tabulate whole 10×10 changes, center and whole
field RMSE, and center pooled MSE skill against zero change. Positive gains
indicate lower RMSE than the named control. Retain all arms and layouts.
Do not select winners using target results.

Use 10,000 shared-index paired bootstrap draws with the [H10 implementation](stats.py).
Report both trajectory and physical-block 95% intervals. The RB panel has
18 conditions. Other panels use trajectory blocks. To reuse the main
implementation deterministic vectors are broadcast along a dummy training
axis. No training replicates are claimed. All summaries omit seed wins and
stability flags. Equal physical family weights give each acoustic panel
one sixth and each other panel one third. Equal panel weights are a
sensitivity analysis. There is no simultaneous coverage claim across these
exploratory comparisons. The output has 96 aggregate error rows, 6,144
paired trajectory records, 432 contrasts, and 216 macro summaries.

## Execution and independent checks

Run from the checkout root, with a separate supplement output directory.
The two commands below generate synthetic tests and predictions only.
The prediction command fixes one CPU thread and records a protocol hash
before fitting. Save its final allocation seal digest independently of ROOT.

~~~sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B -m unittest observatory.test_allocation
python -Bu -m observatory.allocation ROOT
~~~

Only after the complete main report exists, run the scoring command with
the recorded allocation seal digest. Supply the main digest independently
when available. Without that argument, the scorer uses MAIN_REPORT/seal.pin
if present, otherwise the digest in its completed audit.

~~~sh
python -Bu -m observatory.allocation_score ROOT MAIN_REPORT NEW_REPORT ALLOCATION_DIGEST --main-pin MAIN_DIGEST
~~~

Before opening response files, the scorer verifies the main report audit,
its 655-entry seal, all exported checksums, scoring code and table counts.
It then checks the separate allocation digest, all 26 sealed artifacts,
the protocol, the source-only choices and agreement on input hashes with
the main seal. Label files and their ordering are verified independently
against the frozen H10 data index. The supplementary predictions and results
never replace files in the main report.
