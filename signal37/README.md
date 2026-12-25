# Exterior lag coverage and predictive value

These are development studies. The H31 prediction run and H36 run
are separate, already frozen, and were in progress during this work.
No H31 or H36 assessment values enter any fit or decision here.

**Finding.** A layout can identify all second moments needed for the
best Gaussian forecast from a shared pilot in an ideal replica
experiment, yet give worse single-window reconstructions. A design
that helps the distant pulse can also hurt convection. Retain the
distinction between identifying a statistical law, estimating it from
data, and selecting a useful action from one realization.

## 1. Where the earlier predictions lose accuracy

[Historical diagnostic](historical.py) · [all measurements](bounds.csv)
· [original methods and settings](../frontier36/MECHANISM.md).

Use the released H29 and H30 cases, including 4,254 windows. The
estimate here uses one exploratory fit per model and a small simulation
bank. For nonzero y,p let u be their signed cosine. The minimum
possible spatial RMSE at any nonnegative multiple of p is
‖y‖rms √(1 − max(0,u)²). Allowing the sign to change removes the max.
Set u to zero on a zero vector. Average errors before dividing by the
mean norm of y. These are unattainable diagnostics computed using the
answer separately on every window. They only bound rescalings of that
direction. A different response or an algorithm predicting several
directions is outside this bound.

|Chart.Margin|Measured skill %|Mean cosine|Best nonnegative scale %|Best signed scale %|
|---|---:|---:|---:|---:|
|DevitoOut|50.65|.875|57.59|57.61|
|RollH|−.25|.015|2.91|5.88|
|RollV|11.05|.424|24.45|25.63|
|H30Mantle1|−2.86|−.056|3.04|8.90|
|H30Mantle2|−5.96|.036|3.55|5.05|
|H30AFiD|−.34|.114|4.76|5.91|
|H30Cube|5.32|.162|14.83|18.37|

Even an answer-dependent positive scalar has little headroom on four
of these thermal panels measured relative to zero change. Reject the
hypothesis that simple confidence rescaling is sufficient. This is
not a bound on those datasets or on another model. Horizontal and
vertical sections share convection runs.

## 2. A response-specific identifiability test

[Proof and example](IDENTIFICATION.md) · [graph and explicit witness](identify.py)
· [risk-aware designs](optimal.py) · [numerical check](analytic.csv).

Run 32 random positive spectral laws at four sufficient schedules.
Reconstruct the conditional linear operator and residual covariance
from the 75 by 75 exterior covariance alone. Compare to direct dense
conditioning involving the hidden cells. The worst absolute entry
errors in the 128 checks were below 2.4e−15 and 2.1e−15 respectively.
These are population checks under the stated stationary model.

[Replica estimates](replicas.csv) use calibration histories and separate
evaluation trajectories from the [H32 simulations](../aperture32/study.py).
For a lag, pool the matching entries of the sample covariance, centered
by exterior address. Level uses the 16 pilot coordinates. Difference
uses eight pilot increments and subtracts the two lag estimates.
Paired estimates correlations of increments directly, which requires
consecutive readings at **both** ends. Fill missing lag coefficients
with zero in these diagnostic estimates. For a missing component such
a fill is an assumption. The resulting covariance can be indefinite.
The negative column counts negative eigenvalues of the naïve residual
matrix. Oracle rows are supervised linear controls using simulator
calibration outcomes. They are neither optimal nor admissible in the
unlabeled setting. The supplied ridge is relative to the mean
predictor variance. No per-system choice is deployed.

At ridge .2 and the full calibration set, risk25 Difference has
−13.33 and −33.01 skill on Layer and Gauss. Paired gives −.34 and
−1.80 while supervised all-input linear regression gives 2.36 and
.69. The factors changed include mesh, dynamics, spatial
nonstationarity, estimator variance, and the fraction of station pairs
with consecutive readings. Cal and Check are not identical in law.
These numbers alone do not isolate one cause. Multiple translated
views share an origin. The replica experiment supplies many exterior
records per model. Keep its results separate from one-record tests.

## 3. What helps with only one query?

[Development fits](regress.csv) · [designs](designs.json) ·
[station bounds](stations.json) · [increments](increments.json) ·
[controls](../aperture32/development/PILOT.md).

Use the same 2,679,600-parameter reader for 21 schedules at three
seeds, 63 fits in total. The training sampler is checked to have one
digest per seed. Each update takes 24 quartets per family. Compare
4,096 updates and the last eligible 256-step checkpoint within 14
training seconds on the laptop. Each run forecasts independently
from its 75 inputs. Only the number of readings, pilot and admissible
pool are fixed across layouts. Positions and information cost differ.
The two tables give averages over three seeds and every historical
panel. They are exploratory, with no post-selection intervals.

|Steps|Positions|Layer|Gauss|Periodic|In|Out|H|V|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|fixed|20|16.06|17.41|−.09|48.25|51.97|−1.08|7.69|
|cover20|20|11.37|15.09|−.95|47.92|48.06|−1.35|2.24|
|risk25|25|11.55|12.64|−.32|47.63|46.91|−2.07|2.12|
|Tracks|22|18.03|19.96|1.37|51.25|50.73|−.66|6.33|
|dRepeat|37|12.36|16.28|−2.19|52.85|58.13|−1.27|3.19|

|Time|Layer|Gauss|Periodic|In|Out|H|V|
|---|---:|---:|---:|---:|---:|---:|---:|
|fixed|15.01|16.57|−.83|46.52|47.92|−1.19|7.65|
|risk25|11.20|12.57|−.38|44.58|42.78|−1.77|2.54|
|Tracks|17.89|19.39|.82|49.22|47.57|−.71|6.37|
|dRepeat|12.39|16.02|−2.23|50.31|54.69|−1.24|3.82|

The fixed geometry has no exact cross lag under unrestricted
stationarity, but good results on some learned priors. The new rank
therefore certifies a structural question. It is **unsuitable as a
standalone acquisition objective** in these single-query simulations.

## Reproduction

Use the H32 study directory described in [aperture32](../aperture32/README.md),
including its two layout inventories and released H29 history. Use the
same Python packages plus Numba. Run from research423.

```sh
python -m signal37.study /path/to/study32 /path/to/new-output --search --fits
```

Omit both flags to check the graphs, analytic reconstruction and replica
estimates only. The search checks identical coordinates against four
frozen files before testing. The schedule keys risk30 and risk68 give
upper limits on sites, with 28 and 32 sites actually retained. Rebuild
the historical projection diagnostic with the prepared folder from
[prepare_pilot](../frontier36/prepare_pilot.py) and the one-seed fits
described above, then call historical.run with the four study
directories in order 35, 34, 33, 32, the released H30 root, the H36
development directory, a fresh prediction cache and a CSV destination.
No new evaluation histories or labels are required. GPU clocks and
finite precision depend on hardware.
