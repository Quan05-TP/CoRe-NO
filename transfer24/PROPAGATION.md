# What helped extrapolation on simulations?

Development only, before fitting on any new archive. The
[contract](ARCHIVES.md) bars conditioning on other test samples.
We deliberately include negative results. The percentages from
different rows are **not** estimates of performance on the new archives.

## Transport

The two-resolution [Boussinesq surrogate](plates.py) uses smooth
random initial states, an odd vertical extension and a projection
towards no slip. Each training fold comprises 1,792 independent
starts at two resolutions. Train on random translations, time anchors,
horizontal reflections and flips of height with inverted buoyancy.
Report 384 fixed windows from 96 held-out simulated starts. The two
layouts share the same simulations, but never exchange readings.
None of these augmentations is applied across public trajectories.

The preprocessing comparison uses three hidden layers, width 128,
batch 128, one trial seed 14387. Entries are **percentage reduction
in mean per-window center RMSE versus zero change**. Left entry is
at exactly 2,048 updates. Right entry is selected by the same
simulated development score before 19 single-thread process seconds,
including creation and evaluation. This is an optimistic screening
measure. The number of iterations to that cap varied across methods.

|Input|Long at 2,048|Long by time|Short at 2,048|Short by time|
|---|---:|---:|---:|---:|
|Demeaned trace|12.99|17.57|14.61|20.00|
|Plus differences|14.99|18.03|16.75|22.27|
|Balanced differences|13.70|17.93|16.59|22.24|
|Spatial supplement|12.67|18.22|16.01|21.70|
|Temporal supplement|15.07|18.27|17.15|22.05|

For the second comparison every input uses the same measured trace
plus differences. Increase the width to 160, dense output to 4 times
by 4 horizontal positions by 10 depths, and time cap to 30 seconds.
Use an additional weight .32 on the entire strip beyond the center
objective. A single carrier has an inferred drift field and local
innovation. Its derivative and curvature act on one time slice at a
time. Predict four consecutive **increments** ending at times
−1, 0, 1, 2. Q measures the power-weighted cosine of the *relative*
quarter-frequency phase change from the first to fifth cell along
the inward direction. For a four-sample time series this is a projection,
not a resolved estimate of a physical frequency. No nonexistent
trajectory is assigned to the center-only model.

|Decoder|Long at 2,048|Long by time|Long Q|Short at 2,048|Short by time|Short Q|
|---|---:|---:|---:|---:|---:|---:|
|Direct|14.56|18.21|–|16.48|21.17|–|
|Joint|14.58|18.49|.402|17.12|21.46|.413|
|Frozen|14.13|17.36|.170|15.83|20.61|.136|
|Drift|13.87|17.93|.297|16.05|21.18|.264|
|Displace|13.93|17.86|.314|15.70|20.72|.311|
|Free|13.84|18.15|.285|15.37|20.96|.283|
|Slip|14.53|17.66|.336|15.46|20.52|.385|
|Linear|11.61|16.69|.306|13.21|20.15|.397|

For the best joint forecasts the MSE skill on the destination
quarter-frequency coefficient was 16.72% and 20.69% versus 51.30%
and 57.10% at the first cell. Mean-change MSE skill at the center
was 48.78% and 51.97%, while texture skill was 25.44% and 27.47%.
Forcing one transport field onto this problem can move the phase
statistic without improving the action. A direct structured predictor
is a necessary control.

### Replay

Generate the training folders as in [INVERSE](INVERSE.md), then run
with one linear algebra thread. The two additional grids use shared
backgrounds within each four-member simulation group. They supply
velocity and subcell flux supervision in later experiments only.

~~~sh
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.shifts OUT/training "$mode" 19 14387 Plain Differences Balance OnlySpatial OnlyTemporal
    python -Bm transfer24.advection OUT/training "$mode" 14387 30 Direct Joint Frozen Displace Drift Free Linear Slip
done
python -Bm transfer24.volume OUT/training/fine 0 2 256 120 80 33
python -Bm transfer24.volume OUT/training/fine 1 2 256 144 80 38
~~~

## Sparse waves

On the old Damped set retain every previous prediction unless the
likelihood search's revised initialization and 17-step inversion
**improve the measured residual**. Use only samples with relative
squared residual above 1e−8 to attempt refinements. Pick up to six
separated speeds on the profiled likelihood grid, rerank using a
precision-weighted source pursuit and stop upon reaching residual
1e−9. The first trial uses the best-ranked speed and two different
excitation counts. See [implementation](clocks.py).

|Layout|Initial|After one|Two|Three|Four|Five|Six|
|---|---:|---:|---:|---:|---:|---:|---:|
|Long|95.46|99.10|99.13|99.10|99.16|99.16|99.16|
|Short|81.06|97.34|97.51|97.56|97.55|97.49|97.48|

The number of refits is 102 of 1,200 on the long layout and 298 of
1,200 on the short layout. The spread of gains across attempts
was dominated by the first. Improving the outer residual beyond that
can degrade the target score. These are retrospective results with
substantial physics and prior knowledge. The specific posterior search
is not evidence of cross-equation generality.

Reducing only the optimized heterogeneous propagation grid from 40
to 20 with six candidates and the same regularization damaged
[the blended estimator](INVERSE.md). From 25.50 to 1.22 and 26.19
to 0.60 for Layer and Gauss on the long layout, respectively. On
the short layout the gains went from 16.68 to 9.15 and 19.41 to 7.56.
Keep the internal propagation grid finer than the measurements.
This sensitivity experiment does not separate dispersion from
boundary discretization or changes in the optimization landscape.

~~~sh
for mode in Twelve Thermal1Now
do
    python -Bm transfer24.clocks WORK OUT "$mode"
    python -Bm transfer24.diagnose coarse WORK OUT "$mode"
    python -Bm transfer24.paths OUT "$mode" dev=384 fit=2304 cal=384 check=256
done
~~~
