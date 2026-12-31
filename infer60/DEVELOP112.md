# H112 · Testing dispersion with three observations on nine sites

[Oscillatory model](pulse112.py) · [Development](dev112.py) · [Panel scores](probes112/scores.csv) · [Averages](probes112/mean.csv) · [Shift](probes112/shift.csv) · [H111 checks](probes112/geometry.csv)

**Decision.** Leave the oscillatory estimator out of the main reader. Even the no-acceleration version fails to compete with [H106](DEVELOP106.md) across the old studies. This investigation uses previously opened panels. It has no vote in the H106 evaluation.

For a mode whose stored phase per step is $w$, define the midpoint $m$, latest difference $d$ and second difference $a$ from three scalar readings at one sensor. The identity $a=(1-\cos w)(d-2m)$ follows from the second order recurrence $u_t+u_{t-2}=2\cos(w)u_{t-1}$. For a spectrum symmetric in the direction of travel, $m$ and $d$ are uncorrelated in this working model. The acceleration provides a noisy local measurement of a combination of these fields with frequency-dependent weights. All 33 latest measurement pairs, the nine additional lagged measurements, and exact spatial offsets are available. Use angular integration and 37 radial samples to build 5,796 model fits per gap. The historical term uses correlations at 97 sites over five times together with likelihoods from the exterior packets. The current likelihood has 72 contrasts. It does not borrow another query. The NoAcceleration arm omits acceleration from the likelihood and the conditional map, but still uses the lag-based measure of regime shift to weight the historical likelihood.

| Gap and group | Adapt to shift | Current only | Pooled history | Free amplitudes | NoAcceleration |
|---|---:|---:|---:|---:|---:|
| 14, all 12 | .93930 | .93677 | .93831 | .90631 | .89268 |
| 14, Scatter | 1.06343 | 1.06146 | 1.07283 | 1.03930 | 1.00174 |
| 14, Thermal | 1.02755 | 1.02748 | 1.03051 | 1.02270 | 1.00659 |
| 4, all 12 | .6345 | .6160 | .6367 | .6099 | .5247 |

At gap 14 in Thermal the first two request times have median correlation .9996 and .9966 between consecutive increment patterns at the nine pilot sensors. They carry only 2.66% of the target RMS mass. The fourth request carries 20.74% of that mass at a median correlation of .1502. The ratio of mean RMS of exterior changes over all requests to the corresponding history statistic is 18.82. Both the low-energy early history and the rapid change in motion make extrapolation problematic. A high median correlation on Scatter did not make this assumed dispersion family reliable. In particular the directional symmetry assumption is unnecessary for the recurrence at one frequency but imposing it across modes can lose directional information. No score for these four proxy corners justifies an extrapolation guarantee to the central patch.

The raw source files, caches and study-level forecasts stay on the compute cluster. [Manifest](probes112/manifest.json), archive SHA-256 `a9ec4f0c136d42e7b89fcde0e6ed1b9ec42854a6ca6a46a1c82d82ce42a0f206`.
