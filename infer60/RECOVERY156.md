# H156 · Removing a steady background before estimating transport

[Method](panel156.py) · [Diagnostics and tests](dev156.py) · [Group means](probes156/means.csv) · [All scores](probes156/scores.csv) · [Mixing weights](probes156/diag.csv)

A third successful text consultation with Gemini Carbon High proposed a three-channel spectral estimator for the earlier failures. Only an abstract description of the problem and summary figures were shared. No remote records, credentials or code from the repository were supplied. The implementation and tests ran independently on the cluster. Only previously opened studies are used. H140 contributes an unweighted diagnostic mean over its four panels here. This differs from the group-balanced [H150 result](RUN150.md). The H53 reference is the first replica.

## Method

Measure a midpoint field and an increment at 97 sites per historical patch and a previous increment at the nine pilots. Subtract the simultaneous 33-site mean from the midpoint. Scale all channels within a location by the average Euclidean length of the five 33-site increment vectors plus a small constant. Estimate a persistent field at each exterior location by averaging the five scaled midpoint fields at the same sites. Use the deviations multiplied by $\sqrt{5/4}$ as the fluctuating midpoint. The separation is approximate for a correlated time series. A mean of five times cannot establish what part is steady.

Construct a spatial dictionary with four log-spaced radii by eight unoriented angles, including both real and imaginary features. Use the actual sampled coordinates, their maximum extent and their median nearest-neighbor spacing. Project the increment and fluctuating midpoint with ridge coefficient .05 times the site count. Lift the nine lagged increments by the fitted change spectrum. Average per-frequency complex outer products, using a nonnegative correction for lag power and diagonal regularization. Add a positive steady covariance and a random affine gradient to the midpoint block. Its scale uses the positive part of a residual second moment. The predictive map is the regularized covariance of the centered 16 changes against the 75 current inputs times their inverse covariance. A finite basis and ridge regression need not identify true spatial frequencies. For example, aliased frequencies can give different interior responses at identical readings.

Recompute the entire map four times, leaving out one exterior location in each fit. At that location predict from the measured query alone. Use these disjoint-fit predictions and a thin-plate spline interpolation to fit two coefficients between 0 and 1.5 on the exterior responses. Apply 25 inverse-residual reweightings, solving the two-variable box problem at each iteration. The final operator uses the full historical fit. The simpler Null fits only the spline coefficient. Extras, position, sign and time controls use the same fitting procedure. Shift moves the fluctuating midpoint by two windows within each location. Real zeros the imaginary cross-spectrum. Reverse conjugates all components. Unsteady omits the nuisance covariance but keeps demeaning. NoExtras omits 48 additional axial sites at fit time.

## Measurements

| Far panel | Filtered | Null | Thin plate | No steady covariance | Shift | Real | Reference | Error |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| Scatter | .935240 | .950862 | .962322 | .935754 | .951407 | .952423 | H53 | .867000 |
| Thermal | 1.013235 | 1.010343 | 1.029208 | 1.011554 | 1.013046 | 1.013338 | H53 | .987643 |
| Layer | 1.186332 | 1.186332 | 1.118964 | 1.186332 | 1.186332 | 1.186332 | Smooth | .929142 |
| Wake | .854093 | .854093 | .827317 | .856753 | .854093 | .854093 | OnlyPast | .695108 |

| Gap | Group | Filtered | Null | No steady covariance | Best common column tested | Error |
|---|---|---:|---:|---:|---|---:|
| 14 | Six analytic | .94843 | .95064 | .95498 | Wiener | .90387 |
| 14 | Thermal, Scatter, Elastic | .68542 | .68959 | .68510 | Aniso | .65732 |
| 14 | Vortex, Arena, Drop | .99918 | .97618 | 1.00183 | Kriging | .95790 |
| 14 | H140 four panels | 1.01238 | 1.01216 | 1.01315 | Smooth | .93156 |
| 4 | Six analytic | .42046 | .42344 | .42318 | OnlyPast | .26446 |
| 4 | Thermal, Scatter, Elastic | .51914 | .51404 | .51606 | NoHistory | .43044 |
| 4 | Vortex, Arena, Drop | .75053 | .74978 | .75034 | H53 | .62527 |
| 4 | H140 four panels | .67782 | .67324 | .67749 | LocalAxis | .44006 |

The sign and lag sensitivity on far Scatter warrants studying genuine time evolution. Its direction is insufficient to beat H53. The proposed steady covariance fails to improve far Layer. The near test favors the null over the filtered method on three of four aggregate columns. No broad superiority follows. All eight workers checked omitted center corruption, sign reversal, zero inputs, isolation between queries and a direct complex covariance calculation before their panels.

[Manifest](probes156/manifest.json) · Archive SHA-256 `e8094e17ffd67e2f4ee0d446fcd26e1bd6bfa1ab2287486140c0becd070e573f`.
