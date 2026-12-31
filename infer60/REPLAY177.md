# H177 · Why the nonlinear cases fail

[Original decision on the opened data](RUN173.md) · [Cluster audit](audit177.py) · [Spectra](probes177/spec.csv) · [Errors and directions](probes177/angles.csv)

The following uses full fields **after** H173. These diagnostics cannot enter a blinded test. They motivated a subsequent candidate and must be disclosed when discussing the first-shard replication.

The high regime of Burgers and that of Navier–Stokes call for different analyses. At the final two transitions, the fraction of the global spectral gradient energy of the change in the square of half-width nine is .0801 on high Burgers and over .9999 on high Navier–Stokes. The statistic weights frequency $(i,j)$ by $2-\cos(2\pi i/128)-\cos(2\pi j/128)$. It is a discrete first-difference energy and does not give an error lower bound on any particular patch. Only .00585 of that Burgers energy is inside width three, while the analogous fraction reaches .7603 on high Navier–Stokes. A narrow initial field can develop a wide range of scales. A low-dimensional linear representation **at every time** cannot express that evolution.

| High regime | Original | Weighted cosine | Best common rescaling | Ideal query-specific positive rescaling |
|---|---:|---:|---:|---:|
| Heat | .006022 | .99995 | .00600 | .00386 |
| Reaction diffusion | .460817 | .92102 | .46006 | .24738 |
| Burgers | 1.190336 | .13346 | .99755 | .90916 |
| Navier–Stokes | .367125 | .89874 | .36313 | .24551 |

All scores use the signed centered last change and distance 14. For the last column choose an independent nonnegative multiplier **using each true response**. In the third numerical column choose a single multiplier in [0,3] over all samples and slots of that cell. The fall in high Burgers error mostly reflects shrinking the prediction close to zero. Even perfect nonnegative amplitude recovery leaves a large directional error. On high Navier–Stokes the local-axis kernel has a higher cosine of .94552 and an error of .28036. A lone new amplitude parameter cannot explain that gap.

A separate diagnostic on the first 20 recordings of each regime regresses full field changes against midpoint derivatives including a cubic polynomial, nonlinear transport, streamfunction advection and periodic forcing. The residual on the final two transitions of high Navier–Stokes is .00152 versus .79434 on high Burgers. That diagnostic sees the current full midpoint and uses a global Euclidean norm. Neither the lowest residual nor a new full-field example qualifies as an exterior-only score. The initial fields in this opened source have very little high-frequency energy. This suggests constraining the initial state and letting nonlinear terms generate later frequencies.

The public generator includes periodic scalar [advection](https://github.com/ru1ch3n/PDE-OBS/blob/main/src/pdeobs/pdes/burgers.py), [reaction](https://github.com/ru1ch3n/PDE-OBS/blob/main/src/pdeobs/pdes/reaction_diffusion.py), [vorticity](https://github.com/ru1ch3n/PDE-OBS/blob/main/src/pdeobs/pdes/navier_stokes.py) and [diffusion](https://github.com/ru1ch3n/PDE-OBS/blob/main/src/pdeobs/pdes/heat.py). We reviewed these public equations and the numerical representations after opening H173. An inverse solver with that operator library is prior-informed and should be compared with the same library in the hands of other estimators.

Archive SHA-256 `4556702fa93afd6c2d2569e6348476c882891689a994e9b45f01bd9df4a0f9ca`.
