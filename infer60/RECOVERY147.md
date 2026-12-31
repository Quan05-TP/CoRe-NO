# H147 · Wave, acceleration and transport corrections

[Predictor](bessel147.py) · [Checks](dev147.py) · [All scores](probes147/full.csv) · [Amplitude checks](probes147/audit.csv) · [Grouped errors](probes147/mean.csv)

## Hypothesis

After [H144](RECOVERY144.md), a second text-only consultation with Gemini Carbon High in Antigravity CLI proposed changing the response basis with the observed angular roughness and separating amplitude from transfer perpendicular to H53. Only the problem and development observations in words and aggregate figures were supplied. The implementation, checks and measurements below are independent work on the A800 cluster. The earlier twelve systems are development data, excluded from the new reserve. All of these checks ran on cluster CPUs concurrently with training.

Apply a centered Bessel continuation operator at three nominal spatial frequencies $1.4/g,3.3/g,5.2/g$ to 33 observed changes. Here $g$ is the distance parameter. The operator uses $J_0(k\|x-x'\|)$ and a diagonal regularizer .01 at the measured sites. Weight the three channels by the discrepancy between the corresponding nominal lobes and an angular roughness score. A fourth channel continues the second difference of nine pilot histories. Two additional channels differentiate the kernel with respect to each target coordinate and act on the contemporaneous midpoint with its affine trend removed. The predictor uses the actual square-array sites, including the lone landmark. Even on a circle, a finite angular spectrum after removal of the zero mode need not recover wavenumber. There is no wavenumber consistency or exact symmetry assumption on this array.

On each of the 20 proxy cases omit both its entire spatial corner and its time window, keeping 12 of 20 cases. Refit all scales and coefficients on these 12. Use the above six channels plus H53. Minimize a smoothed sum of Euclidean residual norms with a quadratic penalty about the H53 coefficients by 15 reweighting iterations. Compare five fixed penalty values, with the same trials for the amplitude-only control. The default gradient check requires positive out-of-fold alignment of the orthogonal component on four of the five time windows. Two versions are reported.

* Original takes the largest positive improvement over the amplitude refit at the **same** penalty among eligible values.
* Bessel compares to the best amplitude fit over all five penalties and identity, then takes the lowest eligible held error if it improves on this comparator. Both versions can fall back to the amplitude fit or identity.

These are data-dependent checks on 20 correlated cases. They give no general validation guarantee at the true target. The per-channel removal columns keep coefficients fixed. In the diagnostic export, joint is the best unconstrained joint error. The three channel sizes refer to the trial full correction, even when it is vetoed. A nonfinite or zero prior scale requires special treatment. At zero scale we leave the fit at identity and nonfinite output raises an error.

## What does an amplitude change buy?

For residual norm induced by the spatial inner product, the exact infimum over signed scalar multipliers for one request with anchor $h\ne0$ is
$$
\min_a\|y-ah\|=\|y\|\sqrt{1-\rho(h,y)^2}.
$$
Use $\|y\|$ when $h=0$ and zero when $y=0$. Project $y$ onto the span of $h$ and use orthogonality. Summing the right side and dividing by summed target magnitudes is a lower bound on every amplitude-only method for that fixed anchor. This oracle has the hidden labels. It does not demonstrate that a realizable algorithm can estimate the multiplier, or that a method can beat it. The test below uses the equivalent direct projection. A floor of $10^{-60}$ protects its norm-square denominator.

| Method | Six simulations 14 | Public dev 14 | Public dev 4 | Challenge 14 | Challenge 4 |
|---|---:|---:|---:|---:|---:|
| Frozen H53 | .938364 | .662705 | .444665 | 1.012553 | .621597 |
| Scalar | .951259 | .665584 | .449537 | 1.007774 | .629815 |
| Original | 2.474318 | .668861 | .469319 | 1.010685 | .632257 |
| Bessel | 1.507670 | .668027 | .464630 | 1.010078 | .631561 |
| Suppress wave terms after fitting | .960841 | .698853 | .670079 | 1.009179 | .631823 |

| Gap 14 | Frozen H53 | Bessel | Original | Scalar | Label oracle | Bessel active |
|---|---:|---:|---:|---:|---:|---:|
| Thermal convection | .989201 | 1.000848 | 1.004270 | .990993 | .851894 | 19.11% |
| Acoustic scattering | .859627 | .864356 | .863537 | .866462 | .497554 | 6.88% |
| Viscoelastic | .139286 | .138878 | .138775 | .139296 | .058308 | 32.87% |

The proposed basis is harmful on the development average. The true best scalar has substantial room on the acoustic study. Neither calibration transfers reliably. Removing wave channels after a joint fit reduces extreme simulation error but degrades real near performance sharply. Correlated cancellation of the fitted components makes a single-component interpretation unsafe. The numerical checks include literal reweighting with direct residuals, contamination of all forbidden rows, scaling by −2 and an affine space-time trend on the six new channels. The maximum normalized difference to the explicit solver was $5.9\times10^{-13}$, and the largest absolute drift under the added trend was $2.92\times10^{-11}$. The frozen neural anchor is not covered by the trend identity.

[Summary manifest](probes147/manifest.json) · SHA-256 of archive `e44c771ad7c7d2c13df1bab98da905642ceced15c14e1c41b1da46eb981d34e4`.
