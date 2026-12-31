# H163 · What even perfect choice of one law cannot do

[Formal result](RUN162.md) · [Label-informed diagnosis](audit163.py) · [Scores](probes163/attrib.csv) · [Spectra](probes163/spec.csv) · [Path statistics](probes163/paths.csv)

All results below were produced **after** the H162 verdict. They can inform hypotheses for later tests. They are not estimates of deployable prediction performance. We used hidden targets to check reconstruction error and examined full fields to measure propagation. These fields are separate from the input to later predictors.

## Selecting a single candidate per request

| Gap 14 | Lens160 | Perfect selection from 24 state updates | Perfect selection among retained updates | Perfect selection from 424 columns |
|---|---:|---:|---:|---:|
| Transport | .85237 | .56404 | .65387 | .17671 |
| Mixed | .34525 | .37426 | .45624 | .07522 |
| Viscous | .99983 | .68727 | .90804 | .60233 |
| High | 1.15206 | .67733 | .77549 | .30890 |
| Fisher | .91620 | .59966 | .75734 | .43332 |
| Gray | .98974 | .61206 | .73899 | .66202 |
| Kolmogorov | .99234 | .61556 | .73963 | .64993 |
| Chaotic | 1.00107 | .70699 | .86736 | .73644 |

The two pools are non-nested. Each row uses the true answer separately for every decision, which rewards even unrelated diverse guesses. On High no hard selector from the existing 24 can beat .62702. This argument does not rule out combinations. For Transport and Viscous, pruning based on the estimated observable error throws away high-quality candidates. On Mixed, a spatial reference plus a partial correction is already better than choosing a single dynamical update.

A single global nonnegative rescaling of Lens160 chosen on these same targets gives .85194 on Transport, .34308 on Mixed and 1.00000 on High. On High the weighted cosine of Lens160 and the target is −.18331. Its best nonnegative scale in [0,3] is essentially zero. Even a different optimal positive amplitude for every High query gives .90119. These directions need to change.

## Full-field falsification

Use the first 15 recordings through frame 23 to fit a scalar complex one-step gain per Fourier mode. The diagnostics use the last 15 recordings. This full-field estimator sees vastly more than the exterior instrument. It is not a baseline. The output measures normalized global squared-energy RMS error of a one-step forecast from the preceding **true full field**, not the patch score. The query diagnostic uses ten transitions beginning with change from frame 27 to 28. The exterior history uses five-step spacing between its windows. Evaluation requests are eight steps apart.

The estimated velocity for Transport is approximately (5.25, 5.25) pixels per step. Four consecutive increments separated by five steps are poor local velocity probes here. The six-radius moving fit starts from a five-step estimate and ends with a negative median velocity in both directions. The two-dimensional frequency support is also important. In Transport almost all first-difference spatial gradient energy is inside the square of half-width five, while a radius-six disk misses part of its corners. The [published generator's default](https://github.com/Ceyron/apebench/blob/main/apebench/_base_scenario.py) and the [collection notebook](https://huggingface.co/mamoeed/apebench-pde-simulation-data/blob/main/generate_datasets.ipynb) are relevant prior information for this new hypothesis. A radius is an upper limit. The old Fourier disk retained low modes.

In High the magnitudes of the fitted level multipliers at frequencies (5,0) and (5,5) are about .999093 and .998187. Negative log attenuation approximately doubles along that diagonal. A radial quartic would predict a fourfold increase, while the sum of separate coordinate fourth powers predicts a twofold increase. Along the axis, the attenuation grows by about 16 times from frequency two to four. These are test-label-informed diagnoses from the old records. Neither the true velocities, attenuation values nor any panel names are supplied to the new estimator. On the more complicated recordings the one-step error on full changes is appreciable even for this privileged multiplier. It reaches .801 on Gray and .323 on Kolmogorov. We do not infer impossibility of nonlinear or nonstationary prediction.

The spectral table also reports mean power weighted by the symbol of a nearest-neighbor gradient. Each frequency support column is its cumulative fraction. The prediction table averages per-slot errors over all eight slots. Path statistics after the keep and shape columns are medians over recordings followed by medians over query columns.

Archive SHA-256 `c7d0f798cfdc6e4e38c1958f02bb342f2d340f0db7894e41f1fc4b5f3fc07ef1`.
