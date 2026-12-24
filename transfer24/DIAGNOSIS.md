# A pressure-displacement diagnostic with the full boundary model

This analysis uses the **spent** [H21 Damped release](../observatory/h21/DAMPED.md).
We examined the stored initial fields, velocities and parameters to diagnose
the generator and used the same archive for method development. All figures
below are retrospective. The physical hypotheses are shared design information.
They do not constitute a solution to zero-knowledge physics discovery.

## What is propagating?

[ZEBRA Appendix B.7](https://arxiv.org/html/2410.03437v3#A2.SS7)
describes an equation with damping, a sum of Gaussians and a fourth-order
time integrator. See the earlier note for differences between that text
and the data. We tested a second-derivative operator on each coordinate
whose interior uses the fourth-order centered stencil. Its first two
and last two rows vanish, with the orthogonal derivative left in place.
Thus a boundary line can still oscillate. This convention is an empirical
hypothesis, distinct from imposing constant Dirichlet values on all walls.
The archive is consistent with a frame duration of .005/29 and a spacing
of 1/64 in the units of the diagnostic. Their ratio is what matters.

Diagonalize the interior block and supplement it with four zero modes
computed by discrete harmonic extension of basis vectors on the two
strips. For each eigenvalue sum $d$ on the Cartesian product, the multiplier
for zero starting velocity is

$$
e^{-kt/2}\left[\cos(wt)+\tfrac12 kt\,\mathrm{sinc}(wt)\right],
\quad w^2=(64 c)^2d-k^2/4,
$$

with sinc equal to sin divided by its argument. For negative squared
frequency use the real hyperbolic continuation. The modal transformation
need not be orthogonal. [Implementation](resonance.py).

With **known** initial frame, speed and damping, one trajectory for
every ten rows (120 trajectories) gives the following relative Frobenius
errors over all pixels and 30 frames. These three priors all use the
same damping and frame duration. The reference images are float32.

| Spatial convention | Median | Maximum |
|---|---:|---:|
| 0, symmetric reflection | 1.245 | 1.496 |
| 1, one fixed strip, second order | .484 | 1.118 |
| 2, two strips, fourth order | .000018 | .000130 |

## What can be inferred from the exterior?

In a separate task use only 75 readings of the first field. Search 155
equally spaced speed hypotheses from 97 to 559, use damping 25, a
three-pulse second-moment prior, a relative nugget of .0001 and a common
window origin in the library for all cases. The prior uses unit pulse
heights and 26 by 26 possible centers with three width values. No
individual initial frame, speed or damping enters the estimate. Search
breadth and regularization were developed on this same history. Infer a
conditional mean for each speed. Integrated first averages the joint
second moments, then conditions. Uniform instead averages the resulting
conditional means. ScaleFixed uses a fixed signal variance, MAP takes one
candidate, Mix weights by the Gaussian profile likelihood (one common
unknown multiplicative scale for each candidate). LOO uses a product of
leave-one-reading-out densities with a profiled scale. The speed and
boundary ranges are priors, not additional measurements.

[Detailed results](old_wave.csv) report percent reduction in mean
per-trajectory root mean square error of the center increment versus
a zero predicted change. The table uses all 1,200 trajectories. Each
row shares one boundary prior across readers.

| Layout | Boundary | Integrated | LOO | ScaleFixed | MAP | Mix |
|---|---:|---:|---:|---:|---:|---:|
| Twelve | 2 | 8.64 | 33.39 | 36.13 | 35.54 | 36.19 |
| Thermal1Now | 2 | 7.04 | 26.25 | 31.60 | 32.15 | 33.32 |
| Twelve | 0 | 1.45 | −19.43 | −16.58 | −19.41 | −12.10 |
| Thermal1Now | 0 | 6.42 | .02 | 8.02 | 3.58 | 8.15 |

Most of the gain comes from the shared propagation hypothesis with
query-conditional speed estimation. The extra .06 points in the first
row would be an especially weak basis for a superiority claim. The
between- and within-hypothesis power score in [mixture](mixture.py)
has AUC .710 and .692 at detecting improvements over zero, given
boundary 2. With the wrong symmetric prior on Twelve that drops to .458.
The most confident quarter degrades by 22.03% on that misspecified
prior. This motivates an explicit test for evidence against a whole
family of hypotheses and strong prior-matched controls on fresh cases.
None of these fits is a registered independent comparison.

~~~sh
python -Bm transfer24.legacy WORK
python -Bm transfer24.historical WORK outside.csv
python -Bm unittest transfer24.test_resonance
~~~

## A second source family

We also implement approximate [no-slip convection](plates.py) for
shared development. The [public generator](https://github.com/katiana22/latent-deeponet/blob/main/code/data/generate-data-rayleigh-benard.py)
uses a buoyancy disturbance over a common background, a Fourier and
Chebyshev discretization, and a 0.5 nominal interval between retained
snapshots. We draw independent low-frequency backgrounds and shape
perturbations in a cosine basis, use a sine expansion relative to a linear
temperature field, de-alias the conservative fluxes and project tangential
velocity on the plates. We vary the dissipation, initialization and
clock. This is an approximate prior, with no public initial condition
or reference included. It cannot establish transfer by itself.
