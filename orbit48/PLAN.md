# Conditional direction of a spatial response

The [H46 archive](../interval46/RESULTS.md) suggests that the direction
of the missing spatial change, and the relationship between directional
and amplitude transfer, are more difficult than a global rescaling.
On its released development data, at delay zero, the pooled correlations
of measurements separated by one site in the high-band, early room
increments are about 0.25. At four sites from the core the exterior
to interior correlation at grid distance four is about 0.04. The
corresponding numbers for the finest porous boundary crop are 0.98
and 0.69. A common estimator that extrapolates sign from distance
alone has to contend with both regimes. This comparison motivates
[the model](response.py). No H47 neural scores have been examined.

## Fixed experiment

Nominate **Vector on Cross**. Fit eight models at eight seeds, 64
fits, against all 21 practical references of [H47](../aperture47/SOURCE.md)
with identical observations and its additional Concord model. Include
the best across the two H47 layouts as a second benchmark, and every
replay, ablation and additional fit as a stricter comparison. Do not
choose a specialist in hindsight. Use the same real archives and
all three delays, including both [elastic](../aperture47/RESERVE.md)
and [paired convection](../aperture47/STAGES.md) extensions. These
last two were selected before H47 and H48 outcomes, and are shared
tests of the two commitments. They will cease to be fresh once read.

Use the exact saved input tensors, bank of 215,040 simulator draws,
14 H47 fitted competitors per seed on Cross, same training-index
generator, optimizer, fixed endpoint at 16,384 updates, and 135 s
training cap. Share no test context and no H47 weights with H48.
Inference cost is an additional reported measurement. The layout has
24 points closed under the square symmetry group plus one off-axis
site. Retain all 25 sites and their three samples, including all
quiet windows. Eight coordinate systems are computed internally
from these 75 numbers. Compare [paired mean spatial RMS](../aperture47/analysis.py)
with the same reference denominator and both clocks. Use the eight
positive signs and paired 10,000-resample lower bound above zero rule.
Replicate only by room or simulation setting. No significance from
multiple filters, regions, components or training seeds of the same
experiment. Report unadjusted paired intervals and all failures.

## What is being learned

Use normalized levels and differences as in H47. For every physical
frame of reference from the square's eight symmetries, index the
24 symmetric readings in local coordinates, put the extra site in
its correct local slot among eight possibilities, and provide a
presence indicator. This is an invertible change of coordinates on
the measured record. It never fills an unobserved site with a real
measurement. Apply the same encoder to the two signs, share the
mean of sign-even features over all eight frames and keep local
features. Decode two signed vectors in each frame, transform them
back and average. The first estimates a spatial change. The second
estimates the direction of improvement for the risk at zero.

For a nonzero response Y of 16 entries, let n(Y) denote its spatial
RMS. Conditional on exterior X, let r(v) = E[n(Y−v) | X]. Along a
candidate p, the right derivative at zero is

    r'(0;p) = − E[1{Y≠0} Y/n(Y) | X] · p / 16
               + P(Y=0 | X) n(p).

This follows from pointwise directional differentiation and the
norm bound n(p) on each difference quotient. In particular, improving
on zero is possible along p precisely when this derivative is negative.
For the forward direction use the definition of the derivative. For
the converse use convexity. At nonzero probability of exactly zero,
the atom matters. For the smoothed norm sqrt(n²+ε), replace n in the
denominator with the smoothed norm and drop the atom term. Its
Hessian is bounded above by I/(16 sqrt(ε)), giving a sufficient
finite step for the true smoothed gradient by the quadratic upper
bound. This does not identify the realized change or a population
conditional from one unknown system.

The auxiliary squared loss targets the conditional mean of that
smoothed direction with ε = 1e−5 in normalized units. Signed agreement
with the first output is one input to a learned scalar magnitude.
The primary response has no hard exclusion threshold. Cut and Firm
separately test direction and predicted utility as rejection criteria.
Template returns the second output in observation scale. Raw removes
the learned gain. The direction may be estimated poorly, the physical
problem may have a preferred orientation, and a useful infinitesimal
step does not justify an arbitrary response magnitude. In particular
the raw sigmoid score is not a confidence bound.

## Comparisons and scope

* Plain fits the corresponding direct response with no directional or
  auxiliary supervision. Frame keeps a single coordinate system.
  Uncoupled disables cross-frame information in the spatial head.
  NoUnit retains the latent second vector but removes its supervision.
  NoSign removes the second sign. Frame, NoSign and GroupDeep do not
  pay for all 16 signed frame passes.
* OddDeep and GroupDeep are strengthened controls. OddDeep antisymmetrizes
  the H47 DeepONet adaptation. GroupDeep uses all eight coordinate
  systems in a shared unconditioned DeepONet adaptation.
* The symmetry concerns a joint transformation of both data and
  sensor geometry. With a fixed asymmetric 25th point, rotating only
  values at the first 24 points is not a symmetry. Shared weighting
  and group averaging themselves are established techniques. The
  question is the incremental contribution of conditional direction
  supervision to external recovery, including whether this survives
  the stronger controls. The earlier [geometric median study](../observatory/h18/THEORY.md)
  discussed the loss. A new empirical advantage remains to be tested.

Training manifest `c4f289a507f9892b0e66eacae32f02d76bc207303a1649acf469a77d283206fb`. The source
overlay is [H47](../aperture47/stage.py) with manifest
`5b062a40d5687c53dadac7d6f5c9e55b6cf091a07f578ad473c891a11d6dd5d4`.
