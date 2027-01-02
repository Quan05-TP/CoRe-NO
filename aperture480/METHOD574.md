# From demodulation accuracy to image decisions

[Waveform model](DEV566.md) · [Image intervention](image569.py) · [Decision study](trust574.py) · [Blind protocol](LOCK556.md)

This study tests one failure mode. The correction with the smallest
measurement error may put that error in a direction the inverse amplifies.
For example, suppose the clean measurement is $(1,1)$ and the inverse
multiplies its second coordinate by 100. A residual of $(0,.01)$ is ten
times smaller in measurement norm than $(.1,0)$ yet produces ten times
the image error. The same example works for relative norms with the two
fixed denominators. A learned inverse, a prior that suppresses features,
and a profile chosen from a restricted family can all change the relevant
error geometry. This is separate from estimating an unknown physical law.

## Intervention without refitting the inverse

The baseline is the full-history, learned separate-space development model
at seed 524957. On its unrestricted relative-delay and gain branch, compare
the original estimate and five wide-band iterations initialized from that
estimate. Never revise a structured branch or the impulse-response gate.
The changes are applied to the automatic observation and its four history
maps. The other three measurement paths, four witnesses and 13-dimensional
summary stay fixed. Both experiments use CPU inference with single-precision
network arithmetic and a recalibrated operator on the training prefix.
Their speed and errors are not directly comparable to the CUDA study.

The first experiment uses validation indices 256 through 511 with fresh
CPU perturbations. The lower endpoint is the deployed development decision
for this CPU experiment. The weighted waveform mixture recomputes the
history and applies one inverse. The output mixture computes two inverses
and uses a single waveform-trained weight for the entire image. Equal-cost
comparisons cannot be inferred by comparing these two policies.

## Learning where two reconstructions differ usefully

For baseline and wide predictions $x_0,x_1$ and the training target $t$,
let $d=x_1-x_0$, $v=t-x_0$ and let $B$ bilinearly interpolate
a $16\times16$ grid to the output image. For a grid of mixing weights $a$,
the reconstructed image is $x_0 + d\odot(Ba)$. Its exact squared relative
error is

$$
e - 2 h^\top a + a^\top M a,\quad
(e,h,M)=\frac{1}{\|t\|^2}
\left(\|v\|^2,\, B^\top(d\odot v),\,
 B^\top{\rm diag}(d^2)B\right).
$$

Each row of $B$ has at most four distinct entries. On the grid $M$ has
at most nine nonzero diagonals in the local stencil. A grid point with
no endpoint disagreement in its support has zero local information for
this decision. A tiny disagreement need not support a large correction.
The fit does not divide by the squared difference of the two images.

Each object has a feature matrix $Z$ with one row per grid point.
Substituting $a=Z\theta$ gives $b=Z^\top h$ and $G=Z^\top M Z$.
Standardize features using training moments only, clip each standardized
coordinate to $[-4,4]$, and append its square and an intercept. The
training loss is mean relative L2 with $10^{-12}$ under the square root
and an L2 penalty on the non-intercept coefficients. At the current
parameters let $u_i$ be the smoothed relative norm of example $i$.
Use the tangent upper bound for the square root as a function of the
squared norm. This gives the following fixed, ten-iteration procedure.

$$
\left(\frac1N\sum_i G_i/u_i + R\right)\theta_{\rm next}
 = \frac1N\sum_i b_i/u_i .
$$

The diagonal $R$ is zero on the intercept and otherwise
$.025\,\overline{G_{00}}/\sqrt{\bar e}$ with a floor on the denominator.
The initial constant is .5. An exact linear solve of each surrogate
cannot increase the smoothed training objective. The code checks this
inequality and compares the sparse computation against explicit image
interpolation. Bounds apply to the unclipped training objective. At
prediction we clip the coefficient grid to $[0,1]$ before interpolation.
This restricts each pixel to the interval between its two proposals.
Clipping the grid is a deployment decision without a guarantee of global
optimality. If both reconstructions miss the same feature, this procedure
cannot create it.

## Data, controls and limits

* Generate new mixtures of supported and unsupported variations on training
  indices 13,200 through 13,775. Their new interventions are excluded from
  the 10,500-object span fit. The frozen network and common controller
  have seen these training objects. This is a stacked, in-sample training
  stage, with possible optimism. Performance is evaluated separately.
* Use validation indices 512 through 831, in both geometries. Reuse
  paired simulation IDs and equal perturbations for all variants. These
  objects belong to the previously explored validation split. They are
  distinct from the first two waveform and image probes. No evaluation
  references from the sealed experiment inform fitted coefficients.
* Compare the two endpoints, constant half blending, a learned constant,
  a whole-image decision from six waveform or gate summaries, estimated
  uncertainty alone, local image features alone, and their combination.
  Include an inverse-scale rule and controls for the average coefficient
  and the spatially shifted coefficient field. Compare changes with both
  the always-wide and the learned-constant policies.
* Apply the other array's decision parameters without re-estimating
  feature normalization. Each inverse, acquisition operator, calibration
  and risk head is still array-specific. Only the decision layer transfers.
  The two arrays share training objects and the same simulation law.
* Count mean per-object relative image error and relative two-direction
  finite-difference error, upper tail, changes, standard errors and signs.
  Analytical standard errors describe paired objects in one development
  condition. They do not correct for exploration or training variation.
  The CPU study has a different stencil at the last row and column from
  the primary gradient metric.
* Count an inactive gate as no change. All mixtures of two image proposals
  require both proposals when active, even if their predicted weight
  only uses waveform features. Retain this cost when interpreting results.

This intervention has no effect on the assigned budgets, models or data
flow for the paired blind comparison. The test set is reserved for that
comparison and the already described diagnostic analyses.
