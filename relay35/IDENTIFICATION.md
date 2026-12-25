# Which part of a forecast is identified by the last observations?

The input comprises 67 exterior scalars U and eight additional measured
values V from the inward edge of the two flanks at time zero. U includes
other measurements at time zero. This is an information split, not an
earlier time. Y is the hidden change on the four by four center.

## A conditional moment with an action interpretation

Use Euclidean distance below. Dividing all distances by four gives
the score on this task. Let b(U) be an optimal geometric median given
only U. Assume finite first moment and no atom at b. Define

    R = (Y − b) / ||Y − b||
    m = E[R | U, V].

Differentiation under the expectation is justified by the norm's
Lipschitz bound. The derivative of conditional risk at b, along any
vector h, is −hᵀm. First-order optimality of the earlier prediction
gives E[R | U] = 0. Consequently:

* In a unit ball, the steepest decrease has size ||m||. When m = 0,
  convexity makes b already optimal after the new observations. When
  m is nonzero, a sufficiently small step in that direction helps
  in conditional expectation. If there is mass at b, set R to zero
  at the atom and subtract its conditional probability from the
  preceding maximum decrease, clipping at zero.
* For any fixed baseline b learned on separate data, the same
  derivative formula holds, but the tower property now gives
  E[m | U] = E[R | U], potentially nonzero. The component
  m − E[m | U] distinguishes value attributable to new information
  from a systematic error in the old predictor. This correction is
  unique in squared integrable function space up to null sets.

For a finite feature vector F(U,V), subtract its conditional mean.
Let B be the conditional second moment of these centered features and
C the conditional cross moment of R with them. The optimal projection
of R onto functions of the form W(U) F_centered is W = C B⁺. To see
this, expand the quadratic risk and use that C vanishes on the kernel
of B. The reduction in squared directional error relative to using
only U is tr(C B⁺ Cᵀ), bounded above by the expected squared norm
of the new information component conditional on U. This identity
is invariant under invertible changes of basis in the same feature
span. It does not identify a wave speed, guarantee transfer, or set
the optimal finite step.

## What the implementation approximates

[The reader](martingale.py) fits the mean and triangular precision
factor for eight DCT-transformed updates. The teacher has access to
the true response only in source training. The earlier branch,
including normalization, cannot inspect the final eight values.
It supervises the actual earlier error direction with a detached
residual, an estimate of the conditional mean of bounded linear and
second-order features, and a low-rank map from their differences to
the hidden region. The learned direction also guides a separate
field decoder that can represent finite corrections. The unrestricted
adaptation branch can introduce drift. OneStep removes this path.
DirectPlus has access to all 75 from the beginning. Compare the
effect of disabling direction supervision, centering, second moments,
cross-layer features and predictive standardization. The saturation
breaks exact Gaussian orthogonality. Even without saturation, moment
whitening alone does not establish Gaussianity.

The model uses estimated conditional means and an unrestricted
auxiliary loss. It does not explicitly invert B. A sign correction
above could be wrong if shape and orientation change at test time.
Optimality holds for the mathematical projection under a specified
joint law. Every empirical claim requires an independent test.
A forecast of exterior error or of winning against zero is a
separate observable statistic, with no guarantee of hidden accuracy.
