# Which systems benefit from sharing propagation parameters?

[Implementation](sharing.py) · [Tests](tests_sharing.py)

### Comparing responses under one common disturbance

Sparse draws from two systems cannot be paired experimentally in the
target task. Use a common reference distribution over **measured
contrasts** instead. For training population i, use the slope $L_i$
of a regularized linear map from the 75 standardized observations to
the signed response, with a separate intercept. For two such slopes,

$$
\langle A,B\rangle_C
=\operatorname{tr}(A^\top C B)
=E[\langle A^\top Z,B^\top Z\rangle],\qquad E[ZZ^\top]=C.
$$

Choose C as an equally weighted average of second moments on the
16 fitting populations with diagonal ridge .005. No samples from Z
are needed. Its distribution need not correspond to a physically
possible input for each system. Comparing slopes using different
population measures in the two slots would forfeit this identity.

Build feature vectors for changes of center mean, center texture,
signed quadrature at all depths on 16 rays, and four contrasts between
nested subregions and their enclosing rings at adjacent times. Normalize
each vector under C. Use a separate normalized intercept feature for
the center. Concatenate the five blocks after multiplying by the square
roots of .43, .52, .5, .5, .05 respectively. Set the two deep blocks
to zero for the six populations lacking full time profiles. A zero
norm in any coordinate group is handled by a numerical floor. Normalize
again after concatenation. Let G be the matrix of inner products of
these vectors. G is positive semidefinite even when some of the pairs
have strongly negative correlations.

The wave representation retains the relative amplitudes of both
quadratures between rays and ranges, and penalizes reversing their
sign. The scale feature incorporates the same nested contrasts
at successive times. It measures agreement of signed changes,
without identifying the physical mechanism or causal direction of
their propagation. A common change of time index applied to every map
can preserve this similarity. The experiment includes direct phase
and transport tests for this reason.

### Estimating the relevance of a training law

Let w be the soft weights computed from an observed trace's direction
and rate, using [the per-source training statistics](sector.py). The
vector wG contains its average signed affinities. In the idealized
experiment where the latent response map is a draw from these linear
references with weights w, its expected squared distance to a unit
feature $v_j$ equals $2-2(wG)_j$. This does not establish that w is
the true posterior, or that distances for extrapolated solutions have
the same distribution as those for the fitted linear maps.

An exterior network uses w, wG and the original trace summaries to set
**one distribution over hidden channels per nonlinear layer**, including
the input and final readout. Every nonlinear block modulates the product
of the local and oriented pooled signals, and retains an unmodified skip
path. The last step uses the [tensor product readout](CONVEX.md).
Sharing multiplies the rates on each channel group by twice the square
root of a probability. Mean squared multiplier over the four groups
is one. No extra gradient balancing between simulators, no second
forecast pass, no observed law identifier.

### Controls

* MuteShare restores the original NoForce carrier. Equivalence is
  tested numerically with identical parameter initialization.
* Confuse relabels the rows and columns of G consistently but leaves w
  fixed. Its eigenvalues, signs and entry distribution are unchanged.
  OnlyTrace replaces G with identity. SmoothShare uses entrywise
  absolute values, which need not preserve positive semidefiniteness.
* TurnShare injects signed similarities linearly into the channel
  corrections. NoDepthShare removes modulation of the nonlinear
  layers while retaining input and receiver changes. FineShare and
  PaceShare add auxiliary losses for deviations from the mean and
  for changes on short time scales.

No single development fit establishes transfer. In particular,
breaking the correspondence between systems and their signatures
can still act as regularization. Distinguish a predictive improvement
from evidence about its mechanism.
