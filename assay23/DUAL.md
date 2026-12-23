# What should share a propagation rule?

[Conditional evidence](evidence.py) · [Estimator](dual.py) ·
[Readout diagnostic](coupling.py) · [Unit tests](test_evidence.py)

Retain the exact 75-reading contrasts. No law identifier, absolute
offset or system-specific units are available at inference. Source
membership is used to fit a collection of competing covariance models
on the simulated training fold only. The full estimator uses a shared
response and a conditional response with the same total width at the
last layer as [the old reader](../observatory/h22/relay.py).

### Conditional evidence

Partition the 74-dimensional contrast space into four mutually
orthogonal blocks. Use side means, within-face spatial detail, linear
slope and bending over time. The actual observation clock enters each
station's projection. For each training population fit a zero-centered
Gaussian shape model with bandwise regularization. Its lower triangular
Cholesky factor maps latent independent coordinates to the measurements.
Whitening a new trace gives a sequence of residuals for increasingly
detailed blocks. The last two blocks are conditional on the shape of
the spatial trace. This is a scale ordering within the measurements,
not a causal time order.

At cumulative dimension $n$ and energy $s$ under this whitening, score
a prefix by $-\frac12(\log\det C_n+n\log(s/n))$, dropping constants
common to all hypotheses. This is a profiled positive amplitude model.
The score differences telescope across scales. An optional robustness
term lets each successive block of whitened innovations have its own
amplitude. The soft assignment p is computed from 73% joint score,
27% separate score, with logit multiplier .23. It need not estimate
a calibrated population probability. Decouple removes all cross-block
covariances, preserving each marginal covariance before Cholesky
factorization. This acts on the additional evidence path only. All
models retain their ordinary [Sector](../observatory/h22/sector.py)
input features and priors.

### Why a dual frame?

For a column vector p of assignments define $M_{ij}=E[p_i(X)\mid j]$.
For each source j weight a shared set of features by
$A p(X)$ where $A=(MM^\top+\lambda I)^{-1/2}$. For two independent
draws from sources j and k, the mean inner product of weights is

$$
  \left[M^\top(MM^\top+\lambda I)^{-1}M\right]_{jk}
  =\left[V\,\mathrm{diag}
  \left(\frac{\sigma_i^2}{\sigma_i^2+\lambda}\right)V^\top\right]_{jk}.
$$

The second identity follows from the SVD of M. It applies to the empirical
distribution used to construct M with independent sampling from each group.
The experiment normalizes all weights by a common scalar so their training
second moment has unit trace. At full rank and vanishing ridge, unscaled
source weights become orthogonal **in expectation**. If two source columns
coincide their signed contrast is in the nullspace, so no choice of ridge
can separate those two means. An individual source, signed response, or
measurement value need not be statistically identifiable. An average
assignment only tests the class represented by these functions.

For a bias-free linear head multiplying a Kronecker product of assignment
weights and local features, one infinitesimal SGD step on a single case
changes another output by the product of their two kernel overlaps times
the negative error gradient. Dependence between weights, features, units
and errors prevents replacing that product by the matrix above. In
particular the identity does not imply that training gradients become
orthogonal. The nonlinear trunk, shared readout and adaptive optimizer
can also reintroduce conflicts. These require direct measurements.

### Diagnostic

At each checkpoint of the same dual model, hold features, errors, units,
symmetry and the prediction fixed. Differentiate the endpoint loss with
respect to a bias-free readout along eight feature choices. Compare mean
gradients from the last up to 384 training rows per source to the gradients
on independent simulated validation rows. Angles are cosines. Report the
mean on the diagonal, then the means of the negative and positive parts
over **all** 240 off-diagonal entries. These are instantaneous directional
effects of unit SGD updates at that head. They are not performance gains
under AdamW. The analytic gradient of the full readout is checked against
autograd in each probe.

[Long](coupling23long.json) and [short](coupling23short.json) arrays,
seed 929419, [compact simulator folds](historical.py) after the
[pilot repair](../observatory/h22/RESOLVABLE.md). Four snapshots each.
The table uses the last one, step 2,304.

|Tangent|Long self|Long negative|Long positive|Short self|Short negative|Short positive|
|---|---:|---:|---:|---:|---:|---:|
|Spatially shared layer|.1566|−.0224|.0253|.1382|−.0247|.0276|
|Equal law weights|.1987|−.0524|.0477|.1294|−.0584|.0525|
|Probability weights|.1400|−.0134|.0162|.1093|−.0128|.0136|
|Dual frame|.1139|−.0112|.0138|.0768|−.0085|.0107|
|Weaker correction|.1316|−.0112|.0144|.0849|−.0095|.0109|
|Actual full layer|.1443|−.0174|.0195|.1201|−.0198|.0227|

At both endpoints the dual weights sacrifice useful transfer and within-law
agreement along with some interference. At step 1,024 they have **more**
negative interference than direct probability weights on both arrays. The
randomized metric and sign controls are in the linked records. The remaining
question is whether this tradeoff yields any useful signed prediction.

~~~sh
python -Bm unittest assay23.test_evidence
python -Bm assay23.coupling SIM RESOLVED Twelve long.json
python -Bm assay23.coupling SIM RESOLVED Thermal1Now short.json
~~~
