# From propagation at depth to an observable contrast

[Implementation](relay.py) · [Gradient and phase tests](tests_relay.py)
· [Development diagnostics](diagnose.py)

The two questions are whether a disturbance propagates and what
its signed value is at a hidden receiver. A pair of complex responses
$(a,b)$ and $(-a,-b)$ have the same energy, phase difference and
cross spectrum. An estimator trained just to match these products can
be wrong by 180 degrees. Instead of using the quadratic response as the
prediction, use its **gradient with respect to the observed trace**.
This allows propagation information to affect a signed increment even
for an observation vector whose predicted product is zero.

### Construction

Work with column observations $z$ on the 74-dimensional contrast
subspace of 75 measurements. For each of ten training populations
with dense responses, construct

$$
 C=E[zz^\top]+\lambda I,\qquad J=E[z y^\top],\qquad
 m(z)=J^\top C^{-1}z .
$$

Here $y$ comprises five signed increments on a ten by ten grid. Use
the same positive physical unit for all 500 coordinates in one
example, clip components at six, and put $\lambda=.019$. This
linear estimator with a ridge penalty is a reference orientation.
Neither the 500 labels nor a predicted motion scale are available as
additional features at test time. The state includes the original
measured contrasts and an estimate of pace.

For a real symmetric bilinear form Q on the field, define
$\phi(z)=m(z)^\top Q m(z)/2$. Let $T=J Q J^\top$. Under metric
$C^{-1}$ in exterior space the gradient is

$$
 v(z)=T C^{-1}z,\qquad
 \langle v,\delta\rangle_{C^{-1}}
 =z^\top C^{-1}T C^{-1}\delta .
$$

Use the symmetric part of a nonsymmetric product. The code works with
row vectors and applies this map on both sides of the constant projector.
That projector commutes with C since z is centered. Normalize the
linear map so that the expected squared RMS of v is 1 for a hypothetical
trace with covariance C, except at the numerical floor. This follows
by cyclically permuting the trace of $TC^{-1}T^\top$. The expression
depends on the ridge predictor and is **not** a claim of identifying
the physical transfer function. A covariance of the random remainder
that varies with z can also contribute to the derivative of an expected
quadratic statistic. Estimating that term would require more than
the fitted cross moment.

* For each of 16 rays form a complex quadrature from four consecutive
  increments, after removing each time's spatial mean. The first two
  samples and last two samples are separated by two intervals in
  each difference. Use real and imaginary parts of the product of
  the conjugate at depths 1 and 2 with the response at depths 4 and 5,
  paired in order. A global change of quadrature sign reverses the
  second form. Flipping all observations negates **both** gradients.
* Form five square averages at side lengths 10, 8, 6, 4 and 2. Within
  each larger region also compute the contrast between its inner square
  and its outer ring. Sum products of each of the first four averages
  with its contrast, both at equal times and antisymmetrically across
  successive times. These are measures of redistribution in a scalar
  field. They are not measurements of advective heat flux.

Products are formed on the same training-fold map at all depths. Project
the ten sets of four exterior gradients onto the measured orientation
views, with weights computed separately for the four contrasts from
the trace. Use both the signed directions and scalar alignment with z.
The output head combines the two symmetry hypotheses and the
[population overlap](CONVEX.md) features. Use direct signed losses,
including texture and temporal quadratures in the Crest variant. The
baseline MuteRelay has the same supervised objective as Relay and turns
off all four contrast inputs. FalseRelay permutes the receiver labels
only in the fitted cross moment, consistently across time and different
from the prediction task. EnergyRelay drops cross-component products.
OnlyPhase and OnlyScale suppress the other channels in both mixing and
output. The two changes need independent controls. Even if a gradient
helps, any performance difference could result from optimization or data
efficiency, since all derived features are functions of the 75 readings.

### Checks

Only the declared training splits enter the reference operators.
Historical profiles are masked from training and checkpoint selection.
Measure the spatially varying component of the endpoint and the signed
complex agreement at depth *before* inspecting relative phase products.
Compute the same scores with the spatial mean removed at all times.
A texture-only score need not agree in sign with the marginal change
in vector RMSE from adding texture to the same predicted mean.
All numerical scores in this section are exploratory.
