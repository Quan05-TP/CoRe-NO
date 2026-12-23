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

### Historical results, long layout

[All nine fits](relay22long.json) use the [16-source screen](SHARE.md).
The first three columns give the reduction in mean vector RMSE at the
center relative to zero, in percent. For each of the same panels also
report percentage reduction in pooled squared error on depth-five
complex responses and on the product from depth one to five,
respectively. All values here have a zero reference. Positive numbers
are improvements. The complete file includes the version that first
removes the instantaneous spatial mean. One seed, checkpoints chosen
on simulation only.

|Model|Layer|Gauss|Heating|Layer deep|Layer pair|Gauss deep|Gauss pair|Heating deep|Heating pair|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Relay|14.69|22.87|7.63|19.41|11.23|18.08|16.71|9.63|8.93|
|Muted|15.78|23.80|11.65|18.85|11.60|20.80|19.95|14.35|9.91|
|Crest|14.37|23.76|12.35|21.00|12.29|20.82|17.80|13.32|11.62|
|False|13.95|22.35|9.44|18.39|7.77|19.78|17.90|16.43|10.58|
|Phase only|14.48|23.28|12.36|20.44|12.24|20.48|18.98|16.09|10.47|
|Scale only|15.55|22.94|9.88|21.84|13.31|20.71|20.12|12.13|9.59|
|Energy|15.05|21.58|11.88|20.98|11.35|19.16|16.17|14.09|9.24|
|Detail|14.10|23.05|11.81|20.88|11.30|18.20|15.63|10.18|6.86|
|No metric|13.79|23.00|9.21|18.45|8.70|17.82|16.73|13.31|9.81|

Two important reversals argue against a simple physical interpretation.
The best phase scores on Layer come from **scale** features, including
a depth-five score of 24.32 after removal of the instantaneous mean,
versus 21.74 with no relay. The best deep score on Heating comes from
scrambled locations. The strength of cross-frequency regularization
and a physically correct transfer map can produce different effects.
The same carrier with both gradient types disabled remains best on
both wave endpoints. Relay alone has failed the endpoint comparison.

~~~sh
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve Relay,MuteRelay,Crest,FalseRelay,OnlyPhase,OnlyScale,EnergyRelay,DetailRelay,NoMetric 2304 929419
~~~
