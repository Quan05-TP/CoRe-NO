# Can source polarity be distinguished from wave propagation?

[Reader and controls](polarity.py) · [Numerical checks](tests_polarity.py)
· [Decision metrics](decisions.py)

A spatially constant positive predictor explains much of the reduction
in RMSE on the [old smooth-wave panel](CONVEX.md). An acoustic field
with a sign-reversed initial condition supplies a direct test of this
shortcut. The same interpretation need not apply to a heated channel.
There reversing the sign of the scalar without reversing the gravity
and boundary conditions can leave the physical model class.
For those panels this is a contrast transformation only.

## A quotient experiment

Reflect every measured contrast z and the signed outcome Y by a
common sign S. Take S equiprobable and independent. Let m be a
predictor on the original population and decompose it as

$$
o(z)=(m(z)-m(-z))/2,\quad e(z)=(m(z)+m(-z))/2 .
$$

The two possible forecasts conditional on the orientation of a
presented measurement are $m(z)$ and $-m(-z)$. Their mixture with
weights $(1+q)/2$ and $(1-q)/2$ is $o(z)+q e(z)$. Given correct
native conditional means and $q=E[S\mid SZ=z]$, this is exactly
the conditional mean of SY, by total expectation. If q is odd the
result is odd even though the native response need not be odd.
This equality is for squared error. For mean vector RMSE, the optimal
action may be a different point of the line or leave the line.
With conditional means and squared risk, the excess risk of the pure
odd forecast over the mixture is $E[q^2\|e\|^2]$. The excess risk of a
misspecified coefficient b is $E[(b-q)^2\|e\|^2]$. Thus significance
of orientation errors depends on the energy of a second, even field.

One assertion survives switching to vector RMSE. On the symmetric
experiment, convexity of the norm implies that the odd part of **any**
fixed reader has no higher expected risk than the original reader.
Pair each case with its reflection and apply Jensen's inequality to
the two signed errors. The proof requires an equiprobable orientation.
Real-world sharp changes in the frequency of one polarity can reverse
the ordering on the native population.

## Implementation

Start with per-source Gaussian reference means and regularized
covariances computed only on the training fold of the measured
contrasts. The half log likelihood ratio of two opposite means with
the same covariance is $z^\top\Sigma^{-1}\mu$. Under equal orientation
priors the posterior sign is its hyperbolic tangent. All component
weights and scale factors are invariant to sign. Learn odd adjustments
of those reference scores, convex mixture weights and a probability
of retaining the original orientation. All measurements are the
same 75 signed scalar readings. No second simulated experiment,
material label, original pressure level or reference frame is
available at deployment. Charge the doubled native reader pass to
the training and inference clocks.

* **Polarity** interpolates the native and sign-balanced estimators
  using an invariant trust score. It also supervises the native
  forecast and trains on the binary orientation loss. The reflected
  half of the latter is identical by construction.
* **LatentSign** sets native trust to zero. **Symmetric** directly
  returns and trains the odd component. **Positive** returns the
  original predictor. **Even** only trains the even component.
* **MetricSign** has fixed Gaussian sign references.
  **ShuffledSign** scrambles which law receives each sign score.
  **BlindSign** removes the linear references but keeps the
  learnable odd part. Additional controls vary the balance of
  native and symmetrized losses.

Evaluate the fixed-weight odd, even, native, sign-balanced and
reversed components with the same test receipt. In the simulated
reflection experiment the error of the native prediction for a
reversed case is the error of $o-e$ in forward coordinates. The
acquisition policy itself uses only sign-invariant pilot features.
All component scores are secondary diagnostics and never select a
different reader for a panel.
