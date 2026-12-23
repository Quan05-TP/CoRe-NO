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


### Long and short historical measurements

[Long](polar22long.json) and [short](polar22short.json). These initial
CPU diagnostics used the same 2,304 updates, 128 examples per update,
seed 929419, equal-sampling rule, reduced original training bank and
validation rule as the [earlier screens](SHARE.md). Different training
costs. Only the simulator-selected snapshots are shown. Steps denotes
the selected step. Layer, Gauss and Heating use percent reduction
of the mean central RMSE vs zero update. Deep and pair use reductions
of pooled squared error in the signed depth-five quadrature and
depth-one to depth-five complex product, respectively, relative to
zero, including the mean. [Precise implementation](diagnose.py).
Ocean, Pressure and Maze are included in the linked records.

#### Long

|Model|Steps|Layer|Gauss|Heating|Layer deep|Layer pair|Gauss deep|Gauss pair|Heating deep|Heating pair|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Polarity|1920|14.45|23.14|9.96|18.31|9.96|20.31|18.22|9.05|7.27|
|Symmetric|1920|9.14|18.92|4.77|10.67|5.77|16.57|12.83|6.49|1.52|
|LatentSign|2304|13.37|22.40|11.87|17.58|9.07|19.20|19.00|10.04|8.12|
|Positive|2304|15.78|23.80|11.65|18.85|11.60|20.80|19.95|14.35|9.91|
|Even|1536|12.54|22.50|9.00|19.01|6.97|20.91|18.94|13.92|9.21|
|ShuffledSign|1920|12.69|23.33|12.28|15.51|8.45|19.15|17.30|12.84|7.75|
|BlindSign|2304|12.85|23.21|13.17|18.29|9.42|18.54|16.77|13.47|8.65|
|RobustSign|2304|13.19|22.21|12.93|17.40|8.92|18.16|19.07|10.14|7.23|

#### Short

|Model|Steps|Layer|Gauss|Heating|Layer deep|Layer pair|Gauss deep|Gauss pair|Heating deep|Heating pair|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Polarity|2304|13.88|19.66|13.55|17.67|9.78|17.23|16.41|17.37|11.01|
|Symmetric|2304|7.74|13.67|6.55|12.12|9.47|12.11|9.61|14.36|7.26|
|LatentSign|2304|10.89|16.88|13.43|14.85|10.70|16.41|10.46|16.08|9.46|
|Positive|1920|13.02|19.84|10.91|16.05|10.54|16.31|14.64|14.84|8.57|
|Even|2304|12.51|19.44|14.80|11.16|8.02|15.88|11.16|14.91|3.85|
|ShuffledSign|2304|11.41|18.29|13.66|16.11|11.70|16.88|13.10|18.51|13.48|
|BlindSign|1920|9.84|16.14|11.46|14.73|11.33|16.26|12.10|13.51|9.01|
|RobustSign|2304|10.97|17.02|13.00|13.97|11.04|14.58|9.61|17.65|10.43|

The global reversal symmetry incurs large losses on all three tasks,
including −5.31 and −4.22 percentage points vs Polarity in the two
long acoustic columns. The native predictor Positive nevertheless
beats Polarity on both of these columns. On short Heating, Even alone
reaches 14.80% vs 13.55% for Polarity, but only 3.85% vs 11.01% on
the cross-depth product. A model insensitive to reversal of the whole
input can still vary with **relative** signs and timing. ShuffledSign
is particularly strong there. Absent more evidence neither the inferred
orientation nor a more interpretable propagation mechanism explains
these historical rankings.

~~~sh
python -Bm observatory.h22.broad SIM BLOCKS long.jsonl Twelve Polarity,Symmetric,LatentSign,Positive,Even,ShuffledSign,BlindSign,RobustSign 2304 929419
python -Bm observatory.h22.broad SIM BLOCKS short.jsonl Thermal1Now Polarity,Symmetric,LatentSign,Positive,Even,ShuffledSign,BlindSign,RobustSign 2304 929419
~~~
