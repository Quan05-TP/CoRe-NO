# Identifiability within a propagation bank

[Matrix construction](fiber.py) · [Diagnostic](fiberspace.py) · [Results](fiberspace.json) · [Tests](tests_fiber.py)

All configurations use the same 75 readings of one scalar. A takes a
latent spectral state to differences divided by the elapsed frame count
for adjacent measurements at the same station. There are 59 such
contrasts in Twelve and 55 in Thermal1Now. B takes that same state
to hidden increments. The remaining information in the 75 readings,
including spatial contrasts at a common time, is available to the encoder.
No observed center value is used.

For a measured contrast vector x, a minimum norm coefficient vector is
$A^\dagger x$. The set of solutions is

$$
A^\dagger x + (I-A^\dagger A)h.
$$

Under full row rank this gives exactly x for every h. If $A=U S V^T$,
the deterministic part of the hidden field is $B V S^{-1} U^T x$,
while unresolved changes lie in the range of $B(I-VV^T)$. We use the
top 128 right singular vectors of the latter operator. The inverse
can amplify perturbations. A shared attenuation, learned from the
readings, shrinks the coefficient for singular value s by
$s^2/(s^2+\alpha(x)^2)$. All three candidate fields have the
same predicted measured differences. They can disagree on the
internal response. The Exact control has no attenuation. When
attenuation is positive, measured and predicted differences can differ.

The table below holds the untrained spectral bank at 32 carrier pairs.
Each number is for the signed increment at the final queried time.
Null share is the squared Frobenius norm in the null directions divided
by total squared norm of the receiver map. Sensitivity is the RMS
response to isotropic noise with unit variance added to the vector
of differences. Physical observation noise need not be isotropic in
these coordinates.

|Layout|Condition number|Null share at depth 1|Null share at depth 5|Sensitivity at depth 5|
|---|---:|---:|---:|---:|
|Twelve|6.54|.767|.791|.628|
|Thermal1Now|203.26|.682|.755|3.613|

These fractions describe the reference geometry under an isotropic
distribution on the latent bank. The different conditioning of the
two geometries motivates testing a regularized inverse. The fractions
alone cannot measure predictability under the true nonlinear data law.
Both extrema change if we change the carrier count. For example, on
the short plan the condition number falls from 329 to 136 between 16
and 48 carriers, while the null share at depth 5 grows from .621 to .796.
This is why estimating condition number alone is insufficient. See the
[finite norm bounds](INTERVALS.md) for actual worst-case claims.

The independent [Scenarios](scenarios.py) model uses a four-point
distribution over learned propagation laws. In the shared version
the candidate fields start from the same coefficients. Each evolves
with its own wave speed, drift and diffusion. Free allows a distinct
initial coefficient perturbation under every law. Neither version
imposes the linear bank's difference constraint. For either model we
evaluate candidate diversity using the conditional energy score

$$
\sum_j p_j d(f_j,y)-\tfrac12 \sum_{j,k}p_jp_k d(f_j,f_k)
$$

where d is Euclidean length divided by the square root of dimension.
Its expectation is minimized by the conditional law when that law is
representable and the first moment is finite. The finite model also
optimizes the point loss, includes smoothing near zero, and has no
guarantee of recovering an interpretable physical parameter.
The reported point estimate uses a finite number of smoothed geometric
median iterations starting at the mean. All candidates share the
resulting weights across the entire missing field.

For recognized distribution models the [diagnostic](diagnose.py)
compares RMS dispersion with actual error both before and after dividing
by exterior standard deviation. It also ranks predictions by the ratio
of predicted signal magnitude to dispersion plus 0.003 times exterior
standard deviation. The upper half of that ranking is kept. Every other
item receives prediction zero and is charged at its full error. Compare
to ranking by normalized amplitude alone and by negative normalized
spread. All ranks are calculated within panel without outcome labels
and are exploratory batch diagnostics. They are excluded from the
primary comparison.
