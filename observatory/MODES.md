# H10 spatial modes and target dynamics

The model takes five normalized readings at 15 exterior locations and predicts
two future frames on the central 10 by 10 grid. It uses the same set of sensor
coordinates in all five frames. A layout can differ between batch elements.
There are no target task codes, medium maps or target interior measurements.
The source training loss sees paired observations and future fields. Each query
is processed in isolation at inference time.

## 1. Spatial representation

Eight dictionaries compete for each query. Four contain global sinusoidal
pairs with low, higher and anisotropic frequencies. Four contain localized
sinusoidal pairs with Gaussian envelopes. Every dictionary has five sine and
cosine pairs. Shared weights learn frequencies, packet widths and centers
from the source systems. An additional network adjusts frequencies by a
bounded offset using observed frame differences, energy and spatial first
moments. These features are invariant to jointly reordering sensors and values.
The encoder and decoder evaluate the same spatial functions at the given
exterior coordinates and at the 100 destinations. The motion and level
heads share these functions.

For one dictionary, let $H$ contain the 15 rows of exterior measurements of
the modes and $D$ their 100 interior rows. Subtract the mean over the 75
readings. For each observed frame recover $z_t = W(x_t-\bar x)$ using

$$
W \simeq (H^\top H+\alpha I)^{-1}H^\top.
$$

The positive ridge $\alpha$ lies between 0.16 and 0.81. We use ten
Newton–Schulz iterations starting with the reciprocal matrix infinity norm
times identity. For a positive definite matrix $A$, the initial inverse
residual has spectral radius below one because
$\lambda_{\max}(A)\leq\|A\|_\infty$, and each iteration squares the residual
in exact arithmetic. A fixed iteration count leaves an approximation.
Use FP32 with TF32 disabled. No matrix factorization or data-dependent
host synchronization is required in the training graph.

## 2. Per-query dynamics

Interpret each pair in $z_t$ as a complex coefficient. Conditional on the
encoded trajectory and one dictionary, estimate each pole by

$$
\lambda =
\Pi_{|\lambda|\le1}
\frac{\sum_{t=0}^3 \overline{z_t}z_{t+1}+\beta\lambda_0}
     {\sum_{t=0}^3 |z_t|^2+\beta}.
$$

This is the constrained minimizer of
$\sum_{t=0}^3|z_{t+1}-\lambda z_t|^2+\beta|\lambda-\lambda_0|^2$.
Completing the square gives a positive scalar times the squared distance
to the unconstrained fraction. Projection onto the unit disk enforces the
constraint. Source-learned pole defaults and positive $\beta$ regularize
unexcited modes. At horizon $j=1,2$, apply
$R_j = D\,\mathrm{blockdiag}(\lambda_1^j,\ldots,\lambda_5^j)$ in real
two-coordinate representation. The single-candidate estimate is
$\bar x+R_jW(x_4-\bar x)$. Mixture weights are a softmax of an MLP score,
trainable log prior and observation reconstruction penalties. Its features
include temporal and spatial fit residuals, signal activity and pole properties.
All five observed frames enter this fit. Neither its residuals nor the candidate
weights are out-of-sample likelihoods.

The poles follow a short-window, time-invariant, uncoupled approximation.
Shear, unknown forcing, strong transient growth, coupling or reflections can
break it. Dictionary sharing is a modeling assumption beyond the calibrated
synthetic controls in [conditional.py](conditional.py).

## 3. Target identifiability, amplification and calibration inputs

For each candidate and each target row $r$ of $R_j$, compute the fraction

$$
u(r)=\frac{\|r-rWH\|^2}{\|r\|^2+10^{-5}}.
$$

This measures unresolved signal including regularization attenuation. Without
regularization and with the exact pseudoinverse, the numerator is the
squared magnitude of the component along the null space of $H$. In H10 it
is a proxy. For motion, compute the same quantity using $R_2-R_1$.

For a single target row let $\ell=rW$. The conditional coefficient of the
last-frame readings is $\ell$, plus a centering term applied to every reading.
For independent unit-variance perturbations to all 75 normalized observations
the squared coefficient norm is

$$
\|\ell\|^2+\frac{1-(\ell\,\mathbf 1)^2}{75}.
$$

The analogous expression for motion replaces the 1 by 0 because the added mean
cancels. These calculations condition on the fitted dictionary, poles, mixture
weights and upstream normalization. They exclude derivatives of those objects
and the output gate. They describe the candidate responses before fusion with
the initial analytic predictor. The model also measures weighted disagreement
of candidate predictions at each target. All candidates can agree and be wrong.

Denote the mixture-averaged unresolved fraction by $U$, weighted conditional
squared noise gain by $N$, disagreement variance by $V$, weighted exterior
reconstruction MSE by $E$, and mean squared exterior time difference by $A$.
The raw calibration scores use separately computed $U,N,V$ for motion and
levels in the following expressions.

$$
s_{\rm level}^2=0.0025+V+0.0025N+0.05E+0.05U,\qquad
s_{\rm change}^2=0.0001+V+0.0025N+0.05(E+U)(A+0.001).
$$

The fixed scales are heuristics in normalized units. Any coverage claim
requires separate evaluation under transfer. A source quantile cannot
guarantee coverage on an arbitrary unseen family.

The final predictor blends the weighted modal and analytic predictions with
a separate gate per target for midpoint and increment. Features measure
the distance between the two predictors, analytic prediction magnitude,
activity and exterior reconstruction error. Additional risk inputs are
disagreement, conditional noise amplification, unresolved signal and motion
scale. A learned function plus a fixed negative contribution of these risk
inputs sets each logistic gate. Training can compensate for the fixed penalty.
An untrained model already proposes a nonzero update. To permit common
fallback, include the untouched analytic prediction in model selection.

## Controls and interface

| Variant | Intervention |
|---|---|
| full | All dictionaries, trajectory-specific poles and predictive risk gates |
| static | Use learned default poles for every query. The dictionary adjustments and mixture weights still adapt |
| single | Retain only the first global dictionary. Capacity and local kernels also change |
| blind | Omit six explicit risk inputs and their fixed penalty from both gates. Exterior residuals and candidate scoring remain |
| direct | Use the mixture alone. Ignore the analytic prior and bypass the blend |

With a missing prior, any variant emits the unblended mixture. The direct
control also omits the prior if one is explicitly supplied. The return value
of the forward pass is a pair of tensors with shape [batch,2,100] for the
future samples and raw level scales. For the full model,
```python
from observatory.modes import ModalOperator

model = ModalOperator("full").to(x.device)
prediction, level_scale = model(x, xy, prior)
aux = model.diagnostics(x, xy, prior)
change_scale = aux["motion_scale"]  # [batch,100]
```

The diagnostics also include modal predictions, gates, spread, noise gain,
unresolved fractions, exterior mismatch, mixture weights and poles. With
a bypassed blend the reported gate is unused. Scale outputs of the blind
control still contain the diagnostics for reporting.

Run `python -B -m unittest observatory.test_modes -v` in the repository
root to check gradients, inverse approximation, pole recovery, sensor
permutations, layout changes, query isolation, translation equivariance,
vanishing activity, rank-deficient inputs and the conditional noise identity.
