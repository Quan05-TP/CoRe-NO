# H11 exterior-to-interior change estimator

[operator_net.py](operator_net.py) takes a batch of five normalized scalar
frames at 15 exterior sites, their row and column coordinates, and a
SpectralProbe forecast of two future fields at the 100 blind locations.
Each sample has its own site layout, fixed across frames. The method
retains the prior midpoint and corrects its signed change. It does not
attempt to improve the static background. No auxiliary loss or target
task identifier enters the operator. Model selection, layout acquisition
and any separate distribution-shift guard are outside this module.

## Learned covariance

Let $z_t$ be the readings at frame $t$ for $t=0,\ldots,4$. Stack the four
observed differences $v_t=z_t-z_{t-1}$ in time-major order at relative
times $-3,-2,-1,0$. We seek the difference from future frame 5 to future
frame 6 at time $+2$. This gives 60 scalar inputs to the regressor, and
the original five frames supply the context used to construct its kernel.

The three kernels below form a positive semidefinite mixture for each
fixed context. They contain no prescribed harmonic basis. A shared MLP
maps continuous coordinates $(r/5,t/2)$ to bounded deformations $d_j$
and two-dimensional features $\phi_j$ for each component. Coordinates
$r$ are grid offsets from $(9.5,9.5)$. A second MLP transforms prefix
statistics into weights $w_j$ summing to one, length scales $\ell_j>0$
and velocities $u_j$. Learned global offsets and widths are shared
across trajectories. For location-time pairs $a,b$ the kernel is

$$
f_j(a) = [(r_a-u_j t_a),\,t_a]/\ell_j + 0.5\,d_j(a),
$$

$$
k(a,b)=\sum_{j=1}^{3}w_j
\left[0.3+\phi_j(a)^\top\phi_j(b)\right]
\exp\left(-\|f_j(a)-f_j(b)\|^2/2\right).
$$

For fixed context each summand is a positive coefficient times the
product of a Gaussian kernel on the transformed coordinates and an
inner product including a constant channel. Hence its Gram matrix is
positive semidefinite. Cross-covariances may be negative. This is a
learned conditional model. Positive semidefiniteness alone does not
ensure a physically correct covariance or identifiable interior state.

Let $K$ be the Gram matrix on the exterior increments, $C$ the
interior-to-exterior covariance, and $\alpha\in(0.04,0.26)$ the learned
ridge. The predicted change is

$$
q=L v,\qquad L=C(K+\alpha I)^{-1}.
$$

The implementation estimates the inverse with ten Newton–Schulz steps,
initializing with the identity divided by the largest absolute row sum.
The iteration is approximate, fixed length and CUDA-graph compatible.
Use FP32 without TF32 for the solve. The operator also computes
$V_i=\max(0,k(i,i)-(LC^\top)_{ii})$, relative variance reduction
$c_i=\operatorname{clip}(1-V_i/k(i,i),0,1)$ and row norm $\|L_i\|$.
These quantities describe the conditional linear map with the kernel
held fixed. They are proxies for uncertainty and amplification.

## Conditional self-check

The contextual MLP uses the first four frames. They are re-centered
and re-scaled using those four frames only. Eleven statistics describe
three consecutive increment energies, two second-difference energies
and six spatial first moments. The same kernel predicts the final
observed increment $v_4$ from $v_1,v_2,v_3$ with a separate masked
ridge solve. The 15 omitted coefficients are exactly zeroed. The
actual interior estimate uses the unmasked system. These two inverses
are evaluated in a single batched call.

For probe prediction $b$, the normalized mismatch is

$$
e=\frac{\operatorname{mean}[(b-v_4)^2]}
        {0.01+\operatorname{mean}(v_4^2)}.
$$

Here the numerator means the average of squared pointwise residuals.
A second feature measures the probe's signed agreement with $v_4$.
The predictive check is conditional on the selected layout. If a
two-stage policy used all five pilot readings to choose that layout,
the layout itself can transmit information about the final pilot
frame. Thus this is a consistency diagnostic at fixed geometry, not
an independent prospective evaluation of the acquisition policy.
Changing an upstream five-frame normalization only rescales the
physical increment prediction, up to floating-point precision and
the small-variance floor. The score, as distinct from the withheld
prediction, considers the observed fourth difference.

## Separating shrinkage from an additional direction

Let $p$ be the difference in the supplied prior. The proposed direction

$$
v_\perp=q-p\frac{p^\top q}{p^\top p+10^{-6}}
$$

approximately removes the prior component over the full 100 sites.
The output difference is $(1-s)\odot p+g\odot v_\perp$. Each shrinkage
$s_i$ lies between 0 and 0.4, and the signed factor $g_i$ is bounded
in magnitude by $0.55(0.04+0.96c_i)/(1+e+0.2\|L_i\|)$. A shared
pointwise MLP determines both from the probe diagnostics, speed scale,
conditional variance and capture, amplification, prior magnitude,
new-direction magnitude and prior RMS. This gate can switch the sign
of a correction. Pointwise gating and spatial restriction to the central
16 sites can reintroduce a projection on the prior. The decomposition
does not imply exact orthogonality of the final measurements.

Diagnostics include the ungated proposal, new direction, signed gate,
shrinkage fraction, held-out increment prediction, mismatch and change
risk. For $h=0.025+\sqrt{\operatorname{mean}(v^2)}$ with a small positive
numerical floor the raw risk scale is

$$
h\sqrt{0.025+V_i+0.02\|L_i\|^2+0.2e}.
$$

This score is in normalized units. Uncertainty intervals require external
calibration. No transfer coverage guarantee follows from the score.

| Variant | Intervention |
|---|---|
| full | All features and both correction terms |
| fixed | Retain learned spatial warp and shared propagation parameters, disable query-conditioned velocities, lengths and mixture weights |
| nocheck | Remove final-frame mismatch and agreement from the prediction gate and shrinkage path. Keep both in diagnostics only |
| shrink | Delete the additive new direction. The shrinkage scorer still sees the proposal and self-check |

The last control isolates what the new direction adds beyond spatially
varying conservative rescaling. A training improvement over the analytic
prior does not imply an improvement over this control.

## Verification

Run `python -B -m unittest observatory.h11.test_operator_net -v` at the
repository root. The generated-input tests exercise CPU differentiation,
positive semidefiniteness, the ridge approximation, the absent final-frame
Jacobian of the probe, upstream normalization, mixed layouts and permutation
invariance, zero activity, and CUDA graph training when CUDA is present.
