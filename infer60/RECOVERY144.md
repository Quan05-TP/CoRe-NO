# H144 · A direct check of the external multipole correction

[Predictor](orbit144.py) · [Numerical checks and development](dev144.py) · [Results](probes144/mean.csv) · [Diagnostics](probes144/audit.csv) · [All scores](probes144/full.csv)

A consultation with Gemini Carbon High through the local Antigravity CLI suggested a response correction, a dispersion estimate and a two-axis validation mask using only a description of the observation task and previous results. The independent implementation and numerical tests ran on the cluster. No predictions, credentials or measurement files were supplied to that consultation. There is no third-party evaluation of the new reserve.

## Estimator

For an exterior proxy packet $i$, let $r_i=y_i-b_i$ be the centered error of H53. The same packet produces a matrix $\Phi_i$ of response directions. These are the three nonconstant cosine bands of H53 and the first and second angular harmonics of a regularized polynomial fit to the exterior increments. The mean band, increment monopole and acceleration monopole each vanish after centering. The Acceleration ablation instead adds nonconstant first and second acceleration harmonics at the nine pilots. The radius unit is the requested gap, and the actual exterior coordinates are used. No exact continuous rotation symmetry follows for irregular discrete arrays.

Fit one coefficient vector on the 20 proxy packets. Divide fields and basis by a common scale estimated within the training subset. Write $\rho_i$ for a smoothed RMS of the residual. Compute
$$
 g=\operatorname{mean}_i\Phi_i^\top r_i/(16\rho_i),\quad
 H_i=\Phi_i^\top\Phi_i/(16\rho_i),\quad
 M=\bar H+.25\operatorname{diag}(\operatorname{diag}\bar H+10^{-8}).
$$
With $LL^\top=M$ and $\nu=\|L^{-1}g\|_2$, measure the spatial and temporal dispersion of whitened gradients at the four locations and five times. Set $\tau$ to the square root of the sum of their mean squared deviations. Use the highest location or time mean of $\operatorname{tr}(H_iM^{-1})$ relative to its overall mean as $\gamma$, with a minimum of one. The step is
$$
 \delta=\gamma^{-1}(1-\tau/\nu)_+ M^{-1}g,
$$
defined as zero at $\nu=0$. For each held-out packet delete its whole location and its whole time, leaving $3\times4=12$ examples. Recompute the inputs to the coefficient fit, including its scale. Use the full step only if the sum of held-out unsquared RMS reductions is positive. All historical labels are exterior. There is one set of coefficients per history. The query can change the directions, never the historical labels.

## What is conditional

For a future residual $r$ and basis $\Phi$, suppose $r\ne0$ almost surely and the following expectations exist. In the same units define $g_0=\mathbb E\Phi^\top r/(16\|r\|)$ and $H_0=\mathbb E\Phi^\top\Phi/(16\|r\|)$. If $\|L^{-1}(g_0-g)\|_2\le e$ and $H_0\preceq\gamma M$, the **expected** change in RMS risk obeys
$$
 -g_0^\top\delta\ \le\ \Delta\ \le\
 -(\nu-e)\|\delta\|_M +\gamma\|\delta\|_M^2/2
 \ \le\ (e-\tau)_+^2/(2\gamma).
$$
The left inequality is the supporting hyperplane at the original residual. The right follows from the tangent upper bound on the square root, the metric Cauchy inequality and substitution of this particular step. For $\tau\ge e$ the ungated step has $\Delta\le-(\nu-\tau)_+^2/(2\gamma)$. The veto can reduce this improvement to zero. At a zero residual a movement costs its full norm, as in [H143](RECOVERY143.md). The estimates of $\tau$ and $\gamma$ are **not** guaranteed bounds on shift and curvature. The influence of measurement variation and activation must be checked empirically. The proof does not certify the measured data.

## Results on the same 12 development panels as H143

| Rule | Public 14 | Public 4 | Challenge 14 | Challenge 4 |
|---|---:|---:|---:|---:|
| H53 | .662705 | .444665 | 1.012553 | .621597 |
| Proposed | .662634 | .444384 | 1.012554 | .621597 |
| Remove two-axis veto | .662634 | .444384 | 1.012554 | .621597 |
| Remove dispersion term | .662394 | .444368 | 1.008628 | .624342 |
| Remove both | .662327 | .445797 | 1.008270 | .627635 |

At gap 14 the update is inactive on every acoustic and convection example. It activates on 14.35% of viscoelastic cases averaged across replicas. Removing both checks worsens the near result on the three challenges. The weak effect cannot be assigned solely to the final held-out veto. This diagnosis motivates learning the response dictionary and evaluating directions beyond amplitude calibration. A favorable error estimate on these data does not supply an independent win. All eight replicas passed deliberate corruption of the excluded location and time, a signed scale transformation, query isolation and a zero-input test.

[Archive hashes](probes144/manifest.json) `9e2c56dfcb572f0c7604e15ee085209a52cd1ad5687e8d266a074e118620c435`.
