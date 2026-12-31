# H124–H125 · What exterior measurements identify about spatial response

[Signed propagation test](phase124.py) · [Development runs](dev124.py) · [Displacement audit](rank125.py) · [Ranks](probes125/rank.csv) · [Numerical witnesses](probes125/witness.csv) · [Control scores](probes125/phase.csv)

The hidden patch and the exterior arrays can be studied without choosing an evolution equation. Consider a single stationary field of signed increments on the integer lattice. Write $T$ for the 16 hidden sites, $X$ for the 33 paired sites on Dense and $M$ for an exterior array with known population second moments. Use $P=I-11^\top/16$ on $T$ and any orthonormal contrast matrix $H$ on $X$ with 32 rows. The covariance of $H u_X$ is $A$. The cross covariance of $P u_T$ and $H u_X$ is $B$.

## Population identification theorem

Assume the covariance is unrestricted except for translation invariance, scalar symmetry $K(v)=K(-v)$ and positive definiteness. Suppose $X\subseteq M$ up to translation. Assume the complete population covariance of $u_M$ is known, with $A$ positive definite. The best linear response to $H u_X=x$ is $BA^{-1}x$. For a missing displacement class $e$ in $(T-X)\setminus (M-M)$ after scalar symmetry, write $D_e(t,s)=1_{\{t-s\in e\}}$ and $C_e=P D_e H^\top$.

1. The full response matrix is determined for **all** admissible laws exactly when every $C_e=0$. For attainable input covariance in the interior, in the sense of a spectral density bounded away from zero on the whole torus, the dimension of local response-matrix ambiguity is the rank of the matrix with columns $\mathrm{vec}(C_e)$.
2. At a fixed interior law and request $x$, the identifiable scalar contrasts are exactly the vectors orthogonal to all $C_e A^{-1}x$. This space can be larger than the law-identification space. No complete recovery claim follows for the realized random residual.
3. If historical and current covariance agree up to a common positive scale and history covers all the missing displacements, the best linear response is identified at population level. For Gaussian centered observations it is also the conditional mean. For finite data a model still has to estimate the moments and check for drift.

**Proof.** Every measured displacement determines its covariance value, leaving a linear combination of the $C_e$ in the unknown part of $B$. Right multiplication by $A^{-1}$ is an invertible linear transformation of this matrix space. Every sufficiently small independent perturbation of finitely many unknown $K(v)$ and $K(-v)$ is feasible at an interior law. The sum of its absolute Fourier coefficients bounds the change of spectral density uniformly. No measured covariance changes. This proves both implications and the rank statement, and contraction against $x$ gives part 2. Common scaling cancels in $BA^{-1}$. The Gaussian assertion follows from linear conditioning. Boundary spectra can impose further restrictions. The argument also works with additional finite square symmetries by perturbing one orbit at a time. We report other geometries as linear-map diagnostics without assuming this scalar theorem applies to arbitrary multichannel fields.

## Concrete design

The 528 pairs are ordered target-to-sensor pairs. They are not independent samples. An 81-site array uses the history before adding the 16 actually measured proxy cells. The 97-site array contains these translated cells and all paired inputs and has full displacement coverage by design. It has no reading in the missing region. The ranks refer to ambiguity in a matrix with 16 rows and 32 columns, not 205 independent spatial field components.

| Gap | Measured sites | Covered pairs | Missing scalar classes | Ambiguity rank |
|---|---:|---:|---:|---:|
| 14 | 33 | 19 | 207 | 205 |
| 14 | 81 | 349 | 76 | 76 |
| 14 | 97 | 528 | 0 | 0 |
| 4 | 33 | 416 | 32 | 31 |
| 4 | 81 | 528 | 0 | 0 |
| 4 | 97 | 528 | 0 | 0 |

Full radial tying on the 33 current sites retains ambiguity ranks 43 and 19 respectively. The SVD uses absolute tolerance $10^{-9}$. The separate pilot row in the table file only measures coverage of the **same full packet**. It does not imply that the nine pilot sites by themselves identify its covariance.

## An explicit impossibility result and its limits

Set $v=(-17,-11)$ at gap 14 or $(-2,-4)$ at gap 4. For $s\in\{-1,1\}$ define a Gaussian stationary field with $K_s(0)=1$, $K_s(v)=K_s(-v)=.48s$ and all other covariances zero. The spectral density $1+.96s\cos(v^\top\omega)$ is positive. Neither within-$X$ nor within-$T$ differences include these offsets. The distribution of **all current exterior increments** is identical and the conditional means given the centered increments are $\pm Qx$ for $Q=.48 C_e$. Earlier values can be identical constants in both models if the covariance can change at the current request. Under this construction even the additional older current measurements give no side information. This does not imply that smooth wave trajectories are white noise.

For estimators of $P u_T$ observing only $x=H u_X$ and evaluated in mean squared RMS, the average excess over the two oracles is
$$
  \mathbb E \|\hat y(x)\|^2/16+\|Q\|_F^2/16.
$$
The larger of the two excesses is at least this large. The zero estimate attains the minimax excess $\|Q\|_F^2/16$, numerically .05269091 and .07936364. The squared-risk statement uses centered **inputs** and does not transfer its constants to the sum-of-RMS benchmark or to a predictor also using the spatial mean. The two full-input laws still agree on the observations. An independent set of proxy measurements with invariant covariance distinguishes the two distributions, and at population level selects the correct sign. Under drift this argument can fail completely.

## Does a learned odd component transfer?

H124 uses exterior spectra and fits complex coherence at the single-step midpoint and at separate five-, ten- and fifteen-frame differences. The sign of the large-step sine is corrected with a short-step estimate of absolute phase. A convolution around a wave vector includes the conjugate with its orientation reversed. Forward and reverse change the sign of the fitted odd cross-spectrum, holding both marginal spectra and the even component fixed. Omit averages the two conditional means before clipping. Marginal conditions only on increments. It is a different intervention from setting the odd cross-spectrum to zero. The [test](dev124.py) reversed the odd component, compared a shorter batch and removed other requests on three histories per panel. The maximum relative discrepancy was below $1.4\times10^{-9}$.

| Development group | Gap | Signed | Reverse | Omit | Marginal |
|---|---:|---:|---:|---:|---:|
| Public | 14 | .889074 | .887815 | .887926 | .874797 |
| Simulation | 14 | .867454 | .875799 | .870482 | .870170 |
| Public | 4 | .734836 | .739425 | .736141 | .727277 |
| Simulation | 4 | .260358 | .269600 | .264024 | .263718 |

The marginal model is stronger than the proposed direction on the public development aggregate at either gap. The reverse comparison does not support a general advantage for the correct direction. The spatial ambiguity theorem and this empirical failure are separate results. No numerical gap for an arbitrary PDE follows from the theorem. All observations, fitted spectra and score computation remained on the cluster. [Digest list](probes125/manifest.json), archive SHA-256 `cb2ea68e6893940e2d325ae6b530872dcf47aa2ed513f238e86a5cb1ad9438e4`.
