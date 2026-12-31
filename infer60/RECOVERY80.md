# H80 · When can a hidden response be recovered without identifying the equation?

[Geometry](RESERVE80.md) · [Transfer fit](flow80.py) · [Risk solver](radius80.py) · [Independent check](radius_check80.py)

## The target of identification

Write $m=(u_{t+1}+u_t)/2$ and $d=u_{t+1}-u_t$ for two successive measured fields. Spatial offsets common to an entire measurement slice are removed. For a deterministic multiplier $T(k)$ acting on one Fourier component, the ratio is $d/m=2(T-1)/(T+1)$ whenever the denominator and the component are nonzero. At $T=-1$ the midpoint vanishes. In the more general stationary second-moment model write the joint spectral matrix as

$$
S(k)=\begin{pmatrix}a & c-id_0\\c+id_0 & b\end{pmatrix},\qquad
a,b\ge0,\quad c^2+d_0^2\le ab.
$$

Among complex scalar responses from $m$ to $d$, the best linear coefficient is $(c+id_0)/a$ for $a>0$, by completing the square. Its residual variance is $b-(c^2+d_0^2)/a$. The reduction from allowing a phase-sensitive coefficient compared with a real coefficient is $d_0^2/a$. For $a=0$ the cross term is zero by positivity. The real part of $(c+id_0)\exp(i k^\top r)$ is $c\cos(k^\top r)-d_0\sin(k^\top r)$. Swapping time order negates both cross components when the increment changes sign. Reversing the spatial phase alone negates the imaginary component. These are distinct interventions.

The implemented coefficients refer to overlapping frequency bands whose contribution is integrated over a Gaussian packet and its conjugate at the opposite frequency. Each atom is a positive semidefinite spectral measure because its spatial weight is nonnegative and its two-channel power matrix is positive semidefinite. The sum is a real covariance. Packet coefficients are estimates from finite observations. The single-mode identity does not prove unique recovery of the individual packet coefficients, or an exact continuous PDE. A velocity and sampling interval that preserve velocity times interval have indistinguishable sampled advection. Directions of the effective phase can survive this ambiguity.

## A response can be identified across indistinguishable laws

Let $\ell$ index compatible laws with linear observation $A_\ell$ and target $B_\ell$ on latent states in finite dimensional spaces. For all unrestricted states and all law pairs, a single point predictor exists exactly when

$$
\ker [A_i,-A_j]\ \subseteq\ \ker [B_i,-B_j]\qquad\text{for all }i,j.
$$

Necessity follows by evaluating the predictor on a common observation. For sufficiency define it on the union of the observation ranges by taking any representative. The inclusion makes that choice immaterial. A predictor defined this way may be piecewise linear rather than globally linear. A single linear map on the ambient observation space exists precisely when the same kernel inclusion holds for the *horizontal stack of all observation maps* and the corresponding target stack. This follows by factoring the latter through the image of the former. Pairwise intersections by themselves do not control linear relations involving three ranges. For example in two dimensions let the ranges be the lines through $(1,0),(0,1),(1,1)$ with respectively scalar targets $0,0,1$ at the three indicated points. All three lines agree at their only intersection but no common linear predictor exists.

For a fixed observation with noise and bounded states, take the union $F$ of attainable target vectors across the compatible states and laws. For a scalar target projection, any diameter $D$ imposes absolute error at least $D/2$ in the worst case by the triangle inequality. The midpoint of the enclosing interval attains the lower bound. In a vector norm, the radius of the smallest enclosing ball is the exact pointwise minimax error. It can exceed $D/2$. Neither a rank computation at one law nor a best-fit curve establishes the diameter over all laws.

## A computable robust risk for a finite set

After fitting and checking exterior locations, let the retained *conditional* distributions have means $\mu_j$ and variances $v_j=\mathbb E_j\|Y-\mu_j\|^2$, with the squared norm defined as average square over the 16 sites. Their worst mean-square risk at $x$ is $\max_j L_j(x)$ for $L_j(x)=\|x-\mu_j\|^2+v_j$. The optimization is over Euclidean vectors of spatial contrasts, and the finite conditional distributions can also be mixed adversarially. This is a different estimand from mean RMS over a test set.

For any probability vector $p$, the mixture risk is minimized at $\bar\mu=\sum p_j\mu_j$. Therefore

$$
\underbrace{\sum_j p_j(\|\mu_j-\bar\mu\|^2+v_j)}_{D(p)}
\quad\le\quad R_*=\min_x\max_j L_j(x)\quad\le\quad
\max_j L_j(\bar\mu).
$$

Equality is achievable. At the minimizer of the convex coercive maximum, zero lies in the convex hull of the active gradients $2(x-\mu_j)/16$. Choose those convex weights and all active losses coincide with the average. For a directly implementable iteration let $k$ maximize the current loss. Along $p+\alpha(e_k-p)$ the dual increases by $\alpha(\max L-D)-\alpha^2\|\mu_k-\bar\mu\|^2$. Clip its maximizer to $[0,1]$ and retain the lower and upper bounds even without convergence. The lower bound uses the centered formula to avoid cancellation in the difference of two squared norms. The solver's duality gap quantifies optimization error only.

**Failure under misspecification.** Suppose some retained conditional mean differs from the true conditional mean by at most $\epsilon$ in the target norm and the corresponding true variance is at most $v_j+\eta$. At the computed predictor, conditional squared risk is at most
$$
U + 2\epsilon\sqrt{U} + \epsilon^2 + \eta,\qquad U=\max_j L_j(\bar\mu),
$$
by the triangle inequality and $v_j\ge0$. If the true distribution is within that error of a mixture, the same proof uses the mixture variance including the variance of the means. Without such a discrepancy condition the formula supplies no guarantee. A truth that adds an unobserved component of arbitrary size while leaving observations fixed is an immediate counterexample.

## What can finite exterior moments constrain?

Let $\theta$ be any real vector of packet powers and cross powers, $M\theta$ the vector of available linear covariance entries and $B\theta$ the vector of required entries. On an unrestricted linear span, exact determination of $B\theta$ from $M\theta$ is equivalent to $\ker M\subseteq\ker B$. If the admissible set has a nonempty interior and the inclusion fails, a sufficiently small multiple of a null direction can perturb an interior point in both directions without violating positivity. For a measured vector within $\epsilon$ of $M\theta$, the error of the linear moment predictor $BM^\dagger$ is bounded by

$$
\|B(I-M^\dagger M)\theta\|+\epsilon\|BM^\dagger\|.
$$

The first term is ambiguity under noiseless moments, the second instability. This statement concerns second moments, not unique recovery of a sampled random field. A useful consequence for a conditional linear predictor is obtained by writing $K=CA^{-1}$ with $A$ the regularized measured covariance and $C$ the cross covariance. If both measured covariance matrices have eigenvalues at least $\lambda>0$, then
$$
\|K-K'\|\le \|C-C'\|/\lambda+
\|C'\|\|A-A'\|/\lambda^2.
$$
This follows from the resolvent identity. A tight spectral fit with a small nugget can still be an unstable extension.

The observations in a single record are dependent. A held-out corner may have dynamics different from the target. Consequently the model score, candidate survival, side checks and predictive variance are empirical diagnostics. A statement of distribution-free coverage would require additional assumptions or exchangeable calibration data.
