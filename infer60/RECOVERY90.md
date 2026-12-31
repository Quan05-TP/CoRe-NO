# What added value can historical observations establish?

[Pair construction](paired90.py) · [Development diagnostics](probe90.py) · [Conditional risk assumptions](RECOVERY84.md)

## A test of identification separate from average field error

For one paired experiment the paid current packet is the same vector $q$ for both states. The histories are $h_0,h_1$. The target $y_i$ is a signed change, projected off the constant mode in each patch. Use the norm $\|a\|=(\sum_j a_j^2/16)^{1/2}$. A predictor that only sees $q$ has paired loss at least $\|y_1-y_0\|$ by the triangle inequality. The midpoint attains it within this pair. A randomized predictor looking only at $q$ cannot improve this in expectation, even under independent prediction noise, since its marginal output law is the same for both states. Sum the bounds and divide by the common sum of the two target norms over all pairs. If multiple pairs share the same $q$ this sum remains a lower bound and need not be sharp.

The proof still holds conditional on source weights or arbitrary public metadata shared between the two observations. It only applies when branch identity, example order, file, physical coefficients and the other request are hidden. For $f_i=f(h_i,q)$ the same inequality on the two residuals gives

$$
\|y_1-y_0\|-\sum_i\|y_i-f_i\|
\le \|y_1-y_0\|-\|(y_1-y_0)-(f_1-f_0)\|\le\|f_1-f_0\|.
$$

Beating the bound demonstrates that history resolves some otherwise unobservable response. A positive gain from keeping the correct history over swapping histories is a weaker association test. A predictor can pass this swap test and still have poor absolute error. The swap is the corresponding other physical solution with the *same* paid packet. If the histories also coincide the bound applies to the complete estimator. Any claim of universal recovery with unrestricted hidden forcing then fails.

Squared error gives a more specific decomposition. Let bars and deltas denote the midpoint and full difference of a pair. The mean squared error over the two worlds is
$$
\|\bar f-\bar y\|^2+\tfrac14\|\Delta f-\Delta y\|^2.
$$
Its change under swapping the two forecasts (swapped minus correct) is the inner product $\langle\Delta f,\Delta y\rangle$. History can have the right sign and still make the response worse than the best joint midpoint if its norm or mean is wrong. This identity motivates separate alignment and amplitude checks, and a loss on the contrast. All primary empirical ratios still use the sum of norms.

## Designing pairs without a bespoke observation channel

On a 160-cell periodic domain, choose 104 distinct nonzero wavevectors, one of each conjugate pair. For each $k$ take both cosine and sine features with common radial weight and coordinate phase $k\cdot x\mp\omega(k)t$. The law can be advection, a cubic anisotropic dispersion, advection with diffusive attenuation, or the two travelling branches of a wave with $\omega(k)=c\|k\|$. The last example changes an unobserved initial rate while retaining the same wave equation. Let $Q_+,Q_-$ be the two forward maps from initial Fourier coefficients to the 75 paid current measurements. Maps for historical and target measurements follow from the same trajectories.

* **Reverse** projects a standard normal coefficient vector onto the null space of $Q_+-Q_-$. The two trajectories have identical initial fields and different evolution.
* **TwinState** projects a pair of independent standard normal coefficient vectors onto the null space of $[Q_+,-Q_-]$. The resulting pair is dependent with potentially different initial fields. These projected Gaussians are regular conditional laws of the starting random variables given the linear equality. This follows by an orthogonal decomposition into the row space and its orthogonal complement. It deliberately selects exact ambiguities. Their prevalence is not estimated here.
* **Unseen** adds an arbitrary localized perturbation at the final unmeasured patch. For example a smooth source can excite a compactly supported spatial function between the last two instants. Choose any smooth interpolant of the 16 specified values, zero outside the gap, and apply the differential operator to its time-modulated value to obtain an admissible forcing if forcing is unrestricted. This is a negative control outside the unforced model.

The construction checks the maximum absolute mismatch of the two independently propagated packets relative to the maximum magnitude on either complete measured path. It supplies the identical float32 packet twice after the check. The comparison therefore cannot exploit roundoff differences. Historical values are float32 and the target uses unrounded double fields. The mode, branch, forcing and construction details never enter the estimator. Sampling seeds across the three interventions are shared, so they are dependent. The verification set is for development only. The final seeds require a frozen model.
