# Exterior recovery under region shift

[Observation protocol](RESERVE80.md) · [Schur calculation](polar82.py) · [Learned residual](transfer83.py) · [Robust test](rule84.py) · [Development verification](panel85.py)

## A common estimand

The field can have an arbitrary unknown level. The primary target $Y$ is the change on 16 cells after subtracting its average. Use the norm $\|a\|^2=\sum_{j=1}^{16}a_j^2/16$. Report the mean change separately as well as the total error on the original signed change. The test denominator is common to all methods. A reduction of the sum of RMS errors is therefore directly relevant. The first two results below address squared errors or the feasibility of linear prediction. The last result uses the actual RMS objective.

## How much can dynamics explain after knowing the spatial pattern?

Write $D$ for the measured change, $M$ for a measured auxiliary channel such as a midpoint or previous change, and use mean-zero variables. Work in the Hilbert space of random variables with finite second moments. Let $P_D$ denote linear projection onto the span of $D$. The unexplained quantities are $R=Y-P_DY$ and $U=M-P_DM$. With $C=\mathbb E[RU^\top]$ and $S=\mathbb E[UU^\top]$, the optimal extra linear prediction is $CS^\dagger U$. Indeed a vector in the kernel of $S$ has zero projection on $U$ almost surely and thus belongs to the kernel of $C$. Expanding the square gives, for any proposed matrix $B$,

$$
16\{\mathbb E\|R\|^2-\mathbb E\|R-BU\|^2\}
 = \|CS^{\dagger/2}\|_F^2
 -\|(B-CS^\dagger)S^{1/2}\|_F^2 .
$$

Here $S^{\dagger/2}$ denotes the positive square root of $S^\dagger$. The first term is the recoverable energy. The second is the transfer penalty. An exactly learned direction of propagation need not add recoverable energy. Nor does positive energy on the source imply a gain on another region. A zero residual cross moment precludes any improvement from this linear update, even with unlimited optimization. It does not preclude a nonlinear estimator.

For a target direction $v$, the attainable gain is $v^\top CS^\dagger C^\top v$ in scalar mean square. Whitening the target residual by its covariance on the supported subspace gives the squared canonical correlations. Equivalently, for any unit contrast $v$ and any candidate linear predictor in that direction, a positive gain requires its transfer penalty to be less than that recoverable energy. This calculation uses an actual joint distribution. With finite history all of these terms are model dependent.

The spectral estimator forms each candidate jointly for $D,M,Y$ and uses the Schur complement. The directional term of the cross spectrum has odd displacement symmetry. Interventions on that term preserve both marginal power spectra. The implementation normalizes, bounds and averages model outputs. The identity applies to a fixed linear update before nonlinear postprocessing. The [learned operator](transfer83.py) instead estimates spatial and temporal features on exterior examples. It projects temporal features and a response residual through a regularized spatial solve before fitting a second map. It is not the population least-squares solution. The same spatial candidates, time stamps and exterior responses are available to each competing readout.

## What exact indistinguishability means for the algorithm

A second obstruction exists even before training. Suppose two systems induce the same observation law. Under each, the conditional response is deterministic with values $y_+(x),y_-(x)$ and the priors are equal. For any estimator, conditional mean RMS error is at least $\|y_+(x)-y_-(x)\|/2$, by the triangle inequality. Every point on the segment between the two values attains the bound. The midpoint also minimizes the maximum of the two distances. The radius can be computed per recoverable contrast after projection. For noisy cases with observation densities $p_\pm$, integrate the pointwise bound against $\min(p_+,p_-)/2$. If the two targets have separation at least $d$ everywhere, this yields $(1-\mathrm{TV})d/2$ with the conventional half-L1 total variation. If $y_\pm$ are conditional means, Jensen's inequality gives the same lower bound but the equality argument no longer applies in general.

A constructive example uses a compact component supported entirely in the hidden square at the final step after a quiescent history. Its sign is absent from all paid measurements. Finite propagation speed, source support or a restricted spatial basis can exclude some of these examples. Unknown dynamics do not by themselves exclude the example. The [earlier rank test](RECOVERY80.md) treats fixed observation maps. These results neither assert that the public tasks contain such a mode nor identify its size on real measurements.

## A conditional robust step for the sum of RMS errors

For an observed packet, fix the spatial reference $a$ and the difference $b$ between a directed and uncoupled prediction. At step $\lambda$ define efficiency

$$
g_\lambda(Y,a,b)=\frac{\|Y-a\|-\|Y-a-\lambda b\|}{\|b\|}.
$$

Set the value to zero for a null move. The reverse triangle inequality gives $|g_\lambda|\le\lambda$. An arbitrary distribution over normalized residuals suffices. No square-loss substitution is needed.

Take four exterior corner distributions $Q_j$ on the vector of efficiencies for all candidate steps. In the implementation a distribution can be a weighted empirical one, conditioning on the observed packet via similarity and local magnitude. Let $Q=\sum_j w_j Q_j$. Consider all distributions
$$
(1-\epsilon)\{(1-\rho)Q+\rho\sum_j v_jQ_j\}+\epsilon H
$$
with $v$ any probability vector and $H$ any distribution supported on admissible efficiency curves. An empty or zero-motion corner uses the zero curve. The worst expected efficiency at each fixed step is exactly

$$
L_\lambda=(1-\epsilon)\{(1-\rho)\mathbb E_Q g_\lambda+
 \rho\min_j\mathbb E_{Q_j}g_\lambda\}-\epsilon\lambda.
$$

The linear objective attains the minimizing corner. The contamination term is sharp simultaneously at all steps by taking $Y=a$. The maximizer on a finite grid including zero therefore has nonnegative worst expected gain $\|b\|\max L_\lambda$ **if the conditional law belongs to the postulated set**. This is a pure deterministic step result. It makes no claim that randomization over the grid is minimax against an adversary who must choose a law before a random step. The implementation forces zero step and zero gain if the normalized move is at most $10^{-6}$. It evaluates six steps and transports empirical gains within each of four variants, keeping the spatial weights fixed. The small numerical floors for zero movement and scale should be understood as regularization.

A different system, corner, measurement orientation or time period can violate the assumption. Four spatial regions with five repeated snapshots each cannot by themselves justify exchangeability or a coverage rate. The code measures the signed aggregate gain, modeled margin, rate of nonzero corrections and per-request events clearing the modeled margin. A conditional expectation inequality is not a per-request bound. A low rate of clearing the margin does not by itself falsify the inequality. Negative aggregate gain with a positive average modeled margin is a warning, especially where it persists across independent trajectories. The two auxiliary checks use only retained measurements on the current square, one dropping each side and the other masking the neighborhood of each short difference. They measure the strength of the transfer assumption and can disagree with the hidden target.

## Checks against independent numerical methods

[Verification](verify84.py) tests 64 random examples including deliberately singular designs, no-move cases and an inactive threshold. Each case uses 3 interventions and 6 step sizes, for 1,152 linear programs. Relative discrepancies in the energy identity reached at most 6.42e−14, and in the projection computed by direct least squares at most 3.46e−13. The worst absolute discrepancy from the linear-program calculation was 2.23e−16 or less. The last test modifies every unretained value in a probe by 1,000 on a synthetic input, independently in four side deletions and eight short-difference deletions per gap. The resulting 24 predictions at the dropped sites are bitwise unchanged. These small regression checks are distinct from measuring whether a model generalizes.

Earlier work has considered [transfer from synthetic systems without target training](https://www.nature.com/articles/s41467-025-63019-8), [history-based decoding](https://arxiv.org/abs/2301.12011) and [sparse-to-full PDE prediction](https://arxiv.org/abs/2609.36527). The focus here is conditional improvement in the incremental response in an entirely unobserved region. Recurrent, Fourier and attention variants in this repository are task-specific implementations. No paper's published score is being reproduced.
