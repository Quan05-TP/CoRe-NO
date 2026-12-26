# Can a stationary nuisance change the response?

## A prediction that can be checked

Write the field at location $s$ and time $t$ as
$Z(s,t)=S(s)+D(s,t)$, with an independent, time-constant field
$S$. Let $x$ be the 75 noisy exterior measurements in the realized
program, and let $Y$ denote the 16 hidden increments at fixed locations.
The constant field cancels in $Y$. That observation alone does **not**
imply that it can be ignored in the estimator.

Let $Q$ be an orthonormal basis orthogonal to the constant vector.
Let $b=Q^\top x$, $A$ denote exterior sampling of the static component,
$V$ the positive definite covariance of the dynamical measurements
including noise on this contrast space, and
$H=\operatorname{Cov}(Y,Q^\top x)$. The covariance of $S$ is $K$.
For one Gaussian propagation law the least squares predictor is

$$
m_\lambda=H(V+\lambda Q^\top A K A^\top Q)^{-1}b .
$$

Here $H$ is unchanged by the nuisance. With $U=Q^\top A K^{1/2}$,
the difference from ignoring the nuisance is exactly

$$
m_0-m_\lambda=H V^{-1} U
(\lambda^{-1} I+U^\top V^{-1}U)^{-1}U^\top V^{-1}b .
$$

Thus the nuisance changes the answer only through the overlap of
whitened static patterns and observable propagation directions.
The extra mean squared loss of ignoring it at a fixed true law is
$\mathbb{E}\|m_0-m_\lambda\|_2^2$, by conditional orthogonality.
This does **not** imply a gain under an incorrect dictionary, a
mixture with learned weights, an RMS loss or a finite training clock.
If two laws have the same contrast covariance and different $H$,
no choice based solely on that covariance identifies the correct
conditional mean. This also holds for deterministic adaptive selection
when the laws agree on the joint distribution of the entire feasible
exterior array. The policy and its transcript then have identical laws.

## Implementation and controls

The [hypotheses](evidence.py) use zero, moderate and strong static
power. The observation likelihood integrates a common unknown scale
after projection. Within a family the log evidence is tempered by a
factor of one half. Multiplicity is removed in the family comparison.
A neural component is combined with the conditional means using
observable contrasts, component agreement and summary statistics.
The resulting weights are learned and need empirical calibration.
The Evolve contrasts compare the same site at two times. An earlier
Dual feature subtracts two contiguous blocks of ordered values and can
also encode spatial differences. The policy only chooses from four
measurement programs. It does not reveal the entire feasible array.

[Run plan](PLAN.md) · [Three seed source results](evidence.csv)
· [Earlier mixtures](mixer.csv) · [Source protocol](SOURCES.md)

| Model | 8,192 steps | 48 seconds | Steps reached in 48 seconds |
|---|---:|---:|---|
| Evolve | 0.71549 | 0.72579 | 4,224 to 4,352 |
| NoScene | 0.71594 | 0.71824 | 5,504 to 5,632 |
| Credible | 0.71771 | 0.72472 | 4,352 |

Each cell averages seven source families, then three paired seeds.
Evolve beats NoScene on two of three runs at fixed steps, zero of
three at fixed time. A larger dictionary has a real opportunity cost.
This motivates measuring the value of each hypothesis *at inference*
with identical weights and readings, alongside retraining controls.
The renewal family still has mean error above Hold for all three.
The per-window rescaling using the target in the CSV is a diagnostic
upper bound on improving the length of a fixed signed prediction.
It is unavailable at deployment.

To reproduce the last pilot, follow [the source steps](SOURCES.md),
call S.one for Evolve, NoScene and Credible with mode base on each
development seed and export those three pairs using T.report.
The summary utility displays per-seed counts vs the first model for
base candidates and vs their own base for data changes. The earlier
display compared every base candidate to itself. That display bug
did not alter the raw CSV, risk estimates or model selection.
