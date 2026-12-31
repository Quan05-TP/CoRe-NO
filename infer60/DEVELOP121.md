# H121 · Agreement can coexist with missing physics

[Operator](isolate121.py) · [Test](dev121.py) · [Macro averages](probes121/macro.csv) · [Interventions](probes121/state.csv) · [Starting estimators](probes121/base.csv) · [Failure mass](probes121/transfer.csv)

These are twelve already opened development panels and eight replicates of one fixed H53 prior. All use 20 exterior calibration tasks, one contemporaneous 75-scalar request, and the same 4,060 paid historical readings per trajectory and view. An exterior risk mixture combines the prior with covariance, directional and local readers and an option for zero change. The update uses the current observation and the history to infer six possible latent evolutions. Time, initial state and scale are estimated. [H106](PROTOCOL106.md) used a different fallback with a learned Chart81 reader.

## What is identified if the candidates cover the truth?

In the centered patch use the RMS inner product (Euclidean dot divided by 16). All quantities below are in units of the measured exterior increment scale. Let $b$ denote the spatial forecast and $U_c=f_c-b$ a fitted correction. Retain laws within .36 of the minimum exterior cost. In each of the three mutually orthogonal [spatial bands](DEVELOP114.md), take $d_j$ along the projected posterior mean correction with unit norm. Omit a zero direction. For each candidate add uncertainty of radius $r_c=.009+.12\min(2,\max(0,s_c))$ using the fitted error proxy $s_c$. Set

$$
l_j=\min_c(\langle U_c,d_j\rangle-r_c),\qquad
a_j=\max(0,l_j),\qquad
\hat y=b+\gamma\sum_j a_j d_j.
$$

For $0\leq\gamma\leq1$, if $y-b$ belongs to the union of those balls, then

$$
\|y-b\|^2-\|y-\hat y\|^2
\geq \gamma(2-\gamma)\sum_j a_j^2.
$$

Indeed each projection of $y-b$ is at least $l_j$ by Cauchy–Schwarz. Expand the square and use orthogonality. The same implication holds for any $y$ satisfying the lower projection inequalities on active bands. For nonnegative steps on those rays and uncertainty given only by the simultaneous half-spaces, the largest guaranteed gain has $\gamma=1$, since $2u l_j-u^2$ is maximized at $u=(l_j)_+$. The half-spaces are an outer approximation. The argmax need not be minimax for the smaller union of balls. The bounded gate is a test of exterior support, not a calibrated probability.

## Where does the implication fail empirically?

| Variant | Gap 14 | Gap 4 |
|---|---:|---:|
| Spatial starting point | .845869 | .376706 |
| Directional support | .749081 | .362327 |
| Remove the estimated initial state | .842588 | .364627 |
| Posterior on the kept laws without a lower envelope | .743133 | .362361 |
| H105 projector on the same starting point | .745202 | .360651 |
| Scalar H105 correction on this starting point | .742816 | .360837 |

The error is a ratio of sums of patch RMS norms. The inequality uses squared norms per packet. The [transfer table](probes121/transfer.csv) reports violations larger than $10^{-9}$ in normalized squared gain on requests moving more than $10^{-4}$, weighted by target RMS and divided by **all** target RMS. A violation disproves coverage on that request. A positive gain does not prove coverage. On the long gap, violation mass is about .355 on Plate (active mass .652) and .335 on Exchange (active mass .553). The substantial long-gap gains concentrate on the numerical generators. The six public development systems change very little. Neither the directional constraint nor the fit diagnostics demonstrate transferable coverage. This falsification motivates an out-of-family check of the decision itself, including loss of signal when rejecting a correction.

Cluster summary archive SHA-256 `13713b6a4e7719737556ed4b973f8731749a06c496a28d32ae07913235b5af99`.
