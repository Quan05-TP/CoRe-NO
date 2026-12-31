# H126 and H127 · Coverage is valuable only when the response transfers

[Geometry and theorem](RECOVERY125.md) · [Pair pooling](mom126.py) · [Development comparison](probes127/moment.csv) · [Drift](probes127/drift.csv) · [Unit checks](probes127/units.csv) · [Controlled test](witness127.py) · [Monte Carlo results](probes127/precision.csv)

## Finite samples with known covariance family

Use the explicit two-law construction from H125, retaining the same offsets but varying the coefficient from .06 to .48. There are 33, 81 or 97 historical sites per window and between zero and 20 **independent** historical windows here. This controlled test is deliberately more favorable than correlated physical samples. The historical sign $s$ is equally likely to be positive or negative. The increment covariance on the historical array is $I+sD$, with $D$ the signed-offset adjacency times the coefficient. In the eigenbasis of $D$ the eigenvalues are $\lambda_j$ and the observed coordinates are $z_{ij}$. The posterior sign mean is
$$
 h=\tanh(L/2),\qquad
 L=\sum_{i,j}\left(\frac{\lambda_j z_{ij}^2}{1-\lambda_j^2}
 -\frac12\log\frac{1+\lambda_j}{1-\lambda_j}\right).
$$

The code draws standard Gaussian coordinates under both signs using common random numbers and the corresponding variance factors. It integrates the current input and conditional residual analytically. The 32,768 Monte Carlo units per design are paired draws, and different window counts reuse prefixes. Under the invariant model, the estimate of the conditional response is $hQx$. Let $q=\|Q\|_F^2/16$. Ignoring history has excess $q$ over the oracle for the current sign. Assuming aligned transfer, history changes excess to $q(1-\mathbb E h^2)$. With an independent current sign, it becomes $q(1+\mathbb E h^2)$. With opposite sign it becomes $q(1+3\mathbb E h^2)$. These expressions follow by expanding the squared difference of the two conditional means and using $\mathbb E[sh]=\mathbb E[h^2]$. The program evaluates the uncollapsed squared differences. The empirical identities have Monte Carlo error.

At coefficient .18, gap 14, 20 historical windows, **normalized excess** is as follows. The accuracy column pertains to the historical sign.

| Sites | Matched pairs | Accuracy | Aligned | Independent | Inverted |
|---:|---:|---:|---:|---:|---:|
| 33 | 0 | .5000 | 1.0000 | 1.0000 | 1.0000 |
| 81 | 2 | .8741 | .3615 | 1.6350 | 2.9085 |
| 97 | 6 | .9760 | .0721 | 1.9288 | 3.7855 |

One can estimate the historical law exceptionally well while making worse predictions than ignoring it. More strongly, all three mechanisms have the same distribution of observed history and current input. If the analyst knows only that the current sign equals the historical one with probability $(1+\rho)/2$, with fixed independent flip noise, the optimal response is $\rho hQx$. The excess of $\beta hQx$ is $q[1+(\beta^2-2\beta\rho)\mathbb E h^2]$. For unknown $\rho\in[a,b]$, the minimax coefficient over these linear-in-posterior actions is the projection of zero onto that interval. An interval containing zero admits no uniformly useful update. A transferable coverage assumption or extra informative observation is needed. These are conditional squared-error statements for this pair, not numerical lower bounds for actual records.

## Full estimator on the development studies

H126 pools exact translated products of normalized centered increments and midpoints across 97 historical sites. It projects the resulting joint covariance to the positive semidefinite cone, regularizes, and estimates the innovation in the midpoint given the increment. Normalizing each window, varying spatial law and using a short set of dependent observations can bias estimates. Each of the following rows reports the mean of six **public development** ratios of sums of centered RMS errors.

| Model | Gap 14 | Gap 4 |
|---|---:|---:|
| Directed, increment | 1.12678 | .79252 |
| Directed, both | 1.30304 | .88318 |
| Square symmetry, increment | 1.02250 | .77384 |
| Square symmetry, both | 1.07923 | .79628 |

No direct deployment of these rules is justified. Thermal at gap 14 has a target-RMS-weighted ratio of external increment RMS to midpoint RMS of about 1.184 on current inputs versus .023 on the corresponding historical windows. Such differences indicate shift. They cannot diagnose the sign of transfer at an unobserved offset. These summaries use labels only for reporting.

An initial implementation mixed normalized predictions and a dimensional output cap. Discard that run. The corrected replay restores the measured scale before applying the cap. All 72 signed power-of-two scale interventions gave zero observed discrepancy in the [recheck](verify127.py). Numerical work ran entirely on the cluster. Archive SHA-256 `f98bae2e1fa1135888eee8d03419324cb2c80ba92aa08fcff0aff2daf7ee0936`.
