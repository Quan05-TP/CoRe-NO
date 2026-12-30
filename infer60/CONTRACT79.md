# H79 · Does exterior spatial direction transfer?

[New systems](RESERVE79.md) · [Previous failure](RUN78.md) · [Reproduction](run79.sh) · [Commitments](COMMITMENTS.md)

**Primary pair is Oriented + Forecast79**, nominated before any predictive score or optional packet on either new record. H78, including its ablations, is now development only. The same 4,060 scalar history, 27 pilot and 48 optional scalar budget applies across all systems and clocks. The only visible information is the measured scalar and the registered relative positions and offsets. No latent labels, equation ID, pixel size, physical intervals, other query values or future data are delivered to the estimator. Eight times per trajectory remain a dependent cluster. Prediction precedes use of answers.

## Prediction

Use every simultaneous increment contrast in a set of 97 historical exterior points (81 candidate locations and 16 measured proxy responses) for each of 20 blocks. Fit a stationary spectral law, assuming neither a known direction nor a known length scale. For a spatial offset $d$ the correlation of one hypothesis has the form

$$
K(d)=\sum_m p_m J_0\left(\omega_m\sqrt{(b^\top d)^2+(b_\perp^\top d/a)^2}\right).
$$

Angular integration of a uniform phase direction produces the Bessel factor. For each radius the corresponding spectral random feature has positive semidefinite covariance since $\operatorname{Re} E[z z^*]$ is positive semidefinite on real vectors. Nonnegative radial quadrature and a positive sensor nugget permit Gaussian conditioning. The numerical approximation interpolates the radial average. The separate audit compares it to direct evaluation. The [law bank](cov79.py) uses 15 radii, 3 widths, 25 choices of direction and aspect including a round model, and 3 noise ratios. All inference is double precision in the new covariance bank. H53 retains its original precision.

Remove the spatial mean of increments by orthogonal contrasts. For each hypothesis the conditional mean for the centered target is a linear function of the packet contrasts. The fitted joint distribution reweights 3,375 maps by a scale-profile likelihood. Earlier corners contribute a clipped, tempered log score, with the entire evaluated corner excluded in replay. Five values per corner may be dependent and are averaged. Isotropic components receive the same prior mass as one group of 8 rotated components. Past and current evidence have respective weights 0.32 and 0.76 in readout, current evidence 0.63 in pricing.

For a proposed increment readout and H53, AKR, the adaptive spectral model and a level-aware estimate and zero, compare spatial loss on proxy blocks. Combine by softmax with logit −32 log(loss+0.06) and bonus 1 for the proposed map. Use the old 13-member historical gate for the spatial mean. Preserve H53 as a pretrained base. The procedure infers a distribution over **spatial increment covariances**. Its response directions depend on dynamics via measured increments. A fit does not identify a PDE or a future trajectory.

## Controls, identifiability and policy

Oriented, Round79 (only round), Single79 (no historical spectral score), History79 (no current spectral score), Pure79 (no mixture gate on the contrast), Flat79 (equal expert average), NoField79 (omit the new contrast direction) are computed together. Single79 still uses historical proxy performance. The common program also computes the controls' unused choices. All existing competitors remain frozen. Use [evaluator](compare79.py) and [standalone cost](timing79.py). This is a new analytical inference procedure. There is no new source optimization. The 480 inherited fit records and the two training endpoints are reused. No claim of matching latency with every previous method.

Only the pilot and historical readings may affect the choice. Compare layout-wise errors of the gate with one corner left out. Multiply error plus 0.025 by relative posterior RMS to the power 0.45. The latter uses pilot information, including the policy's uncertainty over directional models. The three reduced versions use the corresponding restricted posterior and replay gates. Compare pure posterior pricing (Price79), pure proxy pricing (Replay79), all older policies, and three randomized controls. A good prediction of pilot-conditioned uncertainty is a *hypothesis*. Residual conditional variances omit between-law disagreement, and the reuse of covariates in the replay gate can bias estimated risk. They do not certify that an individual query can be recovered. For confidence against Zero, H53, Trace and AKR retain the H75 plug-in score, including its potentially incorrect stationary assumptions.

## Tests

Require the [H78 criteria](CONTRACT78.md) unchanged for the new pair with 100 readers, 68 deterministic policies, three randomized comparators and 6,800 deterministic combinations. H78 and earlier form the prior envelope. The new seven readers and six policies form the companion group. Preserve both previously trained clocks and both gaps. The primary gap is 14. Bootstrap seed 7936521, 10,000 paired resamples of training seeds and complete trajectories stratified by spectral scale and interval. Independently check the score in Helmert coordinates. A win on one subject is insufficient. Include per-scale, same-layout and within-trajectory 50% coverage summaries as secondary [diagnostics](strata79.py). Compute all summary tables on the cluster. The fresh reserve consists of two synthetic systems, not community leaderboard results.
