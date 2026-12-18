# Align two observed innovations with their interior destinations

## Task

Five scalar snapshots at the same 15 exterior sites give a vector of 75 measurements $x$. The hidden square has 100 cells. Predict the midpoint $m=(u_1+u_2)/2$ and signed motion $d=u_2-u_1$ at the next two times. Report the RMSE of $d$ on the innermost 16 cells separately. The corresponding output is $m-d/2,m+d/2$. Every model uses the same last-frame observed offset and observed history scale. Unknown media and interior velocity can create multiple hidden responses to a single history.

## A path decomposition conditional on a covariance

For one of 72 development-informed positive definite covariance hypotheses $K$, let $T$ map all 275 observed and hidden scalars to the same 200 target functionals at every prefix. Write $V=K_{1:n,1:n}, b=V^{-1}\mathbf{1}$, and $P=V^{-1}-bb^\top/(\mathbf{1}^\top b)$. With an unknown common offset the best linear unbiased prediction has gain

$$G_n=P K_{1:n,:}T + b(\mathbf{1}^\top T)/(\mathbf{1}^\top b).$$

The second term is zero for motion. For arriving frames $j=4,5$ let $r_j$ be the row of 15 innovations relative to the optimal predictor from the earlier readings. Let $H_j$ be the last 15 rows of $G_{15j}$. Then

$$x^\top G_{75}=x_{1:45}^\top G_{45}+r_4 H_4+r_5 H_5.$$

Indeed, remove $r_j H_j$ from the new predictor. The resulting linear predictor uses only the previous prefix, has the same mean constraint and has errors orthogonal to every previous contrast. This follows because both the new errors and the innovations are orthogonal to these contrasts. Uniqueness gives the previous predictor. The code verifies the identity independently for every law. This identity applies to the per-law linear predictor before the learned correction, mixture reweighting and H7 shrinkage. It does not imply optimality for a physical dataset.

## What is actually learned

The fixed paths have signed coefficients from each measured site and arrival time to each target. A shared 1,106-parameter network learns two bounded multipliers from 16 features per site, time and law. The features include standardized innovations, exterior differences, acceleration, evidence and transfer energy. For output type $e$, PairRoute adds

$$0.22\sum_\ell w_\ell \sum_{j,i} H_{\ell,j,i,e}\,r_{\ell,j,i}\,\tanh f_{\theta,e}(z_{\ell,j,i})$$

to the same SpectralProbe start used by the matched controls. The weights $w$ combine restricted likelihood and held-out exterior site predictions. Only the residual computation is sequential. The weights and gates use the available five-frame history. The bank and its geometry are fixed. DelayRoute also considers a signed radial shell and lagged column templates, with an analytic Cone starting prediction. These hypothesized paths may be wrong even when an exterior predictor works well.

OffTime exchanges the last two source corrections within each site. OffSite shifts the 15 sites in array order by seven, preserving time. Those operations leave the common prior intact. Shared averages gates over sites and times. NoPath drops four strength features and still uses the propagation matrices. Direct removes the innovation multiplier. Frozen interventions hold weights fixed. Retrained controls can compensate for the intervention. Neither proves a physical causal effect.

## When recovery is ambiguous

Within one covariance law the exact expected loss of a linear gain $G$ for the central difference target $D$ is $\mathrm{tr}((D-\bar G)^\top K(D-\bar G))/16$ where $\bar G$ pads the observation gain with zeros. The identity above and orthogonality allow exact losses for wrong-path controls. See [known.json](known.json). [spacing.json](spacing.json) repeats this calculation with different history spacing. Long histories change the time horizon covered by the observations. They are excluded from H8.

The [wave twins](../resolve/twins.py) are distinct wave solutions with identical exterior samples. For hidden changes $d_+,d_-$ the worst of the two RMSEs is at least half their RMS distance by the triangle inequality. This is 0.57210 in the example's own units on the central 16 cells. The result is specific to the sampled geometry and the constructed pair.

## Auditing the correction

For pooled energy $E=\langle d,d\rangle$, initial forecast $a$ and learned update $v$, the reduction in normalized MSE is

$$[2\langle d-a,v\rangle-\langle v,v\rangle]/E.$$

A negative first term rules out any gain by a single positive rescaling of that update. Otherwise the maximal gain over that ray is $\max(0,\langle d-a,v\rangle)^2/(E\langle v,v\rangle)$ for nonzero $v$. This bound uses labels for diagnosis. [attribution.py](attribution.py) reports it after sealing, including exploratory top-quartile trajectories ranked by actual motion within each region. These labels never affect a forecast or checkpoint selection. Treat the highest-energy stratum as descriptive.
