# Origin | Do the observations support a nonzero direction?

[Population and frozen test](ORIGIN.md) · [Origin](origin.py) · [Floor](origin_policy.py) · [Training](origin_train.py) · [Tests](test_origin.py)

The two nominations are **Origin** and **Floor**. All benchmarks, previous ablations and seven new variants per component are included. The [Path](PATH_RESULTS.md) results motivated both changes. This is a subsequent experiment with separate rows under the same controls. It is not an opportunity to change earlier endpoints.

## Recovery at the origin

For a paid packet let $Y$ be the centered last interior change divided by a positive measured scale. The norm is the root mean square on the patch. For absolute spatial norm loss and finite first moment, the exact directional derivative of conditional risk at zero in direction $v$ is

$$R'(0;v)=p_0\|v\|-\langle v,m\rangle,\quad
m=\mathbb E[\mathbf1_{Y\ne0}Y/\|Y\|\mid X],\quad p_0=P(Y=0\mid X).$$

This follows by bounded convergence, using the triangle inequality as a uniform bound. Convexity then makes zero optimal exactly when $\|m\|\le p_0$. This does not require a unique continuation or recovery of wave speed. It concerns a full conditional distribution. A single training trajectory cannot certify that distribution on a new system.

Use eight oriented views of the observed history, matching FieldStep's scale. Represent the radius by linear interpolation between 0, 0.012, 0.04, 0.125, 0.4, 1.25, 4 and 12, clipping above 12. This intentionally adds soft zero mass from weak signals. It does **not** estimate the probability of exact physical inactivity. Fit posterior radial weights $p_k$ by cross-entropy and signed direction averages $u_k$ by the corresponding weighted squared losses. Each $u_k$ is centered and has norm at most one. A conditional angular mean can shrink towards zero in the presence of cancellation even when the corresponding shell has high energy.

For the *quantized model* Jensen's inequality gives a conditional upper bound if these moments are exact,

$$J(x)=p_0\|x\|+\sum_{k>0}p_k
\sqrt{\|x-r_ku_k\|^2+r_k^2(1-\|u_k\|^2)}.$$

The expression is convex and agrees with the quantized conditional norm risk at zero, including its directional derivative. At iterate $x$, let $d_k$ be the corresponding square root, $h_k=p_k/d_k$, $b=\sum h_kr_ku_k$, $a=\sum h_k$. Majorize the nonzero terms by the tangent of the square root as a function of squared distance. Keep the zero term exact. Completing the square gives the update

$$x'=\frac{b}{a}\left(1-\frac{p_0}{\|b\|}\right)_+.$$

At zero the vector b is the predicted nonzero angular moment. Take zero for a vanishing b. Use three updates, with numerical floors for finite precision. In exact arithmetic with positive denominators every step decreases or preserves J. This is no bound on out-of-distribution error with learned moments. The joint loss includes actual task error, so posterior estimates need not be calibrated. It is possible to outperform this rule by learning a sharper surrogate or by estimating a better conditional distribution.

The three updates combine learned conditional signed directions. This replaces the four specific residual vectors of FieldStep with vectors that can rotate across seven radius strata. It is still a restricted representation. Positive weights and a learned estimate of the unmeasured magnitude remain. No unseen equation is uniquely identified by construction.

### Fixed controls

* OneSweep takes just one update. NoAtom moves the mass at zero onto the smallest nonzero radius. NoRadius ties signed residuals across all nonzero radii.
* SameLine projects angular residuals onto the initial estimate. FreeSign uses the unscaled conditional directional moment. MeanShell uses the conditional mean of the quantized radius-times-sign. NoShellLoss removes direct supervision of both probability and sign heads.
* The objective is 0.45 times the initial task loss plus 0.55 times the refined task loss, plus 0.045 times the probability loss and 0.15 times the angular loss. Each task loss mixes 80% centered and 20% uncentered RMS, with the same training stabilizer as Path. Deployment uses the refined signed patch and the original mean. Every path uses the same training order. Neither distance nor pitch is changed to favor the proposed method.

## Can the pilot predict the cost of a wrong purchase?

Acquire 27 exterior values and choose one of the same six blocks of 48. The acquisition network only sees the pilot, gap class and public cadence. Each simulated example supplies six realized absolute centered RMS errors $e_j$. Let $h=\min_i e_i$, $r_j=e_j-h$, $g_j=(e_0-e_j)_+$ and $l_j=(e_j-e_0)_+$, with 0 denoting Even. Then $r_0-r_j=g_j-l_j$ for **every** realization. The common floor cancels any additive example difficulty shared by all six errors. Predict the two forms separately before testing the size of their disagreement.

Use four training strata for normalized target strength (cuts 0.012, 0.18, 0.8). A network predicts stratum probabilities and nonnegative conditional means of $r,g,l$. A score $b-y\log b$ elicits the conditional arithmetic mean of any nonnegative variable with a finite mean. No Poisson assumption is needed. Marginalize over predicted stratum probabilities. Combine the two predicted benefits with equal weights for each purchase. Subtract 0.06 times the predicted sum of gain and harm and 0.12 times the absolute discrepancy between the two forms. Set Even exactly to zero and choose a maximum. The two penalties are heuristics and not confidence bounds. The pilot never sees any hidden outcomes of the test cases.

NoFloor uses the raw errors. NoPairLoss removes gain/harm training. NoStrata averages over all heads with no stratum supervision. NoPenalty drops both penalties. FloorOnly ignores the second estimate in scoring. NoShape drops the ordered pilot branch. Downside uses predicted gain less 1.5 times predicted harm. All 24 previous learned policies are retrained for the new reader and new supervision. Reuse the fixed, synthetic source, posterior, uniform and matched-frequency rules. Hindsight is descriptive only.

## Commitments and diagnostics

66 readers (52 fitted, 14 analytic). 32 learned policies with two trained versions per seed. One 78-second and one 16,384-step checkpoint for each reader seed. One 24-second and one 8,192-step comparison for policies conditional on the corresponding frozen readers. No pooling of the two budgets. Keep the prelisted external comparison, the 58 earlier controls, and the full per-panel envelope. Include the ordinary policy cost, matched-frequency contrast and the full-error safeguard. Use 10,000 resampled draws and the exact [earlier gate](PATH_METHOD.md). A narrow lead over one reference cannot rescue failure of the joint criterion.

After sealing, verify exact replay of the deployed forecasts within the same tolerances as Path. Compare the initial, single-step, mean-shell and deployed responses on identical inputs. Report the proportion suppressed by the zero criterion, mass and moment norms, and loss on the suppressed examples if forced to use the initial estimate. Include all panels, both purchases, all distances and both clocks. Keep estimated risk coverage and the post-seal frequency decomposition for every reader. These diagnostics use outcomes and do not change the gate.
