# Re-estimating the propagation path after purchase

This follow-up is motivated by the noisy failure in [the first tracer test](UNCODED65.md). It uses **new random tracers and noise**, seed 14325601 plus the gap. The same set of possible integer velocities and centers is retained. No real transfer data appear in the design, and no H65 model, clock, action or score is replaced.

Hypothesis: an observation should sometimes identify a nuisance velocity instead of intercepting an event. An imprecise velocity can spoil the interpretation of a successful intercept. Test this in an exactly specified family before attributing the failure to a lack of GPU optimization.

* Keep the 27 + 48 scalar budget, four-step history, velocities, two distances, sign pairs, two tracer draws and four data conditions of the previous tracer check.
* Search all 440 candidate velocity projections on the 27 pilot measurements with an unknown quadratic background. Use an estimated residual scale and profile weights. A model-free decoder cannot be guaranteed to achieve the same risk when the quadratic prior fails.
* Compare a fixed coverage optimizer, a restricted six-layout control, a single pilot estimate with the original layout, a layout that covers posterior mass, a second conditional layout reserving 16 high-leverage readings, the identical latter layouts after permutation and a fixed calibration design. None uses a true velocity, center or a target label. For a strong task-specific fixed design include a coverage optimizer on the 32 remaining positions after the same 16 fixed readings.
* Cross these choices with the original one-velocity decoder and a new common decoder. The new one re-estimates velocity after observing the paid packet. Use a robust space-time quadratic fit, explicit consistency with the measured positions of a unit impulse and profile projection onto transported backgrounds. The control of primary interest is the conditional 16+32 layout with revised decoder vs the most accurate non-adaptive alternative using that decoder. The conditional and permuted layouts have equal search budgets. Also compare correction under the **same actual layouts**. Costs of unlearned selectors and decoders are separate. They are not part of the equal-training-budget ML test.
* Include all 4 noise and mismatch cells and score relative centered error of the entire signed last change, exact velocity recovery, the actual hit rate, and a paired comparison under resampling whole velocity groups. The finite integer prior, known impulse amplitude and support are deliberate assumptions. The seeded draws probe the mechanism. They cannot rank methods on the previously registered unseen systems.


## Finite solver

For pilot vector $y$ and hypothesis $v$, let $B_v$ be the six-column spatial quadratic basis evaluated at $x-vt$. Project on its column space. The first distribution uses all 440 hypotheses, weights proportional to
$$
 \exp(-\|y-B_vB_v^+ y\|^2/(2s^2)),\qquad
 s^2=\max(10^{-8},\min_w\|y-B_wB_w^+ y\|^2/21).
$$
These are profile weights, without a determinant correction. They are a scoring rule for this experiment, not calibrated posterior probabilities. For each reachable velocity-center pair retain one allowed address, its smallest available lag. Credit that address the conditional perturbation mass. This excludes double counting hits. Sum over pairs with the estimated distribution and purchase the highest total credits. For Split, first credit any hit at the 16 fixed sites and do not buy it again. The entire 48-reading order is decided from the pilot. The fixed readings do not provide an extra decision round. Retaining one address per pair gives a feasible heuristic. It can undervalue addresses which intercept several trajectories at different lags.

After purchase, infer signed outliers by three refits of a ten-term space-time quadratic. For a true transport $b(x-vt)$ the mixed derivatives satisfy $\partial_t\nabla b+H_b v=0$ in native units. The same relation for the gradient and the second temporal derivative gives four scalar constraints in total. Evaluate the four residuals for all velocities and penalize an outlier traced outside the target. Pool the best 12 hypotheses with the best 12 by the pilot score, removing duplicates. For each retained velocity, reconstruct an impulse path consistent with a candidate intercept. Disallow pilot collisions. Remove the predicted impulse at every purchased site, fit the six remaining coefficients and evaluate the residual over the full packet. Use these profile weights with 69 degrees of freedom and six smoothed geometric-median iterations on the predicted contrast. Report the velocity of the minimum-residual hypothesis separately. An undetected impulse has zero estimated amplitude.

[Implementation](paths65.py). Use one slot for each gap and noise setting, then report all 8 plans and their two readers. Check the original torch decoder against the earlier NumPy decoder on a noiseless subsample. Use 10,000 paired draws of 440 velocity groups with replacement, recomputing the minimum among the four fixed designs in every draw. Keep both signs, all centers, tracer replicates and policies together in each velocity group. These intervals characterize reweighting of the finite velocity set. The velocities form a census of the chosen lattice, so the intervals do not represent uncertainty about unfamiliar PDEs.


## Noiseless check and change before full scoring

The first small check at 17a0164 failed under Posterior at gap 4 on the case with velocity $(-3,3)$ and center $(-2,1)$, for both signs. The pilot ranked the correct velocity first. A thresholded fit of the space-time polynomial missed an actual intercept and the subsequent velocity changed. This failure is part of development. All exact-condition tests on this mechanism are now regression checks. The noisy cases were not evaluated with this version.

The threshold estimates are retained **only to propose velocities**. For each shortlisted velocity we now compare a zero residual event and both signs at all 16 feasible centers. For candidate vector $d$ of binary impulses and $R=I-BB^+$, use the reduction
$$
  \|Rz\|^2-\min_{s\in\{-1,1\}}\|R(z-sd)\|^2=2|d^\top Rz|-d^\top R d.
$$
Choose the largest strictly positive reduction over all pilot-invisible, intercepted centers. A center not intercepted by any reading leaves the background fit unchanged and its sign unknowable. In that case use zero for the sign contribution. The likelihood includes the full 75 readings. This finite profiling rule is exact for the least-squares objective *given the shortlist*, including the selected sign. It does not establish Bayesian optimality, unique latent velocity, a generalization bound or performance outside this family.


## Results on the simulation cluster

[Every error and velocity diagnostic](paths/paths.csv) · [paired velocity resampling](paths/contrasts.csv) · [timing](paths/timing.csv)

The final smoke check passed on both gaps after the correction. All full exact-condition cases also passed the previously derived intercept and missed-event identities under both decoders. For each of 7,004 and 6,876 velocity-center combinations at the two gaps, the test includes two independent tracer draws and both signs. In the table below every fixed competitor can use the revised decoder too. A gain is 100 times one minus the ratio of the Split loss to the competitor loss. The brackets span the 2.5 and 97.5 percentiles under velocity reweighting.

| Gap | Tracer | Split loss | Recovered velocity | Intercept | Gain over best of four fixed designs | Gain over permuted Split |
|---|---|---:|---:|---:|---:|---:|
| 14 | Exact | 0.62746 | 100% | 37.81% | 35.48% [32.69, 38.22] | 36.03% |
| 14 | Noise 0.001 | 0.62747 | 100% | 37.81% | 35.48% [32.69, 38.22] | 36.21% |
| 14 | Noise 0.01 | 0.63375 | 99.65% | 37.32% | 34.85% [32.11, 37.54] | 35.64% |
| 14 | Noise 0.01 with sinusoid | 0.69584 | 87.69% | 34.79% | 28.67% [26.40, 30.89] | 29.43% |
| 4 | Exact | 0.01755 | 100% | 98.78% | 98.03% [96.57, 99.29] | 98.17% |
| 4 | Noise 0.001 | 0.01766 | 100% | 98.77% | 98.02% [96.57, 99.27] | 98.14% |
| 4 | Noise 0.01 | 0.16826 | 98.78% | 85.22% | 81.85% [80.23, 83.38] | 82.19% |
| 4 | Noise 0.01 with sinusoid | 0.36735 | 89.64% | 75.59% | 60.86% [59.48, 62.22] | 61.46% |

At gap 14 and noise 0.01, Calibration gets the velocity exactly right **99.91%** of the time, yet intercepts only **0.80%** of events. Its loss is 0.99158. Posterior maximizes trajectory coverage without reserving calibration sites. It intercepts **37.66%** and reaches loss 0.64301. Split sacrifices a few hits for more accurate decoding. It reduces the error contribution from intercepted cases from 0.01407 to 0.00152, but missed events still contribute 0.63224. Using Split instead of Posterior gains 1.44% at gap 14 and 59.31% at gap 4. Under the **same Split addresses**, updating after payment improves on the pilot-only velocity by 34.06% and 83.66% for these two gaps. The original decoder costs less. The gain against the assigned-permutation control holds with the same inference code and multiset of addresses.

These are favorable results on a specific observation game with a known parametric transport class. Their scale is conditioned by the unit impulse, prescribed support, shared velocity, bounded integer lattice and the enlarged set of addresses. A posterior conditional on a completely different physical prior may be wrong even when a projected speed is correct. No percentage here transfers to the H65 leaderboard.
