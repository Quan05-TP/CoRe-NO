# Can the layout benefit survive unknown velocity?

This ancillary experiment was designed after the two exact advection examples and before the transfer decision stage. It changes neither the H65 method nor its criterion. It uses no archive data. The construction stress-tests the dependence of the finite-prior result on a deliberately velocity-revealing affine background.

Retain the velocities, centers, signs, filtered pilot-invisible supports, spatial ranges, 27+48 readings, and four-step historical window of [the advection example](THEORY65.md). Replace the plane by an unknown quadratic tracer with random orientation, linear term, curvature and offset. It is advected at the same unknown velocity as the compact perturbation. Use four predetermined noise/mismatch conditions, measuring the **entire centered increment**, including the background.

* Exact quadratic, no observation noise.
* Quadratic with measurement noise of standard deviation 0.001.
* Quadratic with measurement noise of standard deviation 0.01.
* Add a sinusoidal component of amplitude 0.02 to the previous noisy tracer, violating the degree assumption while preserving the transport law.

All cases use common noise for shared addresses. Use two independent tracer draws per retained pair, with both signs. Keep all cases regardless of whether the velocity or the support is learned. A quadratic fit to the 27 pilot levels yields a velocity estimate through the mixed time-space derivatives. The adaptive address plan covers as many feasible incoming trajectories as possible for that estimated velocity. The decoder may refit to its own 75 readings. The test also reports how often the estimate is exactly correct. Neither estimated design nor decoder uses the true velocity, sign or center.

Compare a fixed layout among the original six (Even at gap 14, Dense at 4), the globally optimal **fixed coverage** design for the ideal perturbation problem on the expanded geometry, the adaptive design with estimated velocity and the same adaptive layouts assigned independently within the condition by a seeded permutation. As a diagnostic also supply the true velocity to the acquisition stage alone. Use the identical post-purchase solver for all decisions. Include the exact-case controls to check that the decoder agrees with the known-velocity result on noiseless quadratics. The fixed coverage solution optimizes the hidden perturbation objective, not total prediction loss in the noisy, nonquadratic experiments. This demonstration does not isolate unknown-equation transfer or constitute evidence of superiority on any natural dataset.

## Estimator and assumptions

[Implementation](uncoded65.py). The unobserved tracer has the form
$$
 b(x-vt)=c+\ell^\top z+\tfrac12 z^\top H z,\quad z=(x+\tfrac12\mathbf 1-vt)/18 .
$$
The Hessian eigenvalues have independent magnitudes drawn uniformly from 0.12 to 0.42 and a random orientation, with either sign for the second eigenvalue. The transport is still a common translation, the background parameters change independently, and no term encodes a velocity index. The space-time polynomial coefficients in the pilot include $H$ and the mixed derivatives $-Hv/18$. When the 27-row design has full rank, fit the ten coefficients and project the inferred velocity to the known bounded integer lattice. If the spatial features are not full rank the code instead searches the same lattice by residual. This is a strong hypothesis on the data-generating process.

In the second stage, use the velocity estimated from the same pilot for every decoder. Fit a quadratic tracer to all paid samples at their displaced positions, identify residuals with magnitude greater than one half, and remove their estimated unit impulses before refitting twice. Recover the final center and sign of a detected impulse by the fitted trajectory. The same algorithm is used with the restricted, fixed, conditional, permuted and known-velocity layouts. Synthetic pilot-clean addresses have no compact residual by construction. The known-velocity upper diagnostic supplies velocity to the designer only. It gives no privileged information to the decoder. In particular the designer may hit the event even while a wrong decoder velocity sends its signal to the wrong interior location. The solver uses the correct support width and unit impulse amplitude. These are tests of sensitivity in a specified family.

## Results

The [complete table](tracer/tracer.csv) measures spatial loss on the **combined** signed increment. Reused noise is common across policies. Each randomized background is paired with the two signs, so the cases are not independent replicates.

| Gap | Tracer | Correct velocity | Restricted | Fixed coverage | Adaptive | Permuted | Known velocity for design only |
|---|---|---:|---:|---:|---:|---:|---:|
| 14 | Exact | 100% | 0.99046 | 0.97248 | 0.62746 | 0.98800 | 0.62746 |
| 14 | Noise 0.001 | 93.26% | 0.99119 | 0.97327 | 0.65582 | 0.98904 | 0.65582 |
| 14 | Noise 0.01 | 17.36% | 0.99867 | 0.99772 | 0.96189 | 0.99829 | 0.96189 |
| 14 | Noise 0.01 and sinusoid | 12.06% | 0.99926 | 0.99819 | 0.97883 | 0.99915 | 0.97883 |
| 4 | Exact | 100% | 0.94451 | 0.88957 | 0.01755 | 0.93149 | 0.01755 |
| 4 | Noise 0.001 | 54.41% | 0.97303 | 0.95902 | 0.59387 | 0.96853 | 0.59538 |
| 4 | Noise 0.01 | 3.13% | 1.00270 | 1.00445 | 1.02551 | 1.00298 | 1.02630 |
| 4 | Noise 0.01 and sinusoid | 2.29% | 1.00181 | 1.00333 | 1.02617 | 1.00207 | 1.02619 |

The advantage survives exact velocity estimation from a generic quadratic background. Under noise, estimates based on local mixed derivatives become fragile. Moving the pilot closer reduces the spatial lever arm for estimating those derivatives even though a greater fraction of trajectories can be intercepted. Changing only the designer to use true velocity does little on these noisy tests. The first decoder locks onto one uncertain velocity and never revisits it after purchase.
