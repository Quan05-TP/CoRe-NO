# Can the layout benefit survive unknown velocity?

This ancillary experiment was designed after the two exact advection examples and before the transfer decision stage. It changes neither the H65 method nor its criterion. It uses no archive data. The construction stress-tests the dependence of the finite-prior result on a deliberately velocity-revealing affine background.

Retain the velocities, centers, signs, filtered pilot-invisible supports, spatial ranges, 27+48 readings, and four-step historical window of [the advection example](THEORY65.md). Replace the plane by an unknown quadratic tracer with random orientation, linear term, curvature and offset. It is advected at the same unknown velocity as the compact perturbation. Use four predetermined noise/mismatch conditions, measuring the **entire centered increment**, including the background.

* Exact quadratic, no observation noise.
* Quadratic with measurement noise of standard deviation 0.001.
* Quadratic with measurement noise of standard deviation 0.01.
* Add a sinusoidal component of amplitude 0.02 to the previous noisy tracer, violating the degree assumption while preserving the transport law.

All cases use common noise for shared addresses. Use two independent tracer draws per retained pair, with both signs. Keep all cases regardless of whether the velocity or the support is learned. A quadratic fit to the 27 pilot levels yields a velocity estimate through the mixed time-space derivatives. The adaptive address plan covers as many feasible incoming trajectories as possible for that estimated velocity. The decoder may refit to its own 75 readings. The test also reports how often the estimate is exactly correct. Neither estimated design nor decoder uses the true velocity, sign or center.

Compare a fixed layout among the original six (Even at gap 14, Dense at 4), the globally optimal **fixed coverage** design for the ideal perturbation problem on the expanded geometry, the adaptive design with estimated velocity and the same adaptive layouts assigned independently within the condition by a seeded permutation. As a diagnostic also supply the true velocity to the acquisition stage alone. Use the identical post-purchase solver for all decisions. Include the exact-case controls to check that the decoder agrees with the known-velocity result on noiseless quadratics. The fixed coverage solution optimizes the hidden perturbation objective, not total prediction loss in the noisy, nonquadratic experiments. This demonstration does not isolate unknown-equation transfer or constitute evidence of superiority on any natural dataset.
