# H283 · Prospective stress test for a dispersive response

H278 and H280 are synthetic development experiments. H281 scores are allowed to inform subsequent design, but these simulations are independent. Before simulation freeze the H280 projected update as primary, H260 along with all other H280 outputs as controls, and the following new conditions. No further selection based on these response values.

Simulate 8 × 256 trajectories with independent frequency coefficients on a **128×128** periodic grid of side 64. Draw smooth random amplitudes and phases, modulate the initial spectrum elliptically by a random angle, and choose radial support between 4 and 9 modes. Evolve one scalar wave with a three-term time recurrence independently of the reconstruction code. Sample every other point in each spatial coordinate to get 64×64. Perturb the observed field with additive independent Gaussian sensor noise of 0.005 RMS before measuring the H188 aperture. Keep the clean change as the response. Two ages per trajectory are drawn without replacement from 13…18. No physical metadata, second aperture, other query or age label is available to the predictor.

| Subfamily | Squared angular frequency or change |
|---|---|
| Mix | Random positive mixture of constant, squared and fourth powers of radial frequency. |
| Fractional | A noninteger power of radial frequency with small constant term. |
| Surface | Gravity and capillary dispersion with finite depth. |
| Lattice | Symbol of a discrete isotropic lattice Laplacian, with optical offset. |
| Crystal | A tilted wave cone with elliptical principal axes. |
| Current | Isotropic mixed dispersion under translation, with unknown direction. |
| Broad | Mixed dispersion with radial support between 11 and 15. |
| Loss | Mixed dispersion with frequency-dependent damping. |

Primary effect is the ratio of sums of spatially centered Euclidean errors over each trajectory group, then the mean over all eight groups. Use a locked H280 Projected against the best fixed H260 output, the best H260 per family and the best of all other H280 outputs. Compute paired trajectory bootstrap intervals with 10,000 draws. Audit elapsed time, frequency prediction and true age separately from the target error. Doubling a sample with an unobservable local discrete wave should leave all decisions invariant. This twin check is diagnostic only. No finite data experiment alone will establish broad dominance or conditional coverage.
