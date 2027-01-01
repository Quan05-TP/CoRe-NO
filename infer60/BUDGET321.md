# H318–321 · Additional comparators and falsification tests

[Generator](teacher318.py) · [Neural training](neural319.py) · [Training ledger](probes319/budget.csv) · [Fixed iterations](probes320/diagnostic.csv) · [Tolerance and transfer](probes321/audit.csv)

## Direct learners

H318 uses 32,768 synthetic training examples per seed and geometry. Randomize the equation independently of the mesh and sine source class. Choose an independent query time in 13–18. Train on two mass assumptions and hold out the intermediate one for a 2,048-case shift with its own stepping scheme, amplitude weighting and sensor perturbations. Use 2,048 other synthetic examples for validation. Four different training seeds and shared minibatch order within each panel and seed. No public trajectory is used for a gradient step or validation decision.

H319 consumes the complete observed vector. It includes a dense learner, a temporal convolution, an operator performing complex Fourier mixing across the 10 times, two conditional linear maps with nonlinear context and a sign-equivariant conditional operator. All models use sign antisymmetrization at prediction. These are task adaptations. No claim of a reproduction of a named pretrained model or the full spatial FNO architecture. One fixed linear output incorporates the hidden coordinates implicitly under a fixed mesh. The target is the signed change, scored both with and without its spatial mean removed.

The same run supplies six checkpoints for each of 4,096 steps and 24 seconds of synchronized training. AdamW, batch 256, learning rate .0007, gradient clipping at 1, no public examples. The step and time variants are correlated. The 24-second accounting excludes initialization, warm-up, validation and checkpoint operations. Stopping granularity is 16 updates. Timing depends on the host. The selected model minimizes the sum of centered and raw norm ratios on synthetic validation. Public predictions are made only after selection, with a hash of the selected weights. A common seed is used for each architecture but the parameter tensors have different shapes.

| Network | Parameters | Mean updates in clock arm | Mean train seconds | Validation shape | Shift shape |
|---|---:|---:|---:|---:|---:|
| Dense | 1,572,856 | 6,614 | 24.040 | .5880 | .5709 |
| Temporal | 1,554,896 | 3,248 | 24.079 | .3894 | .3385 |
| TimeFourier | 1,603,056 | 2,330 | 24.063 | .4326 | .3841 |
| Bilinear | 1,688,752 | 5,446 | 24.050 | .5775 | .5698 |
| Conditioned | 1,484,624 | 5,292 | 24.045 | .6698 | .6849 |
| Operator | 1,600,332 | 4,454 | 24.050 | .6446 | .6786 |

The synthetic metrics here divide each example by its own history RMS before aggregating. Public comparisons use physical units as originally specified. The direct learners do not use the costly system-identification bank. The matching of step counts or synchronized budgets applies among the six neural learners. The solver comparisons use their own common computation separately.

## Testing a proposed explanation

Carbon High suggested that residuals of a nearly exact finite-element evolution might reflect inaccurate solves or the local shape of the incident elements. The following experiments use only observed values. H320 takes histories 0–127 on each mesh. H321 takes 128–223. These are separate subsets for this diagnosis. Earlier aggregate analyses of the inputs included them both.

* H320 uses a native sparse mass and stiffness recurrence with four kinds of inner solves and eight iteration counts. The scale is rounded to the closest decimal exponent of the inferred scale. Time substeps use the two leading law-specific exterior fits. The reference uses all eigenmodes. On the disk, the norm of second time differences in the residual is 1.156 times that of the first differences. The L-shape ratio is .205. In the output column called star, the value denotes this temporal ratio. At 11 unpreconditioned CG iterations, the disk median level residual is worse, yet the median late centered error is .003494 against .004447. Better level fit need not identify the most transferable change.

* H321 tests residuals of CG, diagonally preconditioned CG, stabilized bi-conjugate gradients and geometry-dependent directions. Infer their coefficients from changes across the first six post-initial frames on a subset of sensors. Score transfer to the three subsequent differences on separate locations. The best-by-median held-out fit from a solver group yields a ratio .9983 for waves and .8755 for heat. For the latter, the CG direction with relative tolerance .001 reduces squared error by at least 20% on 56.25% of records. None of the disk's best-by-group directions meet this criterion on any record. Geometry-only directions do not pass either. Early sensor fits here reuse previously inferred upstream parameters, so the split validates only the defect-fitting step.
* The H321 shape column uses the clock estimated with all 33 late sites. The late column withholds the scored sites from clock estimation. Solver signatures could correlate with a different discrepancy. These tests do not determine the original generator implementation. They support considering a limited set of such perturbations and checking their transfer to new sensors before extrapolation to the unseen core.

The sparse trials are additional physical computation. An augmented procedure should be compared with strong alternatives able to use the same trials. Both sets of results must remain separate from the fixed instrument information audit.
