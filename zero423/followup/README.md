# What does the private response term change?

This is a retrospective mechanism study on three sparse-source problems. It reuses the data layouts in zero423. It does not reproduce the official dense-supervision scores of the original dataset papers. Some cases served as training or validation examples in the earlier campaign. Treat this as development evidence.

## Reproduce on Linux

Run inside the repository's `zero423` directory with NumPy and PyTorch. The original directory must contain the completed campaign's `results/manifest.json`, the data directories for LDC, LDN, HX, HXN and AR, and the verified five-case AirfRANS batches under `air-cache`. Use separate output directories. The second command reuses the first command's frozen cohort and checkpoints. Each job expects four A800 cards.

```bash
python -B -u -m followup.runner "$ORIGINAL" "$SCREEN"
python -B -u -m followup.supplement "$SCREEN" "$EXTENDED"
python -B -m followup.analyze "$SCREEN/results.zip" --out "$REPORT" --draws 10000
python -B -m followup.decompose "$SCREEN/results.zip" --out "$REPORT/decomposition.csv"
python -B -m followup.compare "$SCREEN/results.zip" "$EXTENDED/results.zip" --out "$REPORT"
```

Run CPU tests from the repository root.

```bash
python -B -m unittest zero423.followup.test_analyze zero423.followup.test_cohort zero423.followup.test_geometry zero423.followup.test_innovation zero423.followup.test_panel zero423.followup.test_spatial zero423.followup.test_observable
python -B -m zero423.followup.decompose --self-test
python -B -m zero423.followup.transfer_stats --self-test
```

## Original AirfRANS core

Run the following commands in `zero423`. The full-core replay needs the original AR, AA and AG arrays and score files under `$ORIGINAL`, the earlier compact export `$EXPORT`, and a separate destination `$REPLAY`. Use the SHA-256 values printed when exporting each archive. The replay does no fitting.

```bash
python -B -u -m followup.transfer "$ORIGINAL" "$REPLAY"
python -B -m followup.transfer_stats "$EXPORT" "$REPLAY/results.zip" --out "$REPORT/transfer.csv" --old-sha256 "$EXPORT_HASH" --sha256 "$REPLAY_HASH"
```

For every case, all four views use the same panel geometry. Kutta initializes the circulation from the trailing edge. Pressure makes one regularized, mean-free pressure update. Shifted rolls the residual by four taps. Lift uses nearest same-side pressure quadrature and the lift-circulation relation. The measured channels here are predicted velocity components and kinematic pressure. All hybrid four-channel scores include the same frozen geometry FNO turbulent viscosity from the original campaign. That FNO received pressure inputs, including in the Kutta hybrid. This differs from the separate GF0 used for the development subset.

The analysis verifies matching group identifiers, manifest, old score digests, checkpoints, normalization and original group losses. It combines channel MSEs before the square root and pools over the three historical seeds. Report the three-channel comparison with Lift separately. The deterministic panel solve contributes one estimate per case. There are overlapping cases across the splits.

## Information contract

* LDC and HX train on 42 and 40 fixed exterior probes. The target supplies the driver and no response. Split the former training pool by group for fitting and validation. After freezing, recover the center on the former validation cases from the matching native data. The center has 841 or 627 query locations.
* AR trains on 256 exterior nodes per source and includes 16 wall pressure taps on targets. The new split has 319 fitting, 35 validation and 150 held-out geometries. The held-out cases all have four-digit profiles. None were test cases under the four earlier airfoil protocols used for the exclusion. They can occur in older training and validation sets. This does not test Reynolds-number extrapolation. Sample at most 4096 non-wall core nodes uniformly without replacement per held-out case, then normalize original area weights within each case.
* All fitting, checkpoint selection and shrinkage depend only on the new training and validation sets. The same outer validation cases select checkpoints and shrinkage. The resulting coefficients have no coverage guarantee at unseen interior locations.

## Mechanism checks

The 96-model screen uses three seeds, 2500 AdamW steps and 500-step validation intervals. PM retains the P architecture and replaces the mixed likelihood loss with MSE. The four P views independently switch off source and target private factors at fixed weights. For losses f indexed by enabled source and target bits, half the sum of f11 minus f01 and f10 minus f00 gives the source contribution. Exchange the bits for the target contribution. Adding f00 minus the separately trained S loss recovers P minus S exactly. That last term includes training, optimization and checkpoint selection.

P, PM, S, DK and NP have three evaluation support banks per seed. B has one bank in the first archive. The supplement re-evaluates B over all three and verifies its first-bank result. Models without an explicit context still receive the same training pool. The available information is matched, while inference-time retrieval, priors, capacity and compute differ. See [the baseline notes](../BASELINES.md) for the adapted implementations.

Spatial fits a source POD basis with a cubic ridge trend and neural residual. It uses blocked spatial holdouts of training probes to select interpolation kernels. IDW keeps the branch and substitutes inverse squared distance. Geometry is an additional task-specific control using a rotating-core prior or reflection and a separate near-wall layer. The supplement separates the error in the mean field from the residual error after centering across evaluation cases. Centering is used only for diagnostics.

Innovation uses a geometry FNO backbone with pressure values suppressed, five inflow folds for a ridge forecast of standardized tap values, a bias-free linear lift of pressure residuals with geometry-dependent coefficients, and a per-output shrinkage estimate. Global normalization is shared across training folds. The correction loss detaches the backbone. Joint gradient clipping and checkpoint selection still couple them. The permutation view rolls residuals by four positions within a case. Missing readings leave the tap layout in place. GF0 is an independently trained geometry FNO without pressure.

The 18-model extension runs 5000 steps on LDC CNO, HX GINO and AR geometry FNO with and without pressure, latent recurrence and Innovation. It also compares a constant-source panel approximation with one circulation mode estimated by linearizing Bernoulli pressure at the taps. Only the prior starts from a trailing-edge Kutta condition. The pressure update preserves the collocation constraint but can violate Kutta. The panel views retain GF0 turbulent viscosity, including the free-stream control. Mix views use the same shrinkage learned for the pressure-conditioned panel relative to GF0.

## Statistics

For exact replay of the GPU study use commit `ecbb59f`. A subsequent refactor implements the same one-mode formula through `observable.observable_update` and limits duplicate-point resampling to the affected case. Earlier development batches could resample other profiles when any profile contained repeated vertices. The original full-core replay runs one case per solve. The generalized inference module needs a prescribed feasible basis and Jacobian. Its masked, nuisance-projected ridge solve alone makes no claim of cross-equation transfer.

The main RMSE averages seeds after taking the square root within each seed. The combined table also reports pooled RMSE with a single square root after seed averaging. Decomposition uses additive MSE. Bootstrap intervals resample aligned groups jointly across methods and seeds. They are conditional on the trained seeds and sampled nodes, with no multiple-comparison correction. Deterministic controls appear in all three seed columns for pairing and are one estimate each. A ranking alone does not identify a causal mechanism or establish transfer to other equations.
