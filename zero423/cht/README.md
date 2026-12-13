# Paired conjugate heat transfer (CH)

The generator constructs previously unused 2-D Boussinesq systems with two conducting plates. It reuses the finite-volume, limited-advection, pressure-projection and SSPRK2 routines from the existing experiment workspace. No external dataset or proprietary solver is needed. The new source term is independently controlled volumetric heating in each of eight strips per plate.

## Commands

From the repository root, using a fresh data root for production and a separate scratch root for smoke checks, run one of the following.

    python -B -m zero423.cht.generate --root ./scratch --device cpu --smoke
    python -B -m zero423.cht.generate --root ./data --device cuda
    torchrun --standalone --nproc-per-node=4 -m zero423.cht.generate --root ./data --device cuda
    python -B -m unittest zero423.cht.test_cht -v

From inside zero423, the shorter module path is cht.generate. All ranks must share the same filesystem. Torchrun partitions independent initial families by rank. Gloo synchronizes the workers and rank zero publishes a complete copy after validating the per-pair receipts. No gradients are communicated. Per-pair files live in a hidden cache directory under the specified data root, keyed by solver and generator hashes and configuration. Keep it outside the training program's accessible files. Rerunning checks stored hashes before reuse. A different published CH configuration requires a new data root.

## Protocol

| Setting | Production | Smoke only |
|---|---|---|
| Independent source, validation, ID, OOD families | 160, 32, 32, 32 | 4, 2, 1, 1 |
| Commands per initial state | 2 | 2 |
| Fluid grid in height × width | 128 × 256 | 32 × 64 |
| Nondimensional time per interval | 0.1 | 0.02 |
| Warmup and control intervals | 8 + 8 | 8 + 8 |
| Additional refinement | First four ID and four OOD families at 256 × 512 | Disabled |

Each family has the same initial perturbation, material properties and time envelope under two different spatial allocations of the same total power. Equal total powers are tested for all control steps. New initial seeds stay together across train, validation, test, repeats and grid views. OOD shifts the material combination, heater center and modulation frequency jointly. It cannot attribute the error change to one of those shifts alone.

The fluid has height 1, width 2 and periodic horizontal boundaries. Both solids have thickness 1/8. Their external faces are held at temperatures 1 and 0. Each actuator occupies the 1/32 thickness nearest the fluid. Eight horizontal cells of equal physical extent per plate define the actuator and sensor footprints at every grid resolution. The solver holds power fixed during each interval and records the solid response at its start. No temperature or velocity from the target fluid is supplied as input.

## Data contract

Each view contains x[N,128,10], q[Q,2], y[N,Q,1] and group[N]. Columns of x give the normalized lateral center, side, fraction of the command program, log10(Rayleigh), lower and upper conductivity ratios, lower and upper heat-capacity ratios, applied power, and measured solid temperature. Time runs first, then plate, then strip. Positions q are cell centers in normalized fluid coordinates. y is the actual cell-average temperature.

- train.npz and val.npz provide only 64 fixed measured cell averages from the 32 × 64 grid. The central quarter by height stays uninstrumented. Source files and their pair caches omit full temperature histories, transport and dense training labels.
- test.npz contains the entire 32 × 64 final field for independent scoring. Stable group IDs start with test-id or test-ood. The two rows in a pair are adjacent.
- test_2x.npz and test_4x.npz use the same observations, but query at 64 × 128 and 128 × 256. Both use cell averages of the finer numerical solution. The generator verifies exact restriction in double precision before serialization. The 2× and 4× references are nested views of the same trajectories.
- test_pre.npz replaces all solid readings with the common warmup history. Commands remain visible. Only the paired field difference in this view avoids conditioning on post-intervention measurements. The model was trained with time-aligned responses, so this is a shifted-input sensitivity check, not a trained counterfactual estimator.
- test_transport.npz is sealed scoring metadata. It contains the horizontally averaged, step-integrated vertical flux at all fluid faces, the pre-drive mean fluid temperature profile, and optional grid-refinement references. Do not expose it during training or model selection.

## Verification

The generator checks the analytic steady conductive profile, finite fields, global heat closure including volumetric forcing, and fluid slab closure using both Runge–Kutta stages. The combined maximum numerical residual must remain below 1e−10 in double precision. The median training-family RMS contrast of each of the solid observations and the 64 accessible fluid labels must exceed 1e−6 in production or 1e−8 for smoke. These are numerical propagation screens. Sensor noise and practical predictability require separate validation. All assumptions and achieved residuals are stored in provenance.json.

After freeze, pass the CH directory, view stem and raw predictions [N,Q,1] in original row order to cht.score.diagnostic. Its budget check uses the solver's independent time-integrated flux to evaluate predicted slab storage change. This does not test whether the network has inferred unobserved fluxes. Report the two output strata separately and resample whole initial families. A small conservation residual does not validate spatial convergence. Inspect refined_coarse_rmse and compare it to model differences before interpreting any claimed cross-scale gain.

Only the lightweight CPU smoke and unit tests have been exercised locally. Four-GPU synchronization, production runtimes and full-resolution convergence remain to be checked on the target hardware.
