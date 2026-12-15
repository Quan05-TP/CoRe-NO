# Atlas baseline and TwinPaths implementation notes

These are **controlled PyTorch adaptations** to the common information contract.
Do not report them as author-code replications, native benchmark numbers, or
pretrained/foundation-model comparisons. See also [the older implementations](../zero423/BASELINES.md).
Run from the repository root:

```
python -m unittest -v atlas.baseline_tests atlas.test_twins
python -m atlas.twins --root scratch-fixtures --tiny --workers 2
python -m atlas.twins --root DATA --workers 4
python -m atlas.twins --root DATA --verify-only
```

Use separate fixture and full roots. The full generator requires NumPy and SciPy.
Numba accelerates ADI steps when installed. Set ATLAS_ADI_SCIPY=1 to use the
same line factors in LAPACK. Threadpoolctl is recommended to avoid BLAS
oversubscription. A process owns
a full-domain solve. Use only one generator per root. Each completed pair has a
digest receipt; resuming an interrupted build reuses intact pairs of the exact same
source revision. A complete task is renamed atomically into place. Verification
rejects a different generator version or a tiny/full mismatch. Do not change
line endings between packaging and execution. Budget space for the dataset,
its receipts, and scratch storage for other tasks.

## Operators and conditioning

Known geometry/controls, the candidate layout and availability mask, individually
revealed measurements and their time mask, support summary, and channel validity are
packed into tokens. The raw known payload is transformed with asinh. Padded geometry
tokens are dropped, and unavailable readings are zeroed even if the caller supplies
nonzero values. Absent readings are not confused with revealed zeros. Sensor geometry
is available before acquisition. Unknown sensors have no value token. Calls do not
depend on the ordering or batching of output queries, except that acquisition values
are integrals over the requested region and its weights.

|Control|Mechanism and departures|
|---|---|
|DeepONet, MIMONet|Set branch with positional trunk; MIMONet multiplies four feature-branch embeddings. These are grouped measurement tokens, not native field arrays.|
|FNO, GINO|Three spectral layers on a padded auxiliary grid, eight modes per dimension. FNO splats with occupancy; GINO adds learned local quadrature kernels in both directions.|
|CNO|Antialiased bicubic oversampling around nonlinearities, multilevel encoder-decoder. No original custom CUDA filters.|
|Transolver|Soft slicing, physical-token attention, deslicing, then an independent query cross-readout.|
|TNP|Factorized conditional Gaussian with context self-attention and non-autoregressive, independent query attention. Not a posterior conditioned on evaluation labels.|
|GlobalGaussian|Rank-32 global latent. The prior encoder sees public controls, support and candidate geometries only. Reveals enter once via a linear Gaussian observation update. Joint masked query log density and reconstruction error train the low-rank basis, not PCA. Whole histories are conditioned jointly; the gain is a trace reduction computed in latent space.|
|LearnedCondensation|25 local SPD elements with four private and sixteen shared endpoint coordinates each. Exact static condensation and shared skeleton solve, then ordinary local decoding. No learned compression schedule.|
|MGN_history|GRU over 32-step sensor histories, residual edge and node updates on an observation-augmented auxiliary graph and a local query decoder. No unavailable interior state or CFD mesh is fed into it.|
|XGAOT, XRIGNO|Cross-attention extension from boundary into a public auxiliary point cloud, then regional aggregation, attention or multiscale graph interactions and local decoding. These are adapted controls inspired by [OLBC](https://github.com/sprmsv/olbc), not its original full mesh JAX implementations.|
|PanelDirect, PressureGF|Historical inviscid panel solver with a new observation Jacobian at the revealed sites. The fourth channel is the historical two-plume model or geometric Fourier network. The plume branch interpolates only revealed pressures to its sixteen reference sites; it does not read occluded taps.|
|RotationDirect, ReflectionDirect, IDWRidge|Historical fixed-anchor sparse-source models. IDWRidge includes a neural residual on a ridge/POD trend and is trainable.|
|LakeDirect, ClimateRidge|Historical weather-conditioned two-layer profile, and closed-form ridge on public weather summaries interacted with depth splines.|
|CoarseDA|Conditional mean/covariance from an independently seeded 16² ensemble with 16/32/64 particles, paired hidden worlds, source-scale observation error SD 0.1. Simulations use the public drive and a 2×2 training prior. The solver receives neither the actual latent fields nor the target topology family. No neural fitting.|

The common neural controls have 1.11–2.45 million trainable parameters each. Report
actual per-method compute, including closed-form prefit and per-query simulation
costs, not the time cap as measured usage. Training-only sparse labels are needed
to initialize historical models even for restoring a checkpoint.

## TwinPaths definitions and audit boundaries

Square domain, cell-centered unknowns. A dyadic mesh of 32 cells per layout unit
is used for standard data, 2× and 4× refinements are recomputed at the same physical
coordinates and sensor footprints. The generating random seed is a hash of the
group ID, not the fitting seed. It is never a model input. A sign/phase variant
creates pairs with identical exposed drive. Non-null strata allocate one in four
base geometries to a continuous random Fourier medium. Main/recombination use
rotated meandering bands, while branch/long-range strata add crossing families.
These are procedural topology and length-scale shifts, not exact copies of
discrete training components. The exposed square does not reveal the internal
partition. Unresolved variability, including permeability contrast or Péclet
number sampled log-uniformly between 10 and 100, is latent.

* Darcy: left linear interpolation of 32 prescribed pressures, right pressure zero,
  top/bottom no flux. Harmonic face permeability, finite-volume balance checked
  by residual and inlet/outlet flux, direct sparse solve through 128², then geometric
  V-cycle preconditioned CG. Externally observable quantities are outward face
  flux averages over 16 intervals on each pressure boundary. Query channels are
  pressure, x and y Darcy velocities.
* Transport: divergence-free staggered velocity from a streamfunction. Initially
  zero, left pressure-independent temperature profile times a sine-squared pulse
  over t in [0,0.6], insulating horizontal edges, convective outflow on the right.
  Conservative upwind advection, centered diffusion and Douglas ADI time stepping
  with at least 32 steps. Query temperature at t=1. Measurements are 32 outlet
  intervals each sampled at times 1/32,...,1.
* Null: isolated square cavity with balanced Neumann pressure source or isolated
  initial temperature, opposite signs across paired worlds. Outside the cavity the
  same numerical problem is solved. Generation checks bit-identical sensor arrays.
* Train and validation expose only 64 interior labels per case. A test family
  includes both worlds and all its refinements in the same group. Each system has
  8,192 training, 1,024 validation and 3,328 evaluation records, not that many
  independent units. Baseline, recombination, topology and long-range each have
  256 independent test pairs. The isolated-cavity test has 128.
* The per-task provenance includes relative field and sensor discrepancies
  between consecutive meshes after conservative restriction, and a secondary
  discretization for sixteen groups per stratum (arithmetic face permeability
  or fully implicit ADI weights). These checks share the code path; they are not
  a second independent PDE package. Report the discrepancies and avoid calling
  a difference below the numerical uncertainty a resolution gain.

## Frozen evaluation

The primary panel evaluates all eligible locations, including the entire
AirfRANS non-wall core and all primary TwinPaths grids. Mesh refinements alone
use up to 1,024 stratified area-weighted points. The acquisition and rank panels
use 32 hash-selected groups per non-null base stratum with up to 256 stratified
points, both paired worlds, and one fixed window per cylinder trajectory.
View names in the case-level CSV distinguish uniform, random, geometry-only RBF
GP, fixed training-greedy, model-active, and shared-head readings. Training-greedy
uses up to 1,024 source objects' empirical observation/field-moment covariance.
The active selector takes the native gain when available, the learned shared head
for other neural controls, and a recorded GP fallback on methods with neither.
For models carrying both heads, the shared selector also has its own trajectory.
The acquisition clock includes all model calls to reach the given count, but
excludes file reads, scoring, and fitting the offline greedy order.

At each reveal, `gain_observed` is the reduction in standardized MSE relative to
the prior mask. The candidate value is predicted before that reading is revealed.
The order and rank diagnostics give `field_drift` relative to the same original
queries and revealed readings. Prediction means in the null pair must agree.
Distance bins use area-weighted distance to geometric boundary support (Euclidean
in the task coordinate system, not obstacle-aware shortest paths). Lake depth,
lid distance and circular cross-section radius are treated explicitly.
The future cylinder diagnostic is persistence of the current reconstruction
against the t+8 target. There is no separately trained forecasting head.
The exported 90% intervals and CRPS use moment-matched Gaussian approximations;
deterministic in-domain models get a validation-residual RMS per channel.
Held-out deterministic methods get no such calibration. Held-out inference uses
fixed engineering units at zero examples and only the selected contexts for
16/64 examples. Post-hoc evaluation standardizes physical errors using a common
training-split scale so the three context levels remain comparable.
