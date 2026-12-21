# H10 controlled learning experiment

## Question

If the exterior readings contain enough information to identify future center
motion, does the actual H10 learner extract it? This CPU experiment uses
the unchanged [ModalOperator](modes.py), the H10 loss and a frozen layout
from the Acoustic-excluded source fold. No H10 measurements, weights,
scores or test labels enter. Keep these findings separate from the real-data
protocol. No physical task name is given to the learner.

## Replay

From the checkout, with NumPy, PyTorch and threadpoolctl installed, run

~~~sh
python -B -m unittest observatory.test_synthetic_fit -v
python -Bu -m observatory.synthetic_fit train
python -Bu -m observatory.synthetic_fit evaluate
~~~

The default input path is ../work/h10_data/layouts/Acoustic.json. Supply
the same file via --layout to use another location. The SHA-256 check
requires the original LF line endings. The exact coordinates also appear
in the protocol receipt. Use --out to redirect
the default ../work/h10_synthetic_fit. The training and evaluation commands
set CUDA_VISIBLE_DEVICES to an empty value and restrict CPU math libraries
and PyTorch intra-op and inter-op execution to one thread. For unit tests,
set those environment limits in the launching shell. CUDA APIs and test
label archives are unnecessary.

Only the Target layout in that file is evaluated. The same ordered
15 locations are used on every example. Each query contains the five
histories at times 0 through 4, with two predictions at times 5 and 6 on
the inner 10 × 10 region. The primary diagnostic takes the signed difference
between these two future frames on the 4 × 4 center, computes each
trajectory's RMSE, then averages across trajectories and initialization
seeds. Also report full-field error, pooled MSE skill against zero motion,
motion cosine and predicted-to-true RMS. The latter three pool energies over
all predictions, so their weighting differs from the primary metric.

## Source and controller conditions

Each source has 768 training trajectories and 192 disjoint validation
trajectories. All use the same five spatial frequencies as the first H10
dictionary. This is deliberately favorable and tests learning the dynamics
and choosing the useful representation. It cannot establish discovery of
new spatial frequencies.

- **fixed** uses constant complex poles shared across all trajectories,
  with phases linearly spaced from 0.31 to 2.7 and damping 0.025 per step.
  The target wave and advection-diffusion generators are absent from both
  training and validation.
- **mixed** contains equal counts from that fixed generator and from the
  variable-speed wave and advection-diffusion families. No trajectory IDs
  recur across training, validation and evaluation. This tests the impact
  of mechanism coverage at constant training-set size. Nominally identical
  train/validation seeds intentionally couple the fixed subset between the
  two conditions.

Use the complete H10 loss, weighting central changes, whole-patch changes,
central field and whole field by 0.4, 0.2, 0.2 and 0.2, with the original
relative-error normalizers. Train full, direct and static variants at
seeds 18311, 18312 and 18313 with paired mini-batches of 16. The first two
variants estimate trajectory poles. The direct variant dispenses with
prior blending. The static variant uses learned constant pole defaults.
AdamW uses weight decay 0.0005 and cosine decay from 0.002 to 0.00015.
Run up to 3,000 updates with checks every 100. Stop after eight checks
without at least 0.0001 improvement, no earlier than step 1,200. The
best observed source-validation score selects the updated checkpoint.
Retain the SpectralProbe prior if that checkpoint underperforms the
unmodified prior. Report updated outputs separately. The same-condition
neural comparison matches data, the maximum step count, validation access
and optimization schedule. It does not equalize FLOPs or wall times.
The analytical controls have fixed algorithms and no hyperparameter search.
Their native linear algebra uses float64 on the same standardized float32
observation and source-target tensors as the network unless otherwise noted.

## Evaluation shifts

Each mechanism has 384 independent latent trajectories, reused across
all sources, spatial bases and noise conditions. The two mechanisms have
separate seeds. The clean independent checks use waves with variable speed
and direction signs or constant-velocity advection with diffusion.
The partial basis offsets the reference wavevectors by the deterministic
pattern in [conditional.py](conditional.py). The changes are substantial
and can exceed the adaptation range of the reference dictionary.
The new basis draws five independent directions and radii once using
seed 391432. None of its modes is supplied to the deployed learners.
Changing spatial frequencies also changes the true physical dispersion.
Two target noise conditions use zero and 5% independent Gaussian noise,
relative to the latent initial amplitude RMS. Noise is generated only in
the observed histories. The primary experiment has no source noise.

## Controls and information

|Method|Inputs beyond the 75 target scalars and their coordinates|
|---|---|
|Zero|None. Repeats the final exterior mean at both horizons.|
|SpectralProbe|The same analytic prior used by H10, with the frozen layout.|
|Linear|Ridge map from 75 observations to both future 100-point fields.|
|DMDModal|A single pooled transition fit to source exterior observations. Estimates per-query scalar poles and fits a decoder using source future fields.|
|PencilModal|Finds shared modal coordinates from three-frame recurrences in training histories. Uses only source future fields for its decoder.|
|FrozenBasis|Hard-codes the first H10 frequency initialization and adds a constant spatial feature to remove offsets. Uses an exact least-squares encoder and estimates per-query poles. This is particularly favorable on the shared basis.|
|Modal|Extra calibration trajectories under known common source evolution, including **simultaneous source interior** snapshots at time 0 and float64 input. This privileged control corresponds to the earlier synthetic mechanism experiment.|
|KnownBasis|Uses the actual target wavevectors and float64 readings. This privileged sensor-geometry check is excluded from deployment claims.|

The methods with learned decoders use 0–4 exterior histories and 5–6
source future center supervision only. No sample trajectory from the
privileged calibration set enters those methods. In all comparisons the
0–4 observations are the only target measurements. The reference wave
family is aligned with the hand-designed initial H10 dictionary, which
can make FrozenBasis exceptionally strong.

## Algebra of the second-order control

Let $x_t$ be an exterior row reduced to its numerical spatial rank $r$.
The ideal noiseless state is a sum of $r$ complex modal coordinates
(counting conjugate and constant modes). An encoding vector $a$ for a
single mode satisfies

$$
(x_t a)(x_{t+2}a)-(x_{t+1}a)^2=0 .
$$

This identity holds even when the pole varies **between** trajectories.
Stack the linear constraints on the symmetric form $aa^\top$ obtained
from each of the three consecutive triples per source trajectory.
Rank and nullity are determined by a relative singular-value tolerance of
$10^{-6}$. The algorithm explicitly rejects a nullity different from
$r$. If the encoder $A$ is nonsingular and the nullity equals $r$, the
independent forms $a_j a_j^\top$ span the complexified nullspace. Two
generic combinations are $L=A\Lambda A^\top$ and $R=A\Gamma A^\top$,
where $\Lambda$ and $\Gamma$ are diagonal. For invertible $R$ and distinct
diagonal ratios, $L R^{-1}=A\Lambda\Gamma^{-1}A^{-1}$ has eigenvectors
equal to the encoder columns up to order and scale.

The trajectory-specific scalar least-squares pole is constrained to the
closed unit disk. Predict latent states at times 5 and 6. Fit a common
linear readout using both supervised horizons. If the training latent
futures span all active coordinates, their ordering and scaling are
absorbed by the decoder. This proves recovery for the ideal shared,
exactly separable, noiseless model. It provides no guarantee once the
source and target use different bases, source histories are noisy,
modes interact nonlinearly, or the nullspace fails to separate.
Subtracting a query-wide constant adds one stationary coordinate. This
explains the numerical rank of 11 in the normalized training data.
The same construction on raw clean data has rank 10.

## Reporting

The initial and updated network outputs and the unblended modal path of
full are diagnostic controls. Average per-seed RMSE enters each contrast,
with 5,000 paired trajectory bootstrap draws, conditional on the fitted
models. The intervals are pointwise. Report absolute differences for
near-exact controls where percentage gains would be unstable. The aggregate
results use repeated source mixtures and shifts of the same underlying
latent draws. The 24 panels do not represent independent physical systems.

The files fits.csv and timings.csv report neural parameters, update and
total fitting time, validation loss, selected checkpoints, analytic
fit costs and batched prediction costs. The shared prior is timed
separately and its cost must be added for end-to-end comparisons.
Inference timings omit I/O and auxiliary diagnostics. Individual training
receipts preserve the validation curves. The two target mechanisms share
no example identifiers with the earlier conditional panels.

## Separate displacement control

After inspecting source validation curves and before evaluating the first
synthetic test panel, we added an explicit test of spatial learning.

~~~sh
python -Bu -m observatory.synthetic_fit displaced
~~~

Keep the mixed source composition, optimization, data seeds, and unaltered
H10 architecture. Change every wavevector by the sign of its prescribed
offset times 0.09 radians per cell. Train three fresh full models, with
the **original** dictionary initialization. Generate independent target
trajectories with the **same changed** basis at seeds 1481021 and 1482031.
The observed channel, timing and future targets are unchanged. The spatial
shift is deliberately inside the adjustable range of the first dictionary.
The comparison asks whether the learner can adapt a local representation
when calibration and target share that shifted representation. It cannot
establish transfer across an unseen basis.

Report the first dictionary's componentwise frequency RMSE relative to the
generating frequencies in their original order, plus prediction error and
the mean first-dictionary weight. Correct frequency recovery is a stricter
claim than accurate predictions. Other dictionaries, permutation, sign or
a compensatory frequency bias can change the relationship between the two.
The fixed FrozenBasis receives no displacement information. As in the
primary analytic comparisons, PencilModal and DMDModal see the same source
observations and future supervision as full. Only KnownBasis receives
the target spatial frequencies.

## Measured center change errors

Each cell reports mean trajectory RMSE under **clean / 5% noisy**
observations. Smaller is better. Zero has the same value under both noise
conditions. Entries marked ≈0 are below 0.00001. Modal has extra source
supervision. The second-order estimator PencilModal uses the same paired
future supervision as H10. Each row has 384 trajectories and the neural
results average three separately trained models.

|Source|Basis|Target|Zero|SpectralProbe|static|direct|full|PencilModal|Modal|FrozenBasis|
|---|---|---|---|---|---|---|---|---|---|---|
|fixed|shared|wave|0.933|0.875 / 0.841|2.383 / 2.388|0.245 / 0.258|0.241 / 0.255|≈0 / 0.077|≈0 / 0.077|≈0 / 0.076|
|fixed|shared|advection|0.511|0.511 / 0.508|1.769 / 1.773|0.134 / 0.141|0.131 / 0.139|≈0 / 0.050|≈0 / 0.048|≈0 / 0.050|
|fixed|partial|wave|1.118|1.115 / 1.115|2.914 / 2.921|0.976 / 0.974|0.987 / 0.988|1.110 / 1.109|1.119 / 1.116|1.110 / 1.109|
|fixed|partial|advection|0.596|0.596 / 0.595|2.115 / 2.116|0.466 / 0.469|0.455 / 0.459|0.549 / 0.551|0.564 / 0.561|0.547 / 0.549|
|fixed|new|wave|1.482|1.475 / 1.475|1.982 / 1.986|1.572 / 1.576|1.691 / 1.695|2.201 / 2.201|2.012 / 2.012|2.161 / 2.160|
|fixed|new|advection|0.732|0.733 / 0.732|1.311 / 1.321|0.748 / 0.750|0.791 / 0.793|1.040 / 1.043|0.951 / 0.951|1.015 / 1.017|
|mixed|shared|wave|0.933|0.875 / 0.841|0.598 / 0.584|0.207 / 0.219|0.202 / 0.214|≈0 / 0.077|≈0 / 0.077|≈0 / 0.076|
|mixed|shared|advection|0.511|0.511 / 0.508|0.299 / 0.301|0.104 / 0.112|0.101 / 0.109|≈0 / 0.050|≈0 / 0.048|≈0 / 0.050|
|mixed|partial|wave|1.118|1.115 / 1.115|1.026 / 1.026|1.047 / 1.046|0.965 / 0.966|1.110 / 1.109|1.119 / 1.116|1.110 / 1.109|
|mixed|partial|advection|0.596|0.596 / 0.595|0.499 / 0.501|0.515 / 0.516|0.472 / 0.475|0.549 / 0.551|0.564 / 0.561|0.547 / 0.549|
|mixed|new|wave|1.482|1.475 / 1.475|1.554 / 1.554|1.835 / 1.838|1.897 / 1.900|2.201 / 2.201|2.012 / 2.012|2.161 / 2.160|
|mixed|new|advection|0.732|0.733 / 0.732|0.842 / 0.841|0.824 / 0.831|0.864 / 0.869|1.040 / 1.043|0.951 / 0.951|1.015 / 1.017|

### What changes under transfer

1. **Shared representation.** With a single fixed source evolution, full
   reduces RMSE by 69.7–74.4% against SpectralProbe on unseen dynamics.
   Mixing the source laws increases these reductions to 74.6–80.2%.
   The fixed-source comparison to static is unusually favorable because
   that control must reuse its fixed poles. A stronger check is the
   mixed-source comparison, where estimating per-query poles still reduces
   RMSE by 63.4–66.2% relative to static. The direct variant is close to
   full. Its fixed-source pairwise confidence intervals against full
   include zero on all four shared panels.
2. **Separable modes expose a gap.** On clean shared examples, PencilModal
   gets below $4\times10^{-7}$ RMSE. With 5% noise it reaches 0.0768 for
   waves and 0.0505 for advection, far below full. The rank and nullity
   both equal 11 and the smallest retained singular value exceeds the
   largest discarded one by a factor above 380,000 in both source
   conditions. DMDModal also succeeds on the fixed source. Its erroneous
   pooled transition on the mixed source raises its clean shared RMSE to
   0.315 and 0.173. The quadratic constraints avoid assuming a single
   transition. The control relies on separability and extremely clean
   training data.
3. **Partial spatial change.** Full trained on mixed sources produces the
   lowest mean error of the deployable trained and analytic controls in
   these four panels. Relative reductions are 13.4–20.9% against
   SpectralProbe, 13.0–14.1% against PencilModal, 7.7–8.4% against direct
   and 5.1–5.9% against static. The last two comparisons each win 10 of
   the 12 seed-panel pairs. On the fixed source, direct is slightly better
   for waves. The trajectories and target basis repeat between the clean
   and noisy panels, which limits generalization of these findings.
4. **Independent basis.** Full loses to both Zero and SpectralProbe in all
   eight panels across the two source protocols. Relative to SpectralProbe
   the error rises 7.9–15.0% on the fixed source and 18.0–28.9% on the
   mixed source. The pointwise paired 95% intervals exclude zero for all
   eight losses. For example, the mixed-source wave error increases by
   28.6% [25.0%, 32.2%] without noise. KnownBasis recovers every clean
   shifted panel up to numerical error. This demonstrates sufficient
   information *conditional on the basis*. It does not show that a single
   observed trajectory uniquely identifies its own unknown basis.

In all main panels, removing the gate after fitting full changes mean RMSE
by less than 0.1% relative to the unblended path. The mean central motion
gate on the new basis is 0.9984 and 0.9997 for fixed and mixed sources,
respectively. The first dictionary's mean weight drops from 0.873 to 0.248
and from 0.777 to 0.230 between shared and new bases. Mixture selection
responds to the shift while the gate still trusts that mixture. The
direct-versus-full training comparison also changes gradient flow, so it
cannot establish a benefit from inference-time blending alone.

### Observed computation

The 18 main fits used 53,800 updates in 1,278.8 seconds of aggregate wall
time and 1,262.1 CPU seconds on one thread. All learned checkpoints beat
the prior on their own source validation. Sixteen selected the step 3,000
checkpoint. Further optimization remains untested. The main evaluation
took 127.7 wall seconds including the resampling and diagnostics. Median
full and direct fitting times were 78.9 and 57.3 seconds. PencilModal
fit in a median 15.8 milliseconds over the two source conditions.
Batched median per-trajectory prediction times were 502 microseconds for
full plus a separately measured 323 microseconds for the shared prior and
normalization, 497 microseconds for direct, and 3.5 microseconds for the
PencilModal prediction on already-normalized inputs. The prior call
also computes two unused reference variants. These figures measure the
CPU implementation and cannot establish equal compute or accelerator speed.

### When the source supports learning the spatial basis

The extra three full fits used 9,000 updates in 245.1 seconds of aggregate
wall time and 236.1 CPU seconds. For each target, training and calibration
used the shifted frequencies. The inference network had no direct access
to those frequencies. The primary comparison uses identical target
observations in full and FrozenBasis. The final column gives the paired
percentage reduction in mean RMSE against FrozenBasis and its pointwise
95% interval.

|Target|Noise|SpectralProbe|FrozenBasis|DMDModal|PencilModal|full|Reduction (%)|
|---|---|---|---|---|---|---|---|
|Wave|0%|1.043|0.709|0.335|≈0|0.182|74.3 [71.8, 76.6]|
|Wave|5%|1.042|0.711|0.345|0.083|0.199|72.0 [69.4, 74.3]|
|Advection|0%|0.567|0.308|0.175|≈0|0.093|69.9 [67.0, 72.5]|
|Advection|5%|0.566|0.308|0.183|0.052|0.103|66.6 [63.4, 69.4]|

The mean first-dictionary frequency RMSE over both targets, noise levels
and fitted seeds fell from 0.0696 to 0.0072 radians per grid cell. Its mean
mixture weight reached 0.868. Full outperformed FrozenBasis in all 12
seed-panel comparisons, and lost to PencilModal in all 12. The network
learns a nearby spatial representation when supervised on it. Transfer to
the unrelated basis in the main experiment remains unresolved. Only one
independent spatial draw was tested, and the protocol provides no bound on
what additional training or a different representation could achieve.
