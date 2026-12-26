# H38 prospective comparison

[Acoustics and PIV](RESERVE.md) · [Temperature](TEMPERATURE.md)
· [Numerics](NUMERICS.md) · [History](DEVELOPMENT.md)
· [Methods](protocol.py) · [Implementation](forward.py)

This plan follows H31 disclosure and the local screens. H36 training is
under way. Neither H36 results nor H38 query or answer values were used
to fix these choices. Previously reserved IDs, instruments and custody
rules remain in force. One team operates both sides. The comparison
is internally prospective.

## Recovery claim

Test whether an observation-conditioned signed propagation basis,
combined with a decision on which internal scales to retain, transfers
to unseen acoustic and thermal histories. **Cone.Supported** is the sole
primary. No changes of nominee based on results. Absolute performance
against Hold and the incremental value over a common inference pipeline
are different questions. Compare against the best of the equal-access
readers, including a strong version of our own prior method.

Each query contains 75 reports from the same exterior sites through
frame 4 in sample coordinates. No observation is inside the central
10 × 10. Estimate the signed increment from frame 5 to 6 on the central
4 × 4. The estimator cannot see physical units, source, clock,
parameters, coordinates in SI units, neighboring test cases, time
index, sequence ID or outcomes. Cross-scale inference here means
transfer over fixed instruments with different spacing and reporting
intervals. This does not test a learned sensor layout, a unique
PDE, reconstruction of the constant field offset, or a campaign with
interior observations.

1. [Cone](cone.py) learns shared signed quadratures for increments
   with varying spatial frequency, delay and attenuation. Relative
   phases, contractions and local derivative products condition
   source amplitudes, complex rotations and a free residual.
2. Full is the shared twelve-column [local action](../frontier36/decision.py),
   trained with the expanded simulation bank and applied identically
   to all comparison readers. The same 16 native predictions and
   geometry enter each time. No extra hidden features of Cone enter.
3. [Witness](witness.py) performs a matched exterior prediction under
   two sets of contrasts, before using the last eight front-edge reports.
   Use two families of 256 covariance laws with 192 quadrature samples
   each and three noise levels. Combine their diagnostics with observed
   contrasts and the direction of the proposed action.
4. On a separate verification fold, [Supported](admissible.py)
   selects signed responses in four orthogonal subspaces, including
   an option to do nothing. Use 144 neighboring verification outcomes.
   Retain the choice with greatest certified lower improvement for a
   finite conditional source distribution under the specified KL shift.
   This is a sensitivity calculation. No assumption proves that an
   unknown query law is in the stated set.
5. Compare Nominal, WideKL, NoWitness, OneBand, Nonnegative and Solo.
   Solo acts directly on the native prediction. For Free it acts on
   the level posterior. Free.Supported uses the common action with
   the neural field omitted. Include declarations of non-recovery
   in all averages.

## Budgets and competitors

Use [48 models](protocol.py), 8 fixed seeds and the common training
order rotated by seven positions per seed. All 384 fits use the
same optimizer and seed-specific draws, checked by hash, with
128 quartets per family per step, base learning rate .00041 and the
same parameter averaging. Three banks contain 118,784, 190,464 and
270,336 quartets, including 55,296 new filtered signal quartets
and 55,296 new layered transport quartets alongside the original H36
simulations. The two new sources are proxies. No examples from the
older assessment archives are used for formal training. Each of
the Law, Tune and Verify partitions uses 68 strata × 192 observations.
The three partitions are separated by trajectory before subsampling
or generated with disjoint seeds.

Read two correlated checkpoints from each path, at 32,768 updates
and at the last 512-step checkpoint within 300 training seconds.
Require an observed overrun. Include initialization, sampling,
training and averaging in the training clock. Report parameter
counts, setup, calibration, evaluation time and peak storage.
Use a common inference procedure without claiming equality of total
lifetime FLOPs or latency. Treat a speed comparison as separate
from a training-budget comparison.

* **Matched** compares all 34 reference readers with the identical
  Supported rule. Include Chart, ChartDirect, Flight, Branch,
  Aperture, Inward, March, Conv, Fourier, DeepONet, Attention,
  Recurrent and the remaining reference roster. Also compare
  **Cone.Native** to all 34 Native readers. These implementations
  are in this repository.
* **Practical** uses 14 versions per reader and 84 additional
  controls, 560 in total. These include Hold, Trace, TraceJ0,
  GappyPOD, LSE, Localized, four analytic kernels, Ridge, Nystrom,
  FullAKR, the no-network alternatives, the two nested posterior
  families, and a continuous packet and drift inverse. The two
  continuous inverses use 32,768 directions, 18 starts and six
  trust-region steps, with grid and reversed-time counterparts.
  The standalone comparators use their own fitting costs. The POD
  predictors predate the expanded banks.
* **Current** compares 829 alternatives, including new designs
  and computational ablations. Report a sensitivity pool with
  every other field, even input perturbations. There are 1,015
  forecast keys per seed and clock, including 109 static keys.
  Do not count alternative evaluations of one fit as independent
  experiments. Do not infer superiority to every published method.

## Estimands and decision

Keep all 16,298 windows from the two inventories. Use spatial RMS over
16 cells per query, then arithmetic mean over the panel. Normalize
panel means by mean Hold error, giving Hold a risk of one. Gain in
percent is 100 times one minus the method risk divided by comparator
risk. Mark zero denominators undefined. Do not clip or remove negative
skill, tiny signals, repeated views or difficult conditions.

|Summary|Fixed contribution|
|---|---|
|Transfer|32 reserved rooms collectively 1/2, each of three temperature Ra panels 1/6|
|Heat|1/3 per temperature Ra panel|
|Measured, descriptive|1/2 Air and 1/2 Piv|

Use 10,000 paired cluster and seed draws with seed 38120371. Resample
32 whole room IDs and 12 initial-state suffixes with replacement.
Couple the latter across all three Ra. Use the same fitted-seed
indices across panels. Keep all views of a cluster together. Report
leave-one-cluster sensitivity. Single-room Air, the three Piv
conditions and the single Mantle example are descriptive, with
seed variation only. Show separately the fixed Piv conditions and
the 45 Mantle views in their reserved groupings. No population
inference from their number of windows.

Re-select the minimum-risk comparator within each pool at the point
estimate, per seed and in every resample. Give both a single best
comparator and the best for each panel for compound summaries.
Use the latter for decisions. A stable cell requires a positive
lower endpoint of the pointwise 95% paired percentile interval
and strictly positive gain in all eight seeds. The main transfer
claim requires every replicated panel, heat and transfer to pass
against **both matched and practical under both budgets**. Require
current as well to claim the strongest in-study comparison. Require
positive Air and Piv gains separately against practical and matched
for extension to the measured modalities. Report Mantle without
generalization. Report all failures. There is no substitution of
a different cohort or budget. The thermal levels share equations
and are not three independent PDE families.

## Mechanism checks

* Give the point estimates of action frequency, strict win rate,
  mean predicted probability, Brier score, ranking area and
  selective performance of the top half, including active-only
  statistics. Also show the achieved gains by predicted lower-bound
  bins. Withholding the forecast is not a strict win.
* Measure error in the eight withheld **exterior** reports separately
  from internal error. Analyze the relation between packet fit,
  posterior disagreement, confidence and true skill. Improvement at
  exterior sites alone does not demonstrate internal recovery.
* Test frozen temporal and spatial sign changes, half-frame delay and
  advance, the free correction, signed imaginary contrast, and the
  response branch with weights fixed. Report retrained alternatives.
  Removing the sign of the explicit imaginary term does not remove
  all phase information. Additional inputs can encode it. Do not
  interpret a mere reversal sensitivity as evidence that the law was
  identified. Compare ConeFree and ConePrior and the no-network action.
* On the 160 native changes give temporal mean, first harmonic,
  Nyquist, and relative phase diagnostics by depth. Mark phase
  unavailable at zero support. Break out Room and Air by stride
  and first versus last half of cutoffs. Give Piv by Ra, width and
  stride, temperature by Ra, width and clock, Mantle by width and
  time scheme. Do not discard early or late energy.

## Custody

Verify the [runtime](package.py) and protocol before releasing a
permuted exterior file. Each card can start only after the preceding
card's forecasts have been committed locally and its process releases
the card lock. Do not change H36. Verify the original source hashes,
regenerated blocks and partitions, all 384 fits, 772 GPU files and
ten local references. Publish the combined prediction receipt before
reading outcomes for scoring. Document any operational repair. Changes
to the estimand, target cohort, or inference rule require a fresh trial.

|Digest|SHA-256|
|---|---|
|Runtime manifest|b12b593a1ab1df3ed422256ca93c0ca37cd5aa452adeb8675bf8ed1999b064f3|
|Runtime zip, 238 entries|766fbd3d9c233c7f0dec534f8334465ea9f7f297939798648920ee764af6ccf6|
|Protocol manifest|aefde84dbf03fe6977356c14e2d20cf73eb8d5e76bfc43fab239a06c74dbcd4f|
