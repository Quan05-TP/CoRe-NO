# Blinded recovery experiment

## Question and claim boundary

Estimate the signed scalar evolution at 16 hidden locations from 75 earlier
exterior readings. The numerical source families include pressure and
convection. Both primary target datasets come from different codes. A
separate, harder test fits all data-dependent parts of a model without any
simulated member of the target physics family. This still uses geometries,
symmetries and architecture choices informed by both equations during
development. No experiment establishes general recovery across all PDEs.

See [provenance and partitions](DATA.md). The primary pressure population
contains 400 trajectories, 200 per geometry. The primary thermal population
contains 19 new starts at each of seven Ra values. The official 20 starts
provide a separately reported sensitivity and an independent set of labels
from the 19. Report all 39 starts together as well. The 96 pressure maze
trajectories form a topology stress test. No early inspection of any target
outcomes, adaptation to the query cohort or use of equation IDs is allowed.

## Decisions

The primary policy sees eight scalar measurements at each of lags 0 and 1.
It spends the remaining 59 readings on one of two fixed layouts, FourComb
or Thermal1Now, including only scalar values of the same field. For each
seed, every method shares that exact policy. Regress real changes in RMSE
of separate orientation-aware proxy readers on a disjoint design fold.
One shared positive denominator per example normalizes gains for policy
training. The policy sees neither candidate response at deployment.
Compare with both fixed choices, source best, uniform random, and the
infeasible per-trajectory oracle as a bound on regret. Assume an archive
that permits retrospective reads. A separate six-option experiment adds
another layout and velocity choices. It uses four multi-channel archives
in common for every option. No extra channels enter the primary models.

Use the same blind order for both source-family exclusions. Evaluate the
wave-only training on convection and the flow-only training on pressure.
Their policies are fitted only on the respective source. Analytic controls
with built-in knowledge of more than one equation are kept visible.

## Training and budgets

Select the six common numerical sources via panels.sources. The optimizer
fold contains 1,970,176 paired training examples. A new minibatch samples
equal counts per archive with replacement. The dev split is for checkpoint
selection only during formal training. The calibration and acquisition
splits are mutually disjoint from these and from each other. Development
used source validation, historical target trajectories and a small set
of current-solver thermal development starts, including prior diagnostic
use of simulated calibration batches. See protocol.py and sweep.py.

Use eight paired seed indices. Each neural estimator gets 104 wall seconds
on one A800 per layout, or 68 s per source-family exclusion. The cap covers
model construction, source covariance computations, graph setup, minibatch
updates, validation and checkpoint cloning. Exclude common archive I/O,
final loading, logging and serialization. Accept a trained checkpoint only
after validation completes within the cap. Log actual cost including last
attempted validation. Train with AdamW, LR 0.00135, batch 384, then a cosine
decrease after the exact 2,048-update checkpoint. Retain this checkpoint
for a second equal-update ranking. The common design cost per seed is two
46-second proxy models and the pilot regression, charged once to each
participating pipeline. No ensemble at deployment.

Calibrate a separate modal predictor on at most 49,152 source cases per
fitted neural reader with a 20 s additional cap. Report raw and corrected
outputs separately. Closed-form methods have actual cost measured and
receive the same input. Their computations do not correspond to identical
optimization steps. Also report fitting time, model size, inference latency
and per-layout costs. No equality of development searches, FLOP counts,
hardware energy or sensor access costs is implied.

## Metrics and inference

Average the 16-site RMSE over test trajectories and then over training
replicas. A gain is 100 times one minus the error ratio. Equal-family
averaging applies to relative gains. Hold is zero increment. Use 10,000
paired resamples with replacement with common resampled seed indices
across both systems. Resample pressure trajectories within each geometry
and thermal starts across all seven conditions. Repeat for the seven Ra
values and for both start and condition factors. Use the more conservative
uncertainty bound for conclusions. A seed wins only if it beats the
minimum mean risk across the full competing library for that seed.
Reselect the competitor after resampling. Report the sampling distribution
of the difference to this adaptive minimum. It is a conservative empirical
competition, not a selective-inference theorem. Compare the same-layout
minimum, all two-action fixed policies as well, and the smaller external
baseline set separately. A stable win requires an advantage for all eight
seeds and a positive 95% lower endpoint, including blocked sensitivities
and positive equal-system mean gain. The exclusion test has its own
scoreboard, and must also pass for a strong transfer claim.

Forecasts in the DCT basis have positive squared-error improvement exactly
when 2 a y − a² > 0. Assess probabilities using Brier versus 1/2 and source
per-mode rates, reliability and AUROC. At probability 0.5, measure actual
RMSE with unresolved coefficients replaced by zero, keeping all cases in
the denominator. A probability of improvement does not imply a positive
expected reduction in squared loss. Also report error energy by band and
complex Fourier phase of the spatial patch. A separate seven-cutoff
extension at times −8 through −2 uses the same frozen readers and 75
observations per forecast. Its repeated times are never independent tests.
Measure temporal phase and lag errors over those windows. Separate these
operational checks from the exact linear-wave non-uniqueness example.

Before reading any target response for scoring, lock all prediction arrays,
training receipts, source code and input identities in a SHA-256 manifest.
The 673 primary and reference trajectories and the 96 stress trajectories
are never used to select among methods, checkpoints or budgets.

## Locked model matrix and comparisons

Use Synthesis.Joint, scalar two-action policy and raw output as the single
primary configuration. It is specified before formal fitting and before
evaluating any query. It had the best average source validation among eight
methods in all four geometries of the two-seed compare stage. The later
development sweeps test failure mechanisms. They cannot replace the
primary hypothesis. Report all such alternatives, including any that
outperform the nominated design. A win against only the smaller standard
family is insufficient to claim best among all tested methods.

* Main uses 26 neural estimators on both geometries with eight seeds, 416 fits.
* Exclusion uses 11 on each geometry for each source family with eight seeds,
  352 fits. It excludes the opposite family from both learned predictors
  and the acquisition regression. The first two numerical archives do not
  enter these experiments.
* Retain twelve analytic predictions per training pool and layout. Exact
  ridge, Gaussian KRR and adaptive kernel regression on 1,152 supports
  complement full-fold regression, multiple-bandwidth Nyström regression,
  full-data kernel stacking, neighborhoods, latent law mixtures, scalar GP,
  original and stabilized Trace and zero increment. Repeated analytic
  predictions share weights across random seeds. Only selected actions vary.
* Compare raw to raw as primary. Report the paired 2,048-step comparison,
  thresholded and corrected alternatives and the best alternative with
  extra calibration separately. A calibrated result cannot replace raw.
  Standard neural comparisons cover MLP, DeepONet, SHRED-style GRU,
  a gated linear mixture, FNO, UNet, self-attention and a set network.
  These are sparse-input implementations in a common framework.
  No claim covers an untested method or an original implementation
  with its own architecture search.
* The temporal extension uses both fixed geometries under the same count
  and independently chosen actions per time. Include a predeclared subset
  of 12 neural models and both Trace variants on the paired source fit.
  Measure the spatial RMSE for each time and report complex temporal
  alignment and lagged correlation as diagnostics only.
