# H13 primary questions

Primary predictor Direct.Cal, Active policy, best source checkpoint within ten
seconds of CUDA updates for each reader, fold and seed. Compare its per-trajectory
center-change RMSE with the best control on the exact same scalar observations.
Also compare with the best control across all tested policies, including older
Trace, spectral, cone and regression controls on a fixed scalar-only layout.
They share 75 scalar readings in cost, but differ in content. Neither comparison
substitutes for the other. Report every panel. No replacement of the primary
after reading new test responses.

The input is an archive, not a claim about installing sensors retroactively.
First read the main field at 10 common sites over the last five historical
frames. From these 50 scalars choose one of 48 blocks. Each block spends another
25 scalars at five new sites on one component per site, at lags 0–4 or 0,2,4,6,8.
The paired option alternates the more radial and more tangential native axes,
without forming a projection from two readings. No center observations.
During synthetic checks an all-radial option duplicated four entire plans.
It was replaced before fitting or scoring on any real data.
Use eight policies, including physical design alone, a fixed source choice,
random, three restrictions and the original farthest-site layout.

Pressure or buoyancy is the main channel. The next two frames define the target
difference on the innermost 4 by 4 cells. Time is in frame steps and coordinates
in index units. Every arm gets the same anonymized geometry. No equation name,
coefficients, target labels or query-batch fitting. Source trajectories contain
all menu actions and center labels. Source data and query inputs are disjoint.
Use only convection for the acoustic fold and only acoustics for convection.
The radiative-layer pressure panel uses both as sources. In each source use
32 training, 16 validation and 16 independent calibration trajectories. Each
test panel has 64 trajectories. Historical parameter reuse and nonuniform
sampling limit generalization claims. See the data scripts for the exact draws.

The neural arms use the same mini-batches, optimizer, cap and validation checks.
Model selection minimizes mean relative change RMSE with an additive 0.03 in
normalized target RMS. Use all eight seeds. Run secondary comparisons under
a common cap of 512 updates. Warmup, validation, CPU setup, calibration and
inference are separate. These are not equal total runtime or FLOP comparisons.
Allow all neural controls the same empirical projection based on source-only
calibration. Include both raw and calibrated variants. Primary controls include
analytic conditional estimators, GP, Ridge, KRR, AKR, Trace adapted to available
scalar readings, zero change, Pool, FNO, UNet, ConvGRU, Set and DeepONet.
The mixed-channel networks are benchmark-specific implementations.

Re-select the best control in each of 10,000 paired draws. Use whole physical
parameter blocks on RB and Radiative and individual trajectories on Acoustic.
Resample the eight seeds as a second crossed factor. Require all eight seed
wins, a positive lower bound in trajectory, block and crossed comparisons, and
positive equal-family gain. These are approximate intervals conditional on
the studied systems. Diagnostic tests and ablations are exploratory.

Report held-out quality of the recovery decision as helpful fraction among
high-score and low-score modes, compared within the same coefficient and
seed. Also check the score against actual sign, calibration, center RMSE and
the gain over zero change. All decisions are empirical, without any guarantee
of identifiability or transfer. Seal all outputs prior to releasing responses.
