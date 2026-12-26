# Can an unordered spatial map and an order-dependent correction separate?

[Source bank](signals.py) · [Model](order.py) · [Training](runner.py) · [Evaluation](analysis.py) · [Field definitions](../interior50/RESERVE.md)

## Commitment

Chrono on Cross is the only nominee. Do not pick a different intervention
after reading the results. The H50 reserves are shared with a second
predeclared hypothesis, locked before receiving either score. The H50 and
H51 arms are separate experiments on the same data. No additional
independent test set or new PDE family is claimed by repeating them.
Keep all 17 panels, the 3 lags and exactly 75 scalar observations in each
lag. Positive lag is a forecast. Zero lag is simultaneous reconstruction.
Use the two family scores **Waves** and **Thermal** and their equal average.
To claim a repeatable two-family improvement require positive gains for
all eight seeds and a positive lower bound for each family at both clocks
against its per-panel leader. Report individual panels, common control,
and pooled score regardless. Report 95% pointwise, paired bootstrap
intervals with 10,000 draws. Include no multiplicity claim from isolated
wins. The grouping, sites, risk and sampling rules follow H50.

## What is recoverable?

At times 0, 1, 2 only the exterior X is visible. For h = 0, 1, 2
predict the central signed increment Y[2+h] − Y[1+h]. Suppose complete
snapshots are conditionally independent and identically distributed given
an unknown environment Z, and have integrable first moments. Let m be
the mean interior field under Z and g(x,Z) the mean after also seeing x
at that time. With G_i the posterior expectation of g(X_i,Z) − m(Z)
given all three views, the conditional mean of the increment is

    (G_2 − G_1, −G_2, 0).

This follows by conditioning on Z and the three views. The mean of any
unseen later frame is m(Z), and exchangeability makes the environment
posterior invariant to permuting the three records. The formula remains
valid with a static unknown background. Exchangeability of the exterior
alone does not imply the interior satisfies these assumptions. The result
concerns the conditional mean. Minimizing expected unsquared RMS yields
a geometric median, which agrees only under additional conditions such
as conditional central symmetry. This assumption is a testable inductive
bias, not a proof of optimality under the reported metric.

## Method and falsification

* Estimate G with a shared frame network and symmetric centering,
  scaling and context over X. Common affine shifts cancel and global
  sign reversal reverses the field. Return to physical units before
  comparing the spatial difference to the ordered contribution.
* From the same representation, score each frame as the potential
  chronological middle, then apply softmax over the three candidates.
  The scorer sees no absolute time index. Relabeling the inputs permutes
  its scores. The cross-entropy on the known middle therefore equals
  the loss averaged over all six presentation permutations. This uses
  no interior labels beyond those shared by all methods.
* If a new triple is exchangeable and the scorer is already fitted, the
  mean probability assigned to its middle is exactly 1/3 by permutation
  symmetry. The log loss is at least log(3) in expectation by Jensen's
  inequality. More sharply, within the six permutations of a fixed
  triple, the mean of three times this probability equals 1. This
  quantity is at most 3 and cannot provide a 5% individual certificate
  by the nonnegative mean bound. Testing for an arrow of time would be
  a different task. Reversible waves can have a predictable middle.
* Multiply a signed group-averaged path by 1.5 times the squared distance
  from the uniform probability vector. This lies between zero and one.
  It can be confidently wrong. It does not measure posterior recovery
  probability. Evaluate ordering accuracy, strength and log loss in
  every panel, independently from the win score trained against Hold.
  The gate is detached for the reconstruction loss. The spatial feature
  extractor is shared and does receive reconstruction gradients.
* Retrain without the spatial term, path, order objective, or gate.
  NoOrder also permits task gradients to train the gate. JointGate keeps
  both objectives and permits task gradients, supplying the matched
  contrast for NoOrder. NoPath drops the order loss. OrderOnly uses
  three times the middle probability as its multiplier. DirectPath
  removes the spatial term, gate and ordering objective. Also report
  isolated Potential, Memory, unattenuated OpenPath and Guarded replays.
  Treat any better replay as exploratory. If the gate or order objective
  fails relative to the corresponding retraining, order prediction alone
  cannot justify keeping it.

## Budget and provenance

Refit all 19 learned references including Lift, wider signed readers and
an independently trained OrbitFlow with gain removed only at inference
(Unblocked). Include the 14 other controls, including the kernel fits,
in the primary same-information pool. Include all other actions in
variants. Refit seven ablations and the nominee. The total is 216 fits on
8 different GPUs. Each of 9 archives requires all 437 inference files.
Reserve timed endpoints at 135 s and 16,384 updates, batch 128, identical
draws within a seed and one common bank of 2,150,400 records. These are
equal training limits, not identical FLOP counts, parameter counts or
inference costs. Analyze inference and setup separately. Auxiliary
inference replays are charged in the recorded prediction time.

There are 30 equally weighted source components with seven independent
blocks each. Preserve the seven H46 and eight H47 components, ten H49
wave and filament components and add five components of a stochastic
advection and renewal prior. The static background is shared in time.
With zero retention, conditional on parameters, independent innovations
give exchangeable snapshots. With memory, damping increases with squared
wavenumber, and stationary random modal amplitudes accompany a phase
advance. The source changes for all readers compared to H50. Cross-round
differences cannot isolate a model effect. Within H51 use only the shared
bank. Do not train on public target records.

|Manifest|SHA-256|
|---|---|
|base|`2dda735c68f0efb877e6d011b5d2683c35eda5aa6dd60078ba254fc2268d1bfc`|
|order|`96a04207697a4319a11bfae70997ad5a797d84f2231e270a820848463c5a415a`|
|infer|`d57c0da74217efaeb5f2507b1410689d1705326e6ffce7b6c7db2db4ce951022`|
|score|`654fcbbd7649532253cdb3a63be1f6ffc9854e24b07583fe2d3b900f777b4b24`|

Overlay these packages on the H50 reduction manifest and its pinned
dependencies. Use `python -B -m unittest chrono51.test_order` on CPU.
To reproduce scoring, run `python -B -m chrono51.analysis Summary51KEY.zip DIGEST chrono51/report`
for each receipt followed by `python -B -m chrono51.paired RETURNS chrono51/report`.
