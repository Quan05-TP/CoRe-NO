# Can the exterior predict a response to a pulse?

## Registration following development

The [development work](OBSERVATION.md) left an ambiguity. A deep
disturbance in thermal convection can be almost invisible from the
outer region. A loss emphasizing deep modes may encourage arbitrary
responses to the trace. The primary reader is **Learn** in
[age_metric](age_metric.py). In a transverse cosine and reflection
basis it estimates the exterior predictability of signed common and
width-dependent responses by two-way cross-fitting over 2,048 distinct
training starts. Each training example contains both signs and both
widths. The inverse used for residual propagation penalizes weakly
predictable ancestors more. Both orders of traversal in depth enter
the loss. The network receives a single exterior observation of 75
scalars. It never receives the identities, physics, times since a pulse,
grid, widths, labels, or partner traces of the test examples. The
training estimates are average conditional associations, not a proof of
casewise observability or an identification of a causal graph.

The 4,096 augmented starts differ from the screening and test sets.
The 384 learn blocks are for checkpoint choice. The 128 development
blocks were used to develop loss functions. Freeze the 512 remaining
blocks, sha256 of the inventory
`3f38da4311c9c11e63bfd7cd224c899552df0b1c11ddd6688797a141229b37e5`.
Each has two simulation meshes, ages 3 and 7 at the last observation,
two widths and two signs. Reconstruct the 4 × 4 core increment between
the next two frames. The 8,192 observations per geometry measure the
same simulated family and are not 8,192 independent systems.

All 12 arms in the [plan](age_fit.py) use the same MLP, action stencil,
output and shuffled training groups for each of eight seeds, batch 96,
a common learning schedule and four symmetry readings. The fixed run
uses the final weights at 8,192 updates. The timed run allows up to 96
seconds of process CPU including metric estimation, training and
validation. Keep the best eligible 256-step checkpoint by ordinary
skill + signed skill + 0.2 interaction skill. Training beyond one cap
to measure the other cannot change an earlier checkpoint. Record
actual usage and throughput. Uniform metric setup for all 12 readers
allows isolation of the effect of the loss. Cheaper arms may not need
this setup outside the experiment. The control study uses no GPUs.

## Decision before test forecasts

For each of Long (Twelve) and Short (Thermal1Now), and both budgets,
the primary endpoint is the fractional reduction in pooled squared
error of the signed response against zero. Use half the plus-minus
difference in the individual forecasts and labels. Also give the
ordinary pooled RMSE reduction and the MSE reduction for the difference
between signed responses at the two widths. Give equally weighted
seed means in percentage points. Resample whole blocks within the
16 design strata (index modulo 16), and paired training-seed indices,
10,000 times. Keep both meshes and both lags together. Report
percentile intervals, reselecting the strongest of the other eleven
single readers per draw. Require a positive lower 95% endpoint and
eight positive seed contrasts against the per-seed strongest control
for a stable win in each cell. A claim covering both geometries and
budgets needs all four cells. No exclusions. Give grid and age
diagnostics, paired method contrasts and compare amplitude and
direction using 2 r cos(theta) − r². These are descriptive. In
particular, the method that wins on the signed metric may sacrifice
ordinary accuracy.

Report 14 earlier single readers on the same traces as supplementary
controls. They have a different training population and time allowance.
Means of readers and [calibrators](age_gain.py) using the learn set
are high-cost references, outside the single-model competition.
Commit test forecast hashes before scoring. This test probes
interventions in a controlled model, not external validation of
real-world temperature recovery. All claims are conditional on the
task and observation geometry.
