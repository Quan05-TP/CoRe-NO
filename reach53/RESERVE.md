# H53 | Independent evaluation reservation

Internal, timestamped in Git before the numerical target retrieval. No
third-party preregistration. Training and tuning on synthetic sources are
in progress. Development already used H50–H52, 60 previously unsealed
public trajectories, earlier thermal fields and constructed pulses. All
panels have been designed using metadata. The cohort is fixed by
[curate.py](curate.py), [catalogue.py](catalogue.py), [layer.py](layer.py)
and [measure.py](measure.py). No numerical field from this reservation
has been used to choose the hypotheses. The archive uses all specified
records, including failures and any discovered overlap. No quality-based
exclusion or replacement is permitted. If a required field is unobtainable,
the full test is incomplete.

The digest of the 72 header records including field locations and times is
`f1c02a8279e19412d58b9fc3721c235f43550f20b6eb435c89b777ccd72a4ffd`.
The canonical [protocol](protocol.py) produced by
`python -m reach53.protocol` has digest
`5d5c6fffbe6d4958b581b4c868e834ef2dd03e6430cc4014e1c1910a10c2e6a8`.
The full software and audit trail must accompany any reported results.
Correct implementation errors transparently. Leave inferential thresholds,
comparisons and sample selection unchanged.

## Question and evidence hierarchy

From only 75 exterior scalar readings, which spatial variations in a
signed interior change can be recovered without fitting to this system?
Can a policy use the first 69 readings to buy two additional three-time
traces that improve the reconstruction? An exact sign example is evidence
about the specified wave class. Empirical performance on a new trajectory
is evidence about transfer. Neither implies that the model identifies an
unknown differential equation, solves a causal inverse problem in general,
or reconstructs an absolute field without anchors.

1. **Primary fixed-layout reader** is RelayPlain. It gave the best equal-time
   spatial score on the three-family H52 development screen and improved on
   SingleHead in seven of eight seeds at both budgets. DeepHead won there
   at fixed updates. RelayPlain is the simpler variant of the signed
   multi-view model, without explicit lag features from signature(), later
   products in Step, or the signed opposite-view exchange. It retains
   the initial interaction, angular pooling, local and global views, and
   conditional error estimation. These decisions were made on development
   data. No switching the designated reader after outcomes.
2. **Strongest comparison** for each panel is the minimum risk among
   all 47 other methods, including the other mechanisms developed here.
   Two fixed secondary reference sets appear in protocol.py. One contains
   six architecture controls (GatedOdd, Position, Senseiver, SHRED,
   MaskedFNO, FLRONet) and six non-neural methods. The other adds Lift,
   NoProduct, EnergyOnly, Bridge, DeepHead and NoShrink. Show both.
   Also show individual methods, the best globally shared algorithm,
   and the independently reported recovery challenger Resolve against
   its own 47-way envelope. A challenger win cannot rescue primary failure.
   The original Lift is an additional historical replay restricted to
   Cross with its original weights and input convention.
3. **Secondary experiments** are distance 14 on primary layouts, staggered
   geometry unseen in training, five frames at 15 sites, one- and two-step
   forecasts, corruption, perceptible contrasts and active purchases.
   Fixed-layout, active and controlled experiments remain separate.
   No positive confirmatory claim for a later endpoint after a failed
   earlier test. Within that hierarchy the order is primary, far, unseen,
   active. All other intervals are descriptive and pointwise.

## Sampling and information

|Panel|Held units|Windows|Weight|
|---|---|---:|---:|
|[Inclusions](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions)|100 pressure trajectories, odd rows of train chunks 24 and 25|900|0.1|
|[Interfaces](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_discontinuous)|100 pressure trajectories, train chunk 12|900|0.1|
|[Buoyant smoke](https://huggingface.co/datasets/pdearena/NavierStokes-2D-conditoned)|19 forcing files, rows 8 to 23 per file, scalar smoke|1,824|0.2|
|[Thermal layer](THERMAL.md)|24 Rayleigh–Prandtl pairs, two initial states per pair|1,728|0.2|
|[Euler](https://huggingface.co/datasets/polymathic-ai/euler_multi_quadrants_openBC)|24 row indices nested across ten gases, density in open-boundary quadrant flows|6,480|0.2|
|[Planet](https://huggingface.co/datasets/polymathic-ai/planetswe)|40 initial states, s1, height, train/valid/test files|840|0.2|

The nominal 12,672 windows belong to five equally weighted physical
families. The two pressure panels split one family weight. Training
uses none of the benchmark files. This is a custom observation task,
including specified files from public training splits. It is not the
original dataset leaderboard. Smoke measures density, the thermal layer
measures temperature, the planet grid uses angular index coordinates.
Euler and planet are new archives in this test. Prior work on related
PDE classes precludes claiming six never-studied governing equations.
New simulation parameters in a familiar solver measure parameter transfer.
Check IDs and identical initial arrays against available earlier manifests.
Share a cluster for identical starts within the pressure panels, including
cross-panel pairs. For other panels respect file, coefficient pair and
row-index clusters. Record duplicates and a conservative sensitivity if
starts repeat across these clusters. If usable independent units collapse
for any source, flag the limit and withhold a cross-system verdict.

Primary target is the last one-tick signed increase of the same scalar
at the central 4 by 4 grid. Read 25 sites at three times ending at the
target end time. Average over the 12 clean simultaneous layouts. Gaps
4, 8, 14 are nearest distances in the max norm measured in target pitches.
Back row distance 16, two lateral patterns, native steps 1 and 2. Keep
centers and pitch fixed when moving sensors. Pool windows within each
panel with unit weight, so pitches with more admissible centers have more
windows. Report separate pitch and gap diagnostics. Shift has spacing 3,
skew 2. Long has 15 sites and five times. Cross uses the legacy geometry.
Score all 25 layouts at lags 0, 1, 2, plus 12 clean-layout variants each
with additive Gaussian error of 0.05 measured standard deviations and
with five of 25 sites missing throughout. Corruptions are paired over
models. Use 16 presampled masks per cell and an independent assignment per
window from the deterministic seeds in measure.py. Missing values are
masked, never supplied. Use elapsed clocks from the archive, native step
duration as unit, no interpolation. No future field readings at forecast
time. No source identity, coordinates of the absolute center, unobserved
sites, grouping information, initial state, parameters, material or velocity
map in a predictor.

## Costs and baselines

The two schedules use 34 plus 8 neural algorithms with exactly the same
effective banks, shuffling distributions, optimizer and learning-rate
search. Compare code and draw hashes. Two seeds 93687 and 95137, three
rates (0.00028, 0.00054, 0.00093), two snapshots per run (6,144 updates
and 42 seconds). Choose minimum mean of 0.8 spatial plus 0.2 full risk
over both generator types, clocks and seeds on the fixed source subset.
Use one selected rate per method. The eight final seeds are 531113,
531119, 531133, 531143, 531151, 531157, 531169 and 531173. Every optimizer
step uses batch 128. Each run produces a fixed 16,384-update and a 135 s
checkpoint, with a check every 64 steps. Both are snapshots of the same
path. Report actual elapsed time, updates, peak allocated memory, fitting,
tuning and prediction costs. Match training budgets, not exact inference
FLOPs or model size. Report deployed inference latency separately. Allow
one reader evaluation per target and no target-time optimization. Treat
late or incomplete runs as missing until repaired.

Six analytical baselines are zero, nearest-site trend, adaptive kernel,
single selected kernel, and mean and best over a 32-prior propagation
bank. Their scale and propagation parameters are fixed in kernel.py.
Use nominal ticks for the stationary prior shape and actual query interval
for scaling. Report the effect of the nonuniform Planet sampling. The
neural competitors are task adaptations. All have the same source labels,
including the central increments for three horizons. No external weights
or dense interior supervision. The choice of spectral grid, sparse input
representation and LSTM sizes belongs to the tested adaptations.


## Scoring and uncertainty

For each window let e be the error in the 16 increments, and y the true
increments. Define C to subtract the patch mean. Within a panel, sum the
RMS of C e over windows and layouts and divide by the analogous sum for
C y. Average risk over the eight seeds. Full risk uses e and y directly.
A zero denominator for an entire contrast is undefined. A zero target
window stays in the sum. Use linearly weighted panel risks. The primary
advantage is 100 times one minus the ratio of the nominee macro risk to
the weighted panel minima. Full-risk reference minima are recomputed for
full risk. No ratios with a zero reference. All fits use both clocks.

Draw 10,000 paired cluster bootstrap resamples with NumPy default_rng seed
5317529. Draw eight seeds with replacement shared across panels. Resample
physical units with replacement independently by family, coupling pressure
duplicates. Retain all nested windows. Each replicate recomputes panel
ratios and reselects each panel winner among the eligible competitors.
Report two-sided percentile intervals (2.5%, 97.5%) plus paired seed signs.
This is an empirical stability check with finite clusters and near ties.
The five families are fixed, not a random sample of all PDEs.

Internal primary criterion at **both clocks** is a positive lower endpoint
of advantage over the full envelope, the same two or more physical
families favorable in both point estimates, and upper confidence endpoint
for the full risk ratio no larger than 1.01. The 1% noninferiority margin
is a project tolerance to limit a trade for spatial contrast, not a
physical law or a conference rule. Report a strict no-deterioration
sensitivity (1.00). Apply the same rule to far and unseen. No significance
claim about one family based on picking a favorable system after the fact.

For both RelayPlain and Resolve report conditional estimates for constant,
first two spatial modes and remaining contrasts, wins against zero, Brier
score, risk ranking, and RMS error as lower-confidence cases are withheld.
The [derivative decision](RECOVERY.md) has predeclared Keep, FreeGain,
Pooled and input ablations. With the independent stage-6 simulator bank,
set one 90% radius multiplier per band, reader, seed and budget by the
empirical 90th percentile of error over predicted scale, no target
calibration. This is an empirical coverage test under shift. It does
not give a distribution-free guarantee for a new PDE. Keep decomposition
terms, and report misalignment versus wrong amplitude, by distance.

## Buying information

All six simultaneous spacing-1 geometries are eligible. A policy receives
69 common observations, geometry and mean observed step time. It chooses
one pair of the remaining ten sites in a single decision. Reveal their
six readings only to the frozen reader. Every choice uses 75 scalars.
This is a retrospective archive experiment. No sequential repositioning,
target-time feedback, learned target-system selection, or internal probes.

Train six policies using policy_fit.py with each of two fixed readers,
RelayPlain and Lift, at each clock and seed. Fixed learning rate 0.00054,
batch 128, optimizer snapshots at 8,192 updates and 35 seconds. Fit on
the same 98,304 simulated records per reader and training seed with 45
joint actions scored on each source realization. The payoff is 0.8 centered
RMS plus 0.2 full RMS with the same reader. Label generation, design
features and selector fitting count separately. Use the clock-matched
selector and reader and swap their training reader as a second analysis.
Compare **Paired** with all other ten policies. Original is action zero.
Fixed minimizes training-source mean absolute cost per geometry for the
training reader. Also compute a source fixed comparator matched to the
evaluation reader on swaps. Uniform is the exact mean of the 45 risks,
not an average prediction. Variance and Law come from the exterior
covariance. Direct, NoSignal, NoPhysics, NoPairs and Absolute use the same
data and clock rules. The source-bank digest includes reader-specific
counterfactual losses. Verify that each selector on a given reader sees
the identical bank and draws. The uniform and best-hindsight references
may enumerate every action for scoring only. Hindsight is a privileged
diagnostic, excluded from comparisons. Source-trained policies spend
more compute than heuristic acquisition. Never count them as zero-cost.

Use the same centered primary and full-risk criteria over these six cells
for Paired on RelayPlain, recomputing the best competing policy per panel.
Report every reader swap, the cost endpoint and all simpler references
separately. Also report achieved gain over source fixed, not only random.
The controlled [pulse experiment](PULSES.md) is a development diagnostic.
Any new mechanism chosen after the locked evaluation requires a fresh
cohort for an independent confirmation.
