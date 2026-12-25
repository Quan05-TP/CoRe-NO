# H31 prospective comparison

The panel definitions and sources are fixed in [RESERVE](RESERVE.md)
and [CUSTODY](CUSTODY.md). The outcome of H29 and the local exploratory
experiments in [development](development) are known at this decision.
H30 has been launched. No H30 or H31 evaluation labels were used to
choose this model. The H31 outcome packet must stay separate from
the prediction program until the complete prediction manifest is
hashed, verified and published. This is an internal prospective
protocol. Investigators control both sides of the transfer.

## Claim and decision

Can a model trained on simulated fields predict signed future changes
in the unseen center of an unfamiliar system using only exterior
readings? Do the learned depth and time phases help, and can the model
detect cases where acting on its estimate is worse than holding still?

One primary, **Resolve.March.raw**, in native units for every panel.
Use the 75 observations through frame 4, none in the central 10 by 10,
to estimate the change from frame 5 to 6 in the central 4 by 4.
The model also estimates four successive increments on the strip.
The primary is the source-conditioned action before the optional
post-hoc adjustment. No system selector, target time, velocity,
coefficient field, coordinates, case label, other target window or
tuning on target batches. The observation design is fixed. No claim
about active acquisition will be inferred from this experiment.

The new [propagator](march.py) lifts exterior modes and normal contrasts
into 48 complex amplitudes. Its spatial and temporal multipliers depend
on the observation. A term at inward distance d and lag t uses phase
kd minus omega t, with nonnegative attenuation per spatial step.
One mixing projection reads every depth and time, inside a flexible
residual predictor. Composition holds for the latent multiplies
at fixed conditioning. It does not imply a physical semigroup for the
complete predictor. A [conditional decision](transfer.py) uses source
neighborhoods and a small convex problem over response directions.
The exact periodic rule, when activated, is a separate part of this
procedure. We will count it separately. The [identifiability checks](OBSERVABILITY.md)
distinguish model support, a predicted win event and structural
ambiguity. None is a guarantee on an arbitrary hidden medium.

## Experimental accounting

* The [roster](plan.py) uses 48 independently trained model designs
  with the same mixed source stream, three source families, identical
  curriculum and schedule. Each of the eight seeds occupies one GPU
  slot. Designs rotate across starting positions. There are 384 fits.
* Keep both the last eligible checkpoint within 300 measured training
  seconds and the one at 32,768 updates. Each update uses 128 quartets
  per family. The two checkpoints share a trajectory. They match
  separate notions of budget and are statistically dependent.
  The [clock](../escape30/budget.py) records setup separately.
  Shared simulation, bank construction, calibration, query, validation
  and transfer costs are outside the training timer. Report them
  separately when comparing efficiency. This is not an equal lifetime
  compute or parameter-count claim.
* Each new comparator also has access to the full inference procedure.
  The 30 [baseline names](plan.py) describe in-project implementations.
  For example Fourier, Conv, DeepONet and Attention do not certify
  superiority to every published implementation of these families.
  A one-input forward pass, source-only recalibration and the
  no-network decision are different controls. The 42 alternate
  decisions reuse weights. They add no training seeds.
* The matched pool has 30 direct networks and 31 raw and 31 adjusted
  decisions, including the no-network control. The current pool adds
  610 historical controls and Hold, Trace, TraceJ0, Ridge, Nystrom,
  FullAKR, for 708. The historical controls see these exterior samples
  but have different training priors. The all pool includes every
  other arm, even our own variants, 843 total. The 844 arms are
  dependent outputs. The full export requires 5,616 per-method and
  budget receipts plus three common archives. No partial scoreboard.
* The affine encodings x, x+0.5 and 0.1x+0.21 describe the same
  4,572 windows. Divide increments by the corresponding scale.
  Keep the last two as unit-sensitivity checks. Do not triple the sample
  size. Do not choose an encoding after seeing scores.

## Scoring contract

Compute the 16-cell RMSE within each window, then average equally
over windows and seeds in each panel. Divide by the same panel's
mean RMSE for a zero change. Lower risk is better. Skill equals
100 times one minus risk. A difference in skill is in percentage
points. Also report relative error reduction against the comparator.

* The primary panels are Devito, Mantle1, Mantle2, Silicon, Cooling
  and Mix. Weight Devito 0.2, Mantle1 and Mantle2 each 0.1,
  and the other three each 0.2 for systems. Inference uses
  0.5, 0.25 and 0.25 for Devito and the two mantles. Fresh averages
  Silicon, Cooling and Mix with equal weights. Silicon is electromagnetic.
  Cooling and Mix do not establish convection performance on their own.
* Preserve the three recurring wave panels and the three individual
  external media as separate diagnostics. New files on the same
  geology are not independent geologies. A single medium cannot
  identify geology-to-geology variability. Report wave and convection
  failures even if pooled systems skill improves.
* Use 10,000 paired bootstrap draws resampling seeds and the predefined
  physical clusters. Keep related views together. Resample within each
  panel's design. Preserve unequal layout multiplicity in the primary.
  Provide layout-balanced Silicon results, leave-one-cluster sensitivity
  and the correlated stride, band and age contrasts. Nine cooling times
  share an initial field and Mix has five runs. Interpret intervals
  conditionally on those designs. Intervals are pointwise.
* For each pool, reselect the lowest error within each draw and within
  each seed, including the point estimate. For macros report both a
  single common comparator and the stronger panel-by-panel choice.
  Use the latter for the decision. The displayed leaders use the point
  estimate. A table entry passes only with a strictly positive lower
  95% gain bound and eight strictly positive seed gains.
* A broad matched claim requires all six primary panels and all three
  primary macros to pass against matched under both clocks. A broad
  strongest-control claim additionally requires current. Report all,
  prior and individual controls even on failure. A winning secondary
  arm cannot replace March. No selection by a favorable subset.
  A held-out success would establish this restricted task only.

## Mechanism checks

Compare the direct network and full decision to the same readouts
after suppressing the depth phase, lag phase, both phases, attenuation,
second-depth contrast or propagation branch. Contrast the learned
lift with the native and other lifting controls. Inspect the complete
strip at depths 1 to 5. At the first complex temporal Fourier mode
report amplitude, phase alignment and shallow-to-deep relative phase,
with the corresponding energy denominators. Four increments cannot
identify a physical dispersion relation. Treat a zero-energy term
as having no phase evidence. A flexible fallback or calibration win
alone does not establish depth transport.

Report Brier scores, retained risk, calibration and gains against
the source win rate and a constant half. The event is lower realized
per-window RMSE than holding. Report source transfer mismatch and
directional support. Rebuild the declared Gram objective and check
the optimization residual. This cannot prove recovery of a component
in the null space. The analytic counterexamples and discrete spectral
library in development are outside the primary procedure.

## Frozen files

|Artifact|Manifest SHA-256|ZIP SHA-256|
|---|---|---|
|Training and deployment|`8fea60923a7084f4c6ef57198f06fd911282459b91a0e65bd3da78bb7bf21505`|`b6054ce58cd1aca3ccad096afdb0073948efcea4d90a4bb6e5095ad8fdcd5e8a`|
|Scoring|`71036487ac8225c2a86fd4d9ae52461f5b8905bf07624af2d769c79fbe4445c0`|`a89188af5859f123df15bc810e44cada5b8595f5d11024a2f0188770a1913729`|
|Shared upstream|`930181fe381282fbbfedd16a8d35df4248fe17e3514ea6a40faf4df029ddc5f1`|See H26|
|Exterior readings|`ae94ac2e832f56aa13e12e0f518ffc89efa655c72733cadca22a00a85852c935`|`ab3189fb8bfe15a1a60172a0914f45d4d2055f6b89db7e5d3d774758a5d49118`|

Verify the per-file digests after extraction. Test scoring on simulated
outputs before target release. Archive and disclose any operational
repair. A change to an estimand, input or model needs a new experiment.
