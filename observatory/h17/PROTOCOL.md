# H17 prospective test of hidden propagation and decisions

## Population and prediction target

See [DATA](DATA.md) and [TRANSFER](TRANSFER.md). Pressure is an equally
weighted combination of three acoustic scattering cohorts, 200 new starts
each. The third, strong impedance contrasts in a maze, was a stress panel
in H15 and counts toward the main H17 result. Confined thermal convection
contributes 22 runs, 22 evaluation windows per run. No window counts as an
independent thermal experiment. These data test the stated solvers and
settings. They are not 1,084 independent physical systems. The two main
populations count equally when averaging relative gains.

The endpoint is next-2 minus next-1 at the 16 central cells. No target
inside the hidden 10×10 block, including past target states, enters any
reader or policy. The sensor plans are those in H16. Observe a common
16-value pilot, then choose one 59-value extension of the retrospective
history. Every reader sees the same exact readings within a regime and
seed. The primary policy is Pilot fitted with paired changes in actual
prediction errors on a separate source design fold. Pilot does not see
the test outcomes or either extended history when making the choice.
Retain the original pilot regression for comparison, and score both
fixed layouts (FourHybrid and Thermal1Now) and a numerical-design
choice. A coin and a non-deployable per-trajectory oracle are references.
A gain only against the coin cannot support an advantage of active sensing.
The anonymous query digest is
`6b7ce544f954bfbe862f46ef04aae64c7fb04d73715fb84bc3884ec8cf285706`.

Score each case by RMSE over 16 positions, then take the mean over
trajectories and eight seeds. Include every case. Report each challenger,
including the best raw predictor at the common pilot actions. No seed or
method ensemble. Score the fixed policies at identical measurement count
as a separate, wider competition. No stopping or replacement of the
nominee based on held performance.

## Locked decisions

The 14-arm, four-seed development sweep uses the same 58 s allocation
per arm and layout. [Nomination](nominate.py) selects one of Path.Coupled,
Refract.Full and Flow.Joint. For each development seed, average gain
relative to zero on legacy acoustic, H15 ordinary acoustic and H15 maze
using FourHybrid. Average gains on older thermal, H15 Oceananigans
and 40 Dedalus training cases using Thermal1Now. Per family use 60%
of this average plus 40% of the gain on the new corresponding numerical
validation source at the selected checkpoint. Combine the two family
scores as 65% of the mean plus 35% of the smaller score. Choose by the
four-seed mean, breaking ties by order. This validation criterion
deliberately includes historical failures. No H16 blind results, H17
response data or H17 evaluation features enter this choice.

One distinct optimizer run per [assignment](matrix.py). Each of eight
A800s trains each arm and layout once per applicable regime with one
assigned seed. Only on-time checks may determine a checkpoint. AdamW,
batch 320, LR 0.00135 held through the equal-step checkpoint at 2,048
updates, then annealed. Solver-balanced sampling with replacement. Timing
includes preprocessing inside model construction, optimizer preparation,
supervision assembly, training and validation, excludes shared archive
I/O and final storage. Record accepted and actual wall times. Record
per-batch inference time, memory and parameter count. No equality of
cumulative development search, peak FLOPs or energy is assumed.

|Regime|Inputs to training|Neural arms per layout|Seconds|Total fits|
|---|---|---:|---:|---:|
|Joint|All ten solvers|48|105|768|
|Exclusion|Opposite family only, five solvers each|18|67|576|
|Original|Eight H16 solvers, no extra dense targets|9|105|144|
|Unforced|Eight solvers after dropping widewave and wideflow|9|105|144|

The last comparison removes both an acoustic and a thermal source. It
cannot isolate damping alone. Family exclusion removes same-family
training trajectories from all empirical stages including calibration,
policy and the first-stage model. The architectures, geometries and
hyperparameters still reflect development on both systems. Analytic
priors including Trace retain their source-independent physical assumptions.

The shared pilot cost includes two 48 s proxy fits per seed per regime and
a design regression. Learned readers use 20 s additional calibration caps
on a disjoint numerical calibration partition. The raw forecast remains
primary. Auxiliary 500-value labels exist in two of the ten numerical
sources. All fits can access them. The three proposed models, unconstrained
Path.Free and Flow.Free, and the dense FNO, UNet, DeepONet, SHRED and
MLP controls all use the same supervision and loss. Original endpoint-only
forms and the proposed models with no intermediate loss are also scored.
Closed-form and nonparametric methods use the same observation input.
They have measured rather than enforced equal optimization costs.
No official leaderboard comparison is implied by the adapted baselines.

## Verification and statistics

Freeze the complete predictions and the exact training and scoring code
using a published SHA-256 manifest before reading held outcomes. The
primary response commitments reside in the cohort identity. Extra hidden
fields use only byte ranges already pinned there. No data from extra
hidden fields may be used to construct a model or select a seed.
Resample pressure by trajectory within material, and thermal by complete
run, with and without resampling the eight paired training seeds. Use
10,000 replicates, common seed indices across families, and reselect
the minimum among challengers in each replicate. Also report sensitivities
for the repeated Prandtl and Rayleigh levels. The runs are not a complete
factorial design. Avoid naive products of resampling weights on missing
pairs. Use the more conservative lower endpoint. Repeated windows and
seeds cannot increase the count of independent experimental conditions.

Require eight paired wins against the best competing method for every seed
and a positive 95% lower endpoint in both families and their macro average.
A stable advantage at identical information also has to survive comparison
with the two fixed policies for a claim at fixed measurement count. Strong
transfer requires passing the family exclusions. A direction-specific
result or an advantageous error bar for a post hoc winner cannot replace
the primary evaluation. Confidence bounds summarize the empirical race,
without a selective-inference or general distribution-free guarantee.

## Mechanistic checks

Analyze the raw forecast for spatial and temporal phase, lag, sign and
energy by scale, including transfer at increasing depth from the faces.
Use five signed intervals with midpoints −3.5, −1.5, −0.5, 0.5, 1.5 relative
to the pilot. Use only the last four equally spaced intervals for lag
diagnostics, hold middle times fixed under shifts of one, and distinguish
retrospective from predictive times. Do not line up estimates with labels
by optimizing a time shift. Analyze the Flow.Joint hypotheses separately.
Interventions on the learned decoder do not establish real material laws.

For an orthonormal coefficient prediction a and truth y, define
q = 2 a y − a² per mode. All modes have the same denominator
4 (norm(y) + norm(y−a)) within a trajectory. The signed contributions
q divided by that denominator sum to the actual RMSE gain against zero,
with 0/0 defined as 0. Separately learn the success probability, 21 joint
utility scores and a continuous amplitude. A [shared calibrator](credit.py)
is fitted per frozen reader. The four bands are the index sum clipped at
three. Assess all 16 possible joint masks and five uniform amplitudes.
Keep the rejected portion in the total risk. Report risk changes, utility
regret, predicted-versus-realized gain, reliability and coverage. These
are testable operational decisions, not certificates of physical uniqueness.
