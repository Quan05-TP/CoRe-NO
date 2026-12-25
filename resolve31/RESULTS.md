# H31 learns a useful update on waves and misjudges convection

**The preregistered model fails both broad comparisons.** At 300
training seconds, its cross-system error is 27.73% below Trace and
4.44% below a zero change, but 5.90% above the matched per-panel
leaders and 8.62% above the full practical leaders. Forcing a single
common practical competitor still leaves a 2.92% deficit. The same
conclusions hold at 32,768 steps. No primary result here establishes
transfer superiority, learning of a unique physical law or sufficient
information for recovering an arbitrary hidden field.

[Decision](DECISION.md) · [Sources and dependence](CUSTODY.md) ·
[Sealed forecasts](commitment/all_predictions31.json) ·
[Receipt](return.json) · [All output digests](report/manifest.json) ·
[Scoring](score.py) · [Local checks](proof.py)

## Locked task and headline results

Predict the change between frames +1 and +2 at the central 4 by 4
cells using only 75 exterior readings through frame zero, with the
entire central 10 by 10 unobserved. We use Resolve.March.raw in native
units, average the 16-cell RMSE over windows and seeds in each panel,
and divide by the corresponding average for Hold (zero change).
Skill is 100 times one minus this ratio. Every **vs** column gives
100 times one minus the ratio of model risk to comparator risk.
Positive means lower error for March. A change in skill is in points.
The Resolve prefix is suppressed. A near-zero reduction can round to
zero with either sign. Leader names show one point minimizer and
can include ties with Hold.

The first six rows are the primary panels. The rest are diagnostics.
The time budget applies except where marked fixed. Per-panel choices
are reselected for each seed and each of 10,000 paired bootstrap
draws of seeds and physical clusters. The intervals are pointwise.
Stable requires a strictly positive lower endpoint and wins on all
eight seeds. A panel count below requires passing at both clocks.
These twelve panels are not twelve independent physical systems.

|Panel|Windows|Skill|vs Trace|vs matched|Practical leader|Leader skill|vs practical [95%]|vs practical, fixed|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Devito|328|39.74|55.02|-8.69|Conv.adjusted|44.55|-8.69 [-15.10, -3.94]|-7.95|
|Mantle1|873|-2.05|41.30|-17.10|Escape.DynamicNoLevel.network|19.87|-27.35 [-36.47, -20.02]|-32.72|
|Mantle2|927|-27.17|17.99|-16.19|Escape.Propagation.adjusted|0.00|-27.17 [-38.67, -17.41]|-26.94|
|Silicon|576|-1.74|5.38|-0.85|Escape.Convective.adjusted|0.00|-1.74 [-3.13, -0.75]|-1.75|
|Cooling|108|-3.19|33.94|-1.89|Escape.Aperture.adjusted|0.00|-3.19 [-7.96, -0.96]|-3.20|
|Mix|120|2.01|0.95|-2.87|Inverse.SingleScale.raw|5.63|-3.84 [-7.37, -1.47]|-3.27|
|Wave-Layer|256|32.44|48.66|-5.38|Escape.MildAmplify.network|38.43|-9.73 [-13.31, -7.26]|-8.24|
|Wave-Gauss|256|33.60|61.18|-4.37|Escape.SymWide.network|41.43|-13.35 [-17.04, -10.18]|-9.90|
|Periodic|264|53.86|68.90|-0.03|Escape.Aperture.raw|53.92|-0.13 [-0.47, -0.00]|-0.14|
|Viking|144|85.65|87.80|-15.90|DynamicRateRef.network|87.61|-15.90 [-20.32, -13.19]|-8.80|
|Marmousi|144|45.88|49.70|-5.55|DynamicSections.adjusted|48.72|-5.55 [-7.21, -4.15]|-6.29|
|Overthrust|576|4.84|68.58|-0.17|Escape.Rough.adjusted|7.48|-2.85 [-3.11, -2.61]|-2.61|

March passes against Trace on 11/12 panels (5/6 primary), against
Hold on 7/12 (1/6 primary), against the matched pool on 0/12 and
against the practical pool on 0/12. On Mix the 300 s gain against
Trace is 0.95% [−2.05, 3.66] with 5/8 seed wins. Other than Devito,
none of the primary panels establishes a useful update relative to
zero. Periodic is a distinct analytic pathway. Its mean aperture
weight is .9984. Its direct network skill is 4.48 versus 53.83 for
NoNet and 53.86 for March. Do not attribute this to learned phase.

## Fair controls and common models

Matched includes 30 direct trained controls and 62 decisions using the
same priors, including two without a network. Practical (current)
adds 610 historical controls with different training priors and six
references, giving 708. All includes every alternative, even proposed
variants. They share data and often weights. The best practical choice
can differ by panel. This is a demanding diagnostic for generality,
not a deployable oracle. The matched pool uses the same training stream,
budget definition and access to postprocessing as the proposal. These
are in-project implementations. There is no claim of parity in full
lifecycle compute, parameter count or tuning effort across papers.

Systems uses 20% each on Devito, Silicon, Cooling, Mix and the average
of the two mantles. Inference gives half to Devito and half to that
mantle average. Fresh averages Silicon, Cooling and Mix. ExternalMedia
and recurring respectively average the last and first three diagnostic
panels in the table above. Each macro combines normalized risks before
taking ratios. The practical per-panel comparison has zero seed wins
out of eight on every macro at both clocks.

|Macro|Budget|vs Hold|vs Trace|vs FullAKR|vs matched [95%]|vs practical [95%]|vs all|
|---|---:|---:|---:|---:|---:|---:|---:|
|systems|time|4.44|27.73|80.31|-5.90 [-8.01, -4.84]|-8.62 [-10.76, -6.98]|-8.62|
|systems|fixed|4.53|27.79|80.33|-6.22 [-8.26, -5.04]|-8.79 [-11.11, -7.16]|-8.79|
|inference|time|12.56|41.40|91.66|-13.74 [-18.58, -10.69]|-20.18 [-25.41, -15.77]|-20.18|
|inference|fixed|12.51|41.36|91.65|-14.58 [-19.63, -11.30]|-21.14 [-26.81, -16.62]|-21.14|
|fresh|time|-0.98|16.47|8.62|-1.85 [-3.66, -1.06]|-2.91 [-4.89, -1.73]|-2.91|
|fresh|fixed|-0.80|16.62|8.78|-1.92 [-3.57, -1.06]|-2.73 [-4.75, -1.66]|-2.73|
|externalMedia|time|45.45|69.01|45.50|-3.14 [-3.99, -2.65]|-4.77 [-5.53, -4.26]|-5.45|
|externalMedia|fixed|45.45|69.01|45.50|-2.84 [-3.68, -2.44]|-4.33 [-5.06, -3.91]|-5.09|
|recurring|time|39.97|60.06|34.29|-3.59 [-5.20, -2.46]|-8.35 [-10.19, -6.98]|-8.35|
|recurring|fixed|40.06|60.12|34.38|-2.62 [-4.12, -1.46]|-6.62 [-8.46, -5.47]|-6.62|

Against Trace, the 300 s systems interval is [23.64, 32.29] with eight
seed wins. Against Hold it is [2.00, 6.70]. Against Hold on fresh it
is [−2.74, 0.37]. The large gain versus FullAKR depends strongly on
the comparator failing on inference.

The table below reselects **one** method across systems for each draw
and seed. Rows naming a specific model use that fixed opponent. Prior
keeps the 62 matched decisions, network only the 30 direct models.

|Pool or model|Leader at 300 s|Reduction [95%]|Seed wins|Leader at fixed steps|Reduction [95%]|Seed wins|
|---|---:|---:|---:|---:|---:|---:|
|current|Inward.adjusted|-2.92 [-4.61, -1.59]|0|Inward.raw|-2.68 [-4.30, -1.48]|0|
|matched|Inward.adjusted|-2.92 [-4.61, -1.59]|0|Inward.raw|-2.68 [-4.30, -1.48]|0|
|prior|Inward.adjusted|-2.92 [-4.61, -1.59]|0|Inward.raw|-2.68 [-4.30, -1.48]|0|
|network|PastWave.network|1.63 [-0.19, 2.95]|4|SymWide.network|1.11 [-0.76, 2.40]|4|
|previous|Escape.Ray.adjusted|0.98 [-1.06, 2.31]|6|Escape.Ray.adjusted|1.07 [-1.00, 2.40]|7|
|classical|Hold|4.44 [2.00, 6.70]|8|Hold|4.53 [2.04, 6.78]|8|
|all|Inward.adjusted|-2.92 [-4.61, -1.61]|0|Inward.raw|-2.68 [-4.30, -1.53]|0|
|March.network|March.network|6.45 [5.34, 7.73]|8|March.network|6.59 [5.47, 7.88]|8|
|March.adjusted|March.adjusted|0.26 [-0.57, 0.93]|5|March.adjusted|0.38 [-0.48, 1.07]|6|
|NoNet.raw|NoNet.raw|10.21 [8.46, 12.07]|8|NoNet.raw|10.29 [8.49, 12.14]|8|
|NoNet.adjusted|NoNet.adjusted|10.22 [8.56, 11.82]|8|NoNet.adjusted|10.30 [8.63, 11.92]|8|

Neither the direct March network nor this no-network ablation is
sufficient. Adding the network changes systems skill from −6.43 to
4.44. The decision lifts it from −2.14 for the direct predictor.
The best common alternative still wins without any panel selector.
The gains relative to NoNet average highly inconsistent effects.
On Mantle1, March reduces error by 51.92% [48.72, 54.99] relative
to a failing NoNet. On Mantle2 it increases error by 13.28%
[5.09, 22.24]. The current result cannot be compared as a paired
improvement over H30, whose panel composition and records differed.

## Why high confidence does not rescue the update

The event is lower realized RMSE than Hold on a window. The table
uses the registered source-calibrated probability (chance). Brier
for a fixed probability of 0.5 is 0.25. The top half is ordered by
this probability within each seed with fractional retention of ties.
Its skill is conditional on those retained windows. Step / Hold is
the ratio of mean predicted and true increment norms. Mean cosine
gives a zero vector zero credit. Two diagnostic ceilings use the
hidden answer. The list oracle selects the lowest-loss candidate
including Hold separately per window. The span ceiling projects
the answer into the full local response span with freely chosen
coefficients. Neither is an achievable score without additional
information or inductive assumptions.

|Panel|Direct|No net|March|Mean cosine|Step / Hold|Win estimate|Actual|Brier|AUC|Top half skill|List oracle|Span ceiling|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Devito|33.25|38.78|39.74|0.677|0.683|0.837|0.825|0.111|0.842|60.37|54.58|89.86|
|Mantle1|-1.68|-112.26|-2.05|0.138|0.292|0.697|0.427|0.337|0.457|-1.70|10.76|71.69|
|Mantle2|-69.71|-12.26|-27.17|0.143|0.524|0.544|0.351|0.278|0.479|-39.37|12.40|67.11|
|Silicon|-3.27|-4.93|-1.74|0.044|0.087|0.651|0.476|0.278|0.581|-2.43|2.76|69.94|
|Cooling|-6.06|-8.38|-3.19|0.021|0.128|0.642|0.345|0.322|0.516|-4.27|7.85|66.61|
|Mix|1.05|4.66|2.01|0.271|0.365|0.616|0.566|0.246|0.598|5.08|10.46|50.74|
|Wave-Layer|33.65|3.99|32.44|0.694|0.734|0.880|0.828|0.144|0.593|41.60|37.40|81.17|
|Wave-Gauss|33.98|7.53|33.60|0.773|0.792|0.884|0.850|0.129|0.546|37.35|39.36|84.10|
|Periodic|4.48|53.83|53.86|0.837|0.888|0.862|0.943|0.059|0.639|62.20|56.01|91.32|
|Viking|87.28|75.59|85.65|0.966|0.951|0.915|0.987|0.022|0.958|93.93|90.08|99.48|
|Marmousi|42.82|41.02|45.88|0.773|0.719|0.875|0.881|0.091|0.806|68.47|57.62|91.30|
|Overthrust|4.62|5.00|4.84|0.254|0.308|0.688|0.574|0.238|0.649|13.73|19.97|85.78|

The selected vectors on both mantles are weakly aligned with the
target. On Mantle2, even restricting predictions to the top half by
estimated win probability makes the conditional skill worse. The
Brier scores of both mantle runs beat the source-frequency constant
(.399 and .448), yet lose to a constant half. Their low AUC values
show why shifting a single confidence threshold has little support.
The data do not establish that reversing the ranking will transfer.

The trained decision's postulated neighborhood law anticipates
24.34 and 15.25 points of improvement on the mantles. It obtains
−2.05 and −27.17. At a contamination fraction of .12 the model's
calculated lower bounds are +15.42 and +6.75 points. Acting only
when approved retains 100% and 70.2% of cases and realizes −2.05
and −25.61 points across all cases. At .24 the corresponding bounds
are +6.71 and +1.06 and gains −1.39 and −15.00. These are conditional
source-law statements. The target law has no verified membership
in the assumed neighborhood. Reconstructing the Gram calculation
and checking the projection identity succeeded. The largest group
mean of the recorded scaled optimization gap was below 0.000156
in native units. Numerical consistency cannot correct a wrong
conditional response distribution.

[Confidence](report/calibration.csv) · [Retention](report/retained.csv)
· [Neighborhood diagnostics](report/routes.csv) ·
[Contamination](report/contamination.csv) · [Oracles](report/oracle.csv)
· [Spatial scales](report/modes.csv) · [Gap checks](report/gaps.csv)

## Does the propagation branch explain the gain?

Each cell is the error reduction of March against the named retrained
control at 300 s, with like-for-like direct or decision readouts.
A dagger marks a positive pointwise pass on that clock. Suppress
the depth phase (Frozen), time phase (Instant), both (Standing),
attenuation (Lossless), the entire propagation residual (Free), or
the second-depth contrast (NoTail). Only removes the free output.
These edits are fully refitted, so compensation by other weights is
possible. They are not interventions on a fixed learned system.

|Control|Devito direct|Devito decision|Mantle1 direct|Mantle1 decision|Mantle2 direct|Mantle2 decision|
|---|---:|---:|---:|---:|---:|---:|
|MarchFrozen|-0.13|0.08|7.51|6.91|-4.67|-3.54|
|MarchInstant|1.24|1.54|1.25|1.22|-4.02|-3.72|
|MarchStanding|0.63|0.98|9.09|9.23 †|-3.56|-3.45|
|MarchLossless|0.96|0.62|4.66|4.22|-1.30|-1.21|
|MarchFree|1.23|0.64|9.45 †|9.24 †|-0.40|-3.20|
|MarchNoTail|0.46|0.62|4.74|4.01|-3.74|-3.02|
|MarchOnly|0.96|0.17|7.08|6.79|-9.62|-4.62|
|MarchThin|0.62|1.19|2.31|2.85|-1.99|-3.35|
|MarchNoLift|-3.48|-1.31|0.73|1.39|-3.77|-2.37|
|MarchNoMode|-5.14|-2.78|-0.86|0.00|-4.17|-3.48|
|Lift|2.60|2.32|6.43|5.90|2.18|-2.24|
|LiftNative|-1.27|-0.09|9.00 †|8.75 †|-2.98|-4.35|
|Conv|-11.79|-8.69|-12.68|2.25|-15.95|-9.37|
|Inward|-3.43|-1.99|-16.19|-12.80|-25.54|-13.57|

Against MarchFree, the Devito decision gains 0.64% [−1.05, 2.44]
and 0.27% [−1.43, 2.21] at the two clocks. Mantle1 gains 9.24%
[5.71, 12.83] and 10.09% [6.88, 13.46] but remains worse than
Hold. Mantle2 loses 3.20% [−0.64, 7.82] and 3.48% [0.14, 8.57].
A useful propagation advantage on unknown systems is unestablished.

The next table uses four time increments and both inward-facing
halves of the strip, so the depth skill is distinct from the
one-increment primary metric. The remaining columns refer to depth
five at the first complex Fourier mode. Amplitude is the square root
of the predicted to true power ratio. Absolute uses the target-weighted
phase cosine. Relative compares each phase to depth one. Quadrature
is the normalized product of signed imaginary parts of these
shallow-to-deep products. Full denominators and all depths are in
[depth](report/depth.csv). These short windows cannot identify a
dispersion relation.

|Panel|Method|Skill depth 1|Skill depth 3|Skill depth 5|Amplitude|Absolute|Relative|Quadrature|True power|Forecast power|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|Devito|March|67.16|45.57|33.62|0.732|0.639|0.448|0.316|0.0466|0.025|
|Devito|MarchFree|68.26|46.22|33.55|0.731|0.630|0.438|0.371|0.0466|0.0249|
|Devito|MarchStanding|67.54|45.75|33.26|0.720|0.636|0.411|0.336|0.0466|0.0241|
|Devito|MarchOnly|48.80|38.69|30.49|0.639|0.602|0.413|0.194|0.0466|0.019|
|Devito|Conv|61.32|47.61|38.17|0.820|0.679|0.459|0.386|0.0466|0.0313|
|Devito|Inward|66.48|44.86|33.80|0.756|0.657|0.459|0.380|0.0466|0.0266|
|Mantle1|March|7.93|5.48|-6.25|0.163|0.012|0.036|-0.003|9.04e-07|2.39e-08|
|Mantle1|MarchFree|12.08|-8.70|-16.56|0.177|0.007|-0.011|0.005|9.04e-07|2.82e-08|
|Mantle1|MarchStanding|8.85|-3.41|-13.85|0.195|0.029|-0.008|0.002|9.04e-07|3.42e-08|
|Mantle1|MarchOnly|8.01|-8.73|-10.38|0.102|0.009|0.015|0.004|9.04e-07|9.42e-09|
|Mantle1|Conv|-112.27|-45.72|-65.75|1.088|0.041|-0.047|-0.006|9.04e-07|1.07e-06|
|Mantle1|Inward|-19.85|-6.10|-14.75|0.524|-0.003|0.021|0.000|9.04e-07|2.48e-07|
|Mantle2|March|21.51|-20.69|-48.26|0.831|0.065|-0.018|-0.011|9.08e-05|6.27e-05|
|Mantle2|MarchFree|21.70|-21.95|-49.07|0.724|0.022|-0.078|-0.022|9.08e-05|4.76e-05|
|Mantle2|MarchStanding|20.68|-21.05|-45.06|0.712|0.031|-0.079|-0.029|9.08e-05|4.6e-05|
|Mantle2|MarchOnly|20.23|-14.85|-38.71|0.709|0.065|0.081|0.009|9.08e-05|4.56e-05|
|Mantle2|Conv|12.65|-27.44|-52.69|0.507|0.015|-0.210|-0.147|9.08e-05|2.34e-05|
|Mantle2|Inward|20.64|-17.96|-38.27|0.471|-0.023|-0.031|-0.045|9.08e-05|2.01e-05|

At depth five the Devito Conv control exceeds March in strip skill
and quadrature. March can have sensible amplitude without correct
direction. On Mantle2 its amplitude ratio is .831 and its relative
cosine is −.018. Both mantles have almost zero signed quadrature
there. A spatial norm adjustment alone cannot change a phase cosine.

[All refits](report/ablate.csv) · [Phase calculation](propagation.py)
· [Paths](report/paths.csv) · [Conditional skill](report/subgroups.csv)

## Sensitivity and cost

The first three columns give skill for the same signals represented
as x, x + 0.5 and 0.1x + 0.21. The last two give the range of relative
error reductions against the practical pool after omitting one
physical cluster at a time from the native analysis, with reselection.
All figures in this section use the 300 s checkpoint unless specified.

|Panel|Native|Offset|Scaled|Smallest reduction after omission|Largest reduction after omission|
|---|---:|---:|---:|---:|---:|
|Devito|39.74|39.69|39.68|-9.64|-7.58|
|Mantle1|-2.05|-2.05|-2.05|-28.09|-26.98|
|Mantle2|-27.17|-27.17|-27.17|-28.19|-24.02|
|Silicon|-1.74|-1.73|-1.75|-1.79|-1.12|
|Cooling|-3.19|-3.19|-3.19|-3.85|-1.65|
|Mix|2.01|2.07|2.37|-4.65|-3.28|

Balancing the 71 Silicon layouts gives −1.01% [−1.64, −0.56] against
the practical pool and −0.97% [−2.07, −0.59] at fixed steps. The
three external subsurface media each identify performance on one
geology. Devito reuses geological IDs with disjoint slices. The
cooling times share an initial field, and Mix has only five runs.
The extra encodings do not increase the independent sample size.

The paired differences below measure how March's **advantage in
skill points** over the practical leaders changes across correlated
views. Use high minus low band, wide minus narrow, their interaction,
long minus short stride and late minus early, respectively. The
Devito high-band wide crop has only 10.59 skill versus 71.80 for
low-band narrow. On Mantle2 skill is −2.0, −46.0 and −33.7 across the
three ages. Age is a stronger diagnostic here than a simple stride
effect. These are exploratory pointwise comparisons.

|Panel|Measure|Change in advantage, pp|95% interval|Positive seeds|
|---|---:|---:|---:|---:|
|Devito|band|-5.13|[-8.87, -1.99]|0|
|Devito|width|-2.47|[-6.78, 1.24]|0|
|Devito|interaction|-5.08|[-12.05, 1.95]|0|
|Silicon|stride|3.30|[-0.26, 7.56]|5|
|Cooling|stride|2.06|[-1.40, 3.60]|7|
|Mix|stride|1.69|[0.19, 3.84]|8|
|Mantle1|stride|-2.29|[-6.00, 1.52]|1|
|Mantle1|age|-11.80|[-21.62, -1.53]|2|
|Mantle2|stride|3.43|[-16.00, 25.03]|7|
|Mantle2|age|-30.32|[-57.65, -10.89]|0|

[Unit checks](report/units.csv) · [Omissions](report/unitsensitivity.csv)
· [Contrasts](report/view.csv) · [Balanced](report/balanced.csv)

All 384 fits, 5,616 forecast receipts and three common archives were
accounted for before target scoring. Results have 844 dependent output
arms, 4,572 unique window indices and 10,000 draws. The independent
local consistency checker verified 273,456 comparison rows, 3,186
pool rows and 408 decisions after the returned SHA-256 matched.
The prediction commitment was published at
[1849a0f](https://github.com/Quan05-TP/CoRe-NO/commit/1849a0f).
This was an internal prospective split with common investigators
on both sides.

The two checkpoints share a training trajectory. The recorded fit
wall times total 32.96 GPU hours counted once. Sample-weighted GPU
utilization was 99.51%. March has 5,602,998 parameters. Its time
checkpoint averaged 30,208 steps and 298.19 training seconds, versus
32,768 steps and 323.48 seconds at fixed steps. The separate shared
setup, calibration and query timers have medians 97.78, 64.80 and
19.39 seconds. They are reused and must not be summed across method
rows. March's mean individual load, learn and test timers are .10,
1.55 and .71 seconds at the time checkpoint and .10, 1.55 and .69
at fixed steps. Storage, data preparation and scoring costs are
additional.

[Timing](commitment/timing.csv) · [Shared costs](commitment/shared.csv)
· [Telemetry](commitment/telemetry.csv) · [Seeds](report/seeds.csv)
· [Head-to-head](report/comparisons.csv) · [All pools](report/envelopes.csv)

## Decision

Retain the signed change task, zero-update control, phase checks and
paired readouts. Keep a strong common convolution or inward network as
a falsification test. Do not freeze March as the final architecture.
Separate the question of estimating a cross-distance response from
the question of deciding when it is supported. Any procedure informed
by these failures must treat H31 as development thereafter and score
on different cases.
