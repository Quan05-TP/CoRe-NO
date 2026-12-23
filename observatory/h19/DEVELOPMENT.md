# H19 development log

All results here inform design. They use earlier trajectories. The new
evaluation fields remain unjoined with any prediction. H17 and H18 have
separate prospective protocols.

## Reweighting does not cure the missing phase

We tested whether fitting the objective in physical units would fix
the different behavior of ordinary and maze propagation. Two layouts,
two seeds, four models and six objectives gave 96 fits, budgeted at 19 s
per fit. These local exploratory results are percentages relative to
predicting zero change. Positive is better. Use the long view for the
two acoustic columns, the short for thermal. Each number averages two
seed-specific gains. Training used the reduced H18 simulation bank.

| Model and loss | Ordinary | Maze | Oceananigans | Forced |
|---|---:|---:|---:|---:|
| Dual.Transfer | 6.98 | −0.79 | 19.13 | 14.19 |
| Dual.Transfer+Real | 6.40 | −1.40 | 18.49 | 12.46 |
| Rim.Joint | 7.02 | −0.76 | 19.11 | 11.24 |
| Rim.Joint+Real | 5.83 | −1.70 | 20.87 | 9.83 |
| Flow.Joint | 7.76 | −1.30 | 15.47 | 13.49 |
| Flow.Joint+Real | 6.45 | −2.25 | 16.37 | 12.08 |
| Dispatch.NoLaw | 5.83 | −6.79 | 15.07 | 14.69 |
| Dispatch.NoLaw+Real | 4.48 | −6.07 | 11.97 | 11.80 |

[All models, losses, seeds and quartiles](units_pilot.json).
The Real objective on the principal endpoint equals within-source mean
trajectory RMSE divided by within-source mean target RMS, with small
numerical floors. Its [test](tests_physical.py) checks the identity
through the actual normalized training pipeline. Compared with the
default, the dense alternatives also change auxiliary weights, so the
comparison cannot isolate a causal effect of weighting alone. Compare
the five suffixes for that question. In this screen all objectives
lose to zero change on the maze. The [arrival analysis](PATHS.md)
explains one limit on direct propagation in that condition.

The next [test](modes.py) anchors each complex mode to actual measured
temporal contrasts before gating. Signed rotations and exchange between
different wavelengths can be disabled separately. The positive real
arm has no learned phase rotation or independent source. Flat and
reverse arms change the forecast coordinate. Only a comparison with
equally trained controls can establish whether these restrictions help.


## Direct phasor restriction

[Two seeds, 21 seconds per fit, 48 trials](cone_pilot.json) on the same
reduced H18 sources and development layouts. Positive and Strict disallow
a learned residual carrier. Only Positive locks the quadrature angle.
The center columns use signed increments and report gain over persistence.

| Arm | Ordinary | Maze | Oceananigans | Forced |
|---|---:|---:|---:|---:|
| Cone.Joint | 5.60 | −1.23 | 17.05 | 13.49 |
| Cone.Free | 5.99 | −1.12 | 16.46 | 10.59 |
| Cone.Strict | 5.38 | −0.67 | 13.44 | 12.52 |
| Cone.Real | 6.11 | −1.26 | 17.20 | 12.72 |
| Cone.Same | 6.01 | −1.03 | 16.32 | 15.59 |
| Cone.Positive | −0.03 | −0.12 | 1.66 | 0.02 |
| Cone.Flat | 3.26 | −1.18 | 17.84 | 7.32 |
| Cone.Reverse | 4.87 | −1.44 | 17.91 | 12.29 |
| Cone.Static | 4.92 | −1.42 | 18.08 | 12.92 |
| Dual.Free | 7.07 | −1.91 | 15.28 | 15.81 |
| Dual.Transfer | 7.28 | −0.78 | 18.97 | 13.73 |
| Opening.Kinetic | 7.50 | −1.34 | 21.29 | 10.96 |

Flat reduces ordinary and forced gain. Yet the constrained model loses
to an older arm, and disabling wavelength exchange helps on forced flow.
On Oceananigans a frozen clock improves mean gain in this screen. That
is weak evidence for the claimed transport mechanism. These trials
motivate measuring the *additional* recoverable response between origins
and testing paired identification with a scalar budget.


## Predictable subspace and innovations

[64 local runs](fold_pilot.json), two seeds per arm and layout, 22 s
each including feature fitting and validation, same 360-window batch.
Uses all six previous and six paired source families in small local
partitions, including the updated three-stage integrator for plumes.
Gains are in percent against predicting zero change. Long layout for
waves and short layout for thermal cases are descriptive views.

|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Response.Joint|11.07|19.99|1.00|−1.33|15.45|0.59|
|Response.NoEarly|10.69|20.56|1.08|−2.03|17.00|2.47|
|Response.NoNew|10.38|20.51|0.88|−1.34|16.23|3.28|
|Response.Single|10.27|20.03|0.65|−1.40|15.49|3.27|
|Response.Blind|10.27|21.65|1.00|−1.79|15.20|0.53|
|Response.Variance|9.87|21.28|0.69|−1.64|12.57|3.10|
|Cone.Joint|10.21|18.12|0.83|−2.46|15.37|3.99|
|Opening.Kinetic|11.63|20.02|1.32|−1.91|16.62|−1.06|
|Dual.Transfer|10.23|21.19|2.09|−1.85|15.95|0.85|
|Flow.Joint|12.35|21.51|1.61|−2.52|13.73|3.66|
|Pencil.Response|10.05|22.50|1.06|−3.19|14.19|3.48|

The jointly predictable basis has an isolated advantage over the
variance basis in ocean convection. Its two conditional corrections
do not consistently beat their removal. Even the blind version can
exploit raw measurements via the original encoder. None improves
the historical maze panel. A second test uses a soft posterior over
multiple precision maps estimated on rate-stratified traces. A third
asks whether coupling the temporal frequency to the signed phase
delay with distance and allowing a return path helps.


## Is the displacement loss neglecting slow changes?

For a normalized target d and prediction p the trajectory contribution
is RMS(p−d) / (0.25 + RMS(d)). At p = 0 its value depends on signal
energy. Away from the floor, the derivative norm with respect to p
is 1 / [4(0.25 + RMS(d))]. A small value does not imply negligible
gradients. We therefore measured the norm at the model parameters in
[a pretraining check](explain_loss.py). Each source contributes the
same sample count, using a common initialization. One random 256-row
subset per family, seed 29153, and endpoint term alone.

|Reader|Long bumps|Long plumes|Short bumps|Short plumes|
|---|---:|---:|---:|---:|
|Flow.Joint|2.211|.043|.273|.014|
|Flow.Free|2.510|.065|.365|.041|
|Match.Joint|2.501|.060|.386|.029|
|Arrival.Joint|1.218|.062|.351|.059|

[All 96 measurements](magnitude.json). The nonsymmetric pressure
initializations can create a common gradient across acoustic samples.
These are norms of minibatch averages at initialization. They cannot
establish causal suppression of another source. To test that mechanism
we include a timed [preconditioner](units.py). Estimate inverse powers
of gradient strength with a deterministic training subset per source,
clip and normalize across sources. The cost precedes the optimizer
inside the budget. An independent check verifies that unit weights
recover the original objective, including the paired-window penalty.


## Conditional precision and signed candidates

[48 local trials](match_pilot.json). Same layout convention as above,
23 seconds each, two initializations. The conditional model fits eight
joint second moments of visible contrasts and future changes. Quantile
partitions use the observed variation rate and pilot-rate ratio.
A learned map combines leave-coordinate residuals, signed regression
predictions and relative angular likelihoods from this bank.

|Method|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Match.Joint|11.30|21.77|1.76|−2.55|13.24|1.97|
|Match.Free|11.18|19.34|0.96|−2.34|14.37|3.87|
|Match.NoLaw|10.34|21.34|1.71|−2.74|14.42|2.92|
|Match.Uniform|9.24|21.75|1.47|−3.04|13.60|1.32|
|Match.Pooled|11.54|21.28|1.51|−3.04|16.77|1.97|
|Match.NoPrecision|11.79|21.47|1.30|−2.44|11.28|3.88|
|Match.Flat|10.23|23.09|1.73|−2.51|14.79|4.13|
|Match.Blind|10.31|21.67|1.55|−3.35|14.30|4.48|
|Flow.Joint|11.17|21.69|1.68|−3.09|13.81|3.97|
|Dual.Transfer|12.05|22.17|2.05|−1.60|17.53|1.87|

Little separates the full candidate bank from Flow on ordinary waves.
Removing candidate evidence improves heating. Dual.Transfer remains a
stronger challenger in most panels. Keep the candidate bank as a
control. Quantile regimes are statistical and allow multiple underlying
media to occupy the same cell.


## A complex delay shared by inward and reflected packets

Forty-eight local fits at 25 s, with two seeds, 512-step snapshots and the
same six columns as above. The first two columns use official training
trajectories. All outcomes are gains in percent against persistence.
[Development observations](arrival_pilot.json) are available for every run.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Arrival.Joint|11.93|20.97|1.74|-1.17|14.98|4.66|
|Arrival.Separate|11.75|22.08|1.82|-1.72|15.79|5.16|
|Arrival.Fixed|12.45|23.64|2.02|-2.23|15.91|4.25|
|Arrival.Mixed|11.45|22.29|1.72|-1.28|15.69|2.58|
|Arrival.Reverse|10.81|23.57|1.89|-1.13|16.18|3.40|
|Arrival.Flat|10.00|19.56|1.02|-2.28|15.86|-0.13|
|Arrival.Frozen|11.13|20.26|2.00|-1.24|15.41|0.28|
|Flow.Joint|11.07|22.26|1.35|-2.37|12.05|2.33|
|Flow.Free|8.62|19.16|0.80|-3.17|15.47|1.12|
|Cone.Joint|9.85|17.39|0.80|-2.68|14.51|3.70|
|Dual.Kinetic|10.75|21.10|1.48|-2.26|13.89|2.51|
|Dispatch.NoLaw|9.30|18.46|0.97|-3.50|11.08|-0.44|

The per-example speed predictor can misidentify a wave. Its fixed-rate
counterpart retains a learned population frequency and a conditional
direction coefficient. Reversing the sign of the wave number while also
negating the direction is a symmetry. Retraining with the sign reversed
cannot alone diagnose which physical direction was learned. Test a
reversal with all other parameters fixed.

## A current and two rates of travel

Sixty-four more fits at 24 s, on two new seeds. [Individual runs](gate_pilot.json)
include losses from fitting, the number of updates, early predictions and
quartiles ordered by true development motion. The current is inferred
from exterior differences alone. Where the two spatial rows do not exist,
its prior weight is zero. Gate.Frozen removes the temporal phase clock at
decoding. Gate.Single removes the frequency dilation.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Gate.Joint|10.81|22.09|1.61|-2.41|14.40|2.85|
|Gate.Separate|10.35|20.18|1.89|-2.37|16.43|2.66|
|Gate.Frozen|12.24|21.60|1.91|-0.94|15.04|1.83|
|Gate.Single|9.60|22.12|1.85|-2.95|16.80|2.85|
|Gate.Flat|11.23|20.12|0.85|-1.80|16.95|0.28|
|Gate.Blind|11.50|21.25|2.11|-2.43|15.51|3.87|
|Gate.NoFlow|12.05|21.88|1.95|-1.93|15.58|2.51|
|Gate.Even|10.60|19.47|1.75|-2.10|15.68|2.07|
|Gate.Joint+Tangent|8.85|16.05|1.67|-1.44|14.57|2.56|
|Gate.Joint+Scale|10.12|23.18|1.60|-2.45|15.34|2.91|
|Flow.Joint|11.36|20.54|1.56|-2.17|13.55|2.11|
|Flow.Joint+Tangent|8.01|15.79|1.41|-3.49|16.51|3.17|
|Dual.Transfer|10.98|22.84|1.93|-1.16|16.13|3.81|
|Dual.Transfer+Tangent|10.00|16.61|1.74|-0.97|16.76|2.64|
|Dual.Transfer+Strong|6.29|14.89|1.65|-1.08|14.41|3.51|
|Arrival.Fixed|11.83|22.73|1.64|-2.06|15.82|3.89|

Freezing time helps on Layer. Removing the second scale helps on
Oceananigans. Suppressing the measured current also gives gains. These
comparisons do not establish a need for either mechanism. Reweighting
gradients at initialization systematically hurts at least one wave system.
No method reliably beats persistence in maze propagation. Compare full
training, ablated retraining and frozen interventions independently.

## Learning the actual effect of adding observations

[56 fits](revisions_pilot.json), two new seeds and two layouts per model,
24 seconds per fit. Each adjacent pair presents a different private
history. Fit a predictor on the common measurements alone, then measure
the change in vector RMSE after adding the private ones. Compare the same
target across three spatial bands and the core region. Forecast directly
rewards improvement. Correction also conditions its weight on predicted
improvement, stopped for this term. Reversed interchanges the roles of
adjacent views. Ungated removes the value head from the objective. These
fits use only training pairs. The same observations, including the meters
outside the shared history, are available to every deployed comparison.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Dual.Transfer|11.16|21.72|1.91|-1.29|15.07|1.14|
|Dual.Transfer+Unpaired|10.17|19.62|1.16|-2.41|14.18|1.53|
|Dual.Transfer+Revision|9.81|21.78|1.26|-2.34|15.55|3.22|
|Dual.Transfer+Forecast|11.72|20.54|0.98|-1.78|17.85|2.02|
|Dual.Transfer+Correction|10.33|17.51|1.01|-2.58|14.69|-0.58|
|Dual.Transfer+Reversed|9.98|19.28|0.66|-2.00|16.35|0.53|
|Dual.Transfer+Ungated|10.42|17.31|1.05|-2.50|15.25|0.93|
|Flow.Joint|11.70|21.79|1.68|-3.37|14.33|4.93|
|Flow.Joint+Forecast|8.83|16.91|0.48|-3.22|13.86|3.94|
|Flow.Joint+Unpaired|6.65|19.02|0.95|-4.56|12.87|3.20|
|Arrival.Fixed|11.70|22.50|2.13|-2.14|15.20|4.87|
|Arrival.Fixed+Forecast|8.50|18.44|1.02|-3.42|14.65|2.88|
|Gate.Joint|10.69|21.94|1.97|-2.02|17.32|3.32|
|Gate.Joint+Forecast|8.94|18.37|0.99|-3.31|14.79|2.03|

Forecast improves Oceananigans on Dual.Transfer but reduces Wave-Gauss
and ordinary acoustic skill. The same training intervention hurts all
four primary development columns on Arrival.Fixed. We retain these
as development diagnostics. The data do not support always rewarding
revisions over the current paired baseline. Independent of this test,
[Bridge](bridge.py) measures prediction error on actually observed faces
at deployment. Reference predictions for every side exclude **every**
reading on that side. Predictive evidence thus concerns an observable
region. Its transfer to an entirely hidden region must still be tested.


## External predictability challenge

The bridge only sees exterior measurements and predicts a held-out face from the other faces. A station that is easy to reconstruct from the rim may be redundant for inferring the center. Reverse weights emphasize observable surprises, even though these can be uninformative noise. We fixed this opposite-direction control in advance of these 48 development fits.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Bridge.Joint|11.93|22.24|1.78|-1.43|15.04|3.62|
|Bridge.Speed|11.95|22.05|1.65|-1.24|14.62|3.85|
|Bridge.Pooled|12.66|22.60|1.90|-2.02|13.92|2.54|
|Bridge.Blind|12.90|22.68|1.91|-1.73|14.94|3.39|
|Bridge.Even|12.39|22.81|2.11|-1.73|14.65|3.67|
|Bridge.NoCross|12.42|23.02|1.91|-1.66|16.29|3.41|
|Bridge.Reverse|13.36|23.40|1.98|-1.71|14.98|4.57|
|Gate.Joint|11.84|22.43|2.13|-1.48|12.87|3.18|
|Arrival.Fixed|12.37|23.63|1.68|-2.22|14.74|5.55|
|Dual.Transfer|12.42|21.80|1.68|-1.58|16.41|2.87|
|Flow.Joint|11.48|20.27|1.70|-2.44|14.47|4.93|
|Dual.Free|8.93|19.49|1.14|-3.17|15.70|1.70|

In these short fits, preferring the easiest face failed against the signed reversal on both new wave development panels. The reversal failed against other comparators on Gauss and Ocean. This invalidates the general rationale for using a small exterior leave-one-face-out error as a proxy for high marginal center utility. Test utility should measure improvement on a distant target with the same background information. These are re-used development data, not evidence of transfer.


## Conditional corrections from a nested pilot

Two seeds (24539 and 28243), 26 seconds per fit including initialization, 360 rows per step. Nested models run a pilot and full forecast at training and inference. Joint learns the usefulness of the full correction on disjoint bands and the central patch. Open applies the complete correction. All arms have exactly 75 distinct observations available. Table entries are selected checkpoint improvements over the unchanged-field reference (%).

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Nested.Joint|11.48|20.61|1.08|-0.90|16.49|1.68|
|Nested.Open|11.86|21.57|1.33|-0.84|18.00|2.84|
|Nested.Core|11.46|21.80|1.36|-0.90|16.54|2.09|
|Nested.Anchor|11.58|20.61|0.82|-0.90|15.41|1.99|
|Nested.Variable|10.52|20.89|1.00|-0.87|18.04|0.86|
|Nested.Reverse|10.90|21.54|1.52|-0.98|17.72|2.51|
|Nested.Blind|11.69|21.33|1.23|-0.99|16.30|2.74|
|Arrival.Fixed|11.61|22.13|2.10|-1.73|14.29|1.77|
|Dual.Transfer|9.84|21.40|1.47|-1.84|15.72|3.78|
|Flow.Joint|10.47|21.00|1.50|-3.57|13.37|3.23|

Joint failed against Open in all six columns. The additional prediction and gain heads also consume a large part of a fixed budget. This comparison rules out relying on this particular normalized gain estimate as the main decoder. Improvements over Flow.Joint in a subset of columns cannot be attributed to this gate.


## Learning a mixture of possible laws from trace directions

[36 fits](law_pilot.json) with seeds 26513 and 36177. Each fit receives
23 seconds. [Law](law.py) learns eight components of an angular central
Gaussian mixture with tempered assignments on centered, normalized
exterior readings and no material labels. The fit uses up to 4096
examples per simulation source. Using the final responsibilities,
estimate one signed linear center predictor per component. Two neural
explanations can depart from the trace likelihood. A free 500-value
readout permits deviations from both explanations.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Law.Joint|11.29|21.38|1.44|-1.63|15.16|5.20|
|Law.Blind|10.47|19.31|1.01|-3.44|14.26|3.51|
|Law.NoPhase|9.32|18.78|1.46|-3.77|13.87|4.83|
|Law.Bayes|11.05|19.78|1.24|-2.75|13.49|3.10|
|Law.Free|11.77|19.79|1.27|-3.28|14.02|3.52|
|Law.Reverse|11.58|20.83|1.26|-1.89|15.00|2.75|
|Flow.Free|10.11|20.59|1.08|-3.11|12.17|6.11|
|Dual.Transfer|11.46|22.47|1.37|-1.85|14.77|2.91|
|Arrival.Fixed|11.16|22.42|2.10|-1.76|15.77|2.71|

The trace evidence and signed candidate projections improve on Blind
in all six comparisons of averages. Reverse also performs well on the
new media. Joint is still below Dual.Transfer on Layer and Gauss and
below Flow.Free on Heating. The unit tests include scale invariance
of the angular likelihood. Recovering latent direction from observations
needs a stronger test than fitting a flexible candidate generator.
NoPhase drops both the phase and magnitude of the linear predictions.
This table does not isolate their effects.


## Which dynamical units transfer?

The [observational summaries](pace_audit.json) come from the [historical and
training split only](contrast.py). Pace means the RMS of differences
between consecutive available readings at each site divided by exterior
standard deviation. Each increment spans one or more stored frames.
Relative motion means the RMS of the 16 endpoint targets divided by the
same deviation. Correlations are Pearson on their logs. Medians below
use the short plan.

|Source|Exterior spread|Pace|Relative motion|Log correlation|
|---|---:|---:|---:|---:|
|Rolls simulation|.0800|.6614|.3393|.951|
|Plumes simulation|.2091|.0081|.0081|.921|
|Historical forced heating|.0992|.9803|.5893|.135|
|Historical ocean|.0699|.3602|.1925|.944|
|Wave-Gauss training|.0827|.7990|.2030|−.287|
|Wave-Layer training|.0630|.6350|.2663|−.044|

Within the four local forced batches at slot 0, the median absolute
motion at earlier cutoffs 21.2, 24.6, 28 and 31.4 is .0845, .0556,
.0400 and .0289. Each statistic includes both paired origins. A change
in conditions as well as clock time can affect these numbers. The
historical heating median is .0596. The 40 development runs in the
[Dedalus archive](https://huggingface.co/datasets/ajthor/rayleigh-benard-pi-dedalus)
have an interdecile range of saved intervals [.928, 1.106] over the
last 13 retrospective frames. Extremes reach .856 and 2.575.

In these 40 runs only, comparing the Gaussian specified by the three bump
parameters to the bottom coarse row gives a pooled spatial correlation
of .9999 at time 2 and .1701 at the last observed frame. This comparison
uses a finite cell average near the wall. It does not establish the exact
Dirichlet boundary value. Neither the bump parameters nor physical times
are inputs to the predictors. We report the change to distinguish
a similar forcing profile from recoverable later dynamics.


## Short and long path interventions

[Forty-eight independent fits](shelf_pilot.json), two seeds and two
layouts. Budget 24 seconds with a 512-step snapshot. Shelf combines an
unrestricted prediction and two directions of attenuated scale pairs.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Shelf.Joint|9.73|19.79|1.07|-2.84|13.05|1.65|
|Shelf.Pure|9.23|20.77|1.75|-3.80|14.68|3.20|
|Shelf.Even|10.67|20.31|0.82|-3.13|12.75|3.57|
|Shelf.Still|9.03|19.15|2.02|-2.90|14.07|2.35|
|Shelf.Flat|7.32|18.88|0.89|-4.43|12.76|3.73|
|Shelf.Separate|9.48|20.76|1.07|-3.36|11.85|5.13|
|Shelf.Direct|8.80|19.94|1.10|-2.74|14.62|-0.13|
|Shelf.OneWay|9.26|19.81|1.18|-3.30|12.74|0.96|
|Flow.Free|8.15|19.26|1.22|-4.85|10.27|-0.42|
|Arrival.Fixed|12.60|23.64|1.67|-1.44|14.39|0.39|
|Arrival.Joint|11.41|21.66|1.47|-1.54|13.44|2.85|
|Dual.Transfer|11.45|21.67|1.70|-2.21|16.18|4.24|

With Arrival.Fixed and the same trained weights, reversing transport
changes Layer from 12.60 to 10.65, Gauss from 23.64 to 19.73 and Ocean
from 14.39 to 4.43. It improves Maze from −1.44 to −1.15, Heating from
0.39 to 0.60. Dropping the cross-scale rotation on the same weights
changes Layer to 10.83, Gauss to 19.21 and Ocean to 10.52. Because the
other weights adapted to the original law, a matched retraining is still
needed for attribution. In particular, the two Shelf branches do not
give a reliable additive correction. Their joint fit loses to the
structured Arrival.Fixed on both new wave panels. This describes sensitivity of a learned coordinate system. Inferring the
direction of physical energy would need additional assumptions.


## Time scales inferred from exterior sections

[Forty-eight fits](section_pilot.json), two seeds and two layouts.
[Section](section.py) forms transverse contrasts on observed sites,
measures temporal continuity, dilation and a signed product between
normal and temporal differences, and estimates a banded time rate
and slowness. Only the short layout has simultaneous paired exterior
rows. All retrainings use 24 seconds with a common 512-step snapshot.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Section.Joint|11.34|22.13|2.03|-1.58|16.70|2.89|
|Section.Fixed|11.42|22.00|1.84|-1.42|15.24|3.00|
|Section.Static|12.26|22.71|2.00|-1.49|14.47|2.04|
|Section.Shared|11.77|22.29|1.89|-1.59|15.53|3.65|
|Section.Even|11.30|22.45|1.78|-1.70|15.00|2.16|
|Section.Separate|11.36|22.59|2.28|-1.70|14.64|1.77|
|Section.NoFlux|11.25|22.20|2.15|-1.52|15.58|2.99|
|Section.Invert|11.44|22.26|2.10|-1.62|14.28|1.57|
|Arrival.Fixed|11.96|23.03|1.86|-1.83|15.43|3.40|
|Arrival.Joint|11.45|22.32|1.79|-1.55|13.25|4.97|
|Dual.Transfer|11.70|21.63|1.48|-1.65|16.38|1.58|
|Flow.Free|10.25|18.37|0.99|-4.01|13.08|2.98|

Holding Section.Joint weights fixed, reversing the spatial phase changes
long-plan Layer/Gauss from 11.34/22.13 to 10.18/19.00. Removing rotation
changes them to 9.90/18.52, although retraining without it reaches
11.36/22.59. The short-plan Ocean/Heating change from 16.70/2.89 to
2.56/0.13 on reversal, to 16.75/2.98 without measured current.
The short-plan clock can use an estimated local direction, but it is
not required for these two averages. The older Arrival.Fixed remains
a strong pressure model. The largest heating gain is from Arrival.Joint.
The numerical [counterexamples](INTERVALS.md) illustrate how a trace
can be consistent with sharply different future changes.


## Separating wall variation from sampling irregularity

[60 fits](swap_pilot.json), 24 seconds each with a 512-step snapshot.
The [experiment](swap.py) replaces both local groups of moving-drive
simulations by two versions of a stationary drive [simulator](pulse.py)
with exactly the same parameters per initial condition between versions,
grid and filter. The second version perturbs the intervals after frame
11. One of eight batches has zero jitter by construction. We verified
equality of the sampled wall parameters for every pair across the two
versions. The moving-drive comparison changes resolution, distribution
and alignment of the initial time as well. Every reader sees just the
75 measurements. All counts are held constant.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Arrival.Fixed/moving|11.79|23.68|2.07|-1.95|14.40|3.76|
|Arrival.Fixed/pulse_regular|12.33|22.09|1.81|-1.75|13.99|4.53|
|Arrival.Fixed/pulse|11.70|22.85|2.08|-1.76|17.46|3.27|
|Arrival.Joint/moving|12.20|23.02|1.83|-1.59|14.44|3.54|
|Arrival.Joint/pulse_regular|11.09|22.03|1.71|-1.49|12.89|5.06|
|Arrival.Joint/pulse|11.94|21.76|1.67|-1.37|16.55|2.99|
|Section.Joint/moving|12.32|23.31|2.09|-1.86|14.72|3.64|
|Section.Joint/pulse_regular|11.93|22.61|1.96|-1.58|13.36|3.70|
|Section.Joint/pulse|12.37|22.12|1.84|-1.73|13.41|4.59|
|Dual.Transfer/moving|10.45|22.62|2.31|-1.57|16.26|2.36|
|Dual.Transfer/pulse_regular|10.86|21.56|1.90|-1.61|14.49|4.80|
|Dual.Transfer/pulse|11.50|21.43|1.98|-1.49|15.54|2.70|
|Flow.Free/moving|10.27|19.97|1.31|-4.60|14.31|1.60|
|Flow.Free/pulse_regular|8.93|20.92|1.19|-3.37|13.12|3.44|
|Flow.Free/pulse|9.65|18.20|1.05|-3.67|11.70|3.02|

Short-plan Heating mean gains are 2.98% for the original, 4.30% on
replacement by regular intervals and 3.31% on replacement by irregular
intervals. The corresponding Ocean figures are 14.83, 13.57 and 14.93%.
The fixed-update Heating figures average −0.14%, −0.11% and −0.005%.
The preliminary effect is marginal, conditional on the model, and
sensitive to how much training each model can afford. Whole-bank
changes to the timing law are poorly supported by this trial. Use the
moving prior and also include some uniformly timed stationary forcing
in the main source set at fixed window count. Check both the presence
and absence of the entire source expansion. The mixed-source estimates
alone cannot identify the effect of varying a single training condition.


## Does the arrival strength depend on receiver location?

[Partition](partition.py) supplies an orientation weight that varies
across receivers and propagation depths. It enforces a partition of
unity at each target point. Scores depend on the measured scales,
the existing state, or both. The [44 runs](partition_pilot.json)
use the same two-seed development protocol and original moving drive.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Partition.Fixed|12.55|21.69|1.75|-1.46|16.22|4.57|
|Partition.Joint|12.26|21.31|1.67|-0.99|15.03|2.70|
|Partition.NoRead|12.44|23.11|2.09|-1.47|16.86|4.78|
|Partition.Read|12.58|23.02|2.24|-1.61|16.56|3.83|
|Partition.Tied|11.88|22.42|2.19|-1.72|14.63|3.94|
|Partition.Sym|12.31|22.81|2.14|-1.81|15.77|3.44|
|Partition.Uniform|12.11|22.73|2.16|-1.32|17.03|2.32|
|Section.Joint|11.12|22.88|2.25|-1.49|15.70|2.61|
|Arrival.Fixed|11.78|21.53|2.15|-1.55|17.25|3.64|
|Dual.Transfer|11.14|20.55|1.80|-1.44|15.89|1.86|
|Flow.Free|10.06|17.75|1.48|-4.60|15.62|-0.12|

In the fixed-rate full fit, setting the propagation distance to zero at
evaluation turns +12.55/+21.69 into −15.52/−25.36 on the two wave panels.
Reversing distance gives +11.14/+18.44. Flattening the orientation weights
leaves +12.45/+21.67, and removing the basis rotation leaves +11.61/+18.39.
In the adaptive fit the two short-plan panels score +15.03/+2.70, changing
to +15.12/+2.82 under a uniform readout and −12.67/+0.47 under reversal.
Interventions can make a fitted model inconsistent with its encoder.
Retraining without varying orientation weights is competitive. The
dependence on depth is strong within these fits. These probes offer
little evidence for the new readout.


## A coherent propagation path versus repeated reinitialization

[Passage](passage.py) treats the normal phase slope as a Gaussian variable
sampled once per trajectory, conditional on the actual aperture. A carrier
at distance d acquires the factor exp(−σ²d²/2). A model with independent
reinitialization at every unit step has exp(−σ²|d|/2). They agree in one
step for any variance. The two scale channels can simultaneously rotate
during transit. Rigid fixes their frame along depth. Joint also adapts
the mean phase rates to the individual input.
[All 48 development runs](passage_pilot.json), two seeds and 24 s per fit.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Passage.Fixed|12.24|23.15|1.79|-1.54|17.81|3.93|
|Passage.Joint|11.89|23.04|1.38|-1.24|15.42|2.38|
|Passage.Rigid|12.77|23.75|2.09|-1.53|16.63|2.28|
|Passage.Separate|10.62|23.43|1.77|-1.79|16.43|2.49|
|Passage.Even|11.38|22.90|1.52|-1.53|14.80|2.96|
|Passage.Sharp|11.82|22.84|2.13|-1.66|13.99|4.16|
|Passage.Reset|12.17|22.16|2.07|-1.29|16.53|4.41|
|Passage.Static|11.53|22.31|2.05|-1.62|16.12|3.64|
|Passage.Frozen|11.58|21.00|2.00|-1.18|16.28|0.73|
|Arrival.Fixed|11.22|22.73|1.89|-1.93|16.19|1.70|
|Dual.Transfer|9.66|21.60|1.49|-2.53|18.63|3.07|
|Flow.Free|9.41|19.24|1.25|-4.82|14.67|4.66|

With fixed fitted weights of Passage.Fixed, swapping to independent steps
reduces Layer and Gauss from +12.24/+23.15 to +5.84/+15.14. Setting the
phase uncertainty to zero leaves +1.33/+8.10. Forcing a depth-independent
frame leaves +12.11/+21.59. On the short thermal histories these three
interventions yield +11.87/+3.74, +7.81/+3.18 and +9.58/+2.62 from
+17.81/+3.93. Retraining substantially narrows these differences, so
sensitivity within one fitted representation does not establish its
irreplaceability. Maze still loses to persistence.


## How much does conditional direction alone determine?

[Meridian](meridian.py) targets the derivative of smoothed geometric
risk at zero with a squared loss on the unit future response. This branch
sees the exterior of the same 10 by 10 hole. A second estimate concerns
the size of the physical change, and a third statistic adjusts the amount
to predict. Gradients of the main loss can act on all three branches.
[44 trials with two seeds, 24 seconds per fit](meridian_pilot.json).

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Meridian.Fixed|11.04|20.89|1.01|-3.54|12.60|1.33|
|Meridian.Joint|11.93|21.35|0.86|-1.95|13.86|3.02|
|Meridian.NoAngle|8.17|20.70|1.41|-3.86|12.60|-0.44|
|Meridian.NoEnergy|9.40|21.66|0.85|-3.77|11.26|3.22|
|Meridian.Static|10.71|21.00|0.83|-3.93|13.48|-0.24|
|Meridian.Magnitude|10.45|20.76|0.86|-4.72|11.65|0.09|
|Meridian.Free|9.44|21.14|1.58|-2.34|12.39|5.55|
|Arrival.Fixed|11.08|23.14|2.12|-1.48|15.07|3.13|
|Arrival.Joint|12.20|22.46|1.81|-1.16|14.26|2.66|
|Dual.Transfer|10.64|21.08|2.09|-1.83|16.82|3.46|
|Flow.Free|9.31|19.79|1.13|-3.15|13.91|1.43|

Replacing the learned size by a constant after fitting Meridian.Joint
cuts Layer and Gauss to −10.96/−43.79. Suppressing the extra confidence
factor gives +12.00/+21.25. Thus a learned scale is important for this
factorization. The net performance of the full method does not establish
a general benefit over Arrival or Dual. On the short heating plan
suppressing the factor costs 0.33 points and on the short ocean plan it
helps by 0.19. This is a test of scale handling within each fit.


## Drive down the measured discrepancy and check the hidden target

[Ray](ray.py) shares one bank of carrier amplitudes between measured
time differences and every hidden endpoint. It takes three relaxed
steps on the observation residual. With a fixed trace and the preconditioner
on that trace, each residual is multiplied by I − α R W Rᵀ, up to the
averaging convention over orientations. W is positive and bounded by
identity. The step size is at most 1.88 divided by an upper bound on
the largest eigenvalue. It follows that the Euclidean residual norm
cannot increase. It does not follow that these directions improve the
deep target. The Linear arm starts the iteration from zero but retains
a trace-adaptive preconditioner. Wrong changes the observations used
for the update after forming the initial state.

[48 development fits at 24 seconds per fit](ray_pilot.json).

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Ray.Joint|9.94|19.59|0.82|-4.48|12.23|-1.61|
|Ray.NoTrace|10.52|19.74|0.99|-3.01|14.29|0.26|
|Ray.Off|10.87|19.19|1.19|-4.23|13.57|3.42|
|Ray.Frozen|10.22|20.71|1.58|-3.45|13.75|0.74|
|Ray.Flat|8.39|18.10|0.38|-3.72|13.56|-0.29|
|Ray.Separate|8.50|20.66|1.24|-4.43|12.39|2.23|
|Ray.Linear|5.13|12.24|0.56|-0.43|3.63|0.05|
|Ray.Uniform|9.78|18.08|0.89|-3.47|12.58|3.51|
|Ray.Wrong|8.66|18.08|1.44|-5.08|13.56|-0.44|
|Arrival.Fixed|11.11|22.66|1.96|-1.94|15.52|1.52|
|Dual.Transfer|11.26|20.55|1.21|-1.77|17.43|3.07|
|Flow.Free|9.32|19.78|1.01|-3.42|14.74|3.54|

The observed fit for Ray.Joint is reported in units per frame. The last
column is the fraction of all predictions with smaller exterior residual
and *higher* hidden RMSE than the same frozen weights without correction.
Fractions average both development seeds equally. The checks for an
increased measured residual have zero violations.

|Panel|Before|After|External improvement with internal loss|
|---|---:|---:|---:|
|Layer|.001305|.001175|45.70%|
|Gauss|.001803|.001625|51.95%|
|Pressure|.002895|.002610|48.25%|
|Maze|.001278|.001158|52.08%|
|Ocean|.014288|.013386|48.35%|
|Heating|.067604|.066405|46.25%|

Most of the changes in hidden RMSE are tiny. This documents the limited
diagnostic value of a sign change of the external error. It does not
show substantial damage on half of all examples. In particular, a
more accurate exterior fit cannot be counted as a recovered hidden
state without the independent hidden-region measurement.


## Matched dispersion and dissipation

[Symbol](symbol.py) uses four propagation laws. Each combines wave
motion, drift and diffusion with the same wave vector. A single
geometric transformation and one vector of coefficients supply
all four laws. Joint infers law probabilities per aperture direction.
Shared averages the logits over directions, retaining a different
distribution for each history. Equal imposes a uniform distribution.
Wave disables drift and diffusion, Drift removes wave motion, Dry
removes diffusion and Untied permits extra unconstrained phase rates.

[52 fits, two seeds and 24 s per reader](symbol_pilot.json).

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Symbol.Joint|10.30|21.68|1.78|-3.14|15.47|2.07|
|Symbol.Wave|10.85|19.82|2.36|-3.28|14.49|2.29|
|Symbol.Drift|10.66|20.11|1.73|-2.06|14.60|0.78|
|Symbol.Equal|12.51|21.44|1.90|-1.97|16.02|1.23|
|Symbol.Shared|10.52|21.19|1.40|-2.75|14.51|2.53|
|Symbol.Dry|10.59|21.94|1.72|-3.04|14.60|0.71|
|Symbol.Untied|10.64|21.29|1.63|-2.33|17.13|1.41|
|Symbol.Flat|9.74|19.79|0.85|-2.13|15.48|-0.31|
|Symbol.Separate|11.85|20.15|1.97|-2.02|15.40|2.02|
|Arrival.Fixed|11.66|22.46|2.01|-1.83|14.98|4.52|
|Arrival.Joint|11.89|19.98|1.91|-1.46|14.97|1.28|
|Dual.Transfer|11.11|20.36|1.98|-2.09|14.99|2.22|
|Flow.Free|9.08|19.39|0.97|-4.08|12.11|4.22|

The fitted Joint reader is sensitive to phase. Reversing the normal
wave number at fixed temporal frequency reduces Layer and Gauss from
+10.30/+21.68 to −12.46/−14.00. Permuting the carrier frequencies leaves
−10.15/−17.82. At Thermal1Now reversal reduces the two thermal gains
from +15.47/+2.07 to −26.46/−6.95. In contrast, equal probabilities
after retraining work better than learned probabilities on Layer and
ordinary pressure. The architecture can exploit a fixed dispersion
pattern without identifying input-dependent wave speeds. Retain
the equality control in the prospective comparisons.


## Can plausible trajectories explain the mistakes?

[Scenarios](scenarios.py) assigns one probability to each of four
complete trajectories across the entire missing field. Joint shares
initial velocity between propagators. Free learns a different initial
condition per path. A multivariate energy score supplements the main
objective, and the deployed decision uses five iterations of a
smoothed geometric median on the central patch. Attract drops the
repulsion, Point drops the whole energy score and Mean replaces the
median by the mean. [48 fits](scenarios_pilot.json) at 24 seconds.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Scenarios.Joint|10.98|21.54|1.48|-2.68|16.23|3.23|
|Scenarios.Free|8.51|19.92|1.03|-4.66|15.47|5.38|
|Scenarios.Mean|11.24|21.88|1.95|-2.92|15.55|2.99|
|Scenarios.Equal|10.78|20.84|1.27|-3.97|15.62|1.29|
|Scenarios.Point|10.85|22.31|1.81|-2.98|12.99|0.88|
|Scenarios.Attract|12.13|22.35|1.66|-2.64|13.71|1.05|
|Scenarios.Flat|10.67|19.62|0.86|-2.29|13.17|3.25|
|Scenarios.Separate|10.64|20.81|1.88|-2.95|15.12|3.09|
|Passage.Fixed|10.92|21.58|1.92|-1.46|13.61|1.61|
|Symbol.Joint|10.16|22.14|2.06|-3.09|13.00|1.12|
|Arrival.Fixed|11.61|21.85|2.04|-2.04|13.55|4.82|
|Dual.Transfer|10.76|22.74|1.56|-1.73|16.58|2.97|

The following table diagnoses Scenarios.Joint. The first correlation
is between predicted dispersion and error divided by input standard
deviation (both quantities normalized). The second is between estimated
signal-to-dispersion and the indicator of improvement over Hold. The
last three columns retain the top half by the indicated score and
charge Hold error on all other cases. These are percent improvements
over Hold on the **full** evaluation group, averaging both seeds.

|Panel|Spread vs error|Decision vs success|Signal / spread|Amplitude only|Low spread|
|---|---:|---:|---:|---:|---:|
|Layer|.557|.035|7.32|8.39|5.11|
|Gauss|.462|−.035|14.56|12.71|12.07|
|Pressure|.548|.108|1.43|1.27|1.04|
|Maze|.082|−.104|−2.09|−2.07|−1.10|
|Ocean|.830|.386|16.06|14.29|12.29|
|Heating|.277|−.114|2.13|1.95|.90|

On Ocean, dispersion helps prioritize responses. On Maze it is nearly
uncorrelated with error. The most probable single trajectory from
Joint produces −8.85% on Maze and −1.23% on Ocean. Selecting the most
probable trajectory does not capture the full decision problem. Keep
both tied and unconstrained initial conditions as controls.


## Fit a family constrained by the measured differences

[48 fits](fiber_pilot.json), two seeds with 24 s per reader.
[Fiber](FIBERS.md) propagates a measured minimum-norm part and
a learned ambiguous part. Exact reproduces every observed
time difference in the assumed bank, Static uses fixed regularization,
Joint adjusts regularization, Blind removes the explicit pseudoinverse
but still receives the full exterior history. Untied adds a learnable
term to the observed component.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Fiber.Joint|6.02|15.03|-0.39|-4.88|12.28|-1.69|
|Fiber.Exact|5.05|11.79|-1.01|-6.98|2.92|-16.07|
|Fiber.Static|4.66|11.06|-0.97|-5.56|7.40|-3.79|
|Fiber.Blind|7.38|18.09|0.45|-2.48|14.55|-0.33|
|Fiber.Point|6.68|14.71|-1.00|-4.39|11.13|-3.21|
|Fiber.Single|5.37|14.85|-0.49|-4.93|9.57|-5.04|
|Fiber.Equal|6.69|15.40|-0.48|-5.79|11.30|-3.00|
|Fiber.Untied|7.02|15.06|-0.59|-4.99|10.99|-4.57|
|Fiber.Mean|5.38|13.09|-0.40|-5.48|10.47|-4.70|
|Scenarios.Joint|10.87|21.78|1.74|-2.61|16.16|2.64|
|Passage.Fixed|10.63|22.69|1.85|-1.26|15.09|2.60|
|Dual.Transfer|10.19|20.75|2.02|-2.42|16.89|3.07|

Even when individual training-bank histories admit exact solutions,
the assumed propagation basis can extrapolate incorrectly at the target.
In the short layout the condition number exceeds 200. With **frozen**
weights of Fiber.Joint, forcing exact consistency reduces Ocean from
+12.28% to −536.48% and Heating from −1.69% to −705.23%. Refitting
the Exact control is considerably better than this intervention, yet
worse than Blind in all six columns. This test challenges the chosen
bank and assignment of null-space coefficients. It cannot rule out
other physical laws or better inverses. Retain the exact, blind and
regularized variants in the frozen trial.


## Coherent spread in space and time

[56 development trials](caustic_pilot.json). In [Caustic](caustic.py)
we propagate the same wave number perturbation through the delay and
the distance. Independent redraws remove only the mixed term in the
exponent. Static suppresses the temporal contribution to the width,
Sharp uses a single frequency and Separate removes rotation between
scales. The network learns the sign and bandwidth probabilities at once.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Caustic.Joint|11.04|23.26|2.15|-3.83|15.06|1.97|
|Caustic.Independent|10.70|21.86|1.99|-2.10|16.03|0.97|
|Caustic.Static|10.63|20.90|2.17|-3.05|15.61|2.00|
|Caustic.Counter|10.05|21.41|2.46|-3.87|15.06|2.52|
|Caustic.Constant|11.46|20.68|1.80|-2.58|14.38|2.03|
|Caustic.Sharp|10.31|20.28|2.11|-3.84|12.62|2.53|
|Caustic.Even|9.59|22.52|2.13|-2.56|15.31|0.93|
|Caustic.Uniform|11.15|20.31|1.96|-3.64|13.32|3.25|
|Caustic.Separate|10.87|22.51|2.36|-2.09|14.85|2.34|
|Caustic.Frozen|10.21|21.23|2.25|-2.40|13.84|2.92|
|Passage.Fixed|12.30|23.92|2.00|-1.02|14.34|1.47|
|Passage.Rigid|11.80|22.42|1.81|-1.29|15.65|0.35|
|Symbol.Joint|9.72|22.33|2.12|-2.77|15.65|2.11|
|Dual.Transfer|11.84|21.76|2.15|-1.80|15.93|0.90|

Holding the fitted weights fixed and changing the sign of the spatial
frequency pushes Layer from +11.04 to −9.27 and Gauss from +23.26 to
−16.58. Retaining the phase and reversing just the envelope velocity
leaves +6.28 and +14.15. This is sensitivity to a fitted convention.
Refitting with independent frequency errors tests necessity. Its
deficit on the two wave panels is 0.34 and 1.40 points, but it
performs better on maze pressure and historical convection.
Passage.Fixed remains competitive with fewer degrees of freedom.
The full eight-seed comparison keeps both mechanisms and controls.


## Decisions robust to candidate ambiguity

[48 development trials](shelter_pilot.json) use the same training
conditions as above. [Shelter](shelter.py) estimates four fields, then
protects against contamination of their posterior weights. Joint
takes five steps toward a separating direction for this set. Fixed
holds the contamination fraction at .44. All includes its whole
hull. Shrink keeps the posterior direction and only adjusts magnitude.
Mean uses the unmodified posterior mean.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Shelter.Joint|-0.12|-0.02|0.01|-0.02|-0.00|0.00|
|Shelter.Fixed|-0.13|0.08|-0.03|0.00|0.00|0.00|
|Shelter.All|-0.05|-0.09|-0.02|-0.02|0.00|0.00|
|Shelter.Shrink|11.30|22.76|0.60|-0.67|15.54|-0.06|
|Shelter.Mean|9.14|21.72|1.58|-4.45|13.21|3.27|
|Shelter.Point|0.00|0.00|0.00|0.00|0.00|0.00|
|Shelter.Free|0.00|0.00|0.00|0.00|0.00|0.00|
|Scenarios.Joint|11.86|21.45|2.10|-3.18|15.04|1.63|
|Scenarios.Mean|10.31|23.00|1.36|-3.02|14.39|5.43|
|Passage.Fixed|11.71|22.77|1.69|-1.22|16.31|2.42|
|Arrival.Fixed|12.39|22.49|1.53|-2.03|16.01|3.96|
|Dual.Transfer|12.84|23.35|1.73|-1.87|14.96|1.02|

On the candidate set, Shelter.Joint obtains a nonnegative lower
bound for every development row. Strictly positive at tolerance
1e−8 of the mean hold MSE occurs on 3.91%, 1.95%, 7.13%, 8.33%,
0.18% and 0.00% of rows in table order. On real responses the
corresponding bound is violated on 2.34%, 1.17%, 3.50%, 5.21%,
0.18% and 0.00%. A small unconditional violation rate can be
misleading with so few active forecasts. The gains in the table
use mean RMSE. The bound tests use mean square error.

The posterior direction with no iterative rotation entirely changes
the outcome on the two wave archives. Joint often stops improving
early and predicts almost no change. Both cases remain in the
prospective tournament. A guarantee over the estimated set does not
ensure a nontrivial guarantee over reality.


### A local failure of differentiation

Consider two scenarios with x-coordinates −1.64 and 2.36 and
probabilities .68 and .32. Set $y=d+tx$ and contamination to .5.
The resulting segment joins $(-1,d-t)$ and $(1,d+t)$.
Near $t=0$ its nearest point to zero is
$(-dt,d)/(1+t^2)$. Its derivative at zero is $(-d,0)$.
Detaching the five line searches as in Joint gives horizontal
derivative zero and can send a vertical gradient through a tie in
the rescaling bound. This is a concrete mismatch between the
forward and backward maps. At $d$ equal to 1, .1, .01 and .001,
propagating the derivative through the selected line searches
recovers the correct horizontal derivative and a vertical derivative
below 1e−12 in magnitude. [Regression tests](tests_shelter.py)
also check 250 random fields for bitwise equality of the forward
decisions. At vertex switches one should not assume differentiability.
The counterexample establishes a failure mode. Other explanations
for low utility include misspecified candidates and the objective's
preference for worst-case performance. Both are still possible
with a correct derivative.


### Gradient control on five local models

[20 matched development fits](tangent_pilot.json), two seeds and
both layouts. Each fit gets 24 s. The roster and eligibility had
already been locked for the H19 eight-card trial. This experiment
does not change the submitted code or protocol.

|Model|Layer|Gauss|Pressure|Maze|Ocean|Heating|
|---|---:|---:|---:|---:|---:|---:|
|Shelter.Tangent|0.00|-0.05|-0.02|0.00|0.84|0.01|
|Shelter.Deferred|3.98|10.03|1.41|-1.51|13.33|1.96|
|Shelter.Joint|0.00|0.00|0.01|0.00|0.01|-0.07|
|Shelter.Fixed|-0.06|-0.12|-0.01|-0.02|0.06|-0.02|
|Shelter.Shrink|12.80|22.09|0.42|-0.27|16.33|0.05|

Tangent fixes the derivative on the smooth example but still rarely
acts. On Layer and Gauss its robust improvement exceeded 1e−8
of mean hold MSE for 3.52% and 4.30% of rows. With an identical
contamination fraction, comparing Deferred to Fixed isolates removing
the robust decision during training. Deferred acts on 99.61% of cases
on each wave panel and regains some predictive skill. Its candidate
bound fails on 60.55% and 50.78% of all rows, respectively. This is
failure of the learned set as a certificate on real data. The test
shows why it is essential to evaluate both abstention frequency
and errors when making a positive claim. No public prediction is
reinterpreted as a certified improvement.
