# Pre-confirmation experiments

This directory is under development. A separate locked evaluation is in
[H17](../h17/PROTOCOL.md). This work does not modify H15–17 training.

* [The target and a convex surrogate](THEORY.md) describe how information
  about the *direction* of a response differs from information about its
  magnitude. [moments](moments.py) partitions responses at training time.
* [scattering](scattering.py) tests relative phases measured from
  temporal and spatial portions of the exterior input. It synthesizes
  a third response at the sum of signed wave vectors and frequencies.
  Signed sums include difference frequencies. The phase condition alone
  does not specify an energy flux.
* [advance](advance.py) constructs a time shift on paired complex
  amplitudes followed by spatial transfer. The matrices need not commute.
  [losses](losses.py) superposes errors at overlapping forecast origins,
  giving an explicit comparison to shuffled and unlinked training.
  All reported predictions still take one input per trajectory.
* The contact graph and plate simulators generate new samples independent
  of held-out simulations. [sequence](sequence.py) stores adjacent
  windows from each draw. A trajectory and its neighbor stay together,
  and all arms use the same sampler.

Local screening uses a subset of eight numerical training sources with
only the center endpoint. Every test in the attached pilot logs uses
[historical data](../h17/archive.py). Neither paired nor dense training is
active in these local runs. The pilots screen capacity and units. Their
numbers do not test the linked-training hypothesis. Reproduce using
[scout](scout.py) and [sandbox](../h17/sandbox.py). A fixed local time cap
is hardware-dependent. Runs use seed 56231 for radial and 71832 for loss
diagnostics. A local run with seed 172903 compares coupled and separate
phase models. Treat all of these as exploratory.

All four acquisition scripts write a curator-side record. The only
evaluation files intended for fitting machines are the anonymous x-only
views in the blind folder. Exterior variability and time ordering were
checked on the archive before modeling. Hidden responses are quarantined.


## Linked-origin sanity checks

The local endpoint-only screen [advance](advance_pilot.json) used seed
104723. The linked [single-seed run](paired_pilot.json) used seed 417003
and 19 s per cell. The [three-seed repetition](aligned_pilot.json) used
76251, 89013, 94701 and 15 seconds per fit. The latter uses the same
loss change for the free control. All neural fits use the same AdamW
configuration and checkpoint rule within each repetition. The two new
simulators contributed eight batches of 320 neighboring pairs each.
Use the first seven batches of each to rehearse fitting and hold the
eighth for model development. Include the same numerical subset of the
eight historical solvers in every arm. No held response archive in the
prospective trial contributes to a screen.

Mean improvement over a zero increment (%) across the three new seeds.
Pressure uses FourHybrid, temperature Thermal1Now. Each panel uses the
same field, weights and units for every method in that column. These
columns already informed development. They are not new test evidence.

|Architecture and objective|Sound|Maze|Legacy sound|Ocean|Forcing|Legacy heat|
|---|---:|---:|---:|---:|---:|---:|
|Kinetic consistency|2.79|−2.04|0.74|12.93|6.27|−0.50|
|Kinetic changes and consistency|2.78|−3.05|−0.17|12.86|6.68|−0.57|
|Kinetic without links|2.19|−4.09|−1.07|13.69|7.33|−0.36|
|Implicit consistency|2.97|−2.44|0.41|11.73|6.58|−0.85|
|Free consistency|2.28|−2.89|−0.24|13.62|4.74|−0.01|
|Free changes and consistency|2.23|−3.76|−0.33|13.82|5.21|0.96|
|Synthesis.Uniform|1.73|−2.70|0.24|13.36|5.19|−0.02|
|Dispatch.Soft|2.14|−4.44|−0.66|14.07|1.65|0.20|


The second check uses a response-selected spatial dictionary. Nine
methods, two new seeds (390071, 542179) and two layouts give 36 cells at
17 seconds each. See the [full logs](pencil_pilot.json). In ordinary
acoustics response selection gains 2.85% versus 2.30% for energy
selection. Their mean gains on the historical maze are −1.50% and
−1.73%. On the short layout, mean gains on historical ocean and
forcing are (14.95%, 5.08%) for response selection and
(14.88%, 6.76%) for energy selection. In this repetition the implicit
advance gains 15.29% and 7.15%, and the matched free decoder gains 14.54%
and 7.32%. There is no global winner. The reduced signal in the maze
warrants a specific check of direction rather than a claim of successful
recovery.

These analyses motivate separate controls for the transport law,
dictionary criterion, adjacent-origin penalty, and the loss of late
measurements. [Theory](MOTION.md), [identical-history pairs](WITNESS.md),
[prospective data](DATA.md).


## Repeating the linked screen with thicker walls

[Repetition with wider barriers](wall_pilot.json) has 54 fits on the
same three development seeds and 15 s per fit. The thermal source is
unchanged. The pressure source mixes an ensemble of heterogeneous
impedances with narrow pulses in thick-walled passages. The geometry
uses randomized Kruskal connectivity. The simulation is distinct from
the [held maze generator](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze/blob/main/generation/acoustics_2d_interface_maze.py).
Wall coverage and pulse widths are deliberate design choices, informed
by prior failures and the public geometry.

|Architecture and objective|Sound|Maze|Ocean|Forcing|
|---|---:|---:|---:|---:|
|Kinetic consistency|3.12|−1.73|12.84|4.84|
|Kinetic changes and consistency|2.69|−2.99|13.37|8.17|
|Kinetic without links|2.28|−2.75|12.98|4.94|
|Implicit consistency|3.11|−1.78|13.68|5.71|
|Response consistency|3.19|−1.91|13.73|7.98|
|Free consistency|2.31|−2.48|16.02|4.86|
|Free changes and consistency|2.05|−2.94|13.61|6.18|
|Synthesis.Uniform|1.69|−1.84|14.07|5.25|
|Dispatch.Soft|2.06|−3.66|14.23|2.57|

A small global signed correlation on maze persists. The utility of a
large learned adjustment on this panel is questionable. Even halving
the amplitude fails to restore a positive gain at the group level.
The larger data and training budget of the confirmation experiment can
change these rankings. The screens are not confirmatory comparisons.


## Joint temporal and spatial contrasts

The [aperture screen](open_pilot.json) has two new seeds, 339004 and
470200, nine arms and two layouts at 16 seconds each. Run the
[alignment script](alignment.py) with the thickgen directory as the first
input. All use the same two numerical additions as the thicker wall
check. Causal and retrospective prediction errors are combined with
same-site temporal differences, derivatives in frame units and short
and opposite-face spatial contrasts. The learned relative mixing and
output scale are shared between orientations. Explicit statistics of
the 16 pilot values include soft fractions of nearly stationary sensors.
The table uses the same units and layouts as above.

|Family and operation|Sound|Maze|Ocean|Forcing|
|---|---:|---:|---:|---:|
|Opening.Kinetic|3.65|−1.23|14.71|6.89|
|Opening.Free|2.34|−1.55|16.74|6.04|
|Opening.NoPilot|3.51|−1.98|15.17|6.28|
|Opening.NoLag|2.70|−1.07|14.98|3.26|
|Opening.Fixed|3.31|−1.20|17.50|3.05|
|Advance.Kinetic|3.24|−1.58|15.61|6.34|
|Dispatch.NoLaw|2.43|−2.62|13.62|7.58|

NoPilot removes pilot statistics with the original samples intact.
NoLag removes the explicitly routed space and time differences and
their products, retaining RMS scale features. Fixed removes the
adaptive mixing term, retaining the learned global gain. Direction
agreement on maze is still poor. The 24 s one-seed [comparison screen](modern_pilot.json)
with seed 539064 includes the [adapted controls](REFERENCES.md).
Their widely different update counts make long-budget and equal-step
measurements essential. Use [bench](bench.py) to extend development with
a fixed subset of all ten previous numerical sources, drawn only from
their fitting partitions. The paired origin indices stay together.


## Ten prior solvers plus two paired additions

[76 retrainings](base_pilot.json) use 28 s per arm on a single
development GPU with seeds 458907 and 790111. Use the two plans
independently, 360 examples per batch with 30 per source. The four
most recent solvers provide a field for the dense objective. Adjacent
origins come from seeds 28820100 + 8i + j for rooms and 98225570 + 8i + j
for rolls, i=0,1 and j=0…3, with 320 pairs per batch. They predate
the new slow and forced branches. These are separate from the full
training inventory. Source validation is a slice of the numerical
training subset during these screens. Selection of updates uses only
the corresponding validation loss. Use [bench](bench.py) and the
records for the exact arm list.

|Choice|Sound|Maze|Ocean|Forcing|
|---|---:|---:|---:|---:|
|Opening.Kinetic|7.53|−1.41|19.94|14.95|
|Opening.Free|7.20|−2.14|17.14|13.25|
|Opening.Shallow|3.78|−1.17|20.32|9.42|
|Opening.Separate|7.52|−1.66|17.80|13.41|
|Opening.Kinetic without overlap|6.39|−2.65|16.01|11.69|
|Opening.Kinetic plus changes|6.36|−2.25|17.70|12.76|
|Advance.Kinetic|7.80|−1.75|15.41|14.65|
|Flow.Joint|7.84|−1.26|15.54|15.67|
|Flow.Free|7.43|−1.88|11.46|14.77|
|Dispatch.NoLaw|5.96|−5.39|12.89|12.72|

Shallow removes the normal distance dependence in both phase and
attenuation. Separate disables exchange of the two scales in space
and time. The thermal rankings disagree. In particular, Shallow works
well on Ocean and loses much of the improvement on Forcing. Overlap
has a stronger effect than scale exchange on pressure. No tested arm
recovers positive mean improvement on maze. The signed cosine on this
panel is near zero. Tests of abstention must count its actual cost.
The repetitive use of these four development panels precludes inference
of new-system superiority from their rankings.


## Path selection, temporal revision and sensitivity to distance

[Exchange screen](exchange_pilot.json) uses the same twelve-source
subset as the previous screen with seeds 145702 and 242550 at 26 s
per reader. Values are percent reductions vs a zero increment with
FourHybrid for pressure and Thermal1Now for heat. Every prediction
has one origin only. The settings are in [bench](bench.py) and the
candidate names in the log.

|Choice|Sound|Maze|Ocean|Forcing|
|---|---:|---:|---:|---:|
|Transfer.Joint|6.98|−1.28|20.42|11.90|
|Transfer.Flat|3.62|−0.76|20.95|7.37|
|Transfer.Untied|7.16|−0.97|20.26|12.36|
|Transfer.Separate|7.21|−0.99|21.66|12.64|
|Transfer.Uniform|7.22|−1.11|19.33|13.68|
|Transfer.Single|7.41|−1.17|19.36|12.70|
|Transfer.Joint plus regret|6.69|−1.12|20.70|12.37|
|Transfer.Joint without overlap|5.93|−2.49|18.59|10.41|
|Opening.Kinetic|7.43|−1.30|18.79|10.31|
|Flow.Joint|8.06|−1.31|16.09|15.30|
|Dispatch.NoLaw|5.66|−5.59|16.16|12.24|

Removing distance variation hurts sound and forced convection.
Coupling scales more aggressively is unconvincing on these panels.
The nominal speed reference and learned path scores do not appear to
solve the main issue. Penalizing disagreement on paired forecasts has
a consistently better *mean* than training without links in these four
panels, across only two development seeds. The most favorable thermal
profile changes between tests. This motivated crossing the station
encoder and local trace encoder with both decoders.


## Measured rim and crossed encoders

[84 runs](crossover_pilot.json) on the same historical panels. Two seeds
203111 and 376102. Use 24 seconds per fit, all 21 alternatives on both
layouts. Values below report long-plan pressure and short-plan heat as
percent reduction from the mean trajectory error of a zero increment.

|Choice|Sound|Maze|Ocean|Forcing|
|---|---:|---:|---:|---:|
|Rim.Joint|7.98|-0.78|19.68|12.04|
|Rim.Exact|7.71|-1.63|20.69|12.29|
|Rim.Off|7.41|-1.06|19.71|12.29|
|Rim.Shuffle|6.99|-1.33|19.37|12.64|
|Rim.Reverse|7.01|-1.17|18.79|12.50|
|Rim.Flat|3.93|-0.75|16.55|0.84|
|Dual.Kinetic|7.37|-1.39|17.84|14.79|
|Dual.Flow|7.52|-0.89|16.62|14.32|
|Dual.Transfer|7.62|-0.86|18.12|15.42|
|Dual.Free|6.68|-1.72|13.15|14.27|
|Dual.Rim|7.37|-0.95|17.80|13.29|
|Dual.NoSite|7.53|-1.29|18.44|14.03|
|Dual.NoLocal|7.25|-1.80|15.72|15.16|
|Dual.Fixed|7.65|-1.38|18.02|13.27|
|Opening.Kinetic|7.04|-1.25|18.64|13.03|
|Opening.Free|6.71|-2.20|17.56|13.83|
|Opening.Kinetic+Mislinked|4.74|-2.42|15.66|12.07|
|Opening.Scramble|7.29|-1.57|18.57|12.71|
|Flow.Joint|7.64|-1.61|15.95|15.43|
|Flow.Free|6.77|-2.69|12.59|13.47|
|Transfer.Uniform|7.13|-1.00|19.13|12.71|

A constant distance hurts the most on forced heating. The joint rim
correction is close to the disabled and shuffled versions there.
The temporal link reduces risk in both media relative to deliberately
misaligned links. A randomly permuted distance axis is competitive with
the intended assignment in sound. All choices trail zero in the maze.
See [numerical sensitivity](NUMERICS.md). No proof of physical fidelity
follows from improving over a free decoder. Dual.Transfer is included
in nomination for its combination of low ordinary sound and forced
heating risk. We retain a trainable free alternative, station-only and
local-only deletions. Dual.NoSite, Dual.NoLocal and Dual.Fixed evaluate
ablations of Dual.Kinetic, which uses the same encoder with a different
decoder from Dual.Transfer. No held test was used to choose the four
nominated hypotheses.
