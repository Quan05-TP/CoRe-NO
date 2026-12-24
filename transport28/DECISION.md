# H28 decision before launch

The primary is **Transfer.Anchor.raw**, with one fitted readout per seed.
All panels, inputs, transformations and counts follow [the advance
registration](RESERVE.md). Use Thermal1Now on every case. There is no
routing by file, date, geometry label or other case. The numerical
physics families and grids are explicit priors. Study data, simulator
interventions, previous challenges and the descriptions of the new
instruments informed this design. H25 scores are known. H26 training
is still in progress. H26, H27 and H28 scores and H28 hidden evaluation
fields have not been used to choose this estimator. Nomination is independent
of future scores. Some generator and observation conventions informed
the priors, so an in-grid win does not prove discovery of a new PDE.

## Allocation

The [roster](plan.py) fixes 26 models with eight paired seeds, 208 A800
fits. Each pays for initialization and fitting its representation in
the same meter as [H26](../response26/DECISION.md). One 300-second
checkpoint and one 32,768-update checkpoint per fit. The batch stream,
hardware model, training bank, optimizer, and exposure comparison are
paired. Evaluation, source calibration, peak memory, and setup cost are
reported independently. Wall training time is the primary budget. The
second comparison controls exposure and does not equalize FLOPs.
Input or output transfer and evaluation cost can differ substantially.

* Add the 60 pretrained H25 and H26 arms fitted in the same layout.
* Execute 21 alternatives to the deployment rule using the identical
  frozen Anchor weights. All are declared before reveal. In particular
  Dephase replaces the periodic finite-launch covariances by stationary
  quadrature covariances at the same speeds, spectra and noise levels.
* Score both raw and adjusted outputs. No adjustment or selection by
  thermal panel, start, convention or seed is used in the nominee.
* Keep Hold, Trace, TraceJ0, Ridge, Nystrom and FullAKR as additional
  practical controls. They have the same test measurements. Their
  budgets and training rules differ. A [fixed matrix dispatch](blocks.py)
  for Nystrom keeps the isolation comparison independent of chunk length.
* 107 readers, 1,712 forecast jobs, 3 extra numeric exports, 220 field
  choices including the six practical controls. Only 1,844 unique test
  windows. The other two encodings of each record add no sample size.

## Endpoints and decision

The loss on a window is RMSE over the 16 deep cells of the last
increment. Average over windows, then seeds. Normalize by the mean
loss of Hold computed on the identical cases. PIV first normalizes
by Hold in each run, then averages the five ratios equally. Show
all individual runs. Report native units as primary. Show both blind
unit changes after undoing gain in evaluation. The unscored 144 other
cells of the predicted strip do not receive the final transfer correction.
Report strip diagnostics separately where exported.

The registered practical comparison is the strongest per-panel rival
among all 60 older arms, Mirror, Unpaired, Strong, WideDirect, Direct
and Diffuse, both readouts, plus all six practical controls. Use the
same set without the six for the training-matched check. Also compare
the five direct neural controls given the same physical transfer bank
and the analytical-mean replacement Diffuse. Diffuse is evaluated in
the same runtime using the linear and covariance fits instead of the
neural mean. Its adjusted or confidence outputs can still use learned
auxiliary scores. It is the raw central estimate that tests removal
of neural field prediction. Disclose the extreme envelope of every
other reported field, including all ablations and Anchor.adjusted.
Do not call a variant selected using these tables a validation win.

Compute paired differences in skill points relative to Hold and
relative error reductions versus the competing method itself. Show
the corresponding best single method on the entire macro-average.
The main average puts equal weight on wave and thermal transfer,
one eighth each for Layer, Gauss, Periodic, Maze, one quarter each
for DEIM and PIV. Also report an equal-six summary. Report thermal
run-specific results separately from grouping two scalar quantities
under thermal transfer. No six-independent-physics interpretation.

Use 10,000 paired bootstrap draws with replacement, training seeds in
common and starts for each wave panel. DEIM and PIV remain fixed
because one trajectory and five heterogeneous physical recordings do
not establish a population. For each panel and each draw choose
the lowest-risk competitor anew, then form the macro-average. Require
eight positive seed contrasts and positive lower 2.5th percentiles for
a stable benefit on that panel or mean under both budgets. A cross-system
sweep requires all six panels and the weighted mean to pass. The intervals
are per estimand, conditional on these data sources and candidate set.
No correction for the adaptivity of this research program is claimed.

## Mechanisms

1. For periodic propagation compare Dephase and NoWave, then show
   transfer to both heterogeneous media and scatterers. Report skill
   and signed alignment on the central cells. A gain confined to
   Periodic is evidence only for a matched propagation prior.
2. For thermal transport compare NoDrift, NoBand, Levels and Edges.
   Show the central spatial-frequency errors by DCT band, including
   the spatial average. A change in gain alone cannot establish
   reconstruction of the spatially varying modes.
3. Test the role of paired training against Free and Nominal, and
   contrast-specific coordinates against Same, Contrast and Uniform.
   Test the robust mean against Control, Average, Global and Diagonal.
   Log the pointwise violation of the assumed conditional support
   implication **on realized responses** as a diagnostic. The theorem
   concerns conditional means, so this is not a coverage estimate.
4. For raw improvement over Hold evaluate the source-calibrated
   probability (chance) on the full center and each quadrant. Compare
   Brier risk to a constant one half, source frequency, and support-shrunk
   probability (shade). Report calibration and risk against retained
   fraction. Adjusted confidence is a different event. A useful decision
   for this forecast does not identify a unique interior or generator.

## Order and digests

Check predicted fields, records, source and draw identity, and the
central minimax calculation without opening the score packet. Publish
the prediction commitment before releasing targets for scoring. No
retraining on outcomes. Missing exports are failures unless recovered
with their original checkpoints and documented. Publish all outcomes.

* Upstream code `930181fe381282fbbfedd16a8d35df4248fe17e3514ea6a40faf4df029ddc5f1`
* H28 execution manifest `c7e0fc82868e4f1407ded7676c555f893ce46672feb936b8580b738509798915`
* Observations `8d40c7a80716284de7ec669e0b9c8363d5fd04274ef376355225cba578b640a3`
* Observation archive `7ce991b0951c796fc115ba14c15686d79430b524efd0d70e20abd4600541690c`
* Local receipts `177cdab2116172a9f436265d44f38b75c19100d14f917f80a6493893f7e4c777`
