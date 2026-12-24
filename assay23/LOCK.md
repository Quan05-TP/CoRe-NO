# Transport across an unobserved region with a learned choice of distance

**Prospective test H23.** [Manifest](NOMINATION.json) · [Data](RESERVE.md)
· [Implementation](decide.py) · [Comparators](bench.py) ·
[Receipt](recipe.py) · [Worker](worker.py)

### Hypothesis and designation

The primary reader in all tasks is **ResolvePath**. One choice for both
layouts, every panel, all seeds and all work checkpoints. This is a
scientific nomination, made for the explicit per-trajectory decision
between a local readout and a propagated readout. Historical probes
suggest opposite effects of a fixed inward extension with the two
arrays. The risk of an extra step needs to be estimated from exterior
evidence. The nomination is locked prior to finishing all historical
controls and prior to any new deployment forecasts or scoring of the
concurrent H21 and H22 trials. Later screens cannot switch the method.
This test uses the same historical experience and simulation prior as
H22 but disjoint target cases. The observed case may have a law unlike
any training population. A winning alternative is a result of the
comparison and cannot retrospectively become our proposal.

### Experiment

* Use [the reserved data](RESERVE.md) and [geometry](../observatory/h22/geometry.json).
  A complete case has a scalar 20 by 20 field on a single section.
  The middle 10 by 10 square is never measured. Estimate the signed
  change between frames +2 and +1 on its central 4 by 4 sites. The
  75 samples all come from the exterior and stop at zero. No file
  ID, time in seconds, material values, stationary mask differences,
  true system label, previous central value or target enters inference.
  The two designs read 16 common pilot values and then 59 array-specific
  values, with the longest lags 12 and 4, respectively. Every reader
  has the same [pilot policy](../observatory/h21/policy.py) trained on
  simulator data for choosing the array. Fit both fixed arrays for
  evaluation, without combining their measurements. Save the exact
  receipt before forecasting.
* Three primary panels are Layer (240 starts), Gauss (240 starts) and
  Forced (40 files of 5 forcings). There are 680 main examples. Layer
  and Gauss share an equation. A new application on mixing has five
  runs of six disjoint windows each. Keep every case. Mixing is a
  descriptive stress panel only, an off-domain scalar with few runs.
  This makes 710 examples in 525 groups. These are new samples from
  publicly accessible archives. The train partition of an upstream
  corpus can be a test partition in this experiment. Model training
  uses only [the simulator bank](../observatory/h22/CROSSED.md).
  The criteria do not confer independence of design from earlier
  work on the same generators.
* The [training loader](bench.py) uses a compact selection from the
  [pinned stock](../observatory/h22/stock.json) of H22, after the
  [clock correction](../observatory/h22/RESOLVABLE.md). The 16
  fitting counts are 6,144 for each of the first six populations,
  then 8,192, 8,192, 4,096, 5,120, 6,144, 4,992, 6,144, 960,
  4,160 and 4,992. Take the first up to 192 validation and calibration
  rows per source. The last ten populations include dense labels of
  five increments over the 10 by 10 missing square. All methods have
  access to those targets and may ignore them. All train batches of
  64 include four cases from each population with the same draw per
  step and seed, including one intact quartet from each new
  simulation type and two time pairs from each last source.
* The primary budget is **212 process CPU seconds** with one CPU
  thread. Record wall and calling-thread times separately. Exclude
  loading the common data, include constructor, priors, optimizer
  setup, training, validation and checkpoint saves. Use AdamW, rate
  .00165 and weight decay .001. Retain the earliest checkpoint of
  lowest average source-relative deviation fully validated under
  that cap. The step-matched companion uses exactly 768 updates with
  constant learning rate, no checkpoint selection. Timed training
  beyond this point uses cosine decay. Report any overshoot of the
  final block and restoration, no later selection. Eight new seeds,
  two layouts, 40 neural entrants including six conventional networks,
  640 total neural fits and 22 non-SGD calls. Keep all 13 non-SGD
  predictions including Hold, Trace, TraceJ0, FullAKR and BoundedAKR.
  The three support variants share a job. Count these methods once
  per array, repeat their forecasts only to align the seed axis.
  Report full timing and any over-cap analytics separately. Common
  hardware and budgets do not imply equal FLOPs. Measure inference
  and secondary diagnostics separately. No averaging of predictions
  across training seeds. Four processes share the machine, keeping
  each seed in a single worker. Resume only verified artifacts, and
  preserve any failures. H21 and H22 are distinct hardware trials.
* Lock code and data with inventory.json and a published digest
  before forecasting. Publish a second complete prediction digest
  before unsealing response arrays. Require every expected file,
  finite values, parameter receipt, fixed checkpoint, agreement of
  central and dense fields and reconstruction of the decision from
  both endpoints. Publish only aggregate summaries and risks by
  cluster for independent replay. Local procedural isolation gives
  an auditable order of operations, with no external custodian.

### Primary competition and inference

Compute RMS across the 16 physical signed changes on each case, then
the arithmetic mean over cases per cluster, then clusters and seeds.
The shared pilot competes against each of the other 52 pilot readers.
Also compare each fixed array against the same array. The expanded
competition compares our pilot reader with every other pilot reader
and **every** fixed-array choice including our own. On each panel
compute 100 times one minus primary risk divided by the smallest
competing risk. Use weights 1/4, 1/4, 1/2 for the main macro, giving
each physical family half. Report 10,000 paired bootstrap draws of
whole clusters in each panel with seed 519621, and a second version
with the eight training seeds also resampled, coupled across tasks
and methods, seed 519658. Reselect the strongest rival inside each
draw. Report 2.5% and 97.5% percentiles and per-seed margins against
the strongest rival for each seed. Positive point and both positive
lower endpoints plus 8/8 positive seed margins are required for a
stable panel win. Require each main panel and both macro lower
endpoints to pass under **both** budgets in the shared pilot and
expanded contests for broad superiority. The intervals are
descriptive and do not ensure simultaneous coverage over all tasks.
Also report comparisons to each earlier baseline and every alternative.
No change to nomination, budgets, populations or thresholds after
reading the results.

### Mechanism and calibration checks

Use timed forecasts and report all panels, including failures. These
are secondary diagnostics, without multiplicity-adjusted claims.

1. Evaluate signed quadratures at each depth on 16 fixed rays and
   complex cross-products for every depth pair, with and without
   spatial mean, as in [H22](../observatory/h22/diagnose.py).
   Include pooled squared-error skill on the deepest quadrature and
   the depth one to five product. Report spatial averages over
   10, 8, 6 and 4 wide squares and their consecutive differences.
   Separate sign, level and detail by [direct interventions](../observatory/h22/offset.py).
   Contrast the harmonic removal SwitchPath, average removal SamePath,
   permuted correspondence BlindPath, interrupted composition LostPath
   and reassigned training laws RandomPath. Evaluate the corresponding
   ungated propagation and ablations directly.
2. Contrast the chosen distance with fixed halfway, inverted distance,
   always zero and always full. Compare in-model endpoints with the
   same fitted parameters, and separately retrained comparisons.
   Report error for the hindsight-optimal choice on the same segment
   as a diagnostic ceiling. Report actual gain relative to each end,
   action choice, and calibration of predicted full and chosen gains
   normalized by the distance unit. No oracle is a competitor.
3. Measure the event that a submitted update beats Hold and five other
   interventions, using the signed and event heads produced by training.
   The common secondary calibration fits the gain per unit action and
   success probability using an independent simulator fold. Report
   Brier, empirical frequencies, ROC area when defined, mean predicted
   and realized gain, coverage and risk including zero predictions
   on rejection. Gate at positive predicted utility and separately
   at probability above one half. These gates do not alter the primary
   forecast. Success is a statement about an action conditional on a
   distribution, not uniqueness of the governing law.

### Invocation

Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1.
Use the unmodified H20 simulation directory and H22 packed data.
Use a fresh directory for TRIAL. Publish the inventory hash, then run
the worker line once each with SLOT in 0,1,2,3. After all succeed,
publish the output of seal before running the separate analysis.

~~~sh
python -Bu -m unittest discover -s assay23 -t . -p 'test_*.py'
python -Bu -m assay23.worker start TRIAL SIM PACK BLIND
python -Bu -m assay23.worker worker TRIAL SIM PACK BLIND INVENTORY SLOT 4
python -Bu -m assay23.worker seal TRIAL INVENTORY
~~~
