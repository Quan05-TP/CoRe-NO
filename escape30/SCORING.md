# H30 scoring and replication

Read the [decision](DECISION.md) before interpreting any table.
The forecast and score archives can be reconstructed from the two
member lists in this folder. Use a clean checkout with the inherited
H26 source tree on the import path. All commands here run from the
repository root.

```sh
python -Bm escape30.rebuild forecast.zip
python -Bm escape30.rebuild scoring.zip score
python -Bm escape30.test_decision
python -Bm escape30.simulation
python -Bm escape30.simulation synthetic30 43
python -B -c "import json,pathlib,escape30.proof as p; d=pathlib.Path('synthetic30'); p.verify(d,json.loads((d/'manifest.json').read_bytes()))"
```

The synthetic integration test uses both clocks, all eight seeds and
all 616 columns, reinstates the shuffled row order and verifies the
three encodings. It checks known one-particle solutions and quadrature
labels. It runs only 43 bootstrap draws for speed. It is not evidence
of transfer. Official evaluation requires 10,000 draws and checks the
exact forecast and answer hashes. Run the forecast and score stages in
separate processes. Pin the common H26 package `930181fe38` as well as
the extension. Archive generation used Python's ZIP deflater at level 7.
Equivalent members can have different compression on another system.

| Group | Number of entries | Contents |
|---|---:|---|
| network | 22 | same-source direct models before postprocessing |
| directRaw | 22 | same set after the common decision |
| direct | 44 | also include source adjustment |
| prior | 46 | also include the two NoNet answers |
| matched | 68 | prior plus network |
| previous | 382 | 171 previous readers twice plus 40 networks |
| classical | 6 | Hold and five practical methods |
| current | 456 | matched, previous, classical |
| all | 615 | every alternative to the primary column |

Raw means without the final source correction. A raw output may still
use a source-trained action, phase integration and robust decision.
The network suffix denotes the fitted neural output before the decision.
See [interface.py](interface.py) and [stage.py](stage.py).
The score also distinguishes raw field quality from auxiliary event
prediction. The NoNet field can retain a learned event probability.

## How to read the tables

* `risk` gives mean RMSE in the physical panel units. `comparisons`
  reports Hold-normalized paired differences in percentage points and
  relative reductions in percent. Positive favors the primary.
  `seeds` lists the normalized risks, with r0 through r7 in plan order.
  The first row of a resampling array is the measured mean. The next
  eight are seed means. Subsequent rows are paired bootstrap draws.
* `envelopes` and `decision` refit no models and reselect the strongest
  comparator on every draw. For a macro use perPanel. The single rule
  selects one common comparator for that macro. The sweep field requires
  both clocks on Devito, Mantle1, Mantle2, AFiD, Cube, systems and
  inference. It does not promote the method with the best observed score.
  The recurring-family panels retain their own decision records.
* `units` compares a forecast to itself after changing sensor units and
  scaling the increment back. A constant added to the state disappears
  on differencing. `ablate` tests all other refits before and after
  processing. `view` reports differences of Hold-normalized advantages
  over band, width, age, sampling interval and plane. The AFiD
  strides have different windows. The seed-only contrast is descriptive.
  `groups` reports the average loss over seeds for each independent unit.
  `unitsensitivity` removes one geological model or one thermal simulation
  and reselects the comparator.
* `alignment`, `modes`, `mechanism` split direction, scale and signed
  squared-error contributions. For each band with orthonormal transform
  B and forecast p, truth t, signed decrease of squared error per
  coefficient is 2 mean(Bp · B(t−p)) + mean((Bp)²). A negative dot
  product alone need not imply an inferior RMSE. `strip` includes four
  increments at 40 sites each. The primary decision changes only the
  last central 16 values. `alternative` compares the network, direct
  proposal, conditional mean and local extrapolation.
* `paths` contains proposal weights and descriptor means. Its first
  three weights summarize the construction of a shared forecast. They
  are not posterior probabilities of physical laws. `routes` gives
  the actual cubature and path-block weights, the projection floor,
  residual in the chosen plane, estimated nominal and worst-case gains
  and the residual optimization bound. The geometric ceiling uses
  truth after release. It is unattainable without further inference.
  `oracle` also includes an unattainable per-case minimum from a fixed
  list of eleven answers. These are mechanism diagnostics only.
* `regions`, `calibration`, `retained`, `raw_confidence`,
  `adjusted_confidence` concern the event of strictly improving upon
  zero change. Ties count as failures. AUROC is undefined when there is
  just one outcome class. `frontier` partitions each seed's scores into
  four ordered blocks, keeping input order on ties. `diagnostic` records
  covariate summaries. `contamination` holds the action fixed and varies
  the fraction of arbitrary model error. Count a non-negligible move
  only if its RMSE magnitude exceeds 10⁻⁷ times the visible change.
  `subgroups` includes failures and explicitly empty strata.
  `gaps` gives paired uncertainty in absolute units (or Brier score).
  `influence` names the worst observations by seed, including the
  discrepancy between the proposed lower bound and realized gain.
  The model-error hypothesis applies to expected loss. A single adverse
  event alone cannot reject it. Systematic miscalibration matters.

## Timings and interpretation

The common bank is computed once on each worker. To quote standalone
latency, add the shared setup and calibration to that reader's own
load, fitting and calibration. Add the entire shared query time to
prediction and adjustment. Do not charge it to a reader which does not
use the bank. The two optimization budgets isolate elapsed training time
and training exposure separately. The source-generation cost, GPU
memory and deployment costs are reported separately. Even if the
candidate wins both tests, a matched end-to-end claim requires a
comparison at a common total cost.

For the separate [local development check](localcheck.py), supply the
historical H26 development archive with the study and design arrays
and a new output directory. The 8,192-step endpoint, 20 quartets per
stream and three new seeds are deliberately smaller. Both readers see
the same draws, support and simulation. The 25-second checkpoint is for
timing diagnostics only. A fresh 80 by 64 thermal integration checks grid
sensitivity within one solver family. Treat all four related forecasts
from each initial state as a cluster. These examples never enter the
official benchmark, calibration or selection.
