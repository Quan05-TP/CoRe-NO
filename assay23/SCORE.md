# Reproduce the paired risk and the propagation diagnostics

[Protocol](LOCK.md) · [Primary risk](analysis_risk.py) ·
[Propagation and calibration](analysis_mechanism.py)

1. After the 640 fits and 22 analytic jobs, generate and publish the
   complete prediction checksum. No scoring module accepts an unpinned
   prediction archive. The already published training inventory and
   nominal roster are checked independently.
2. Use this command sequence. OUT should be fresh for scoring.

~~~sh
python -Bu -m assay23.analysis_risk score TRIAL PREDICTION_HASH SIM PACK OUT
python -Bu -m assay23.analysis_risk replay OUT
python -Bu -m assay23.analysis_mechanism TRIAL PREDICTION_HASH SIM PACK OUT
~~~

The replay reads only OUT/design.json, OUT/cluster.npz and
OUT/inference.json plus the registered code and no row-level data.
To share a small, checkable result keep this triple together. The
last axis in each risk array orders clusters exactly as in the frozen
roster, with the within-cluster rows averaged before resampling.
No reader is selected within a cluster. The paired bootstrap reuses
the same draw across methods, layouts and both work points and redraws
the strongest rival for each replicate. The small synthetic replay
initially failed an exact dictionary comparison for per-control risks
because averaging noncontiguous slices and a reloaded contiguous copy
differed in their last digits. Before unblinding, apply the same
absolute tolerance 1e-9 and relative tolerance 1e-10 to numeric
control gains as to all other numeric gains. The key set, order
decisions, competitor names and pass criteria require exact agreement.
There is no tolerance at the zero boundary for a win.

### File definitions

* main.csv and risk.csv record the competition and every reader.
  acquire.csv compares costs under both fixed arrays with the
  common pilot, plus a hindsight lower risk. Gains in this file
  are points on the Hold-relative scale.
* runtime.csv records CPU time per neural fit through the end of
  restoration and the last acceptable validation time. Additional
  forecasts and analysis have their own costs. closed.csv records
  the non-SGD methods once per array. These rows are never counted
  as eight independent seeds.
* phase.csv includes signed quadratures and all ten depth
  pairs, for full fields and texture. A row with
  equal endpoints is a signed quadrature, unequal endpoints encode a
  complex cross-product. Angle is in degrees. Skill is pooled squared
  error reduction in percent. The file scale.csv
  uses the same units for means, adjacent differences, and their
  antisymmetric time products. Lead is a descriptive statistic,
  with no causal claim. The file offset.csv
  includes a sign test and a spatially constant counterfactual.
* event.csv, bins.csv and release.csv record the secondary
  probabilities, calibration by predicted probability and decision
  risks. The common calibration and most heads predict a change
  in risk divided by the size of the change in forecast. In the
  special dual model the denominator includes target norm as a
  training statistic. Only H23 cases with a corresponding head are
  evaluated in this secondary analysis. No thresholds are learned
  from these files.
* action.csv and accuracy.csv compare the chosen transport with the
  endpoints of the same learned segment. The headroom column is
  the most one can gain by changing the location on this segment
  with outcome access. It is given in percentage points of Hold.
  Compare also the retrained endpoint models in the main table.
  Gains ending in left, right, mid and reverse use the corresponding
  method's own risk as denominator. The decision law always
  receives a single trace. The primary score includes every action.

The risk and mechanism tests in test_risk.py and test_mechanism.py
are synthetic and read no deployment predictions or answers.
