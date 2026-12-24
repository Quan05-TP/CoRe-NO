# Development screens on previously seen cases

[All 156 rows](history.csv) · [Generator](analysis_history.py) ·
[Decision](PATH.md) · [Lock](LOCK.md)

A total of 78 fits, 39 configurations on two arrays. This is an
exploration with **one** training seed, 929419. It follows the
[separate latest-packet series](PACKET.md). None of the table entries
are held-out evidence. Each run uses 2,304 updates of 128 samples,
width 112, latent width argument 24 and depth argument 3. The table
shows the final update. The CSV also shows the validation-selected
checkpoints. Neural fits differ in compute time. The validation screen
uses a reduced bank in all cases, and the first two series use the
smaller crossed validation slice read directly from the simulation
files. The current deployment contest has its own fixed 64-row batches,
time cap and seeds.

### Central RMSE reduction over Hold in percentage points

|Method|Layer long|Gauss long|Heating long|Layer short|Gauss short|Heating short|
|---|---:|---:|---:|---:|---:|---:|
|Parent|15.61|23.16|13.20|13.76|19.77|12.82|
|DualFrame|15.15|22.49|14.10|13.98|20.56|11.78|
|Origin|14.76|22.84|11.64|14.59|20.45|15.93|
|Measured|12.44|24.73|10.57|14.05|20.24|13.86|
|Witness|15.46|22.83|11.05|13.08|20.22|12.94|
|Extend|13.72|23.10|11.07|14.07|19.37|13.95|
|Rewire|14.36|23.15|12.21|14.59|21.14|15.00|
|BreakChain|14.70|23.57|11.61|13.71|20.43|13.14|
|FixedPath|13.30|22.83|13.10|13.28|21.02|12.50|
|InvertPath|13.80|23.12|11.91|13.57|20.89|13.20|
|ResolvePath|13.78|22.50|10.44|13.71|19.69|15.04|

* [DualFrame](DUAL.md) reduces certain overlaps of training gradients
  as well as some beneficial transfer. There is no universal gain.
* [Origin](origin.py) adds a phase coordinate referenced to measured
  velocity and curvature, a cross-depth product and differences of
  nested averages. The reference comprises discrete differences on
  the actual station clocks. It is a proxy. Related controls isolate
  which terms affect performance. On short-window Heating the measured
  signed quadrature skill at depth five improves from 14.14 to 20.89
  percent. On long-window Gauss it drops from 20.50 to 18.83.
* [Physical and Measured](target.py) weight central errors by input
  scale divided by the population's mean target norm. This is the
  exact gradient weight for relative mean physical RMSE above
  numerical floors. Measured also scores phase and nested contrasts
  with reliability weights fitted using linear proxies on the training
  data. These reliability probes alternate quartets and therefore can
  split different views of a single 3D run. They do not establish
  independent generalization. They are absent from the primary reader.
  Measured raises long-window Gauss but degrades long-window Layer by
  3.17 points vs Parent. The earlier mean relative objective and the
  average physical objective genuinely differ.
* [Witness](witness.py) fits a signed exterior predictor on alternating
  32-row training blocks. Restrict the target space to the center,
  signed mean and odd transverse phase components along 16 rays, and
  five nested means over five intervals. Whiten by the target second
  moment A with isotropic ridge. Diagonalize A minus the out-of-fold
  residual second moment B in this metric. For any direction u,
  the numerator $u^T(A-B)u$ is exactly the squared prediction gain
  against zero in that direction. The largest value over unit
  regularized energy is the top generalized eigenvalue. Positive
  values measure a particular predictor within training populations.
  They are not population confidence bounds, and a negative value
  does not rule out another predictor. The main transfer experiment
  keeps both Witness and the control with all directions open.
* [Extend](extension.py) transports a full signed response through
  three maps learned between concentric regions. Rewire permutes
  the donor sites while preserving their entire time histories.
  It improves the short layout in all three of these settings. Breaking
  the chain improves both long-layout wave tasks. This directly
  challenges an interpretation that the intended geometry alone
  causes the gain. The trunk could learn to compensate for the fixed
  corruption. Neither outcome establishes recovery of physical paths.
* [ResolvePath](decide.py) chooses how far to travel toward a fully
  propagated field. Compare to fixed halfway and inverting that choice.
  Short-window Heating improves by 2.54 points vs halfway. Long-window
  Heating loses 2.66 points. In Gauss the same short-window decision
  improves depth-pair skill from 14.81 to 15.90 yet loses 1.33 points
  on the endpoint. A phase product cannot select a method by itself.
  The prospective main method is already fixed, including the cases
  where an older one looks better here.

Pressure, maze and ocean remain in the complete CSV. All six series
use historical data including just 40 Heating examples. Do not use
the count of better historical columns as independent discoveries.
For the volume of the CSV see the six pairs of JSON files named in
its file column. Naked, Plain and Parent produce the same central
values within .01 points at this seed on both arrays. They are
implementation controls rather than independent replications.

### Reproduction

Run the following each on MODE Twelve and Thermal1Now with a fresh OUT
per invocation. RESOLVED is the crossed simulator directory and PACK
the packed fold after clock correction. Use a single worker thread per process. The earlier short dual attempt passed an undefined model tag and
produced no complete record. The complete retry is dual23shortA.json. No older result was
replaced. Combine each JSONL into a JSON array in its reported order.

~~~sh
python -Bu -m assay23.laboratory SIM RESOLVED OUT MODE DualFrame,Primal,Paired,WeakDual,Decouple,Focus,Reduced,Discern 929419
python -Bu -m assay23.paths SIM RESOLVED OUT MODE Origin,Parent,Backdrop,Frequency,Nested,WrongSide,Empty,Signed 929419
python -Bu -m assay23.risk SIM PACK OUT MODE Physical,Measured,Sqrt,PhysicalDual,Gate,Weights,Plain,Unanchored 929419
python -Bu -m assay23.coherent SIM PACK OUT MODE Witness,Unseen,NoAdded,NoTrust,Reversed,BlindSignal 929419
python -Bu -m assay23.ladder SIM PACK OUT MODE Extend,Naked,StrongLink,Opposite,Rewire,BreakChain 929419
python -Bu -m assay23.resolve SIM PACK OUT MODE ResolvePath,FixedPath,InvertPath 929419
python -Bu -m assay23.analysis_history history_replay.csv
~~~
