# Prediction manifest, published before transferring benchmark answers

On 28 December 2026 UTC the frozen [primary](RESERVE.md) and
[supplement](AUXILIARY.md) jobs completed blind prediction. All trained
readers and policies had already been selected. Seals precede uploading
the signed target increments to the scoring workers. This timestamped
internal record is not a third-party audit or a guarantee of novelty.

|Object|SHA-256|
|---|---|
|Canonical protocol|5d5c6fffbe6d4958b581b4c868e834ef2dd03e6430cc4014e1c1910a10c2e6a8|
|SEAL.json|97eeecae3fe02464d90420a72bac645cee902b1b8f90fe7319a54aaae178135e|
|SUPP.json|405b5d59a44dfbb2174a40863c2bf6fbb3c1c1da36a4bcea2f606c556e40a5df|

The [primary seal](audit.py) binds 4,518 records and 61,656,678,912
bytes of prediction and decision arrays. The [supplement](supplement_check.py)
binds another 288 records. The [cost ledger](costs.py) covers 264 search
fits, 352 final reader fits and 256 observation-policy fits. Both training
clocks are taken on each optimizer path. We did not double the count.

The checkpoint selected on [development cases](DEVELOPMENT.md) was
RelayPlain for the main fixed-layout comparison and Paired for the
active comparison. The plan includes a comparison to 47 alternatives
per fixed-layout panel. This file contains no numerical outcomes on
the reserved targets. The time and joint acquisition experiments have
separate signatures and must be evaluated separately.


## Older record study

All 160 fits completed with eight paired lanes. The orders of all
policies were written before consuming older measurements. The
[blind prediction seal](span_blind.py) binding the four archives and
all six readers was computed before loading independent target labels.
The transfer test follows [SPAN_TEST](SPAN_TEST.md).

|Object|SHA-256|
|---|---|
|Time manifest|cbe8a9203dda4d3d3734014e14a80f60ba6b73f5990c703366f01d3905cf0379|
|Time predictions|bd3c6758d5891fccc35277ddf7e16e3060959073bf061562be1f2c4f889954e2|


## Joint measurement study

The 320 fits and all eight [joint commitments](array_blind.py) are
complete. The 14 options remain counterfactual alternatives during
auditing. Each deployed selector is limited to the [declared](ARRAY_TEST.md)
48 common plus its chosen 27 measurements. This seal precedes transfer
of the answer arrays for scoring.

|Object|SHA-256|
|---|---|
|Joint manifest|cbdc2983aae8b0865a148bfb4c84ca58c41a89fd34928800c2655f842f48f68d|
|Joint orders and predictions|a419557c8e4ba80e9fa611af73bea9c4a321e6548baa6d66867b4063f350c12f|


## Station outages

All 364 fits have completed. This digest binds the eight seed ledgers and five analytical prediction records of the [outage experiment](CUT_TEST.md) before its held responses go to the scoring node.

|Object|SHA-256|
|---|---|
|Cut manifest|5be8320d458f3e5a3d25f3e48ac31ccb085efd41c4669f34d90d389faae7839d|
|Cut predictions|cd1223b1f58e6d1bd902c3b65000c66b34c80fa6b772fddfd52a8251df43518a|


## External innovations

The [innovation test](WITNESS_TEST.md) binds four new panels, including a planar cross section of a 3-D instability. The digest covers both checkpoints of the frozen and newly fitted readers and all analytical controls before the answer transfer.

|Object|SHA-256|
|---|---|
|Witness manifest|97964f06ee33e5ccb08113a56f943ff9f45645a99c83a0005fb1c480a7a8d33c|
|Witness predictions|320756df8551256e3be0ce10d8ccf3bd39608f715dbec41614d030e7b4653afb|


## Measurement order

The [two-action experiment](FORK_TEST.md) fixes all decisions from the common packet before the optional packets become available. Predictions and responses are still separate.

|Object|SHA-256|
|---|---|
|Fork manifest|30a9787b3d7b98f9fde25a81e9379640f671fb702e9ab92878c0d9e5f43d22ae|
|Fork orders|15b990b4712020e610bad3d23aff0dee4d47a7ceaa30ab943c2c789fce176dd0|


## Purchased readings

The second [two-action](FORK_TEST.md) commitment links every reader prediction for the two alternatives to the order digest above. Only the action previously chosen counts for each policy. The held answers are still withheld.

|Object|SHA-256|
|---|---|
|Fork orders|15b990b4712020e610bad3d23aff0dee4d47a7ceaa30ab943c2c789fce176dd0|
|Fork predictions|bd2b7f817eed338189b46f4a3d44d3841c9855fefd57c47bdb1ab1915dccebbd|


## Separating means from spatial contrasts

This [extension](CENTER_TEST.md) fixes the predictions of 70 readers on three new cohorts. It covers both budgets, eight paired seeds for every learned method, and all six analytical controls. The answers are still withheld.

|Object|SHA-256|
|---|---|
|Center manifest|ddfd6884dec260468799d110940d8f8e03ae3329ea4386b2855ecb1a133c6fa9|
|Center predictions|93520e291e66a7f4825afa1c0f5296201d332bf14877f1e8c1e63e6c9a25a225|


## Exterior gradient scales

The [gradient scale test](SCALE_TEST.md) locks forecasts from all 78 methods on five panels. The initial-array audit in [the run notes](SCALE_RUN.md) precludes a clean five-panel claim. The digest was recorded before answer transfer.

|Object|SHA-256|
|---|---|
|Scale manifest|953dafddd437d1c05a7f7edca0affab0e4c7acd66e31fdba3d47f7e6c753e03a|
|Scale predictions|93fa8c299802242a4d03c3cfee0707685543e5a73ebb77c77c627889dac40917|


## Exterior observation decisions

The [APERTURE extension](APERTURE_HOLDOUT.md) uses only 27 readings for the decision. The following hashes commit to pilot-only choices and risk forecasts from all policies before reader access to the remaining 48 measurements. Retain all 583 records. The Thermal panel has only 50 distinct starts among 175 records, of which 60 match previous starts. This disqualifies a clean five-panel replication. No repeated response block was detected. The four other panels have no detected collisions against the available manifests. Keep a four-panel sensitivity analysis, always beside the full test.

|Object|SHA-256|
|---|---|
|Split|a70a03703fceda91998925f78f1adaa2ec1d57e489a3babf20ffabc52620f1c6|
|Pilots|a9c612f3d0c1ee2b77d2301f685a609d026d31612c0933e4da7d9f5d2895c959|
|256 fit costs|104df78ecf235721818a90d8b16d56a757f0d847fe9d25fee4876b8d3b43b10d|
|Orders|ebcdf44bee9ba1a5f7c7427d3791502385d045e141dc7749217fea48a072f9a1|

Compare Both to every other policy, six constants, a source optimum per gap, twelve posterior covariance rules, and exact uniform and frequency-matched assignment. Count every decision rule with Chord. Compare Chord against the other 15 learned readers, six stationary kernels, Trace, TraceJ0 and six reference predictors at the same measured positions. All comparisons use the last native increment. Retain the complete comparison including numerically weak methods.


## Exterior reconstruction commitment

All 1,350 arrays passed shape, finiteness and file-digest checks before opening the scoring phase. The 16 learned readers use eight seeds and two budgets. Another 14 deterministic comparisons use the same purchases on all five panels. Each of the 14 is evaluated once and paired with the appropriate paid locations in each seed. Trace and TraceJ0 use the actual integer time lags and the most recent increment. All methods operate on grid indices. A comparison of fixed and adaptive measurements uses the same Chord weights.

|Object|SHA-256|
|---|---|
|APERTURE predictions|485cee5f1d832c0c556c450ff5bc1159ecac20894c71f4d6623f68195a2e880f|


## Frontier trajectory commitment

The [reservation](FRONTIER_TEST.md) in f7a444f precedes field retrieval. The 508 records have distinct starting arrays, IDs and seven-frame hashes or controlled-trace hashes. No direct match was found against available prior manifests, including APERTURE. The scan compared 5,626 prior initial hashes and 4,038 prior record and block identifiers. Use of new rows from familiar files and families does not establish transfer to unseen equations. On the two mesh checks the maximum increment discrepancies were 0.0000352 and 0.006357. All 13,956 windows are retained. Only the initial 27 scalar values and geometry are eligible at the decision step. The next 48 remain unavailable to the decision maker.

| Object | SHA-256 |
| --- | --- |
| Frontier partition | 8a9b2f31b32bfa80c6075281d5686c7300b472fd2c41fcf3eaa2e3e073440dae |
| Pilot manifest | c6773ef17f48f45270eb6d4dbec5aa3c7b9ea80a4f274acaf2822304c0665134 |


## Frontier action commitment

All eight training seeds now have both reader and decision checkpoints. Eleven learned rules, six fixed rules, one aggregate source rule and twelve covariance rules have frozen assignments. Uniform and frequency-matched values will be integrated analytically, and hindsight is diagnostic. Before releasing any 48-value options, the SHA-256 of the complete action ledger is `00d6654a8f720ddac9303bf6bc7f947b86f20bd7e4a6d5ed9fc3e622dea9dbf6`.


## Frontier prediction commitment

All 1,990 arrays across the 24 learned readers, 14 deterministic alternatives and five cohorts passed the integrity checks. Forecasts are conditional on a single packet per action. Before reading the held increments, the SHA-256 of the complete prediction ledger is `06b040759770f734d0856625225eb4a32454791d748348342dc05f28b6ee4cce`.
