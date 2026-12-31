# H171–H173 · Test transfer to a new public source

[Acquisition choice and attribution](RESERVE170.md) · [Data audit](survey170/census.csv) · [Overlap](survey170/overlap.csv) · [Cross-family identities](survey170/shared.csv) · [Geometry](short170.py) · [Original method and tests](PROTOCOL168.md)

## Freeze

This specification follows acquisition, observation extraction and the launch of the previously frozen control workflow. No target has been used for comparison or development. We leave the primary H168_Restore168 unchanged despite its failure to beat all alternatives on H169. No tuning, selection, recalibration or gradient steps on this release are permitted. This is a shift of source and temporal cadence. It is not a claim of four previously unknown equation families. The periodic grid and its size are shared design priors.

Use every one of the 800 scalar recordings, two overlapping requests each, and both original spatial gaps. The [original metadata](prepare170.py) gives 200 distinct initial field fingerprints and seeds in each family, with no shared seeds, IDs or initial fields across families. The 356 exact input comparisons yielded no duplicate packet. These checks do not demonstrate statistical independence. The 12 shards mix official splits. Report point estimates on the 120 upstream test records and by regime separately. Do not use those labels to select a design. Do not combine H169 and H173 in one mean.

The only temporal change allowed in the H168 solver maps the five three-frame windows to end at indices 2, 4, 6, 8, 10. There are 3,916 distinct history entries and 75 distinct request entries. Collapse the 144 repeated history values in the normal equations. Use history through frame 8 to predict the entries at 9 and 10. Four-window initialization uses only that prefix. Use the common integer clock support from 11 to 18 inclusive, reflecting the wrong-age control inside that support. The true request ends, 13 and 14, are unavailable at inference. Preserve the H168 weights, 60 hypotheses, regularizers, 12 plus 4 search iterations, clipping, phase and update tests, hard threshold, and fallback.

Each control has the same raw observations in the old order including duplicates. The legacy temporal encoders remain frozen at the older cadence. This compares transfer of the deployed algorithms. It does not test retraining every competing architecture with the new timestamps. The 20 solver-matched alternatives have the same temporal treatment, incumbent histories, generator, gate and correction as the primary. Report source update and source time tracks separately. Prediction cost is measured by stage. These tracks do not match every method in total training plus inference FLOPs.

## Scoring

Seal all 128 original prediction files, eight shared law fits and all 128 added prediction files with metadata before scoring. Validate every prediction checksum and its relationship with the history digest. Reconstruct all gated choices, including the 20 lifted readers. Cross-check scores with an orthonormal basis for spatial contrasts.

Use the original centered last increment at distance 14 under the source time budget as the primary outcome. Sum per-request spatial RMS error and divide by the sum of target spatial RMS for each panel, then give each panel equal weight. Lower is better. Retain levels as the common level prediction for the full objective. The secondary outcomes include the closer gap, separate fixed update count, full error, use and harm, and clock diagnostics.

Resample the 67, 67 and 66 whole recordings separately within each regime and panel, carrying both requests, every prediction and its denominator together. Pair the eight source replica draws across panels, resampling these independently of the recordings. Use 10,000 paired replicates with seed 17217373. Recompute the minimum among eligible competitors in each replicate. Report marginal percentile intervals for the common algorithm and the mean of per-panel minima. Use tails .025/4 for the four panel tests and .025/6 for six original mechanism tests. Exclude the primary from its own competitors. Any undefined ratio makes a positive decision ineligible. A stable overall win requires strictly positive lower limits for both aggregate comparisons and all four panels against all alternatives. A mechanism claim requires all six predeclared tests. Report explicitly the comparison with the 341 old controls, solver-matched alternatives and the effect of a zero fallback. A tie after rejecting a correction is not a success.

Inventory SHA-256 `67d4056dbddf7a99e1a350df8d0d28775ed449d7990c5b25908b0d4f9d4493ae`. Summary archive SHA-256 `c51cb44ef15f376274aa9ad193372b2e6dccd736babb2fc7e9fd1c7784169dc4`.

Control seal SHA-256 `2ba43d6a03477ad5ee8393b58ac231b443d3248a3a29f9c2f51555349124a823`. Summary archive SHA-256 `e4180795e4df497ab9560cd787235684d32243d0a3cc4241a0e876648d8ec0d8`.
