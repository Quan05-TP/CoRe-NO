# H359 · Two precommitted WaveBench evaluations

[Data provenance](RESERVE346.md) · [Training in the known media](RECORD354.md) · [Held-medium plan](RECORD358.md) · [Training receipt](probes358/sealed.json) · [Scores on included media](probes358/dev.csv) · [Held-medium predictions](probes359/predictions.csv) · [Scoring code](score360.py)

The predeclared candidates are **Adaptive** with known medium and **Joint** with an unseen medium. They face 13 and 16 alternatives respectively, including independent controls. The two studies share questions and must not be compared as if they provided independent sources. H359 uses a different bank trained without the target medium for each fold. Validation labels from both included media are used for early stopping. Each result on a test source uses a fixed decoder. The source-medium controls include ridge inversion of the average operator, selecting the source operator with the smallest relative sensor residual, the unweighted mean of the two reconstructions, cosine nearest neighbor, direct kernel ridge averaged over the two source media, pooled linear ridge and zero. For the inverse and direct regressions, respectively choose one relative ridge value on the two directed validation transfers within the included pair. The pooled ridge uses the same value as the averaged direct ridge, with leading eigenvalue estimated by 40 power iterations.

On the included training media, Bank had lower validation error than Joint in all six comparisons. The candidates above stay fixed. Evaluation of the unobserved medium within each fold is deferred until after the receipts and scoring code have been committed.

## Lock before opening targets

|Scope|Fitted weights|Prediction arrays over 550 queries|Receipt SHA-256|
|---|---:|---:|---|
|Known|160|480|7bdac3fa89eb41f7b66960344e8c32e7f9edc187f818e8d2fd45576b51366cf7|
|Held|480|480|21680fe751c8afac646ed32d8ef078e644153b6703f77c899cdc2456031eee04|

The predictions and training inputs were hashed on the supercomputer. The files in the repository contain aggregate diagnostics and digests, with numerical waveforms, labels, weights and predictions remaining on that machine. H359 reproduced every recorded validation mean exactly at the recorded precision. The maximum relative discrepancy between single-record and batched inference on the first sample was 0.00104849. This check covers the first record, without claiming bitwise reproducibility for every input.

## Analysis

For each split use the mean of relative source norm errors averaged over independent training seeds and report the ratio of sums separately. Use 500 line sources for the primary task and 50 digit sources for a separate shift. No pooling across the shift. The macro average weights media equally. The per-medium comparator can be different for each medium, while the overall strongest fixed method must keep one name across the three. Also show the more stringent average of three different winners and the best learned and best classical subsets separately.

Use 10,000 paired source and training-seed bootstrap draws. One source occupies one block across all media and methods. Recompute competitors inside each draw, and separately examine uncertainty from fixed seeds or fixed sources. Gains are rival error minus candidate error. Report 95% percentile intervals and a conservative sensitivity interval using quantiles .025/16 and 1-.025/16 for the 16 primary line-source contrasts including all three media and their average. The 16 digit contrasts are a separate descriptive family. Ranking noise and bootstrap uncertainty for only eight seeds remain limitations. In addition to the strongest comparison report all fixed contrasts, including equal-backbone controls. All gain directions are fixed before scoring. No test-time candidate change.

Check resize-retained and nullspace errors on the 128×128 stored image, block errors on first and last 64 rows, and the error in the 64×64 downsampled target. All components are normalized by the full stored-image norm. The last 64 rows correspond to the farther half of the nominal source support, not an equal-time-of-flight partition. The retained component can still be weakly measured by the actual wave experiment. Use the independently checked identity of squared norm splits for every prediction. Report achieved optimization time, updates, validation, initialization, parameter counts and inference separately. Reused preprocessing and the time spent fitting the classical alternatives prevent interpreting this as identical end-to-end compute.

The unpaired calibration pilot H363 has a separate contract involving independent target-medium records and a specific solver. It has no access to the arrays to be scored here and no bearing on the choice of estimator.
