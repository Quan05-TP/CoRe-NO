# Operations record for the frozen H132 test

The protocol, predictors and decision rules were locked at `ffadc934bc510f242b8c79d535ae0853b5db024b`. Independent public observations were first processed for prediction at 15:33 UTC on December 31. The SHA-256 decision and inventory checks ran first. The old H106 scoring answers are outside this new run.

Two worker hosts acquired concurrent file locks for a common job. The write-once archive did not permit a different JSON timing record to replace an existing record. Several workers exited on their first conflicting entry. At 15:42 UTC, before the state fits started, the scheduler changed to atomic directory claims with a second verification before publication. The prior dispatch source was kept. Only the exited worker lanes were restarted. No model definition, data reader, measurement or scoring decision changed. The separate artifact digests and accounting of repeated work are checked independently. Elapsed stage sums cover successfully published artifacts, not the first failed attempts.

The [scheduler](dispatch132.py) on the cluster has SHA-256 `b64fe7ef8c1c833b9fce54a7bb4629719df2a7455bf93560f4e00400e86d90ab` in LF form. The forecast lock will reference the original algorithm commit. New selection and forecast commitments will be appended before scoring.

## Source selection

At 15:56 UTC December 31 the H118 selector returned SHA-256 `731cdea77baec35382445f01d32deb46277ae55145c06ff30a5ca01cf2de20f9` for selected118a/weights.json. All 864 validation rows, file hashes for source inventory, paired rows, cache and frozen anchor were checked. The eight distinct training, validation, sampling, slot and seed tuples agree exactly with H117. No H118/H130 public forecasts existed when these hashes were compared. The [fixed protocol](PROTOCOL132.md) is unchanged.

## Decision selection

At 16:01 UTC December 31 the H130 fit and verification returned SHA-256 `93b965d3d2558ca5ea9d1708b101fde498b5f55bcb9fd7af63817f44c130719a` for adapt130a/weights.json. All 432 weights agree with the locked ledger. For each seed all 54 paths agree in parameter count (11,349), targets, scales, sampling probabilities, minibatch order, step size (.0027), batch size (192), updates (384) and exposed examples. The only gradient panels are the nine listed in the protocol. There were zero full or new public files at this verification. The H118 release follows [d22c89a](https://github.com/Quan05-TP/CoRe-NO/commit/d22c89aa48d89c6422f93cf13d63d72ba3b8d9bf).

## Forecast commitment before scoring

The [sealer](seal132.py) verified all ten records of 142 files apiece. At 16:16 UTC on December 31 the independently re-read SHA-256 of pred110a/lock132.json is

`83380fdf52562c3800553db061b29ecbae465a7d9d9b4662acf2869831f32ffa`

This binds 1,420 files, 617 outputs, three clocks, eight replicates and all observations. The policy release followed [9f732dc](https://github.com/Quan05-TP/CoRe-NO/commit/9f732dca0a8f44fee61d936af48efc4656a4aa29). No new public answers were used in the forecast process. The separate H135 diagnostic reuses only the opened synthetic H92 pairs and previously sealed state fits. An initial variable name conflict in that replay was repaired without changing any public forecast.
