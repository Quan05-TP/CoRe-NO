# Reproducing H68 on two four-GPU hosts

Use a fresh, shared Linux run directory and a fixed checkout. Use the [H65 sources and dependencies](RUN65.md), [H67 inherited models](RUN67.md), and the verified H67 reader directory reader67a. Use the same eight source seeds, draw orders and action records. A reader trained from a different synthetic generator is ineligible. Timed fits on different hardware can have different update counts. Use both checkpoints.

All archive retrieval, extraction, training, inference, analysis, timing, and generation of the small public tables take place on the cluster. Only summaries and hash commitments leave the run directory. Read the archive creators' [terms and provenance](RESERVE68.md) before retrieval. Run from the checkout with a writable shared RUN and an independently assigned RANK of 0 or 1. Use a common POSIX volume with file locking and hard links, one training process per GPU and no other GPU jobs.

~~~bash
export SRC="$PWD"
export PYTHONPATH="$SRC"
export RUN=/path/to/shared/reproduction
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
bash -n "$SRC/infer60/run68.sh"
bash "$SRC/infer60/run68.sh" "$RUN" 0 checks
~~~

Commands with 0 as the rank run once. Commands with RANK run on both hosts. Independently, the data custodian stages all inputs on the cluster using requests, NumPy, h5py and pyarrow. It reads only the fixed archive formats in [vault68](vault68.py). The optional [bulk reader](bulk68.py) can fetch the untouched end of the Cavity queue while the ordinary range reader works from the beginning. The latter verifies the complete archive manifest. The extractor writes disjoint pilot, optional, historical and answer files. Do not give answer files to estimators. This is a procedural commitment with hash checks, not an access-control service.

~~~bash
for panel in Dispersive Shock Cavity; do
    python -Bu -m infer60.vault68 "$RUN" "$panel"
done
bash "$SRC/infer60/run68.sh" "$RUN" 0 inputs
sha256sum "$RUN/split68a/manifest.json"
~~~

The checked-in [ledger](ledger68.py) binds this manifest. If serialization differs on a fresh reproduction, stop to compare all provenance, extraction parameters and decoded payloads. Record a new digest for the independent reproduction before any inference. Do not change the published reference keys. [Contract](CONTRACT68.md) and [commitments](COMMITMENTS.md).

## Two-host execution

The source-only fit is independent of the new target archives and can start before the input seal. Only start queue after that seal. It prepares CPU historical comparators concurrently with training, waits for the current slot's policy fit and all required CPU comparators, then computes purchase decisions. Launch the following from each host and wait for all eight decisions on the shared filesystem.

~~~bash
bash "$SRC/infer60/run68.sh" "$RUN" "$RANK" fit &
source_fit=$!
bash "$SRC/infer60/run68.sh" "$RUN" "$RANK" queue &
support_and_order=$!
wait "$source_fit"
wait "$support_and_order"
~~~

For serial launch use support and then train on both hosts in that order, with a successful input seal. Use only one of these schedules. Completed logs can be reused. Check locks, model receipts and output hashes before moving aside an incomplete log of a failed, inactive lane. Never overwrite a sealed payload.

~~~bash
bash "$SRC/infer60/run68.sh" "$RUN" 0 lock
~~~

Publish the printed purchase SHA-256. After the publication, predict on both hosts. Predictions are potential outcomes for each admissible layout independently. Only the layout selected for a given policy is used for its score.

~~~bash
bash "$SRC/infer60/run68.sh" "$RUN" "$RANK" predict "$PURCHASE_SHA256"
# After both hosts finish
bash "$SRC/infer60/run68.sh" "$RUN" 0 seal "$PURCHASE_SHA256"
~~~

Publish the printed prediction SHA-256 before opening the evaluation answers. Then run the following.

~~~bash
bash "$SRC/infer60/run68.sh" "$RUN" "$RANK" score "$PREDICTION_SHA256"
# After all reductions, independent audits and bootstrap tasks finish
bash "$SRC/infer60/run68.sh" "$RUN" 0 report "$PREDICTION_SHA256"
~~~

The report lists relative losses per panel, equal-panel means, paired bootstrap intervals, sensitivity to the parameter sweep, individual deletions, the two clocks and gates, and the CPU comparison audit. The independently priced [packet and history experiments](CONTRACT68.md) have separate rankings. The decision grid includes frequency controls. Per-query hindsight has no deployable rank. The prediction hashes must match the scorer. The permanent archive includes the complete summary table manifest. No raw trajectory, internal truth array or model checkpoint belongs in the public archive.

## Separate analyses

* [Serving time](LATENCY68.md) runs after other GPU work has ended.
* [Reader and selector decomposition](SWAP68.md) follows scoring. Run `python -Bu -m infer60.swap68 "$RUN" H68 "$PREDICTION_SHA256" "$SLOT"` once per slot 0 through 7. Pass collect in place of the slot only after all eight finish. The H67 retrospective uses H67 and its own seal.
* [Measurements and identifiability](PLACEMENT68.md) and [finite-history decision risk](FINITE68.md) use only integer geometry. They do not need either archive seal or any field observations. Run in order.

~~~bash
for part in placement68 norm_gap68 finite68 tradeoff68; do
    python -Bu -m "infer60.$part" "$RUN/sensors68a"
done
~~~

The geometry archive contains the first three results. The supplemental tradeoff archive tests whether a shared minimizer exists at the minimum price for full identification. It is separate from the ranked comparisons.
