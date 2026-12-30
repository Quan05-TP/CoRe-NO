# Reproducing H65

The prospective experiment retains the source and manifest lineage in [RUN](RUN.md) and [FLOW_RUN](FLOW_RUN.md). Only the synthetic H53/H60 banks and H62/H63 split manifests are prerequisites. No target-system weights are used. The synthetic directories used here are aperture53a/source, forge53a, medium55a, src55a and source60a. An independent rerun can create those from the earlier scripts. All numerical operations run on the shared Linux cluster. Use Python 3.10 and the package versions in RUN. Use a fresh run directory for an independent reproduction, with an immutable link to each prerequisite directory. Bash commands containing RANK run once on each of two four-A800 hosts concurrently. Commands with literal 0 use only rank zero. The shell entry points use a common POSIX volume, file locks, atomic hard links, Python assertions and at most one timed task per GPU.

## 1. Data, model and source-only checks

Set RUN to the shared work directory and set RANK to 0 or 1 as appropriate. Run from the repository root. The release identifies the prior transfer manifest and the H65 manifest by SHA-256. If a fresh extraction yields different hashes, verify archive contents, provenance and missing-window counts first. The rebind helper can write a separate source copy for the *new* run if the input lineage is unchanged. It checks each supplied digest against a named file. Rebinding does not authorize substituting different scientific inputs. The original checkout and original commitments remain unchanged.

~~~bash
export RUN=/path/to/shared/reproduction
export SRC="$PWD"
export RANK=0
bash -n "$SRC/infer60/run65.sh"
bash "$SRC/infer60/run65.sh" "$RUN" 0 checks
bash "$SRC/infer60/run65.sh" "$RUN" 0 identity
bash "$SRC/infer60/run65.sh" "$RUN" 0 placement
bash "$SRC/infer60/run65.sh" "$RUN" 0 tracer
# Optional for a different, independently published predecessor manifest
# python -Bu "$SRC/infer60/rebind.py" "$RUN" /new/src0 prior63="$SPLIT63"
# export SRC=/new/src0
bash "$SRC/infer60/run65.sh" "$RUN" "$RANK" input
~~~

Check the input digest printed by lane 0. The range fetches are resumable at the complete stored simulation level. For an interrupted fetch inspect and keep all logs. Confirm no process still owns that lane, retain the failed log under a new name, and rerun the same stage. Completed lanes are skipped. Every simulation is required. In a clean reproduction using a different published split digest, prepare the new source copy before the first pilot.

~~~bash
# Optional for a different, independently published input manifest
# python -Bu "$SRC/infer60/rebind.py" "$RUN" /new/src1 split65="$SPLIT65"
# export SRC=/new/src1
bash "$SRC/infer60/run65.sh" "$RUN" "$RANK" train
~~~

The train stage runs 22 controls, the eight ProfileMedian variants, two sets of source policy fits, and one pilot-only release per GPU. Only the order stage uses target pilots. To keep a separate review between source fitting and the pilot, use fit followed by order instead of train. The original run queued these operations in the same order as each previous stage approached completion. Actual wall-clock checkpoints vary slightly across runs. Check the agreement of batch and source hashes within each paired set. The fixed endpoint keeps 32,768 or 16,384 updates, respectively. A slow run is allowed to continue past the time cap to record that endpoint without changing its earlier frozen checkpoint.

## 2. Two release boundaries

After both hosts complete the order step, write the order lock on one host. Publish this SHA before optional measurements. Provide the published SHA for both predict commands and the seal command. Each slot predicts six separate potential responses with every neural model. The CPU replay does not access labels. Only its group elapsed time is measured for the analytic set.

~~~bash
bash "$SRC/infer60/run65.sh" "$RUN" 0 lock
# Assign LOCK65 from the published order commitment.
bash "$SRC/infer60/run65.sh" "$RUN" "$RANK" predict "$LOCK65"
# After both hosts return
bash "$SRC/infer60/run65.sh" "$RUN" 0 seal "$LOCK65"
~~~

Publish the second digest before outcomes. The score step performs a GPU reduction, CPU reconciliation and cluster inference. No outcomes are needed by the earlier stages. Wait for both hosts to complete before report generation.

~~~bash
# Assign SEAL65 from the published prediction commitment.
bash "$SRC/infer60/run65.sh" "$RUN" "$RANK" score "$SEAL65"
bash "$SRC/infer60/run65.sh" "$RUN" 0 report "$SEAL65"
~~~

The release pack has a per-file manifest and a complete ZIP digest. It contains no model inputs, target arrays, credentials or machine paths. Inspect outcome.json, brief.csv, effects.csv and ranks.csv first. The pairwise bootstrap, per-arm controls, per-seed results, calibration bins, planner frequencies, influence, timing ledger and every audit receipt are provided to make failures as visible as wins. The synthetic pipeline check uses a fresh temporary directory on the cluster, artificial scores and only 17 draws. Its diagnostics are unrelated to the actual transfer results. The conditional advection examples are a separate mechanism test, excluded from the three-panel macro and all transfer claims.

## Separate finite transport test

Run these steps on the cluster. The final command requires all eight lanes to have finished. Omit this supplemental experiment for a pure transfer reproduction.

~~~bash
bash "$SRC/infer60/run65.sh" "$RUN" 0 pathcheck
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -Bu -m infer60.paths65 paths65a "$SLOT" "$RUN"
bash "$SRC/infer60/run65.sh" "$RUN" 0 pathreport
~~~

Use one slot from 0 to 7 per process with the repository on PYTHONPATH. The reported run used these CPU workers. On a free two-host GPU allocation, the middle command can instead be replaced by the paths stage with the appropriate host rank. GPU profiling and linear-system tie-breaking can differ.
