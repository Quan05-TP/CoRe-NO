# Origin two-node repeat

Run from a [Path](PATH_RUN.md) directory with prior source proofs, training banks, checksummed snapshots, full logs and the original history dossier. Use a fresh copy of that run directory on the shared Linux volume and the pinned source manifests in [Path](report/path/proof/) and [Census](report/census/proof/). The simulations and predictions stay there. Keep RANK set to 0 and 1 respectively on the two machines and point both at the same RUN and HISTORY. Four A800s are used per node. Set PYTHONPATH to the repository root. Run each line concurrently on both ranks. The driver uses the same underlying tasks as the run, with explicit pauses between data releases.

```sh
python -Bu -m unittest reach53.test_origin reach53.test_origin_audit reach53.test_origin_run
python -Bu -m reach53.run_origin curate "$RUN" "$RANK" --history "$HISTORY"
# Publish the verified split57a/manifest.json and the required simulation refinements.
python -Bu -m reach53.run_origin orders "$RUN" "$RANK" --split "$SPLIT"
# Publish orders57a/locked.json and costs.csv.
python -Bu -m reach53.run_origin predict "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK"
# Publish fore57a/sealed.json before scoring.
python -Bu -m reach53.run_origin score "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK" --seal "$SEAL"
```

The live run trained 8 new readers per seed while waiting for the split audit and other fits. It used the same synthetic bank as all 44 stored readers. A preliminary test imported the previous cohort configuration, found 58 instead of 66 methods and stopped before policy fitting. Correcting the test import allowed all checks to run against the intended configuration. Initial byte-range reads for some Plume examples failed temporarily. Automatic retries completed all 313 records without a change to the population.

The linked training ledger should contain 416 reader fits and 512 policy fits. The forecast ledger should contain 3,384 files, four panels times 52 readers at 16 checkpoints each plus 14 analytic references per panel. Each file includes only independent single-purchase predictions. The runner checks all control frequencies per draw and reports the two unpooled budgets. In addition to the main result, use the post-seal summaries in span57a and effects57a to diagnose the stopped responses and the value of matching acquisitions to cases.

Use the SHA-256 digests of brief57a/decision.json, span57a/summary.json and effects57a/audit.json to validate a release.

```sh
python -Bu -m reach53.publish_origin "$RUN" "$DEST" "$DECISION" --audit "$SPAN" --effects "$EFFECTS"
```

This verifies small outputs without loading test fields. Earlier private records are necessary for the exact overlap audit. Public records alone cannot certify the full historical checks. Passing hash checks does not reproduce wall-clock training paths on different hardware.
