# Path replication on two nodes

[Data](PATH.md) · [Methods](PATH_METHOD.md) · [Diagnostics](PATH_AUDIT.md) · [Runner](run_path.py)

Use a completed [Census run](CENSUS_RUN.md), including the four spatial controls. Preserve the old directories. The root requires the training banks, earlier trained readers, their logs and manifests. Check that the APERTURE, Frontier and Census source proofs are present as split53a, split54a and split55a in that root. Use the published source receipts with the exact registered hashes. A personal rerun of timing-dependent models will normally give different model hashes. The public repository carries code and receipts. Hidden fields, private audit history and fitted weights stay on the compute volume. A site without historical ledgers can test the code, but cannot reproduce the full overlap certificate without obtaining those records.

Use two Linux servers with four A800s per rank. RUN is the absolute shared root, HISTORY is the same dossier as for Census, RANK is 0 or 1. Use distinct processes from the repository root. Run each stage once on each node, in parallel with the same stage on the other. Use the same pins on both. The scripts refuse to overwrite a phase log. Use --dry-run to see the commands for a phase.

```sh
python -Bu -m unittest reach53.test_path reach53.test_path_audit reach53.test_path_run
python -Bu -m reach53.run_path curate "$RUN" "$RANK" --history "$HISTORY"
# Confirm eligibility and publish split56a/manifest.json before opening pilots.
python -Bu -m reach53.run_path orders "$RUN" "$RANK" --split "$SPLIT"
# Verify and publish orders56a/locked.json and costs.csv.
python -Bu -m reach53.run_path predict "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK"
# Verify and publish fore56a/sealed.json before opening any answer.
python -Bu -m reach53.run_path score "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK" --seal "$SEAL"
```

The deployed run used the same tasks with separate launch commands, allowing CPU retrieval to overlap GPU work and each GPU to start policy fitting after its corresponding reader. Tests and dry runs were executed on both hosts. Eight seeds times eight new readers give 64 new fits. Each budget has its own frozen reconstruction on which to generate policy targets. Each of 24 policies is trained once per budget per seed, giving 384 fits. With the 288 older fits, the order ledger has 736 entries. Only a single budget checkpoint per reader per seed is used in a given comparison. For each panel there are 44 trained readers times 16 checkpoints plus 14 analytic references. All six purchases are evaluated independently within each file. The seal covers 2,872 files. No target information may enter a model or the pilot policy.

After the last phase, verify the digests for brief56a/decision.json, span56a/summary.json and effects56a/audit.json and supply them in this order.

```sh
python -Bu -m reach53.publish_path "$RUN" "$DEST" "$DECISION" --audit "$SPAN" --effects "$EFFECTS"
```

The verifier checks the two training budgets, every results ledger, all links between the three commitments, source receipts and optional analyses. It does not recompute the numerical results from raw fields. To recompute the risks one needs both predictions and held-out answers on the compute volume.
