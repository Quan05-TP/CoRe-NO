# Running Census on two four-GPU nodes

[Protocol](CENSUS.md) · [Method](CENSUS_METHOD.md) · [Audit](CENSUS_AUDIT.md) · [Supplement](CENSUS_CONTROLS.md) · [Driver](run_census.py)

## Inputs and roles

Use one new directory on a shared Linux volume. Install the repository on the Python path with PyTorch (CUDA), NumPy, SciPy, h5py and requests. One process sees one A800. One additional CPU process on each node reads pinned public byte ranges in the curation phase. Reconstruct every entry in the [inventory](census_data.py). Report network failures and keep the original row assignments. Check available storage and quotas before running. Never stage field data, hidden outcomes or weights on the SSH controller.

For a historical audit, set HISTORY to an existing dossier with the following directories. These records are needed for the same eligible split. A new installation with no earlier ledger cannot certify independence from prior work.

| Subdirectory | Contents |
| --- | --- |
| previous | Initial hashes and H53 source proofs read by [prior_hashes](overlap.py) and [history](horizon_split.py) |
| split53a and split54a | [APERTURE](report/apertureheld/proof/) and [Frontier](report/frontier/proof/) manifests and panel source ledgers, with the digests checked by [lineage](lineage.py) |
| public | H11 inventory and H11/H12 selections as in the repository's observatory directory |
| private | Archived H15 initial hashes for Acoustic, MoreWave and Maze. No credential is needed in the source tree. |

Set RUN to the same empty absolute path on both machines and RANK to 0 on the first and 1 on the second. Use the repository root. Invoke each line once on **each** node. The two calls for one phase run concurrently. Rank 0 waits for rank 1 at the end of the phase. Keep the logs and verify the indicated SHA-256 digest independently before entering it for the next phase. The driver does not retrieve permissions, create servers, publish commits or cross a release boundary on its own.

```sh
python -Bu -m unittest reach53.test_census reach53.test_census_spatial reach53.test_census_run
python -Bu -m reach53.run_census curate "$RUN" "$RANK" --history "$HISTORY"
# Record and publish split55a/manifest.json, its eligibility and the simulation resolution checks.
python -Bu -m reach53.run_census orders "$RUN" "$RANK" --split "$SPLIT"
# Publish orders55a/locked.json and costs.csv before releasing extra55a.
python -Bu -m reach53.run_census predict "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK"
# Publish fore55a/sealed.json before releasing answer55a.
python -Bu -m reach53.run_census score "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK" --seal "$SEAL"
# Supplementary spatial controls use the original purchases and a separate prediction receipt.
python -Bu -m reach53.run_census controls "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK"
# Publish matrix55a/supplement.json and budget.csv.
python -Bu -m reach53.run_census extended "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK" --seal "$SEAL" --supplement "$SECOND"
```

A curator can expose only the current phase's allowed files to each role. The application checks hashes. It does not isolate accounts. The study used one team, and the same filesystem held the separated inputs. This is an internal commitment. The command driver consolidates the individual jobs used in production. It runs the supplemental phase separately for convenience. In production some supplementary fits overlapped with primary processing **on other devices** or ran while waiting for commitments. The initial four graph fits hit an absent output directory at checkpoint writing. They produced no usable weights. The four lanes restarted from their original seed and full budget after creating the missing directory.

## Verification and artifacts

Append `--dry-run` to any stage to print every command without creating run files. Use `--devices 0,1,2,3` for physical indices visible to the node, or explicit permitted alternatives. Use a new directory for a new run. The driver refuses to append to a completed stage. For an interrupted run inspect logged causes and custody first. The underlying job modules can resume verified source and model snapshots. No step permits substituting a failed case with an easier one.

The two fitting budgets are paired checkpoints on one parameter path. No model receives alternative purchases at prediction. Forecasting evaluates all six possibilities as independent inputs in batches for the purpose of paired scoring. Only the action committed for a given pilot is deployed. Inference and training costs are different. Check budget tables for actual checkpoint times, realized update counts and trial time. Exact wall-clock checkpoints and file digests will normally differ across launches.

Read `brief55a/decision.json` and the eight `risk55a/*/ledger.json` files. Validation of all final tables, including optional audits and the supplement, can run without model libraries. The verifier copies only final CSVs, metadata and provenance, and rejects differing existing files. Replace the names below with the actual published SHA-256 values.

```sh
python -Bu -m reach53.publish_census "$RUN" "$DEST" "$DECISION" --audit "$SPAN" --effects "$EFFECTS" --extended "$SECOND"
```

The primary verdict depends only on the main commitments. The extra comparisons are descriptive. Never reuse the released labels for model selection and subsequently present the same split as a fresh test.
