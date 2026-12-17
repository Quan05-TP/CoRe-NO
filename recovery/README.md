# Replaying the Atlas numerical recovery

The recovery applies to a settled, pre-freeze Atlas run whose only missing rows are GlobalGaussian fits with a nonfinite gradient norm. It preserves the original run. It checks the locked data, source inventory, runtime, receipts, dependencies and weights. A new directory receives the verified unaffected fits. Both affected panels restart from tuning. The recovered run repeats 16 jobs across Lake and held-out flow and carries 1,305 other receipts. It imports no optimizer state and no scores. It must pass the original global freeze before any scoring.

The original Atlas code comes from revision `70dd0d7b9f45b4a4c97b568aec7c60bd2b2d295c`. The deployed inventory has 35 Python files and one matrix. The archive contains several mixed or CRLF line endings. The materializer restores the exact deployed bytes from a checkout and checks each digest. It places the two-host launcher and audit outside both pinned packages. The launcher alternates hosts when assigning the first eight lanes. The shared manifest, training limits and validation selection rules are unchanged.

```sh
python -B recovery/materialize.py new-replay
cd new-replay
export PYTHONPATH="$PWD/src_gg"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
```

On the same Linux shared file system, provide the original locked inputs in `data`, the complete settled directory `run_stable` and its original `dual` bridge. Keep their lock files. Use an independent replay directory and the original compatible runtime on two nodes with four A800s each. Run once on the coordinator.

```sh
python -B atlas_recover_advice.py inspect
python -B atlas_recover_advice.py migrate
```

The training change is limited to GlobalGaussian gradient clipping outside the exposure track. A finite norm takes the original path. If the norm overflows, recompute it in FP64. If gradient entries are nonfinite, replay the identical batch with a private FP64 model before updating any parameters. The fallback records the exact row, step and action. Invalid parameters or a failed replay stop that job. Review any pre-existing skipped batches in carried receipts separately.

On the worker, use the same directory and environment exports.

```sh
python -B -u bridge_gg.py worker --bridge dual_gg --root data --out run_gg --lanes-per-gpu 5
```

On the coordinator, run the scheduler and the independent review.

```sh
python -B -u bridge_gg.py resume --bridge dual_gg -- --root data --out run_gg --lanes-per-gpu 5 --poll-seconds 1
python -B mechanism_review.py --run run_gg --out review
```

Inspect `run_gg/report/issues.txt`, `review/audit.json`, `review/contrasts.csv` and `review/paired_seeds.csv`. A complete run has 1,321 training receipts including 396 tuning jobs, with 925 fitted checkpoints to score. Record any difference in device sharing, effective update count or numerical fallback. Matching wall-clock limits alone cannot establish equal FLOPs. Retain the full migration and host logs privately for review.
