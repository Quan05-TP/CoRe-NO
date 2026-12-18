# Replay the tables or run a fresh experiment

Use the repository root. The aggregate tables, per-trajectory errors, performance measurements and ledger hashes are versioned. The large training data, checkpoints and prediction arrays remain on the experiment volume.

```bash
python -B -m transit.verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s transit -t . -p 'test_*.py'
```

## Data preparation

The full pipeline uses the Python/NumPy/PyTorch stack of [H6](../candidate/RUN.md), h5py and requests. It requires twelve prior ledger directories, the matching exported development arrays, the H6 paired sample archive and the original checkpoint directories latent3/models, signed4/models, candidate6/models, candidate6/paired, candidate6/post, scope7/mixed, scope7/real, scope7/local, path8/mixed, path8/real and path8/hybrid. Keep latent5/public available for verifying earlier archives against their actual arrays. Replace upper-case placeholders with paths. If regenerating on a new environment, archive compression can change. Use the stored development archives and verify identical arrays and hashes. The historical checkpoints require their original archive pins.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
b=transit9
mkdir "$b"
python -Bu -m transit.panel9 IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4 H5 H6 H7 H8 RAW "$b/queries"
python -Bu -m transit.external MAZE_RAW MAZE_PUBLIC
cp MAZE_PUBLIC/Maze.test.npz "$b/queries/"
mkdir "$b/public"
cp path8/public/*.{train,val}.npz path8/public/manifest.json "$b/public/"
cp path8/pairs.npz "$b/"
python -Bu -m transit.infer "$b" cpu
```

The trainer reads only source train/val entries from the older manifest and never opens the older test inputs. The inference directory contains new unlabeled H9 and Maze inputs and matching development arrays. Each worker normalizes its queries independently. Use 4+4 GPUs with identical working directories and a shared volume. On the first node set OFFSET=0 and on the second set OFFSET=4. Allocate exactly one GPU per seed. Timing caps give variable step counts between runs.

```bash
set -eu
: "${OFFSET:?set OFFSET to 0 or 4}"
for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g bash transit/worker.sh transit9 "$((OFFSET+g))" &
    pids[$g]=$!
done
for pid in "${pids[@]}"; do wait "$pid"; done
```

After all workers complete, record the prediction seal independently before giving the scorer the raw labeled files. Start from a fresh report directory for each replay.

```bash
b=transit9
pin=$(python -B -m transit.score "$b")
echo "$pin"
mkdir "$b/labels"
cp RAW/*.test.npz RAW/*.source.json MAZE_RAW/Maze.{test.npz,source.json} "$b/labels/"
python -Bu -m transit.score "$b" "$b/report" "$pin"
python -Bu -m transit.attribution "$b" "$b/report/diagnostics.csv" "$pin"
python -Bu -m transit.paired "$b" "$b/report/paired.csv" "$pin"
python -Bu -m transit.trained "$b" "$b/report/trained.csv"
python -Bu -m transit.positive "$b" "$b/report/positive.csv"
python -Bu -m transit.link "$b/report" "$b/report/link.csv"
```

Use the updated candidate/stats.py when scoring. The H9 scorer uses the trajectory resampling of Acoustic for Maze. The two acoustic panels use the same checkpoints, so the ledger only counts three training folds. Compare new report directories byte for byte on the same frozen output. The original scoring environment used a separate copy of the updated candidate package on the shared volume. audit.json enumerates Python modules present in the staged directory plus the stats hash. The core report hashes cover six CSVs. The remaining auxiliary tables are separate, including two CPU checks that use no test labels and can run as soon as the checkpoints exist.

The model-specific CLI entry points in worker.sh are important. Run the relay and inverse modules directly. The first module transit.train defaults to the spectral engine. Reported latency uses one synchronized forward pass over 64 trajectories or 128 for the combined acoustic panels, with a warm-up for the new methods. This does not measure end-to-end cost.

The archived array names, timestamp selections, dataset versions and file hashes are summarized in [windows.json](windows.json). Regenerating a submission from scratch depends on obtaining the earlier inventories and checkpoints. Training uses time limits and will vary across repetitions. The small results verifier and unit tests above can run without access to the compute volume.
