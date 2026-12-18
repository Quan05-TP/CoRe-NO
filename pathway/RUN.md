# Replay the tables or run a fresh experiment

Use the repository root. The aggregate tables, per-trajectory errors, performance measurements and ledger hashes are versioned. The large training data, checkpoints and prediction arrays remain on the experiment volume.

```bash
python -B -m pathway.verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s pathway -t . -p 'test_*.py'
```

## Data preparation

The full pipeline uses the Python/NumPy/PyTorch stack of [H6](../candidate/RUN.md), h5py and requests. It requires eleven prior ledger directories, the matching exported development arrays, the H6 paired sample archive and the original checkpoint directories latent3/models, signed4/models, candidate6/models, candidate6/paired, candidate6/post, scope7/mixed, scope7/real and scope7/local. Keep latent5/public available for verifying earlier archives against their actual arrays. Replace upper-case placeholders with paths. If regenerating on a new environment, archive compression can change. Use the stored development archives and verify identical arrays and hashes. The historical checkpoints require their original archive pins.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
b=path8
mkdir "$b"
python -Bu -m pathway.panel8 IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4 H5 H6 H7 RAW "$b/queries"
python -Bu -m pathway.external MAZE_RAW MAZE_PUBLIC
cp MAZE_PUBLIC/Maze.test.npz "$b/queries/"
mkdir "$b/public"
cp scope7/public/*.{train,val}.npz scope7/public/manifest.json "$b/public/"
cp scope7/pairs.npz "$b/"
python -Bu -m pathway.infer "$b" cpu
```

The trainer reads only source train/val entries from the older manifest and never opens the older test inputs. The inference directory contains new unlabeled H8 and Maze inputs and matching development arrays. Each worker normalizes its queries independently. Use 4+4 GPUs with identical working directories and a shared volume. On the first node set OFFSET=0 and on the second set OFFSET=4. Allocate exactly one GPU per seed. Timing caps give variable step counts between runs.

```bash
set -eu
: "${OFFSET:?set OFFSET to 0 or 4}"
for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g bash pathway/worker.sh path8 "$((OFFSET+g))" &
    pids[$g]=$!
done
for pid in "${pids[@]}"; do wait "$pid"; done
```

After all workers complete, record the prediction seal independently before giving the scorer the raw labeled files. Start from a fresh report directory for each replay.

```bash
b=path8
pin=$(python -B -m pathway.score "$b")
echo "$pin"
mkdir "$b/labels"
cp RAW/*.test.npz RAW/*.source.json MAZE_RAW/Maze.{test.npz,source.json} "$b/labels/"
python -Bu -m pathway.score "$b" "$b/report" "$pin"
python -Bu -m pathway.attribution "$b" "$b/report/diagnostics.csv" "$pin"
```

Use the current candidate/stats.py when scoring. Maze uses the same trajectory resampling as Acoustic. Compare replay CSVs byte for byte when scoring an existing seal. Multiplying training fits by the number of test tasks would count the Acoustic fold twice. Maze reuses these weights. The timers in compute.csv cover one synchronized forward call over either 64 trajectories or 128 for the combined Acoustic and Maze query. Fresh methods receive a warm-up. This is a training-time matched design with separate inference measurements.

The model-matched sanity checks can be regenerated with `python -B -m pathway.known`. Recreating sealed predictions requires the original mounted archives. Training with a time limit produces a different step count from run to run. In this experiment the scoring environment used a separate copy of the updated candidate package on the compute volume. The per-file code inventory in audit.json covers the modules staged on that volume, with stats.py pinned separately.

The five core CSVs have hashes in audit.json. The auxiliary diagnostics.csv is a separate post-seal calculation. Compare it independently between scoring jobs. Run `python -B -m pathway.spacing` to reproduce the hypothetical sampling study. With Matplotlib available, run `python -B -m pathway.plot` from the repository root to render the depth profile from the published errors.csv.
