# Replay the tables or run a fresh experiment

Use the repository root. The aggregate tables, per-trajectory errors, performance measurements and ledger hashes are versioned. The large training data, checkpoints and prediction arrays remain on the experiment volume.

```bash
python -B -m subspace.verify
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s subspace -t . -p 'test_*.py'
```

## Data preparation

The full pipeline uses the Python/NumPy/PyTorch stack of [H6](../candidate/RUN.md), h5py and requests. It requires ten prior ledger directories, the matching exported development arrays, the H6 paired sample archive and the original checkpoint directories latent3/models, signed4/models, candidate6/models, candidate6/paired and candidate6/post. Keep latent5/public available for verifying earlier archives against their actual arrays. Replace upper-case placeholders with paths. If regenerating on a new environment, archive compression can change. Use the stored development archives and verify identical arrays and hashes. The historical checkpoints require their original archive pins.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
b=scope7
mkdir "$b"
python -Bu -m subspace.panel7 IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4 H5 H6 RAW "$b/queries"
python -Bu -m subspace.external SHEAR_RAW SHEAR_PUBLIC
cp SHEAR_PUBLIC/Shear.test.npz "$b/queries/"
mkdir "$b/public"
cp candidate6/public/*.{train,val}.npz candidate6/public/manifest.json "$b/public/"
cp candidate6/pairs.npz "$b/"
python -Bu -m subspace.predict "$b" cpu
```

The trainer reads only source train/val entries from the older manifest and never opens the older test inputs. The inference directory contains new unlabeled H7 and Shear inputs and matching development arrays. Each worker normalizes its queries independently. Use 4+4 GPUs with identical working directories and a shared volume. On the first node set OFFSET=0 and on the second set OFFSET=4. Allocate exactly one GPU per seed. Timing caps give variable step counts between runs.

```bash
set -eu
: "${OFFSET:?set OFFSET to 0 or 4}"
for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g bash subspace/worker.sh scope7 "$((OFFSET+g))" &
    pids[$g]=$!
done
for pid in "${pids[@]}"; do wait "$pid"; done
```

After all workers complete, record the prediction seal independently before giving the scorer the raw labeled files. Start from a fresh report directory for each replay. H7 adds condition-level resampling for Shear to candidate/stats.py. The actual machines used a separate copy for this step so the previous H6 environment remained intact.

```bash
b=scope7
pin=$(python -B -m subspace.score "$b")
echo "$pin"
mkdir "$b/labels"
cp RAW/*.test.npz RAW/*.source.json SHEAR_RAW/Shear.{test.npz,source.json} "$b/labels/"
python -Bu -m subspace.score "$b" "$b/report" "$pin"
python -Bu -m subspace.transfer "$b" "$b/report/transfer.csv" "$pin"
```

The five core report CSVs are covered by the score audit. The separate transfer diagnostic is exploratory. Reported inference latency uses one synchronized batch per trained checkpoint, with one warm-up for the newly trained methods. It is not a calibrated latency benchmark. The scoring ledger contains three source folds only. Shear reuses the RB-excluded models and is not counted as additional training.
