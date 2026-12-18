# Reproducing the H6 experiment

Run from the repository root. The small published result tables can be checked without private training files. Python, NumPy, PyTorch, h5py, requests and the repository modules are needed for the test suite.

```bash
python -B -m candidate.verify
python -B -m candidate.summarize
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -B -m unittest discover -s candidate -t . -p 'test_*.py'
```

## Full run with the existing experiment archives

These commands require the original nine raw ledgers and their development splits, historical model files in latent3/models and signed4/models, and the matching older development export in latent5/public. Those large files are on the experiment volume. They are excluded from Git. A new run requires a fresh directory. Training caps in CUDA seconds imply variable step counts on replay. Replaying scoring from the identical sealed predictions on a second node gave byte-identical tables.

Prepare raw labels separately from the workers. Replace the uppercase placeholders with archive paths. Keep the H6 manifest intact when adding the two external inputs.

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
b=candidate6
mkdir "$b"
python -Bu -m candidate.fresh IDENT CHRONOS LEGACY EVOLVE H1 H2 H3 H4 H5 RAW "$b/public"
python -Bu -m candidate.gray GRAY_RAW GRAY_PUBLIC
python -Bu -m candidate.active ACTIVE_RAW ACTIVE_PUBLIC
cp GRAY_PUBLIC/Gray.test.npz ACTIVE_PUBLIC/Active.test.npz "$b/public/"
python -Bu -m candidate.synthetic "$b/pairs.npz"
python -Bu -m candidate.query "$b" cpu
```

Run the following once per node with OFFSET=0 on one four-GPU node and OFFSET=4 on the other. Both nodes share the same working directory. Each worker receives a different seed and GPU. Training receipts permit restart with matching inputs. Prediction files deliberately refuse overwrite. The recorded run launched the stages sequentially per slot and added the posterior study after the source validation finding. The worker script reproduces that order.

```bash
set -eu
: "${OFFSET:?set OFFSET to 0 or 4}"
for g in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=$g bash candidate/worker.sh candidate6 "$((OFFSET+g))" &
    pids[$g]=$!
done
for pid in "${pids[@]}"; do wait "$pid"; done
```

After both nodes finish, record the pin externally, then expose the raw labels to the scoring process. For this run the pin is `393e2fdfb4a7c7e1ae7c36cf826358a807ce6c3148b595ef982d1a07bf43667e`. The CPU queries used the earlier query driver, before the neural receipt comparison was extended to verify identical arrays across archives. The CPU path did not change.

```bash
b=candidate6
pin=$(python -B -m candidate.score "$b")
echo "$pin"
mkdir "$b/labels"
cp RAW/*.test.npz RAW/*.source.json GRAY_RAW/Gray.{test.npz,source.json} ACTIVE_RAW/Active.{test.npz,source.json} "$b/labels/"
python -Bu -m candidate.score "$b" "$b/report" "$pin"
python -Bu -m candidate.swap "$b" "$pin"
```

For the post-score convex bounds run one command per GPU, using the same mapping of seed 0 through 7 to local device 0 through 3.

```bash
CUDA_VISIBLE_DEVICES=$g python -Bu -m candidate.hull "$b" "$pin" "$((OFFSET+g))"
```

On completion, combine the diagnostics by retaining one header and all rows in seed order.

```bash
head -n 1 "$b/hull0.csv" > "$b/hull.csv"
for i in {0..7}; do tail -n +2 "$b/hull$i.csv" >> "$b/hull.csv"; done
```

For a new run use a separate results folder with the five report CSVs, audit.json, sealed.json, swap.csv and hull.csv. Call `verify(path)` from candidate.verify and set `candidate.summarize.ROOT` to that folder before calling `decomposition()`. The primary audit file covers the five report tables. The later hull and swap diagnostics are explicitly post hoc.
