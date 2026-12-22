# H14 · What can 75 exterior measurements recover?

[中文实测与局限](RESULTS_ZH.md) · [Locked protocol](PROTOCOL.md) · [Paired comparisons](results/contrasts.csv) · [Post-score replay](replay/summary.csv)

This run targets signed future change inside a completely unobserved square.
Two held-family experiments test the same code on different physics. Each
target is trained on only the opposite family. No test-set tuning or
query-batch conditioning is performed. No stable primary win was observed.

## Verify the published evidence

Run in the repository root with PyTorch and NumPy. The data builders also use
requests and h5py. Use a clean checkout with the recorded LF line endings.
The public tables retain per-case errors, no original fields or checkpoints.

~~~bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
pin=56d7b71571b20b6b401c622bb6d1b00f1e4761ab11d6ab34cbc2d43822be29a8
python -Bm unittest discover -s observatory/h14 -t .
python -Bm observatory.h14.verify observatory/h14/results "$pin"
python -Bm observatory.h14.check_replay
~~~

The first replay verifies code hashes, budgets, sample identities, and the
paired and grouped analysis from per-trajectory errors. The second verifies
the retrospective utility curves from mean errors over seeds and cross-checks
the observed actions. Both exclude re-training and input reconstruction.

## Reproduce from archives

Use a new directory for each run. The curator keeps the archives and labels
separate from the GPU processes. The Well data are used under CC BY 4.0.
[Acoustics](acoustic.py) and [convection](convection.py) specify the exact
public sources and custom splits. Optional caches are described in each file.
Do not submit the original pin to a newly trained run.

~~~bash
python -Bu -m observatory.h14.acoustic DEST/acoustic
python -Bu -m observatory.h14.acoustic DEST/acoustic --initial-only
python -Bu -m observatory.h14.convection DEST/convection --initial
python -Bm observatory.h14.stage DEST RUN
for t in Acoustic RB; do python -Bm observatory.h14.prepare RUN "$t"; done
~~~

Use two Linux workers with four GPUs each, a shared RUN folder, flock and
CUDA graph support. Assign OFFSET=0 to one worker and OFFSET=4 to the other.
Barrier after each parallel stage. Preparation can start with --development
on the staging command while the test data download. In that case rerun
staging without the flag before deciding. Preserve the source caches.

~~~bash
# Both workers, one invocation per worker
bash observatory/h14/run.sh RUN train "$OFFSET"
# Once all eight training processes finish, coordinator only
for t in Acoustic RB; do python -Bm observatory.h14.decision RUN "$t"; done
# Both workers
bash observatory/h14/run.sh RUN infer "$OFFSET"
# After all eight inference workers finish, coordinator only
python -Bm observatory.h14.seal RUN
~~~

Save the printed digest independently as PIN. Verify the training and input
inventory before the curator releases any response. Only then copy
DEST/acoustic/labels/test.npz, DEST/convection/labels/test.npz and
DEST/convection/initial.json to RUN/labels/Acoustic.npz, RUN/labels/RB.npz
and RUN/labels/initial.json respectively. The last file is only for inference
of grouped confidence intervals. The exploratory replay must follow scoring.

~~~bash
python -Bm observatory.h14.score RUN REPORT "$PIN"
python -Bm observatory.h14.verify REPORT "$PIN"
python -Bm observatory.h14.replay RUN REPORT "$PIN" POSTHOC
~~~

Do not pool post-hoc choices with official comparisons. Exact timed update
counts can vary. Original setup, storage transfer and preprocessing durations
were not completely instrumented. The released receipts distinguish accepted
CUDA updates, wall time per network, decision setup, batched network inference
and calibration. Shared computation is amortized. Total cost is not matched.
