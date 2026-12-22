# H11 · Inferring hidden motion from exterior histories

**[H11 evaluation and diagnostics in Chinese](RESULTS_ZH.md)** · Neither primary test passed.
The [score archive](results/audit.json) includes per-trajectory RMSEs and resampling results.

The scientific question is whether a trajectory-specific model can detect
when it has learned a useful direction of motion at unmeasured sites, and
whether spending some readings on a second acquisition improves that decision.
Read the [locked comparison](PROTOCOL.md), [input and sampling boundary](DATA.md),
[kernel](OPERATOR.md), [station policy](POLICY.md) and [diagnostic results](DIAGNOSIS_ZH.md).

The frozen model learns a conditional spatial covariance in continuous
coordinates. Conditioning that kernel on exterior increments produces an
interior proposal and a final-increment consistency check. The model also
sees an analytic forecast. A separate decision based on the distance to
source histories can reject the entire correction. A risk minimizer for a
finite menu of affine updates does not imply optimal station placement for
the actual reconstruction loss. The [constructed ambiguities](STRESS.md)
and [larger station menu](RESCUE.md) test that distinction directly.

## Reproduce

Use a full checkout with Python, NumPy, PyTorch with CUDA, requests, h5py
and a Linux host with Bash and flock. Run commands at repository root.
Prepare the [export](DATA.md) separately. Only the evaluator has access
to the response directory. Use a fresh shared directory for RUN.
The evaluation command refuses to reuse an existing report directory.

~~~sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest discover -s observatory/h11 -t . -p 'test_*.py'
python -Bu -m observatory.h11.data "$EXPORT" --workers 8
mkdir "$RUN"
cp -r "$EXPORT/source" "$EXPORT/queries" "$EXPORT/selection.json" "$RUN/"
for t in Acoustic RB CFD; do
  python -Bu -m observatory.h11.prepare "$RUN" source "$t" || exit 1
done
for t in Acoustic RB CFD Maze; do
  python -Bu -m observatory.h11.prepare "$RUN" query "$t" || exit 1
done
~~~

Use OFFSET=0 on one four-A800 host and OFFSET=4 on the other.
Wait for successful completion on both hosts at each stage. There
are 192 fits and 32 prediction files. A seed maps to one GPU. Steps
and wall times can vary with hardware load. Only accepted CUDA time
is capped. Validation, cache generation and inference cost extra.

~~~sh
bash observatory/h11/run.sh "$RUN" train "$OFFSET"
# After both training workers finish
bash observatory/h11/run.sh "$RUN" infer "$OFFSET"
# Once on the coordinator after all eight seeds finish inference
python -Bu -m observatory.h11.seal "$RUN"
~~~

Independently record the SHA-256 digest printed above as PIN. Check that
the 468 artifact entries and code hashes match the experiment. Then the
evaluator can release the frozen label directory and score the predictions.

~~~sh
cp -r "$EXPORT/labels" "$RUN/"
for i in 1 2; do
  python -Bu -m observatory.h11.score "$RUN" "$RUN/report$i" "$PIN" || exit 1
done
cmp "$RUN/report1/audit.json" "$RUN/report2/audit.json"
python -B -m observatory.h11.verify "$RUN/report1" --pin "$PIN"
~~~

Full verification needs the original measurements and weights. The final
command can also recompute the resampling statistics from the score archive
alone. It tests the integrity of the recorded errors, not the provenance
of the measurements. Use separate directories for the exploratory H10
and synthetic diagnostics.
