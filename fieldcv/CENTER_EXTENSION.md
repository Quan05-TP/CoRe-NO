# Second center study

Before the Atlas test barrier opened, we froze a second study with digest `b43e29d8cb122d65bbc62a836ccd55689a1ece25c5b0e763bc452d20a3f59c11`. The original 15-arm appendix remains unchanged. All comparisons in this extension are secondary, including the new neural baselines. The two systems reuse the original geometry and the Atlas target objects. This study cannot independently validate a claim of transfer to an unseen geometry or to other equations.

## Information and endpoints

Each draw keeps exactly the 16 reference objects and corresponding exterior values specified in [the first appendix](CENTER_CONFIRM.md). There are no measurements from the target. The shared predictor receives no task identifier. It selects temporal and spatial features from the reference data. HX head recovery and the LDC quadratic model are separate specialists. HX uses the entire query cloud to infer an internal gap. This assumption can break if the same query points are submitted separately. All arms have access to the queries, although pointwise decoders cannot use their joint geometry. The HX mirror control gets the identical inferred gap and velocity correction.

The shared arm is compared with adaptive kernels, both previous specialists and all neural models. The focal specialist comparisons are HX head versus mirror and LDC quadratic versus lag_auto_pair. Retain the independent draws of 16 references and equal weight per target. Use 10,000 paired resamples of the five reference draws and the objects, reporting unadjusted descriptive intervals. An interval concerns this fixed mesh. A minimum over test errors is descriptive.

## Training with 16 references

The eight neural models are FNO, CNO, DeepONet, GINO, Transolver, GlobalGaussian, QPE and NoCompression. They use the frozen Atlas implementations. The two endpoints are exactly 2,000 optimizer updates and 90 seconds of synchronized training with final-step overshoot recorded. Each gets batches of eight and the same seeded reference stream within each task. Use AdamW with peak learning rate 0.0003, 5% warmup, cosine decay, gradient clipping at one, no validation and no model selection. The original per-model losses remain in use. NoCompression removes both compression and the distortion penalty. Parameter counts, FLOPs, training time and inference time can differ. Each reference draw owns one GPU. Each task has 16 neural combinations across the two endpoints. The study produces 160 models.

The first launch rejected a potentially valid negative continuous-density loss. Its outputs were excluded in full. The second launch uses a finite-loss check and independent output directories for all jobs. Inspect the policy and all 160 receipts before accepting a score. Both CPU predictors and neural predictors use scaling from their own reference data for fitting. The full training standard deviations enter the final error metric only.

Use the Linux shared directory in [the recovery instructions](../recovery/README.md). Place the new scripts outside the pinned source packages and supply the first appendix's locked plan as `center_plan.json`. Run the check once. Assign each seed in 13, 29, 47, 71 and 101 to one available GPU using a separate worker invocation. Set UNTIL to a Unix time before which the worker may use its device. Freeze on the coordinator when all five workers have finished.

~~~sh
export PYTHONPATH="$PWD/src_gg"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -B center16b_code/center_gpu.py check
CUDA_VISIBLE_DEVICES="$GPU" python -B -u center16b_code/center_gpu.py fit --seed "$SEED" --until "$UNTIL"
python -B center16b_code/center_gpu.py freeze
~~~

## Local evaluation

Start with the locked first plan. On a fresh reproduction use the seal command once before scoring either appendix. The output paths are separate. The local check rebuilds both plans without opening any target arrays. Use the same Atlas freeze, matching receipts and successful independent audit for both evaluations.

~~~sh
python -B -m fieldcv.center_extension seal --root "$ROOT"
HASH=b43e29d8cb122d65bbc62a836ccd55689a1ece25c5b0e763bc452d20a3f59c11
python -B -m fieldcv.center_extension check --root "$ROOT" --sha256 "$HASH"
python -B -m fieldcv.center_extension score --root "$ROOT" --sha256 "$HASH" --atlas-run run_gg --audit review/audit.json
~~~

## Development history

For LDC, the first 96 objects of the 636-object development view were used to test the local geometry and driver model. Its second version adds two trapezoidal memory windows, a local quadratic core, an estimated center displacement and fourth angular harmonics for the nonnegative amplitude. During development a terminal-only ablation extrapolated to negative mean speeds on two objects in one draw. The revised run projects predicted amplitudes onto the nonnegative domain when all reference values are nonnegative and reruns all draws.

On the other 540 development objects, the mean error was 0.02973, versus 0.05486 for lag_auto_pair across 20 draws of 16 references. All 20 draw averages improved. Forcing history, the amplitude constraint and the fourth-order shape each helped in ablation. These objects have appeared in previous development work. Only the locked test protocol can establish the performance on test objects.

~~~sh
python -B -m fieldcv.cavity_audit --root "$ROOT" --out "$OUT/cavity"
python -B -m fieldcv.hx_swirl_run --root "$ROOT" --out "$OUT/swirl/audit"
python -B -m fieldcv.hx_swirl_report --root "$ROOT" --out "$OUT/swirl"
python -B -m fieldcv.shared_center_run --root "$ROOT" --out "$OUT/shared"
python -B -m fieldcv.shared_center_report --root "$ROOT" --out "$OUT/shared"
python -B -m fieldcv.shared_center_report --root "$ROOT" --out "$OUT/shared" --timing
python -B -m fieldcv.shared_center_adaptive --root "$ROOT" --out "$OUT/shared"
~~~

## Stronger kernel control and final merge

After the 12 development panels showed that adaptive regression could close the LDC gap with the same priors, we added three separate controls before Atlas scoring. The comparison of interest is the shared predictor versus history_inner_lift. The latter uses the lag feature, inner weighting and inferred radial powers with a 60-candidate adaptive regressor. History_stretch_inner uses the same driver and weighting with the stretch bank alone. These controls have a separate lock and do not change either earlier plan. Their SHA-256 is `9ffc5136377213f0355450b7392ef6bc8903bf4810add4c55454dcde749fd905`.

On a fresh checkout, seal these controls after the first two plans and before either scoring run. The GPU scoring command runs separately at the shared Linux root once the 160 additional checkpoints are frozen and the entire Atlas archive has passed review. It validates the archive, hashes each prediction before decoding labels and writes the full ordered loss arrays and a manifest. Bring both files in `center16b/score` to the reporting machine. The local merge checks group identity, seed order, receipt hashes, the two GPU budgets and the formal audit digest.

~~~sh
python -B -m fieldcv.center_control seal --root "$ROOT"
HASH=9ffc5136377213f0355450b7392ef6bc8903bf4810add4c55454dcde749fd905
python -B -m fieldcv.center_control score --root "$ROOT" --sha256 "$HASH" --atlas-run run_gg --audit review/audit.json
CUDA_VISIBLE_DEVICES="$GPU" python -B -u center16b_code/center_gpu_score.py --out center16b
python -B -m fieldcv.center_compare --gpu center16b/score --out combined
~~~
