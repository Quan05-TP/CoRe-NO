# Frozen HX and LDC center appendix

This appendix does not modify the Atlas leaderboard. It evaluates a later design on the same two target populations. Since these targets also occur in Atlas, subsequent comparisons to Atlas are exploratory. All methods here receive the same 16 exterior-labelled references per draw and the target driver and center coordinates. They receive no target observations. Atlas uses different training and compute budgets. The two primary predictors are system-specific.

The original plan was prepared outside the checkout at `../outputs/response/hxldc/frozen_addendum/plan.json`. Its public SHA-256 is `bb15ace8168d308ab57f1b43a5799096f8e8d63541e85d7f9ddbdbef9e6df2f6`. The original preparation consumed only HX and LDC training arrays and provenance metadata. For provenance, the validation and test file digests were copied from metadata. No validation or test arrays were opened. The model code, legacy controls, and Atlas manifest verifier are pinned. The recorded runtime is Python 3.12.3, NumPy 1.26.4, SciPy 1.13.1 and threadpoolctl 3.5.0.

## Restoring the exact source bytes

The archived run used CRLF in `atlas/__init__.py` and CRLF except for the final LF in `atlas/run.py`. The plan hashes bytes. In a disposable checkout whose line endings differ, run these commands before preparing the plan. The replay directory stays separate from any live schedule.

~~~sh
python -B recovery/materialize.py clean-snapshot
cp clean-snapshot/src_stable/atlas/__init__.py clean-snapshot/src_stable/atlas/run.py atlas/
~~~

## Protocol

- Seeds 13, 29, 47, 71 and 101 draw 16 training objects without replacement, with all 40 HX or 42 LDC exterior positions. The 310 HX and 988 LDC targets are evaluated at 627 and 841 center positions respectively. These counts come from the compilation metadata.
- HX uses `no_mode`. The controls are `annulus`, `point`, `end_stretch_point_wall`, `matched` and `adaptive`.
- LDC uses `lag_auto_pair`. The controls are `lag_auto_fixed3`, `lag_stretch`, `lag_stretch_inner`, `lag_auto_smooth`, `end_auto_pair`, `lag_auto_uniform`, `object_bounded` and `adaptive`. On all five training panels, the inferred powers are [0, 0, 1]. The method is identical there to the fixed third-channel prior. The two-sided reference layout also makes `lag_stretch_inner` and `lag_auto_smooth` equivalent. Equality is checked before reporting. Neither tie is evidence of a learned improvement.
- Each fitting call uses one CPU thread. The model order is deterministically shuffled within a seed. Fit and predict again for every batch of up to 16 target objects. Report summed CPU and wall time, excluding I/O and scoring. The common 320 optimization steps do not make the candidate sets, FLOPs, memory or runtimes identical.
- Generate all predictions before decoding either target solution array. The metric standardizes each channel by its full training SD, floors the divisor at 1e-7, then takes RMSE over locations and channels for each object. Report individual channels in source order, plus the overall equal-object mean. A positive gain is 100 times one minus primary mean divided by control mean. Intervals use 10,000 crossed paired bootstrap draws of seeds and objects, with no correction for multiple comparisons. The five reference draws provide limited independent evidence. No winner is selected from the results.

## Execution

Run from the repository root. Synthetic tests need no private data or remote connection.

~~~sh
python -B -m unittest fieldcv.test_center_confirm
~~~

Preparation is already complete for the original study. The command for a fresh reproduction is shown below. DATA contains the HX and LDC folders. Preparation refuses a pre-existing output directory. The code rebuilds the same bytes before scoring and requires the independent digest published above.

~~~sh
python -B -m fieldcv.center_confirm prepare --root DATA
~~~

The gate expects the compact `run_gg` export containing lock.json, freeze.json, done/ and scored/ and the full audit.json from a completed `atlas.mechanism_review` run. A filename inventory is insufficient. For all 1,321 training receipts the local check reproduces parent selection and frozen metadata, including common-step exposure paths. The 925 fit rows must have exactly matching score-receipt IDs with valid digest strings. Verification of the underlying score CSV hashes, row counts and panels relies on the original remote audit. The compact export lacks these CSVs and the audit is not a signed certificate. The local gate cannot independently authenticate a modified bundle. Retain the remote archive.

After the completed formal audit, use the one-shot scoring command with at least 2 GiB of free scratch space at the output location.

~~~sh
python -B -m fieldcv.center_confirm score --root DATA --atlas-run run_gg --audit review/audit.json --plan-sha256 bb15ace8168d308ab57f1b43a5799096f8e8d63541e85d7f9ddbdbef9e6df2f6
~~~

After verification, the runner creates started.json by exclusive creation **before** opening the remaining splits. Its presence consumes the attempt even if the process fails later. The guard is local to the frozen output directory. It cannot prevent deliberate copies or deletion. The working directory must remain intact. Only outputs with complete.json count. The compressed error arrays have axes [model, seed, original target object, metric]. Models follow the order in the plan with the primary first. Metric zero is the overall RMSE, followed by each normalized channel RMSE. The report stores losses and prediction digests without copying target fields or model predictions to the permanent output.
