# Reproducing the HX and LDC center reconstruction experiments

**Development evidence only.** These CPU experiments examine reconstruction of the unobserved center of a heat exchanger (HX) or a lid-driven cavity (LDC). They do not produce a formal test score. The HX primary model failed on the dense center. The promising HX result came from selecting an ablation after inspecting development results. In LDC, automatic channel selection exactly tied a fixed third-channel rule.

## Inputs and environment

Run the shell commands from `research423`, the directory containing `fieldcv`. The tested environment used Python 3.12.3, NumPy 1.26.4 and SciPy 1.13.1. No GPU is required. Set `ROOT` to a prepared data directory and `OUT` to a fresh output path. The runners create their own subdirectories and use exclusive file creation. Choose a new output path for each replay.

| System | Sparse reference data | Group and driver check | Dense development labels |
|---|---|---|---|
| HX | `HX/train.npz` | `HX/val.npz` | `HXN/val.npz` |
| LDC | `LDC/train.npz` | `LDC/val.npz` | `LDN/val.npz` |

The six paths are relative to `ROOT`. The sparse and dense validation views must agree on group IDs and external inputs. Reference objects and validation objects must be disjoint. Use the original arrays, group order and coordinate grids. The dense development labels are for scoring and diagnostics only.

```sh
set -eu
ROOT="./zero423-data"
OUT="./runs/center-dev-01"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1
python -B -m unittest fieldcv.test_hxldc_center fieldcv.test_hxldc_operator \
  fieldcv.test_hx_deficit fieldcv.test_ldc_profile
```

The 19 synthetic tests include checks for target leakage, support exclusion, legacy baseline equivalence and a counterexample to the LDC spatial assumption. Use the same shell for the commands below.

## Shared scoring protocol

Each panel fits to 16 reference objects. A target contributes its external inputs and query coordinates, with **zero measurements of its own internal field**. The center is the square defined by `max(abs(q - 0.5)) <= sqrt(0.2)/2` in normalized coordinates. No reference location lies in this square. Full-center scoring uses 627 HX nodes or 841 LDC nodes.

- **Full** uses all exterior sites, 40 for HX and 42 for LDC.
- **Fixed** keeps the same half of the exterior sites for each reference object.
- **Complement** alternates the two halves across reference objects at the same label count per object.
- **Half-domain challenge** restricts references to one side, then subsamples within that side. HX uses a fixed subset and LDC uses complementary subsets. Each panel scores 128 predetermined center nodes on the opposite side. The direction changes across panels.

For each target, divide the prediction error in each output channel by that channel's standard deviation on the sparse training set. Take the square root of the mean squared standardized error across nodes and channels. Average these object errors equally within each panel, then average the panels equally. Lower scores are better. Gains are `100 * (1 - mean(candidate) / mean(control))`. Positive values favor the candidate.

The paired development intervals use 10,000 bootstrap draws, resampling reference panels and target objects separately with replacement and preserving pairings across methods. The HX training-only simulation resamples panels alone because its evaluation objects vary by panel. These descriptive intervals do not account for repeated development use, shared geometry, model selection or multiple comparisons. A win count across panels compares object averages. A win count across objects compares panel averages.

## 1. Reproduce the original center audit

Within each system, sort validation groups by the SHA-256 digest of `dense_v1|` followed by the string form of the group ID. The first 96 objects form the main panel. Positions 97–154 form the separate half-domain challenge. Each condition uses 12 reference draws. Preserve the directory names below so the summary can join the runs.

```sh
for T in HX LDC
do
  python -B -m fieldcv.hxldc_center --task "$T" --root "$ROOT" --out "$OUT/center_$T"
  python -B -m fieldcv.hxldc_challenge --task "$T" --root "$ROOT" --out "$OUT/challenge_$T"
  python -B -m fieldcv.hxldc_center_controls --task "$T" --root "$ROOT" --out "$OUT/check_$T"
done
python -B -m fieldcv.hxldc_center_summary --root "$ROOT" --out "$OUT"
python -B -m fieldcv.hxldc_center_summary --root "$ROOT" --out "$OUT" --with-extra
python -B -m fieldcv.hxldc_center_range --root "$ROOT" --out "$OUT/center_range.csv"
```

Check `center_summary.csv` for the original comparisons and `center_extended.csv` for additional historical controls. The designated model `end_fold_point_wall` scored **1.7177 HX** and **0.3028 LDC** with full exterior coverage. The matched anisotropic stretch model `end_stretch_point_wall` scored **1.5823** and **0.2435** respectively. Both have 60 candidates per channel and 320 optimization steps. The early audit timed the geometry ablations together, so its time entries cannot establish equal cost for separate methods. The label-range bounds in `center_range.csv` use validation truth for diagnosis only.

## 2. HX pressure-mode experiment

```sh
python -B -m fieldcv.hx_experiment --root "$ROOT" --out "$OUT/hx_next/outer" --phases outer
python -B -m fieldcv.hx_experiment --root "$ROOT" --out "$OUT/hx_next/audit" --phases center challenge
python -B -m fieldcv.hx_report --root "$ROOT" --out "$OUT/hx_next"
```

The training-only simulation hides the innermost 4, 8 or 12 exterior probes. Four panels each use 16 training objects for fitting and a separate 16 for scoring. The three masks overlap. The dense audit reuses the 96 main and 58 challenge objects from section 1 with new reference draws. See `hx_next/paired.csv` for both gain columns and `hx_next/geometry.csv` for the candidate weights and spatial amplification diagnostics.

| HX layout | Primary `annulus` | Ablation `no_mode` | Stretch | `matched` | `adaptive` |
|---|---:|---:|---:|---:|---:|
| Full | 1.9508 | 1.4782 | 1.5823 | 1.5938 | 1.6177 |
| Fixed | 1.9130 | 1.6305 | 1.7716 | 1.6681 | 1.7728 |
| Complement | 1.9473 | 1.4795 | 1.5839 | 1.5904 | 1.8750 |
| Half-domain | 1.8806 | 1.6079 | 1.9175 | 1.6879 | 1.8715 |

The predeclared primary `annulus` won all three training-mask comparisons and lost to `matched` on every dense layout. Its local pressure modes can amplify inside the unobserved region. The prelisted ablation `no_mode` retains the low-order pressure background and the velocity predictors. **Its selection as the preferred HX candidate was post hoc.** Its gains over `matched` were 7.25% on full coverage and 6.97% on complementary coverage. Fixed coverage gave 2.26% with a 95% interval of [−0.98%, 6.09%]. Half-domain coverage gave 4.74% [−6.17%, 13.70%]. Only two distinct fixed masks occurred across the 12 panels. Further independent validation is necessary.

The primary, pointwise ablation and stretch control use 60 candidate slots per channel and 320 steps. Removing the pressure mode leaves only two distinct pressure predictions in those slots. Other controls use different computations. The shared 60-second single-thread cap per method and panel does not imply equal operation counts. Full-coverage mean times were 0.829 s for `no_mode`, 0.287 s for stretch, 2.896 s for `matched` and 0.712 s for `adaptive`.

## 3. LDC driver history and spatial extension

```sh
python -B -m fieldcv.ldc_confirm --root "$ROOT" --out "$OUT/ldc_next"
python -B -m fieldcv.ldc_report --root "$ROOT" --out "$OUT/ldc_next"
python -B -m fieldcv.ldc_diagnostic --root "$ROOT" --out "$OUT/ldc_next"
```

Despite the runner name, this is a **development-only replication**. The main comparison was fixed before scoring the remaining 636 LDC validation objects, positions 155–790 under the same hash order. These objects were excluded from the earlier dense center panels. Earlier project work used sparse development views, and all panels share the geometry. The 20 reference seeds run from 41101 through 41120. The designated comparison uses full coverage and `end_stretch`.

| LDC layout | `end_stretch` | `lag_stretch` | Primary `lag_auto_pair` | `lag_auto_fixed3` |
|---|---:|---:|---:|---:|
| Full | 0.2512 | 0.1861 | 0.0519 | 0.0519 |
| Fixed | 0.3536 | 0.2989 | 0.0705 | 0.0705 |
| Complement | 0.2834 | 0.1950 | 0.0722 | 0.0722 |
| Half-domain | 0.3574 | 0.2526 | 0.0854 | 0.0854 |

The model augments the terminal drive with its change over the last 15 steps, emphasizes inner reference sites during calibration and switches to radial smoothing for one-sided coverage. A support-only detector searches for an approximately quadratic relation between channel amplitudes. It divides a selected amplitude by radius before extension and multiplies the prediction by the query radius afterward.

**Automatic selection and fixed channel 3 yielded identical per-object errors on all 80 panels.** The data support the spatial prior on this grid. They provide no observed advantage for learning the channel identity. An amplitude law across objects cannot establish a zero at the spatial center. Spatially constant positive fields of amplitudes `a` and `a²` satisfy the same law while violating the imposed zero. The test suite reproduces this failure. Also, pure radial smoothing scored 0.0684 on fixed coverage, slightly better than the primary's 0.0705. The paired interval included zero. The locked primary was retained.

Read `ldc_next/scores.csv` by **object count**. The 11 main arms use all 636 objects, 60 candidates and 320 optimization steps per panel, with two 160-step fits for the split ablation. The older `adaptive` and `response` controls run on the first 64 objects for memory reasons. Compare those scores only with the primary's 64-object row. Its channel and timing fields are blank because it was sliced from the full run. Median full-coverage times for the 636-object primary and history-stretch control were 0.116 s and 0.118 s. Timings vary by machine.

The files `orders.csv`, `half.csv` and `counterexamples.csv` record channel selections, directional errors and unfavorable paired examples. The adjacent-driver pairs in `pairs.csv` are post hoc diagnostics. The training-only regressions in `diagnostic.json` use the full reference pool to describe signal structure. Each fitted reconstruction still uses only its sampled panel.

## Replay checks

Keep each run's plan, source and input hashes, raw `rows.jsonl` and completion marker together. Run the matching summary against the same source revision and data files. A failure to verify a run or a missing completion marker warrants investigation before quoting scores. Elapsed times are included in raw records, so a fresh replay can change file digests even when predictions agree. Report HX and LDC separately. Their different mechanisms, development reuse and shared grids do not establish cross-system transfer.
