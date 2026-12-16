# Atlas experiments for Query-Preserving Elimination

Can external measurements reveal an interior field when the target object has no interior sensors? Atlas tests this question with sparse interior supervision on **other** objects. Inputs include public geometry and drivers, the requested coordinates, and any revealed external readings. Some systems provide only known drivers. Adding a reading changes the available information, without changing the physical state.

This directory contains an experimental protocol and executable implementations. The [matrix](matrix.csv) defines 1,321 scheduled rows. It records neither completed experiments nor evidence of a performance advantage.

## Method and comparisons

[QPE](qpe.py) pools public features on a binary spatial partition. Four mixture components share latent transitions. Observed sensor histories enter as Gaussian likelihoods. Upward elimination and downward conditioning recover query moments, with mixture probabilities updated by the marginal likelihood. During training, field error and conditional likelihood supervise the prediction. Additional losses compare coarse and fine readouts under virtual evidence and penalize lost query response after projection. For optional sensing, QPE simulates candidate histories and learns a calibration against realized changes in squared error.

The default tree has eight leaves. Each level allocates ranks from 4 to 20, averaging 12, with dense padded 20-dimensional calculations. Rank reduction alone does not imply a speedup. Sensor influence sketches and acquisition estimates are approximate. The dense Gaussian unit test checks elimination for a small specified Gaussian model. It cannot establish accuracy for a physical system.

The nine shared controls are DeepONet, MIMONet, FNO, CNO, GINO, Transolver, TNP, GlobalGaussian and LearnedCondensation. Each task also has dedicated controls. These are adaptations to a common observation interface. See [baseline implementations and numerical checks](baseline_protocol.md) for differences from upstream methods and the [factory](baselines.py) for exact task assignments. Comparisons with native benchmark scores require separate replication.

| Track | Tuning rows | Fits | Nominal slot hours |
| --- | ---: | ---: | ---: |
| Nine tasks trained separately | 306 | 510 | 306 |
| One shared model over six public tasks | 18 | 30 | 108 |
| Four held-out task families | 72 | 120 | 216 |
| Seven QPE ablations on five tasks | 0 | 175 | 87.5 |
| Common training streams on HX, CY and Transport | 0 | 90 | 67.5 |
| Total | 396 | 925 | 785 |

Three configurations use seed 7. Neural learning rates are 0.0001, 0.0003 and 0.001. The lowest validation error selects the configuration, breaking ties alphabetically. The five fit seeds are 13, 29, 47, 71 and 101. Ablation and common-stream rows inherit the parent configuration. Each gradient step samples eight objects with replacement. Validation uses up to 128 evenly indexed cases per training task. The common-stream track scores the latest 500-step milestone reached by all methods for that task and seed, up to 5,000 steps.

Held-out folds remove AR, CY and LDC together, then HX, EL and PO individually. Predictions use 0, 16 or 64 other training objects from the target task. Support examples contribute summary moments and normalization, without updating weights. Zero-context predictions use fixed scales. These folds test transfer between task groups, which may share mathematical structure or a data source.

## Setup and a small diagnostic

Run from the checkout root with Python 3.10 or newer. Keep the sibling `zero423` package. Install a compatible PyTorch build first. The requirements give version ranges. Archive the exact runtime and source revision for each run. Use separate storage outside the checkout for data, diagnostics, and formal outputs.

```sh
python -m pip install -r atlas/requirements.txt
python -m unittest atlas.test_qpe atlas.baseline_tests atlas.test_twins atlas.public_test \
    atlas.test_evaluate atlas.test_report atlas.test_merge atlas.test_lanes

SCRATCH=$(mktemp -d)
python -m atlas.twins --root "$SCRATCH/fixtures" --tasks Darcy --tiny --workers 2
python -m atlas.run --root "$SCRATCH/fixtures" --out "$SCRATCH/smoke" \
    --task Darcy --models QPE FNO --cpu --smoke 3
```

Smoke mode uses a small diagnostic scoring subset and seed 13 after short tuning. Keep its data and receipts separate from formal evaluation.

## Prepare data

Set `WORK` to an absolute, dedicated storage directory and `OLD` to the earlier verified source export with `LDC`, `HX` and `LK` subdirectories. [Data instructions](PUBLIC.md) cover source links, raw acquisition alternatives, split sizes and channels. Obtain the required data permissions independently. The full matrix requires the private retrospective Lake export. Public downloads alone cannot produce it.

```sh
DATA="$WORK/data"
OUT="$WORK/formal"
mkdir -p "$DATA"
python -m atlas.public --root "$DATA" --legacy "$OLD" --tasks LDC HX Lake
python -m atlas.public --root "$DATA" --raw "$WORK/raw" --tasks AR CY EL PO --download --workers 2
python -m atlas.twins --root "$DATA" --workers 4
python -m atlas.run --root "$DATA" --out "$OUT" --check
```

For a low-disk alternative to the AR, CY, EL and PO download command, run the following from the checkout root. The helper writes beneath the working directory of the subprocess. It streams CY and removes verified AR and OLBC raw files from its dedicated `cloud-scratch` directory after conversion. Avoid simultaneous writers to the same task.

```sh
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
(cd "$WORK" && python -u -m atlas.cloud_data AR CY EL PO --workers 4)
```

Each compiled task has a `provenance.json` and per-split samples. Preserve the exact compiled files across hosts. Input and matrix digests are byte-sensitive. Portable training source hashes normalize CRLF to LF. TwinPaths supports a SciPy ADI solver and optional Numba acceleration. Set `ATLAS_ADI_SCIPY=1` before generation to select SciPy explicitly.

## Run, resume and transfer

The full Linux coordinator requires exactly four visible A800 GPUs. After all nine inputs verify, use one command for the fit graph, global checkpoint freeze, scoring and reports. Rerun unchanged in the same output directory to resume. Only resume trusted local optimizer states.

```sh
python -u -m atlas.run --root "$DATA" --out "$OUT"
```

The default is a single training worker per A800. To share each GPU among several fits, supply `--lanes-per-gpu 3` on the initial launch and all resumes. The lock records concurrency and accelerator runtime. Budget CPU RAM for a separate training cache per worker. Choose the count before the run, based on measurements for the largest tasks. The coordinator frees the training caches before scoring with one worker per GPU.

Alternatively, start disjoint task groups on single-GPU Linux hosts before the formal launch. Each line below runs on its own host with one visible GPU and its own data and output directories. Choose the lane count for the available CPU, RAM and GPU memory. The example uses six concurrent fits per GPU.

```sh
python -u -m atlas.lanes --root "$DATA" --out "$WORK/shard-a" --lanes 6 --tasks HX Darcy Transport AR
python -u -m atlas.lanes --root "$DATA" --out "$WORK/shard-b" --lanes 6 --tasks LDC Lake CY EL PO
```

The shard workers run single-task, ablation and common-stream rows only. They can wait for additional tasks to finish compiling. Inspect `progress.json`, `failure/`, `lanes.json` and `events.jsonl`. Create an empty `DRAIN` file in a shard's output directory to stop new assignments after active fits finish. Wait for exit before copying the directory. Remove the marker before resuming the same shard. Runtime, task order, code and lane count are pinned.

Copy the stopped shards and matching compiled data to the coordinator. On the **first** formal launch, supply the shard directories together. Use a fresh output directory, separate from the shards.

```sh
python -u -m atlas.run --root "$DATA" --out "$OUT" --imports "$WORK/shard-a" "$WORK/shard-b"
```

The importer checks source, data, configuration dependencies and weight hashes. A different runtime requires complete single-task and ablation comparisons for each imported task. Exposure comparisons need the full milestone panel. Excluded partial blocks go to `unscored/` for audit and the coordinator schedules their replacements. Corrupt receipts or changed input hashes can halt import. Use the same source directories to repair an interrupted copy. After a successful import, resume without `--imports`. The coordinator runs joint and held-out rows locally.

The 785 hours sum per-row wall-time caps. Actual GPU usage depends on contention, hardware, validation and early completion. Data preparation, scoring and reporting take additional time. Review `imports.json` for `cross_track_unmatched` and retain the original concurrency logs. Equal time limits on unlike GPUs, or different numbers of simultaneous fits, do not establish compute parity. Report actual steps, elapsed times and hardware alongside errors.

## Start before all inputs arrive

Use separate immutable source trees for successive deployments. Construct inputs in staging directories and publish each complete task with an atomic rename. In a four-A800 environment, launch the following from the deployment root with the source tree on `PYTHONPATH`.

```sh
python -u -m atlas.stream_run --root data --out run --lanes-per-gpu 5
```

The coordinator verifies inputs as they arrive. Each lane runs an independent fit and the score stage uses one worker per GPU. Keep the same lane count when resuming. Inspect `stream_progress.json`, `events.jsonl` and `failure/`. The optional `--defer` flag reserves named tasks for stopped shards. Write an empty JSON list to `run/import_request.json` to release those tasks for fresh training when all inputs are verified. For a deliberate pause, create `run/DRAIN`, wait for workers to finish and remove that marker before resuming.

The training loop charges isolated nonfinite gradient batches to wall time and records their indices without stepping the optimizer. A fourth event or a repeat within 100 steps fails the row. Exposure and diagnostic runs fail on the first such event. Compare successful updates as well as elapsed time.

### Recover a numerically failed stream

The QPE neural layers retain their parameter precision. Gaussian updates, marginal evidence and sensor whitening use FP64. Whitened triangular solves avoid cancellation when readings have small noise and correlated loadings. To use this revision on a prior failed stream, prepare a copy of the old source with only the QPE replacement, the recovery module and any regression tests added. Record the approved raw SHA-256 digests of both QPE files independently. Run the following with the replacement on `PYTHONPATH`.

```sh
python -u -m atlas.recover_stream --root data --prior run --prior-code src \
    --out run_fp64 --qpe-before "$OLD_SHA256" --qpe-after "$NEW_SHA256"
```

Recovery waits for the prior coordinator lock. It requires complete, pinned inputs, an empty import history and a settled failure record. It verifies weights and exposure milestones, preserves the original output, then fits missing rows in a fresh directory. It discards prior optimizer states and scores. All final scoring uses the replacement implementation after a new freeze. Publish the migration log alongside results. Successful fits carried from the earlier revision retain their original training arithmetic. Such a run mixes numerical revisions. Refit affected panels from scratch on one revision before making a strict matched-compute claim.

For a uniform QPE revision after a numerical failure, add `--drained-restart-qpe` to the recovery command. Start this waiter and create the old output's `DRAIN` marker. Leave the marker in place. After all active rows finish, this mode verifies already pinned inputs, transfers only successful baseline fits and records all excluded QPE and ablation receipts in `migration.json`. It permits pending data, clears deferrals and reruns every QPE configuration, seed and ablation. The old and new directories contain overlapping baseline IDs. Count only the new directory for the formal run. Resume the new directory with `atlas.stream_run` and the same lane count.

### Split the queue across two four-card nodes

Both nodes must mount the same private working directory at the same absolute path. Copy [bridge_lanes.py](bridge_lanes.py) to that directory outside the immutable training packages. Use identical copies, source paths and PyTorch runtimes. The worker executes only manifest IDs. The coordinator owns scheduling and the scoring barrier. There are five concurrent fits per GPU in this example and one scoring worker per GPU after the global freeze.

```sh
# Run in the shared directory on both hosts
export PYTHONPATH="$PWD/src_stable"

# Second node
python -u bridge_lanes.py worker --bridge dual --root data --out run_stable --lanes-per-gpu 5

# First node for migration from a failed and deliberately drained run
python -u bridge_lanes.py coordinator --bridge dual -- --root data --prior run \
    --prior-code src --out run_stable --drained-restart-qpe \
    --qpe-before "$OLD_SHA256" --qpe-after "$NEW_SHA256"
```

Keep the bridge and output directories separate. Inspect the two host records in `run_stable/bridge-*.json`, worker heartbeats under `dual/`, and `run_stable/stream_progress.json`. Training lanes 0–19 run on the first node and 20–39 on the second. The index within a node modulo four identifies its GPU. After an interrupted session, wait for both prior processes and workers to exit. Start a fresh worker and replace the migration command with `python -u bridge_lanes.py resume --bridge dual -- --root data --out run_stable --lanes-per-gpu 5` if the new output has already been published. A healthy heartbeat alone does not establish GPU activity. Check device counters and row progress on both hosts.

## Interpret the export

The integrated runner hashes all splits at preflight and uses training and validation for fitting. Its scoring stage opens test examples after `freeze.json` is written. This is an application-level barrier. The runner does not enforce filesystem isolation. Earlier work already examined some benchmark splits. Lake reuses 491 training, 361 validation and 748 test profiles after exclusions, with 67 test entities across 58 weather cells. It provides retrospective evidence only.

- Main scores use the common uniform 16-site panel when optional readings exist. CY uses 16 native pressure taps with a 32-frame history. Its lead-eight diagnostic measures persistence of a current reconstruction.
- Secondary acquisition and rank views sample up to 32 groups per eligible stratum and 256 queries per case. Refined TwinPaths meshes use up to 1,024 queries. Consult the field and sensor discrepancies in the numerical audit before interpreting resolution changes.
- The isolated-cavity pairs test the risk lower bound for indistinguishable inputs. Uncertainty summaries use Gaussian moment matching or validation calibration where available. A four-versus-eight sensor comparison is secondary and depends on recorded strategy coverage.
- `report/summary.md` and `report/comparisons.csv` separate validation-selected rivals from test-set minima. The report resamples seeds and independent groups in 10,000 paired draws and applies Holm correction to the six primary public comparisons. Five seeds limit inference about training variability.
- Check `report/coverage.csv`, `report/issues.txt`, `report/per_seed.csv` and any import exclusions before interpreting a summary. To regenerate reports from frozen score files, use `python -m atlas.report --out "$OUT"`. The `--partial` option is for diagnostics only.
