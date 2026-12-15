# Zero-interior operator experiments

This branch implements a research protocol for reconstructing an interior field from external measurements, boundary conditions and a small bank of partially labelled **source** cases. In the strict track, the target supplies no interior field values at inference. The source, validation and target cases are separated before fitting. Other tracks have different information budgets. A PDE-OBS experiment, for example, observes part of the target field.

The [cross-system follow-up](universal/README.md) fits a response-aware estimator and matched controls on seven of these splits, then evaluates a new set of paired CH simulations.

## What runs

[The matrix](plan/general-runs.csv) contains 141 task–method pairs, each with seeds 13, 29 and 47. There are 420 GPU fits and 3 CPU XGBoost fits. The first 171 include 12 timing runs. The remaining 252 complete the suite. Two short validation trials at one eighth of the full steps per neural recipe are extra work and do not count as separate evidence. [The budget](plan/general-budget.json) is a set of assumptions before GPU timing.

The proposed model P learns a mean field and separate low-rank response functions for variation shared across instances and variation private to an instance. It conditions on sparse labels of independent source cases. Wall or solid response sensors, if present, also update the target's private coordinates. It eliminates the private blocks and solves the remaining shared Gaussian system by Cholesky factorization. S removes the private block. I removes explicit source examples at inference. Inputs are discrete point tokens. General invariance to a change in the physical measurement footprint is unverified.

The controlled [baselines](BASELINES.md) use a common PyTorch interface and include adapted FNO, CNO, GINO, DeepONet, Transolver and MIMONet variants. Treat their scores as comparisons within this protocol. Published native results and exact benchmark reproduction require independent upstream checks. The experiments do not by themselves establish novelty or a conference award.

## Prepare once, without GPUs

Use a private Linux workspace with Python 3.11 and a CUDA-compatible PyTorch installation. Run from the checkout root. Provide a volume large enough for the raw archives, compiled data and checkpoints. Keep private datasets, logs and models outside the checkout. The scripts never request SSH credentials.

    python -m pip install -r zero423/requirements.txt
    bash zero423/prepare.sh /data/zero423 /private/lake_root /private/weather.npz /private/exclusions.json

If the private LK directory is already compiled and present under the data root, use only the data argument. Preparation verifies existing outputs and resumes public downloads. Use a fresh directory for different source versions. Do not run multiple writers on the same cache. On a cluster without outbound access, compile off-cluster and transfer the converted task folders via approved storage. The raw archives are unnecessary for training.

* [MIMONet and CNO data](PUBLIC.md) describe fixed, rotating, dense and forward views. The three duplicated training inputs against the official Darcy test set are excluded. All official test cases are preserved.
* [AirfRANS, PDE-OBS and private lake views](OTHER.md) describe sensors, grouping and exclusions. The AIR archive and its uncompressed members alone occupy about 25 GB.
* [Paired conjugate heat transfer](cht/README.md) describes the new simulation and refinement checks. CH is created on the assigned GPUs when all other input checks pass.

## Single four-GPU job

Submit this command as the entry point on one node with four GPUs already allocated. It has no resource allocation or power-control privileges.

    bash zero423/launch.sh /data/zero423 /results/zero423-v1

The launcher runs the full audit, generates missing CH only when it is the sole missing input, runs the 12 pilots, finishes both stages, verifies checkpoints and data, freezes all selected models, scores them, and emits metrics.csv and summary.json. Reissue the identical command to resume. Each GPU has an independent worker. XGBoost runs separately on CPU. Larger estimated recipes are dispatched first. Development selection and later seeds share a winning learning rate for each recipe.

Defaults are 5,000 steps, batch size 8, at most 512 sampled supervised queries per case for fixed-size views, four source cases, up to 64 support points per source, width 64, validation every 500 steps, and FP32. Evaluation uses 16,384 queries per chunk. For ragged views the sampler may use replacement. Verify memory on the actual GPUs before adopting mixed precision or changing chunk size. A changed protocol needs a new output directory. Optional --max-hours stops dispatch between fits and does not kill a running fit.

    python zero423/run.py audit --data /data/zero423 --out /results/zero423-v1
    python zero423/schedule.py --pilot /results/zero423-v1/pilot.csv --efficiency 0.73

Audit exits 2 for incomplete inputs, including absent CH before generation. It checks hashes and group isolation. It does not train. Pilot timings include validation and replace only the measured task–method entries. Remaining entries use scenario assumptions. Queue, downloads, engineering and writing time are excluded.

For a fitting-only run, use run.py train with the same options and --generate-ch. Use run.py score only after the global freeze. An explicit selection or --stage core creates a separate experiment and cannot be resumed as the full matrix. To avoid any early test access during development use smoke, which never scores or freezes.

## Starting before the last input arrives

The [rolling coordinator](rolling.py) can run the same 423 configurations while input preparation proceeds. Start it on one four-GPU node using a fresh output directory. For clusters that accept a single ZIP entry point see [the offline package builder](cluster/README.md). [Compact AirfRANS transport](AIR_STREAM.md) describes the optional cache and its validation.

    python -u -B zero423/rolling.py all --data /data/zero423 --out /results/rolling-v1 --devices 0,1,2,3 --generate-ch --idle-minutes 20 --poll-seconds 4

Publish each complete task directory by renaming it into the data root on the same filesystem, or publish its provenance.json last. Keep each published view immutable. The coordinator records the first verified digest of each view. XC needs RP, RW, RN and RD. Without CH, one GPU runs the paired simulator and then returns to fitting. The remaining GPUs take ready configurations from either stage and an independent CPU process fits XGBoost. The first seed for a method and task must finish tuning before its other seeds start. This changes dispatch order relative to launch.sh.

Use rolling.json for current activity, input errors and training counts. A completed fit has a verified checkpoint and receipt. The count excludes tuning trials, data generation and prediction. The pilot.csv file records completed pilot fit times in minutes. All 423 receipts and a second input audit are required to write freeze.json. Test scoring and aggregation follow the freeze. Check the final complete state together with metrics.csv and summary.json.

If no training or verification can proceed for 20 minutes, the command exits with code 75. Reissue the same command against the same persistent inputs and outputs once missing data arrive. A failed fit writes an error file. Investigate it before resuming. A change to the training code or experimental protocol requires a new output directory. Keep data preparation caches separate from training views.

## Verification and interpretation

For a completed full run, follow the [offline receipt checks](audit/README.md) to reproduce the frozen contrasts, examine sensitivity to reference choice and export per-method tables.

    python -B zero423/conditional_layer.py
    python -B -m unittest zero423.cht.test_cht
    (cd zero423 && python -B -m unittest test_runner test_rolling test_baselines test_lake_metric test_public test_other)
    python -B zero423/cluster/test_cluster.py
    python -B zero423/dev_ldc.py --data /data/zero423 --out /results/ldc-development
    python -B zero423/dev_layout.py --data /data/zero423 --out /results/rotating-development
    python -B zero423/rehearsal.py /scratch/fixture
    python -B zero423/run.py all --devices cpu --data /scratch/fixture --out /scratch/demo --steps 1 --validate 1 --no-tune --demo --tasks LDC HX AR CH OP RP AA AG LK LDN HXN AF OD ON RW RN XC LR LC AR0 --queries 8 --support-points 3 --width 16 --support 2 --batch 2 --chunk 1024

The rehearsal uses synthetic inputs and a tiny CH simulation. It establishes execution only. For a real development check, [the LDC diagnostic](dev_ldc.py) uses 3,159 training and 790 validation cases with 42 fixed probes, one seed, 500 steps and a fixed learning rate. A shuffled-driver control deranges validation inputs without changing source context. This check cannot measure central-region error.

### Early validation results

The [rotating-probe diagnostic](dev_layout.py) keeps the same cases, seed, training steps and per-case supervision count. Probe positions vary across examples. F is an extra development control for LR and does not change the formal 423 rows. The table shows minimum validation NRMSE over five validation checkpoints. Each layout uses its own training scales. Read the ranking within each column.

| Method | [Fixed probes](plan/ldc-development.json) | [Rotating probes](plan/layout-development.json) |
| --- | ---: | ---: |
| P | 0.03494 | 0.11597 |
| S | 0.02888 | 0.11273 |
| F | 0.02686 | 0.13319 |
| MIMO | 0.10345 | 0.25218 |

F leads for fixed probes. For rotating probes, P improves over F by 12.9%, while S leads both. These exploratory results leave the value of the private term unresolved. A decisive check will require targets with actual response sensors, multiple seeds, unseen-region scores and comparable upstream controls. Do not use these validation numbers as test results.

Evaluation uses training-standardized errors and physical RMSE. LDC and HX score a permanently excluded central region. Airfoil comparisons report a core metric as well as the full region, with area weights. LK averages profiles within station and stations within lake before averaging lakes. A separate weather-cell reweighting is available in per-fit scores. Compare XC support sizes using physical units because normalization changes with support. The summary uses 10,000 paired group bootstrap draws conditional on fitted models. It selects the external comparison using validation error. The three-task exploratory contrast takes the geometric mean of LDC, HX and AR error ratios. The intervals do not cover seed or model-selection uncertainty.

Data digests and freeze receipts guard the workflow against accidental changes. They are not an access-control boundary. Independent blind evaluation requires separate permissions for data preparation, training and final scoring. Do not use a partial or synthetic run to select methods based on held-out metrics.
