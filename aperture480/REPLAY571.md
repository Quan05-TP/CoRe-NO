# Replaying the frozen OADAT study

[Question and scope](SCOPE568.md) · [Locked design](LOCK556.md) · [Estimator](STATS565.md) · [Launcher](replay571.py)

The replay is a convenience wrapper around the study programs. The original
experiment used separate queue submissions, identical per-fit workers, and
a rolling transition from training to blind inference. The wrapper is for
a fresh study directory. It does not recreate wall times or exact model
hashes. The two experiments (initial pressure and image translation) have
different data and metrics and must be interpreted separately.

## Prerequisites

Use the original [ETH OADAT release](https://doi.org/10.3929/ethz-b-000551512)
under its terms. Keep the files and all patient-level artifacts on the
authorized compute system. The [source pinning script](sources.py) downloads
code for the PA OmniNet control and the original OADAT checkpoint files.
Review the upstream code and terms before execution. Each study has separate
raw, training, prediction and scoring directories under a single shared path.
The 4 archives require approximately 337 GB. Allow multiple TB for the banks,
predictions, weights, references and results, plus substantial private scratch
on each node. The wrapper never removes study data.

The training hosts ran Python 3.10.12, PyTorch 2.1.0a0+32f93b1, CUDA 12.2,
cuDNN 8.9.5, NumPy 1.22.2 and h5py 3.16.0. The download scripts use requests.
Run the native checkpoint stage separately with TensorFlow 2.15.1 and its
compatible NumPy. Eight A800 80 GB cards were split across two hosts, four
per host. Run on Linux with compatible NumPy, HDF5, CUDA and a filesystem
supporting process locks. Leave Python assertions enabled. Use the checkout
unchanged, including LF line endings on the design and commitment files.

### Stage sources and inputs

In a shell on the compute system, set the working variables to absolute paths.
The study directory must be outside the checkout. The native stage can use
a separate Python environment. The initial dry run only exercises the launcher
and imports, with no downloads, training or label access.

```bash
set -euo pipefail
code="$PWD/aperture480"
study=/path/to/shared/oadat-run
tfpython=/path/to/tensorflow/bin/python
run() { python -Bu "$code/replay571.py" "$study" "$@"; }
run dry-run
run fetch
run stage
run linear
"$tfpython" -Bu "$code/replay571.py" "$study" native
```

The [staging program](stage.py) reads training and validation data. It reads
only the inputs for the held-out indices. The small calibration prefix is
within training. See [sensor audit](DEV523.md) for the controlled receiver
selection. The four native controls use sparse BP only. Files are checked
against the pinned source revisions. If a source is no longer available,
do not silently substitute another version.

### Prepare and train

On a single eight-card node, use `each() { run "$@"; }` in the shell.
For two nodes, define the following function on each host in addition to
the variables and `run` above. Set node to 0 on the first host and 1 on the
second. Adapt the CUDA IDs to the allocated devices, preserving global slots.
The original study placed slots 0–3 on one host and 4–7 on the other.

```bash
node=0
if [ "$node" = 0 ]; then slots=0,1,2,3; else slots=4,5,6,7; fi
each() { run "$@" --node "$node" --slots "$slots" --devices 0,1,2,3; }
```

For each line below, finish the stage on **both** hosts before starting
the next. The slot processes run concurrently within a stage. When using
two hosts, run `each check` once on host 0 and then on host 1 so generation
of the common design file does not race. Only start one launcher per host.

```bash
each phase
each basis
each features
each legacy
each mirror
each check
each train
```

* Phase fits a source-only time-of-flight surface. Basis constructs the
  cross-fitted nuisance and sensitivity banks.
* Features builds common and competing histories. The observation-only
  common test bank is generated here. The two remaining blind banks are
  built after the training queue on the same GPU. Test references remain
  outside these stages.
* Legacy fits the 24 single-seed image controls. Four native predictions
  are also required. Mirror stages complete training banks to local scratch.
  Check validates the locked design, cached calibration, bindings, older
  checkpoints and statistical fixtures. Cost preflight limits are specific to
  this hardware and protocol. A machine too slow to satisfy them does not
  reproduce this budget.
* Train covers 192 locked fits and continues to the 216 model prediction
  sets. Check `replay571/*.log`, `confirm555_bp/`, `confirm555_pressure/`
  and `sealed564/`. Reruns use the same planned assignments. Do not
  overwrite or replace failed fits without a documented investigation.

### Commit predictions before releasing references

When both hosts have finished, run the following once on the shared study.

```bash
run seal
```

Publish the printed SHA-256 inventory with the byte-identical plan and
commitments in an immutable revision or an auditable external record.
Check the remote revision and verify the downloaded bytes against the
printed digests. The study release command is separate, since it requires
that verification. This is a procedural safeguard and does not supply
cryptographic isolation from someone with access to the raw archive.

```bash
sealed="$study/sealed564"
plan="$study/plan559.json"
release() { python -Bu "$code/targets532.py" "$1" "$sealed" "$plan" "${@:2}"; }
release release "$verified_table_sha256" "$verified_plan_sha256" "$verified_git_revision"
for task in sv sm rs rm; do release extract "$task" 8; done
release confirm
```

Run `each score` on both nodes and wait for all eight slot receipts.
Finally run `run summarize` once. Report the entire family of
[pressure comparisons](STATS565.md), both challenge conditions, the
separate BP panels and the training clocks. Publish aggregate tables only.
All exploratory CPU interventions, including the later bandwidth studies,
are deliberately excluded from this replay.
