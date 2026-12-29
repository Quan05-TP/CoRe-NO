# Transfer and Gradient on two A800 nodes

These staged runners reproduce the command graph on the shared Linux volume. All model fitting, numerical checks, downloads, simulation, predictions and scoring run there. The client only coordinates custody steps and receives compact evidence. No credentials, relay, full numerical arrays or checkpoints are in the repository.

## Inputs

Start from the completed [Origin run](ORIGIN_RUN.md), including the full original history, both source banks, original reader and selector checkpoints, per-lane logs and the exact previous manifests. Use a fresh working copy of the earlier run with sufficient space for all predictions. Set RUN to its absolute path, HISTORY to a directory with previous, public and private audit subdirectories, PYTHONPATH to the repository root, and RANK to 0 or 1, respectively. Each node gets four devices. Use the same storage path and code revision on both. Do not reuse partially written directories. The commands below assume CUDA-enabled PyTorch, Python with NumPy, SciPy, h5py and the earlier project dependencies. Run with assertions enabled.

The history includes unpublished records. Without their audit manifests a user can inspect and independently recalculate the released tables where sufficient summaries are available, but cannot certify historical disjointness. Upstream licensing and access apply to the [PDEGym archives](TRANSFER.md) and [earlier public data](ORIGIN.md). Wall-clock cuts depend on hardware and runtime. Numerical reproduction of the two cuts requires the same checkpoint lineage.

## Execution

Run the tests on the compute host. For each phase run the same line on both ranks. The flag `--dry-run` prints the graph without executing jobs. The transfer run checks 928 training records against Origin and uses those weights unchanged. The next study reuses the 52 old learned readers and trains eight more per seed. It refits all 36 learned decision rules for each of the two cuts of the nominated reader. The live run overlapped data acquisition, thermal simulation and training. The scripts serialize some of these operations to simplify replication.

```sh
python -Bu -m unittest reach53.test_transfer reach53.test_transfer_run \
    reach53.test_gradient reach53.test_gradient_policy \
    reach53.test_gradient_audit reach53.test_gradient_run reach53.test_wave_support

# Use transfer for the first study. After all four phases, use gradient
# in the same root with a new set of commitments.
module=reach53.run_transfer
python -Bu -m "$module" curate "$RUN" "$RANK" --history "$HISTORY"
# Verify overlap and eligibility. Publish split and pilot digests.
python -Bu -m "$module" orders "$RUN" "$RANK" --split "$SPLIT"
# Publish the orders and cost ledger before reading any optional values.
python -Bu -m "$module" predict "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK"
# Publish the prediction ledger before scoring any forecasts.
python -Bu -m "$module" score "$RUN" "$RANK" --split "$SPLIT" --lock "$LOCK" --seal "$SEAL"
```

Use `module=reach53.run_gradient` in the second pass. For Transfer use tag 58a and for Gradient use tag 59a. SPLIT is the SHA-256 of split{tag}/manifest.json, LOCK of orders{tag}/locked.json and SEAL of fore{tag}/sealed.json. Never import an outcome to select the next checkpoint or to fill in a missing record. Keep a new report directory for each rerun. The original hashes document the original jobs. A new run needs its own three commitments. The original Transfer split is a pinned predecessor for Gradient.

For verification, set DECISION to the hash of brief{tag}/decision.json. For Gradient also use SPAN from span59a/summary.json and EFFECTS from effects59a/audit.json. Use separate destination folders.

```sh
python -Bu -m reach53.publish_transfer "$RUN" "$DEST/transfer" "$DECISION" "$RUN/orders57a"
# After assigning the three Gradient-specific receipts:
python -Bu -m reach53.publish_gradient "$RUN" "$DEST/gradient" "$DECISION" \
    --audit "$SPAN" --effects "$EFFECTS"
```

The Gradient forecast manifest contains 6,818 files, seven times (60 trained readers × 8 seeds × 2 checkpoints + 14 analytic references). The cost manifest contains 480 + 576 records. Both studies use data-level, order-level and output-level checks. These are internal integrity controls. The same team has access to the storage volume. No external blinding authority is implied.


## Optional, post-outcome checks

These checks require access to the shared compute volume. The independent NumPy replay reads all sealed fields, but never trains a model. Save the replay output in a new log. Run the omission check with one visible GPU and one BLAS thread. Run each wave stage on two four-card nodes as below. RANK denotes the node index. The parent process that collects data can run on either node after both nodes finish.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# Once, on rank zero
python -Bu -m reach53.replay_gradient "$RUN" "$DECISION" >"$RUN/brief59a/replay2.log"
CUDA_VISIBLE_DEVICES=0 python -Bu -m reach53.gradient_influence "$RUN" "$DECISION"

# On both nodes, first for the wave support experiment
module=reach53.wave_support
parent="$DECISION"
mkdir -p "$RUN/pulse59a"
for i in 0 1 2 3
do
    slot=$((4*RANK+i))
    CUDA_VISIBLE_DEVICES="$i" python -Bu -m "$module" "$RUN" "$slot" "$parent" >"$RUN/pulse59a/lane$slot.log" 2>&1 &
done
wait
# Once, on rank zero
python -Bu -m "$module" "$RUN" collect "$parent"
WAVE=$(sha256sum "$RUN/pulse59a/proof.json" | cut -d' ' -f1)

# On both nodes, using WAVE from rank zero
mkdir -p "$RUN/known59a"
for i in 0 1 2 3
do
    slot=$((4*RANK+i))
    CUDA_VISIBLE_DEVICES="$i" python -Bu -m reach53.wave_decode "$RUN" "$slot" "$WAVE" >"$RUN/known59a/lane$slot.log" 2>&1 &
done
wait
# Once, on rank zero
python -Bu -m reach53.wave_decode "$RUN" collect "$WAVE"
```

For a complete verified copy use the original Gradient publishing command with four more options. Supply `--influence` with the hash of influence59a/proof.json, `--wave` with WAVE, `--decode` with the hash of known59a/proof.json and `--replay` with the hash of brief59a/replay2.log. Use a fresh copy of the compute workspace for a new run. These supplemental diagnostics do not affect the primary decision.
