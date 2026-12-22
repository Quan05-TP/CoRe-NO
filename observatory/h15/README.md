# H15 · Recovery from 75 exterior samples

[Protocol](PROTOCOL.md) · [Data provenance](DATA.md) · [Experiment matrix](protocol.py)

[盲测结果与误差归因](RESULTS_ZH.md) · [Reproducible risk tables](results/receipt.json)

The task is to predict the *signed change* of a field at 16 points inside
a 100-cell unseen region. Two subsequent frames define the target. Only
older values measured outside the region are allowed. Readers have no
access to the previous state at any destination. Errors are measured
over all trajectories. No case rejection or tuning on the target cohort.

## What is learned

1. The pilot [design regression](pilots.py) estimates expected differences
   in actual reconstruction utility after a common 16-sample probe.
   Each reader sees just one of the resulting 75-element vectors. For a
   fixed pilot, the score includes both uncertainty about future observations
   and uncertainty about the response. A common proxy computes the training
   utility, so transfer of the ranking to each reader needs testing.
2. [Synthesis](synthesis.py) estimates a response from signed innovation
   filters. In the centered and rescaled input, estimate each reading from
   earlier, later, radially ordered or all other readings by regularized
   covariance projection with a constant-mean constraint. The coefficients
   of an input-dependent mixture vary over sensor and time. The reader
   sees each original reading and its mixture of residuals. It shares
   weights over rotated or reflected observation masks, aggregates information
   across these views and emits 16 signed DCT coefficients in each frame.
   Unrotate before fusing. A full orthogonal output basis does not by itself
   add representational capacity. The method does not enforce the PDE or
   assume an exact group action on the physical medium. Filter ordering
   refers to measured history only. Its reverse also stays in the past.
3. [Retarded](retarded.py) measures the interaction between subsets
   separated by time or distance, with both signed and symmetric contrasts.
   [Dispatch](dispatch.py) derives six branches from observed changes and
   pools them with an approximate marginal likelihood. These are competitors.
4. [Calibration](modalcheck.py) uses a separate source fold to estimate
   whether each predicted component beats zero. This event, expected error
   reduction, and uniqueness of the response given exterior data are three
   distinct questions. [Counterexamples](uniqueness.py) construct admissible
   responses with indistinguishable data under a periodic acoustic model
   and a no-flow conductive subfamily of convection. They place no numerical
   upper bound on performance under a different test distribution.

## Reproduction

Run commands from the repository root with LF line endings and Python.
Use one process per A800, CUDA graph support, CuPy, PyTorch, NumPy, SciPy,
requests and h5py. Keep the original LF bytes of all manifests. Regeneration
from public archives requires network access to the pinned revisions and
the H14 acoustic initial-condition ledger described in [H14](../h14/README.md).
The ledger is only for overlap checks. The curator command skips the
overlapping validation split. Keep the staging directory separate from the
data root. Copy only the 16 staged inputs to the shared run directory.

~~~bash
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -Bm unittest observatory.h15.tests observatory.h15.tests_formal observatory.h15.tests_scoring
python -Bm observatory.h15.rehearsal 10000
bash observatory/h15/curator.sh CURATOR H14_CURATOR STAGE 6
~~~

The anonymous inventories include byte checksums of compressed NumPy files.
Any change of representation must be checked at the array level before
devising a new protocol pin. Run each parallel stage on **both** machines
with OFFSET set to 0 on the first and 4 on the second. Wait for completion
across machines at each stage boundary. The shared disk must have sufficient
room for numerical source batches and contiguous layout files. Slots are
locked individually and writes are restartable. Keep the original data
for independent blind replay.

~~~bash
# Both nodes, no public target outcomes on either node
bash observatory/h15/run.sh RUN simulate "$OFFSET"
# Once, after all simulation batches are available
bash observatory/h15/run.sh RUN pack
# Both nodes, wait between stages
bash observatory/h15/run.sh RUN policy "$OFFSET"
bash observatory/h15/run.sh RUN train "$OFFSET"
bash observatory/h15/run.sh RUN infer "$OFFSET"
# Once, after all inferences
bash observatory/h15/run.sh RUN seal
~~~

Keep the printed SHA-256 separately. Copy the sealed files and seal.json to
a clean replay directory. Only manifests and model receipts are needed for
scoring in addition to the arrays listed by the seal. The original snapshots
are verified during sealing. GPU time budgets imply small nondeterministic
variations on retraining. Use the new seal for a fresh run.

~~~bash
python -Bm observatory.h15.seal REPLAY "$SHA256"
python -Bm observatory.h15.score CURATOR REPLAY "$SHA256" REPORT
~~~

The offline score joins cases only after verifying the complete inventory.
A rehearsal uses artificial values and is never a scientific result.
