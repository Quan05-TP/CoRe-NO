# Reproduction on a shared Linux volume

The release uses two four-device A800 nodes, CUDA-enabled PyTorch, h5py, NumPy, SciPy, requests, urllib3 and Python 3.10 on Linux. The verified software versions were Python 3.10.12, PyTorch 2.1.0a0+32f93b1 with CUDA 12.2, h5py 3.16.0, NumPy 1.22.2, SciPy 1.11.1, requests 2.31.0 and urllib3 1.26.16. The original run reuses the immutable H53 source simulation banks, **no old reader weights**. The training and primary public test run without access to earlier benchmark targets. The seven historical diagnostics separately need split59a, pilot59a, extra59a and answer59a from [the earlier experiment](../reach53/TRANSPORT_RUN.md). An exploratory comparison involving those records is not a new held-out test.

Set RUN to an absolute shared working directory, not the repository. Keep the shell in the repository root. RANK is 0 or 1 on the respective nodes. Run every Bash command containing RANK on both nodes concurrently, with four visible cards per node. The verify, probes and score phases synchronize between nodes. Commands with a literal 0 run on one node only. The code uses POSIX locks, atomic hard links, checked immutable outputs and Python assertions. Do not use python -O. Start from clean H60 directories. No desktop, browser or credentials are part of the research package. Transport and job allocation are installation-specific.

## Input, simulation and training

For a clean reproduction first run the CPU tests on the cluster and check the shell.

~~~bash
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
bash -n infer60/run_pair.sh
python -Bu -m infer60.tests
python -Bu -m infer60.test_decision
python -Bu -m infer60.test_replay
python -Bu -m infer60.crossfit
~~~

Run these phases in order on both nodes, waiting for all eight lanes before advancing to the dependent phase. The data fetch may overlap simulation and training as it is a CPU-only archive operation. The verify phase retries missing indices after all original writers exit. If collect exits nonzero from a failed range, keep all its output files, wait for all the writers to exit, then proceed to verify. Only advance past verify when all eight lanes succeed. Do not skip an index. Row and shard choices are in [RESERVE](RESERVE.md). The archives permit byte-range access. Download remains on the supercomputer.

~~~bash
bash infer60/run_pair.sh "$RUN" "$RANK" collect
bash infer60/run_pair.sh "$RUN" "$RANK" verify
bash infer60/run_pair.sh "$RUN" 0 audit
bash infer60/run_pair.sh "$RUN" "$RANK" banks
bash infer60/run_pair.sh "$RUN" "$RANK" train
~~~

The audit prints the split digest. Record and publish it before continuing. On a fresh run the simulation cache can be rebuilt by [rebuild](rebuild.py). If the H53 banks already exist their checksums are verified. Reader source rows are constructed by [training](../reach53/shell_fit.py) at stage zero plus the fit section of [sources](sources.py). Earlier aperture, forge and medium rows number 393216, 589824 and 675840, respectively, plus 786432 new rows. Choice fitting uses stage two disjoint and medium rows (614400 and 675840), plus 786432 independently generated choice rows. No H60 public field enters these fits. The unused independent calibration and development simulation banks are retained for auditing. The original job used [fit](fit.py), [stage](stage.py) and [train_policy](train_policy.py) on each card, joined by completion logs and locks. The packaged train phase invokes the same training functions consecutively. The source simulation RNG and precision, GPU timing, optimization backend and commit affect exact reproducibility. Wall-clock checkpoint hashes should not be expected to match new hardware runs.

## Ordered release

The shell variables SPLIT, LOCK and SEAL below must match the newly published digests from this run. In each case use the full SHA-256, with no whitespace. Preserve an independent copy of every digest before advancing to the next stage. Publishing a digest is a custody practice. It does not prevent an administrator from inspecting a file.

~~~bash
bash infer60/run_pair.sh "$RUN" "$RANK" pilot "$SPLIT"
bash infer60/run_pair.sh "$RUN" 0 lock "$SPLIT"
bash infer60/run_pair.sh "$RUN" "$RANK" predict "$LOCK"
bash infer60/run_pair.sh "$RUN" 0 seal "$LOCK"
bash infer60/run_pair.sh "$RUN" "$RANK" score "$SEAL"
~~~

Under predict two independent processes handle the shared CPU analytic computations and GPU replay. Under score, each GPU reduces a seed's predictions in float64. The eight resulting inference tasks partition the two clocks and four views. The compact primary decision can be regenerated on node 0, even without the optional historical records.

~~~bash
python -Bu - "$RUN" "$SEAL" <<'PY'
import sys
from pathlib import Path
from infer60.report import statistics, assess, brief
from infer60.registry import SUMMARY, sealed
home=Path(sys.argv[1])
dest=home/SUMMARY
sealed(home,sys.argv[2])
data=statistics(home,dest,sys.argv[2])
brief(data,assess(data))
PY
~~~

## Supplementary diagnostics

The full export also contains the original seven-panel retrospective study, the controlled Fourier witnesses, and the separately recorded early analysis. The following commands use the same previously opened records as the research run. The exploratory programs use the first three fixed seed slots and the original Even design at gap 14. They never modify a primary decision.

~~~bash
bash infer60/run_pair.sh "$RUN" "$RANK" probes
bash infer60/run_pair.sh "$RUN" "$RANK" inspect
(
  cd "$RUN"
  for slot in 0 1 2; do
    python -Bu -m infer60.early early60a "$slot" .
    python -Bu -m infer60.attribution breakdown60a "$slot" .
  done
  for slot in 0 1 2 3 4 5 6 7; do
    python -Bu -m infer60.phase_test phase60a "$slot" .
  done
)
bash infer60/run_pair.sh "$RUN" 0 report "$SEAL"
~~~

For the full run, the auxiliary probes can execute during training using CPU-only processes. Run their GPU scoring only after the relevant device has completed the paired clocks. Our [handoff](handoff.py) dispatched per-lane pilot decisions and old-world audits in that order, publishing the combined lock before further public-archive access. Any diagnostic that relies on knowledge of the analytic mode family or hidden answers is privileged and has no role in paid reconstruction. No fitting on the public test split is permitted.
