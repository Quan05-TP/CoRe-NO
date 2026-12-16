# Hand off two four-A800 allocations after Atlas

Use this waiter only on the original coordinator and worker pods. They must
mount the same trusted private GPFS working directory at the same absolute
path. Both need Linux, local flock support and atomic shared file creation, the same Python version,
and exactly four allocated A800s visible in nvidia-smi. Use the same UID on
both nodes. Keep the current Atlas deployment and data immutable.

Place response, atlas and zero423 together under src_response. Use the
verified dependencies from the pinned Atlas run. Place the
approved nonempty JSON job plan at plan.json in the shared working directory.
Keep the existing src_stable, run_stable, data and dual directories in place.
The output directory must be absent. Use a separate output name for each
handoff attempt. Only use code, plan and environment paths under your control.

## Deploy

In the shared working directory on **each** host, set NODE=0 on the original
coordinator or NODE=1 on the original worker. Inspect the live read-only
status before arming. The examples use a POSIX shell.

~~~sh
NODE=0  # set to 1 on the worker
export PYTHONPATH="$PWD/src_response"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
set -- --root data --previous run_stable --bridge dual --out run_response \
       --node "$NODE" --plan plan.json --poll 15 --timeout 1800
python -B -u -m response.handoff "$@" --check
~~~

WAITING means an original lock or process still exists. READY_LOCAL means
that the local checks passed. These statuses both exit zero. The check
performs no writes and starts no work. It does not test a remote peer.
Investigate any nonzero exit before arming.

Run the following in each prepared shell to arm exactly one waiter per pod.
Keep the allocations alive for the full run.

~~~sh
umask 077
mkdir -p logs
nohup python -B -u -m response.handoff "$@" </dev/null >"logs/response-$NODE.log" 2>&1 &
echo "$!" >"logs/response-$NODE.pid"
~~~

## Release and recovery

- Waiters acquire compatible read locks on the prior output and both bridge
  lock files only after the original exclusive holders exit. They keep these
  locks while the child runs. The old directories are opened read-only. No
  GPU context or model is initialized by the waiter.
- Both waiters check their local prior process, session stop and exit markers,
  absence of a fatal marker or outstanding failures, terminal scoring progress,
  nine manifest pins, the Atlas matrix and the final lock. Atlas does not
  persist shell exit codes. A clean handoff relies on these artifacts and the
  completed report. The waiter cannot attest a historical process exit code.
- Node 0 rehashes the 1,321 fit artifacts, frozen exposure checkpoints and all
  925 score files. It checks receipt identity, complete report coverage, no
  report issues, the final summary and all four completed figures produced by
  the full Atlas matrix. The read-only check performs this audit locally on
  either node once prior locks clear. It can take several minutes.
- The two waiters require distinct host identities, eight distinct A800 UUIDs
  and zero compute PIDs on both nvidia-smi probes. They exchange fresh tokens,
  plan and response source hashes and matching prior evidence via atomic files
  under .run_response.handoff. The timeout starts only at local readiness.
  Both release records must agree. Each host must echo a fresh challenge after seeing the full release record and rechecking its local hardware. The waiter relies on each host checking its own local locks because shared volumes can implement flock locally.
  Keep the allocation exclusive. The probes cannot reserve GPUs against
  unrelated jobs launched after a probe.
- Each approved waiter runs the local Python interpreter with
  `-B -u -m response.run --root DATA --out NEW --plan PLAN --node N --nodes 2 --gpus 4`.
  It preserves device visibility. The child owns job distribution, recovery
  and peer coordination after launch. A two-process start cannot be atomic
  across an abrupt node loss. Inspect both logs and both finished files.
- A detected error prevents local launch or records a failed child exit in
  failed-N.json. An unexpected termination may leave only the waiter lock
  file. Never delete live locks, spoof markers or reuse an old handoff
  directory. Check both pods and GPU PIDs before retrying. If no child started,
  correct the cause and select a fresh output name on both nodes. For partial
  child runs, use the response runner's documented recovery procedure.

Run the offline tests from the complete source checkout with
`python -B -m unittest -v response.test_handoff`. They simulate GPUs and
locks. They do not validate GPFS locking across real pods.
