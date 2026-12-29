# Reproducing H61, H62 and H63

Use the paired A800 configuration in [RUN](RUN.md). Retain the shared H60 source banks, 512 training records, checkpoints, decision lock and split inventory. The study also uses the fixed historical and synthetic probes from the H60 diagnostic stage. Run the phases in order. A command using RANK runs simultaneously on both hosts, with rank 0 on one and rank 1 on the other. A literal 0 denotes a single host. Keep the shell in the repository root. The wrappers are for Linux on the compute cluster. The package is independent of remote access and has no credentials.

## New run identifiers

[The recorded hashes](COMMITMENTS.md) are pins for the original study. A new run has different training times, timings, checkpoint hashes and possibly different archive encodings. Publish the new identifiers externally before passing the corresponding gate. The shell wrapper will refuse to replace an unfinished stage. Use fresh storage for a new study. Never combine two runs. The commit gates below are explicit so that an operator can verify the previous stage before a method gains access to new data. A digest binds a file to the recorded study but does not authenticate its publisher or prevent an administrator from opening it.

For an independent reproduction use [rebind](rebind.py) to prepare **new source directories** on the cluster from the original checkout. It checks each supplied hash against the named file, creates an isolated source copy, and prints all substitutions. The original checkout, checks and archive files stay unchanged. Rebinding never authorizes using a replacement simulation or different physical data. Review the input lineage even if the check succeeds. A reproduction using the exact original identifiers can use the original source folder for every ROOT variable below. Keep all paths absolute.

~~~bash
export RUN=/path/to/your/H60-run
export RANK=0  # set 1 on the other host
export SRC="$PWD"
export ROOT1=/path/to/new/src1
export ROOT2=/path/to/new/src2
export ROOT3=/path/to/new/src3
export ROOT4=/path/to/new/src4
# On one host, set SPLIT60, LOCK60 and SEAL60 to your previously published digests.
python -Bu infer60/rebind.py "$RUN" "$ROOT1" \
    split60="$SPLIT60" lock60="$LOCK60" seal60="$SEAL60"
~~~

## H61

[Input](holdout.py) hashes the reserved public archives, detects byte-identical sequences and writes its digest in fetch61a/lane0.log. Confirm the known overlap of the 96 diffusion records. Do not count them again. The two probe sets are secondary diagnostics. They use the older historical and Fourier inputs. The primary acquisition test requires only H60 weights and the held-out material.

~~~bash
bash "$ROOT1/infer60/run_flow.sh" "$RUN" "$RANK" input61
# Publish SPLIT61 from the input stage. On one host create ROOT2.
python -Bu "$ROOT1/infer60/rebind.py" "$RUN" "$ROOT2" split61="$SPLIT61"
bash "$ROOT2/infer60/run_flow.sh" "$RUN" "$RANK" probe61
bash "$ROOT2/infer60/run_flow.sh" "$RUN" "$RANK" order61
bash "$ROOT2/infer60/run_flow.sh" "$RUN" 0 lock61
# Publish LOCK61 before the six separate packet replays.
bash "$ROOT2/infer60/run_flow.sh" "$RUN" "$RANK" predict61 "$LOCK61"
bash "$ROOT2/infer60/run_flow.sh" "$RUN" 0 seal61 "$LOCK61"
# Publish SEAL61 before scoring. Prepare ROOT3 on one host.
python -Bu "$ROOT2/infer60/rebind.py" "$RUN" "$ROOT3" seal61="$SEAL61"
bash "$ROOT3/infer60/run_flow.sh" "$RUN" "$RANK" score61 "$SEAL61"
bash "$ROOT3/infer60/run_flow.sh" "$RUN" 0 report61 "$SEAL61"
bash "$ROOT3/infer60/run_flow.sh" "$RUN" 0 confirm61
~~~

## H62

[Input addresses](RESERVE62.md) and [study decisions](DESIGN62.md) are separate commitments. Input processing uses only remote CPU and shared storage. It may overlap the independent source simulations or training. The deleted-observation check compares all 63 candidate propagations to direct refits for each action and distance. The policy and scoring unit tests use generated cases. The source run reproduces the old training ledger before comparing the new methods.

~~~bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
bash -n "$ROOT3/infer60/run_flow.sh"
(cd "$ROOT3" && python -Bu -m infer60.test_policy62 && python -Bu -m infer60.test_flow_score)
bash "$ROOT3/infer60/run_flow.sh" "$RUN" "$RANK" test62
bash "$ROOT3/infer60/run_flow.sh" "$RUN" "$RANK" input62
# Publish SPLIT62 from fetch62b/lane0.log. Prepare ROOT4 on one host.
python -Bu "$ROOT3/infer60/rebind.py" "$RUN" "$ROOT4" split62="$SPLIT62"
bash "$ROOT4/infer60/run_flow.sh" "$RUN" "$RANK" train62
bash "$ROOT4/infer60/run_flow.sh" "$RUN" "$RANK" order62
bash "$ROOT4/infer60/run_flow.sh" "$RUN" 0 lock62
# Publish LOCK62 before the extra observations are processed by predictors.
bash "$ROOT4/infer60/run_flow.sh" "$RUN" "$RANK" probe62
bash "$ROOT4/infer60/run_flow.sh" "$RUN" "$RANK" predict62 "$LOCK62"
bash "$ROOT4/infer60/run_flow.sh" "$RUN" 0 seal62 "$LOCK62"
# Publish SEAL62 before passing any answers to the scoring routines.
bash "$ROOT4/infer60/run_flow.sh" "$RUN" "$RANK" score62 "$SEAL62"
bash "$ROOT4/infer60/run_flow.sh" "$RUN" 0 report62 "$SEAL62"
~~~

The probe can also run after each corresponding lane has completed its orders, while the global pilot lock is under review. The probe lacks any of the H62 pilot, purchase or answer arrays. The scoring stage sums errors by file or trajectory and reweights those units and seeds together. Its separate direct computation uses a one-hot action matrix instead of indexed reductions. The reporting stage reconciles both results before creating the final ZIP. Only the allowlisted experiment summaries and integrity records are released. Full trajectories, checkpoints, predictions, deployment scripts and access details remain outside that archive.

## Acoustic and thermal transfer

Continue with those same training records. The two-wave controls run on the cluster. The synthetic integration harness uses a pinned Gradient checkpoint on GPU and zeros on CPU. Neither control opens any new observational file. Keep the control tables, even where a method fails. Use a separate absolute ROOT5 and ROOT6. Execute on both hosts where RANK is used. Publish each new release digest before the next information stage. The field steward can run during H62 training. The pilot stage needs H62's lock, not any H62 labels.

~~~bash
export ROOT5=/path/to/new/src5
export ROOT6=/path/to/new/src6
# In one shell from ROOT4
python -Bu "$ROOT4/infer60/rebind.py" "$RUN" "$ROOT5" prior62="$SPLIT62" \
  lock62="$LOCK62" budget62="$BUDGET62"
bash "$ROOT5/infer60/run_flow.sh" "$RUN" "$RANK" input63
# Publish SPLIT63 from fetch63a/lane0.log before selecting pilot actions
python -Bu "$ROOT5/infer60/rebind.py" "$RUN" "$ROOT6" split63="$SPLIT63"
(
  cd "$RUN"
  export PYTHONPATH="$ROOT6"
  export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
  mkdir -p identities63a bundletest63a review63b review63bgpu
  CUDA_VISIBLE_DEVICES="" python -Bu -m infer60.test_wave63 identities63a cpu
  CUDA_VISIBLE_DEVICES="" python -Bu -m infer60.test_bundle63 bundletest63a 112 6142435 cpu
  CUDA_VISIBLE_DEVICES="" python -Bu -m infer60.integration63 review63b cpu 64
  CUDA_VISIBLE_DEVICES=3 python -Bu -m infer60.integration63 review63bgpu cuda 192
)
bash "$ROOT6/infer60/run_flow.sh" "$RUN" "$RANK" order63
bash "$ROOT6/infer60/run_flow.sh" "$RUN" 0 lock63
# Publish LOCK63 and compare the budget SHA-256 to BUDGET62
# Optional diagnostic on older tasks. Keep this separate from the main endpoints.
bash "$ROOT6/infer60/run_flow.sh" "$RUN" "$RANK" probe63
bash "$ROOT6/infer60/run_flow.sh" "$RUN" "$RANK" predict63 "$LOCK63"
bash "$ROOT6/infer60/run_flow.sh" "$RUN" 0 seal63 "$LOCK63"
# Publish SEAL63 before reading any targets in the scoring routines
bash "$ROOT6/infer60/run_flow.sh" "$RUN" "$RANK" score63 "$SEAL63"
bash "$ROOT6/infer60/run_flow.sh" "$RUN" 0 report63 "$SEAL63"
~~~

Timing and GPU reductions can vary with system load or library version. Never substitute a new independently timed run for the original study without updating all related commitments and preserving the original results. The prior aliases flagged in [LINEAGE](LINEAGE.md) remain relevant to the earlier panels. For H63, [RESERVE63](RESERVE63.md) lists the one earlier split explicitly cross-hashed during input preparation. The checks cannot detect physical dependence between generators or masked versions of the same trajectory.

## Secondary clock and support checks

Run the following after the auxiliary probe, independently of the held-out tests. The second command runs on one host after all eight lanes finish. Its historical observations are from H53 development. Its constructed cases use 640 fields per seed and stratum. They use one checkpoint per seed at the time-limited endpoint. These are **diagnostic**, separate from the pre-registered transfer comparisons.

~~~bash
bash "$ROOT6/infer60/run_flow.sh" "$RUN" "$RANK" recovery63
PYTHONPATH="$ROOT6" CUDA_VISIBLE_DEVICES="" python -Bu -m infer60.collect63 "$RUN"
~~~

The second experiment generates from a common spatial wavenumber magnitude and a shared temporal rate in each field. It uses a single common noise realization for each measured address across layouts. Cases across noise levels and temporal rates share the random directions and complex amplitudes within a seed. Within every group, the diagnostic frequency test is absolute error below 0.002 radians per tick measured on the pilot. A spatial miss means the RMS reconstruction error exceeds 75% of the centered target RMS. The joint indicator is computed relative to *all* cases, before conditioning. It is not the conditional miss rate. The matched design is the expected loss under the overall location mix for that order, clock, noise level and seed, applied independently of the realization. The short and long wavelength subsets retain that same marginal distribution. This is a mechanism test. It cannot identify which cause explains a particular measured pressure error.
