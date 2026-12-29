# Reproducing the second and third tests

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
