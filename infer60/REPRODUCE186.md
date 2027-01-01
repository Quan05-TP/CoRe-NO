# H175–H186 on a two-node cluster

Use a fresh output root with the frozen source checkpoints, earlier inventories and Python paths described in [H173](REPRODUCE173.md). The H170 inputs and inventory are needed for the overlap checks. The commands below run in a shared working directory with NODE set to 0 or 1. Run lines containing NODE on **both** four-GPU machines at the same time and wait for both to finish before the next line. All other lines run once. The driver keeps each score step separate from the forecast steps. Timing and output directories may differ from the original detached workers.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -Bu -m infer60.fetch175 "$NODE" . 4
python -Bu -m infer60.fetch175 catalog .
mkdir release175a
python -Bu -m infer60.prepare175 release175a .
python -Bu -m infer60.launch186 bases "$NODE"
python -Bu -m infer60.launch186 controls "$NODE"
python -Bu -m infer60.launch186 freeze
```

Check the resulting manifest. Runtime and environment can change its digest. For an independent run record your own digest from freeze and use that value for LOCK in predict178.py before running the next block. Retain the original checkout separately.

```sh
python -Bu -m infer60.launch186 earlier "$NODE"
python -Bu -m infer60.launch186 lock
```

Record the new earlier prediction digest and assign it to LOCK in predict185.py in the reproduction checkout. Keep all checks of upstream inventory and metadata.

```sh
python -Bu -m infer60.launch186 predict "$NODE"
python -Bu -m infer60.launch186 seal
```

Publish the prediction manifest before computing any target score. Set SEAL to the digest printed by the last command. The scoring phase waits for all eight jobs.

```sh
python -Bu -m infer60.launch186 score "$NODE" "$SEAL"
python -Bu -m infer60.launch186 report "$SEAL"
```

[H185 record](RECORD185.md) · [H186 driver](launch186.py) · [Acquisition](fetch175.py) · [Preparation](prepare175.py). The repository contains the new code, scores when published, and digests. It does not bundle raw datasets, cluster-only historic files or checkpoints. This driver is for an existing prepared workspace.
