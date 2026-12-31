# Reproducing the H173 and H174 tests

Use an isolated shared output root on the two nodes. The [earlier training instructions](REPRODUCE150.md) apply, including the original validated checkpoints and pinned inputs. The H170 overlap test additionally uses H153 and H165. All measured data, fitted weights and generated arrays stay in the original workspace. The summary repository does not contain them. Use the same Python environment as the earlier stages. Pin the source revision from [the data reservation](RESERVE170.md). The following is the foreground equivalent of the cluster launcher, replacing the detached process and polling wrappers. Set NODE to 0 and 1 on the two four-GPU nodes respectively. Run a line containing NODE concurrently on both nodes and wait for it to finish on both before proceeding to the next line. Other commands run only once.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -Bu -m infer60.release170
python -Bu -m infer60.fetch170 "$NODE" . 4
python -Bu -m infer60.fetch170 catalog .
mkdir release170a
python -Bu -m infer60.prepare170 release170a .
python -Bu -m infer60.launch173 bases "$NODE"
python -Bu -m infer60.launch173 controls "$NODE"
python -Bu -m infer60.launch173 freeze
```

Confirm the release and prior model identifiers. The first-stage seal printed by freeze contains hardware timing metadata, so an independent execution will normally need to record and commit its own control hash in [predict172.py](predict172.py) before continuing. Keep a separate version tied to that model. Preserve the input and previous source selection checks. Do not replace a missing input. The release scanner reads the current source identifier and the fetcher requires the pinned revision. If upstream moves, request the original pinned revision explicitly in a separate checkout.

```sh
python -Bu -m infer60.launch173 predict "$NODE"
python -Bu -m infer60.launch173 seal
```

Verify and publish that prediction manifest before reading the measurements of the hidden target. Set SEAL to the second printed digest. Both nodes need to run the scoring step together as each worker waits for the files of the other seven. Use new output folders if a run was started earlier. Files are written with exclusive creation.

```sh
python -Bu -m infer60.launch173 score "$NODE" "$SEAL"
python -Bu -m infer60.launch173 report "$SEAL"
python -Bu -m infer60.launch173 stress "$NODE"
python -Bu -m infer60.launch173 collect
```

The controlled stress test has independent synthesis in [law174.py](law174.py) and does not need the H173 scores. It can be run separately. The original experiment ran it in parallel with the scoring work. The original prediction key is `b4107425e559a5fc3bbd69d6dc68305f99b9ad4097fc239e4dfe0cc98b5bae96`.
