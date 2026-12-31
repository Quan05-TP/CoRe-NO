# Reproducing H145–H152

The experiment uses two four-GPU nodes with shared storage. Use a separate output workspace for each run. The original cluster runs used shell launchers with one visible A800 per worker, file locks and individual progress logs. [launch150.py](launch150.py) provides a foreground equivalent for repeating the phases. The explicit inputs to each phase are the model identifier and prediction identifier of that run. No credentials or measurement files are distributed with the summary.

## Dependencies

* Install the project Python dependencies, including NumPy, SciPy, PyTorch with CUDA, requests and h5py. Put the parent of both packages on PYTHONPATH and run from the GPFS experiment root.
* The frozen training inputs and weights come from the H53, H74–79, H81, H83, H91 and H116–118 procedures. [DEVELOP118](DEVELOP118.md), [DEVELOP117](DEVELOP117.md) and [PROTOCOL132](PROTOCOL132.md) describe this lineage. The historical development replays also require the H88, H102 and H119 caches. The comparison uses pre-existing, hash-checked weights. This short driver starts after their construction. Regenerating them from source on different hardware will generally produce different weight identifiers. Record those identifiers explicitly in a new version before replication.
* [RESERVE140](RESERVE140.md) gives the pinned data sources. Run `python -Bu -m infer60.fetch140 "$NODE" .` on both nodes to stage the files on the cluster, followed by `python -Bu -m infer60.prepare140 release140a .` and `python -Bu -m infer60.prepare140 release140a . check` on one node. The instrument and answer arrays must stay in separate directories. Sources already processed by a different HDF5 build can have different file-level digests. Check both record shapes and actual digests before proceeding.
* The input audit requires the instrument inventories from H80, H110 and the previous twelve development panels to check for duplicates. Never populate any missing panels from another test or replace a broken record with zeros.

## Phases

Run each line containing NODE concurrently on both machines with NODE set to 0 or 1. Wait for both machines to finish the corresponding phase before its dependent phase. The remaining commands are single-node launches. The stages of the experiment are separated by immutable records. A fresh empty output directory is required for each stage. Logs, model weights and individual observations stay on shared storage.

```bash
python -Bu -m infer60.launch150 common "$NODE"
python -Bu -m infer60.launch150 fit "$NODE"
python -Bu -m infer60.launch150 kernel "$NODE"
python -Bu -m infer60.launch150 assemble
python -Bu -m infer60.launch150 select
sha256sum selected145a/weights.json
```

Publish the selected weights manifest digest and set WEIGHTS to the published value. The replay on earlier data uses no new test answers. Both clocks for each study use the same selected training trajectory at the corresponding clock.

```bash
python -Bu -m infer60.launch150 replay "$NODE" "$WEIGHTS"
python -Bu -m infer60.launch150 collect "$WEIGHTS"
python -Bu -m infer60.launch150 predict "$NODE" "$WEIGHTS"
python -Bu -m infer60.launch150 seal "$WEIGHTS"
sha256sum pred149a/sealed.json
```

Publish the forecast manifest digest before any score evaluation. Set SEAL to that digest. All eight independent score checks must finish before bootstrap, and all eight bootstrap jobs must finish before verification.

```bash
python -Bu -m infer60.launch150 score "$NODE" "$SEAL"
python -Bu -m infer60.launch150 bootstrap "$NODE" "$SEAL"
python -Bu -m infer60.launch150 verify "$SEAL"
```

All new summaries enter report150a. Confirm the number of predictions, finite draws and independent checks in proof.json. The selection audit and the development checks produce their own separate manifests. These commands reproduce the experiment within the specified cluster workspace. The public code and aggregate digests alone do not reconstruct private training checkpoints.

## Counterfactual check

The optional [H152 replay](pairs152.py) takes the existing H106 pair inventory, its sealed H107 inputs and the H145 selection digest. On each of eight visible GPUs run the following with SLOT from zero to seven, one separate process per GPU. After all 192 per-slot files are complete, use the same command with the word summary replacing the slot.

```bash
python -Bu -m infer60.pairs152 pairs152a . "$SLOT" "$WEIGHTS"
```

Create pairs152a once on shared storage before starting the jobs. These scenarios were previously examined and the new results are development diagnostics.
