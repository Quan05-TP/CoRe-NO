# Compact AirfRANS transfer

Use this helper when the machine downloading the official 10,029,067,577-byte archive has limited scratch space or a slow connection to the cluster. The standard `zero423` compilers must be importable. Run the examples from the repository root.

On the data preparation machine the source may be a growing `Dataset.zip.part`. Supply the final ZIP name. The index directory needs the official `manifest.json` and a file named `source-tail.dat` containing the last 709,678 or more bytes of the same ZIP. Both are checked against the digests in `fetch_air.py`. With a completed ZIP, the tail file can be omitted. The script opens the archive read-only and never requests network access.

    python -B zero423/air_stream.py pack --source /private/air-source/Dataset.zip --index /private/air-index --cache /private/air-chunks --watch
    python -B zero423/check_air_stream.py --source /private/air-source/Dataset.zip --cache /private/air-chunks

Each complete batch of five meshes gets a ZIP and a matching SHA-256 sidecar. Transfer only completed batches. The first ZIP is `cases-0000.zip` and the last is `cases-0995.zip`, in steps of five. An interrupted transfer may skip destination batches whose SHA-256 already matches. Copy `manifest.json`, `source-tail.dat` and finally `complete.json` from the cache after the whole download succeeds. Keep this cache private and separate from the training views. It contains all labels. The converter waits when available local disk drops below 5 GB.

On the cluster, run the following on CPU. Reserve space for the compact cache, the converted arrays and any other data or checkpoints. Use the same compiler versions on both sides.

    python -B zero423/air_stream.py materialize --cache /private/air-chunks --out /data/zero423
    python -B zero423/run.py audit --data /data/zero423 --out /results/zero423 --tasks AR AR0 AA AG AF

For a single view, add `--tasks AR` to the materialization command. Repeating the command validates existing outputs and fills in missing views. A partial collection cannot be materialized. All 200 batches are checked against the complete inventory before any training data are published.

The cache stores the float32 arrays at the precision of the benchmark export. Sparse indices are selected in the original mesh coordinates, before float32 conversion. Source VTK hashes and original mesh counts are retained. The check script compares all training and test outputs of the first five cases with direct VTK conversion, including padding, geometry, group assignment, absent taps, weights and the central exclusion region. No trained model is scored during this check.
