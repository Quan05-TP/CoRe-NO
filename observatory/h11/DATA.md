# H11 trajectory selection and export

A frozen set of 206 new trajectory IDs shares the H10 time windows,
variables, grid and development data. The data unit is one trajectory.
Two acoustic panels test transfer within the same family. The benchmark
families have already influenced development, so success would establish
performance on fresh trajectories of familiar systems. These data cannot
establish transfer to a previously unseen equation.

| Panel | Field | History | Response | Excluded IDs | Eligible IDs | Held out | Partition | Blocks |
|---|---|---|---|---:|---:|---:|---|---:|
| [Acoustic](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions) | pressure | 46–50 | 51–52 | 1,456 | 144 | 64 | train | 64 |
| [RB](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard) | buoyancy | 96–100 | 101–102 | 1,464 | 14 | 14 | train | 5 |
| [CFD](https://darus.uni-stuttgart.de/api/access/datafile/164690) | pressure | 6–10 | 11–12 | 2,160 | 7,840 | 64 | single file | 64 |
| [Maze](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze) | pressure | 50–54 | 55–56 | 192 | 208 | 64 | 8 test, 56 valid | 64 |

Frames are zero-based and inclusive. CFD is a PDEBench archive with a single
trajectory axis. Its partition tag retains the historical value `train`.
The other three datasets come from The Well, Polymathic AI, CC BY 4.0.
Please cite the providers and follow each dataset license. The partitions
indicate the original public files. This experiment defines its own held-out
task and reports no official leaderboard result.

## Reproduce from public files

Run the following commands from the repository root with Python,
NumPy, requests and h5py. Use a fresh directory separate from training.

~~~sh
python -Bu -m observatory.h11.data DEST --plan-only
python -Bu -m observatory.h11.data DEST --workers 8
H11_DATA=DEST python -B -m unittest observatory.h11.test_data -v
~~~

The first command uses local metadata only. The full export recovers 720
source ranges via [H10 source replay](../replay.py), then 206 new ranges
and four pressure headers. Payloads are about 945 MiB for sources and
276.5 MiB for new windows before retries. Use `--source H10_SOURCE_DIR`
to reuse a verified H10 source folder. A full export refuses to overwrite
existing test files. Each run produces only the masked queries, source
files, scorer-only responses and provenance metadata. The H10 source
replay uses a temporary cache that is discarded before H11 retrieval.

## Selection and exclusion checks

[The compact inventory](inventory.json) gives the union of known prior
IDs as inclusive integer intervals within each file and the additional
file descriptors absent from the [H10 index](../ranges.json). It contains
no measurements. H11 uses the same eligible file pool as H10 for Acoustic,
RB and CFD. Maze adds valid chunks 16 and 17 from the same revision.
The selection digest below was fixed before any new trajectory retrieval.

1. Remove all recorded trajectories through H10, including development
   trajectories and prior evaluation windows. Keep the historical RB
   exclusion of pilot and early test conditions. The resulting eligibility
   counts apply to this pool only.
2. Order strata, then IDs within each stratum, by the hexadecimal SHA-256
   of UTF-8 text `h11-v1|` followed by the stratum name or trajectory ID.
   Visit public test, valid and train in order, cycling through nonempty
   strata. RB uses Rayleigh and Prandtl pairs, Maze uses storage chunks,
   and the two remaining panels have one stratum per partition.
3. Use all 14 eligible RB trajectories. Condition sizes are 4 for
   (1e10, 2), 3 for (1e9, 0.5), 3 for (1e8, 0.2), 2 for (1e8, 10)
   and 2 for (1e8, 0.1). Preserve whole conditions in block resampling.
   Only five blocks are available. Report leave-one-condition-out
   sensitivity and avoid broad claims about RB generalization.
4. Maze exhausts four remaining IDs each in test chunks 18 and 19, then
   takes 28 each in valid chunks 16 and 17. Each uses the same frame
   indices and identical pressure layout, verified from the file headers.
   Archive chunks carry no physical grouping assumption. The selection
   stores one partition per ID. Split-specific summaries are descriptive.
5. Check all IDs, canonical file URLs and byte intervals for overlap,
   and compare the raw window hashes with each other and with prior
   records. The original build checked 8,144 distinct historical range
   hashes from 13 earlier inventories per core panel, two for Maze and
   the H10 index. Public replay checks the exact exclusion ID set, the
   976 H10 hashes and the frozen H11 lineage digest over all 206 windows.
   It reproduces the original selection without needing earlier local
   files. Neither audit rules out latent shared initialization or nuisance
   parameters across distinct IDs.

Curators with the original inventories can rerun the extended audit by
adding `--work WORK --ident IDENT_EXTERNAL` to the plan command. The local
export audit also accepts `H11_WORK=WORK` when the historical
`../outputs/ident/external` path is available. The audit never opens
a test response NPZ.

## Information boundary

The H10 development manifest is unchanged. For each excluded family, the
other two provide 384 training, 48 model-selection and 48 separate
calibration trajectories. Maze uses the Acoustic-excluded fold.
[The protocol](PROTOCOL.md) specifies the policy and model comparisons.

The exporter zeros the native central half of each spatial axis before
pooling the five history frames onto 20×20 disjoint rectangles in index
space. The center 10×10 stays zero. The model receives only five frames
at 15 selected exterior sites plus their coordinates, as specified by
the acquisition policy. Full query arrays are reserved for the simulator.

* `source/` contains six train or validation archives with x, y and group.
* `queries/` contains four x and group archives. Shape of x is N×5×20×20.
* `labels/` contains four y and group archives for the separate scorer.
  Shape of y is N×2×100, row-major over coordinates 5 through 14 on both
  axes. Keep this directory inaccessible to fitting, selection, calibration
  and inference. Seal predictions before scoring.
* Each manifest records the task, count, ordered group and block IDs and
  archive digest. Metadata and filenames must stay out of model features.
  The lineage file records the public URI, native range and SHA-256 per
  trajectory. Keep it with the curator.

## Frozen SHA-256 digests

| File | SHA-256 |
|---|---|
| inventory.json | c446db8c8e16f5f79792b250d90396840ee18a8e61e15c53d6cf23d44ebef1df |
| selection.json | e56a32ae3d6b6fb0a032d054ddb9d6872d4f3fadc651557c948bd22bf386c022 |
| source/manifest.json | fcae41b58adff477be1736e8ffa7e1956098e5e8263bb9c4f380b96e504db72d |
| queries/manifest.json | d16c41713451a0655729f1263ffc49ac7588fe7eb65a986ada79f9b1403d4d8a |
| labels/manifest.json | 53cead8635a6a21fe5ce57fd3cb14d1afb0cb391a642fdac94205b374f2570f0 |
| lineage.json | 834a4daea14619a43a42eb19ef4171030c4323f705f033e7fbcc6cda1adf71ac |
