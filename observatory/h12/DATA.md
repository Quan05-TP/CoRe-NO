# H12 trajectory holdout

The selection contains 256 fresh trajectory IDs across **three familiar
physical families**. Acoustic and Maze share a family. All four panels
use the [H11](../h11/DATA.md) quantities, time windows, projection and
source files. Dataset names and conditions have informed prior research.
This is a custom holdout of trajectories. It provides no independent
evidence of generalization to unseen equations or unseen parameter pairs.

| Panel | Field | History | Response | Excluded | Eligible | Draw | Partition |
|---|---|---|---|---:|---:|---:|---|
| [Acoustic](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions) | pressure | 46–50 | 51–52 | 1,520 | 80 | 64 | train |
| [RB](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard) | buoyancy | 96–100 | 101–102 | 1,613 | 137 | 64 | train |
| [CFD](https://darus.uni-stuttgart.de/api/access/datafile/164690) | pressure | 6–10 | 11–12 | 2,224 | 7,776 | 64 | single file |
| [Maze](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze) | pressure | 50–54 | 55–56 | 256 | 144 | 64 | valid |

Frames are inclusive, zero-based indices. The CFD partition string
`train` denotes a single PDEBench file. Other panels use The Well from
Polymathic AI. Please cite the dataset authors and observe their licenses.
The partitions refer to the public files. These experiments use their own
holdouts and do not report official leaderboard results.

## Curation and isolation

1. Reconstruct the [H10 index](../ranges.json), [earlier ID
   ranges](../h11/inventory.json) and frozen H11 draw. Exclude all
   recorded trajectories, including development examples and any
   prior window of a trajectory. Check canonical file names and byte
   intervals to reject aliases. Maze uses chunks 16–19 in the inventory.
2. **RB reuses five historical conditions.** H11 exhausted the 26
   conditions eligible under the earlier protocol. Five of the nine
   previously excluded settings appeared in separate pilot projects
   only in the public test files. Reopen only their train files and
   remove all trajectory IDs used by the main experiment series.
   Exclude the other four settings entirely, along with every public
   validation and test file. The 1,613 exclusions comprise 1,478 IDs in
   the main inventory and 135 further IDs excluded at file level.
   Even though the earlier pilot projects only used test files for the
   five settings, four also occur in the main RB development data.
   Leave the entire RB family out of fitting, policy construction,
   calibration and model selection for the RB evaluation.
3. Sort file stems and the IDs within each file by SHA-256 of
   `h12-v1|` followed by the respective string in UTF-8. Cycle over the
   sorted files, taking one ID from each nonempty list until reaching
   64. Maze uses `chunk_16` and `chunk_17` as stems, contributing
   32 cases each. Acoustic samples all eight train chunks.
   The draw digest was fixed before the first H12 trajectory download.
4. The RB blocks (Rayleigh, Prandtl) contain 13 runs each for (1e7, 0.5),
   (1e7, 2), (1e8, 1) and (1e8, 2), and 12 for (1e8, 0.5). Keep these
   five conditions intact in resampling. Report leave-one-condition-out
   sensitivity. Even distinct conditions may share initial perturbations,
   so uncertainty estimates with just five blocks require caution.
   Other panels use one block per trajectory.
5. Verify exact HTTP ranges, both Maze pressure headers and all raw
   window hashes. The original curation compared 8,350 distinct prior
   range hashes, including 206 [H11 hashes](h11_hashes.json). Public
   replay checks the same exclusion set and 1,182 published range
   hashes, plus the frozen full H12 lineage and both output manifests.
   Distinct IDs and raw bytes do not imply statistical independence.

## Reproduce

Run from the repository root with Python, NumPy, requests and h5py.
Use a directory outside the training workspace.

~~~sh
python -Bu -m observatory.h12.data DEST --plan-only
python -Bu -m observatory.h12.data DEST --workers 10
H12_DATA=DEST python -B -m unittest observatory.h12.test_data -v
~~~

The first command uses metadata only. Full replay retrieves the 720
development records through the [H10 source exporter](../replay.py)
before fetching 364 MiB of H12 data plus two 64 KiB headers. Add
`--source H11_SOURCE_DIR` to reuse six verified development archives.
Existing test files are never overwritten. Curators can add
`--work WORK --ident IDENT_EXTERNAL` to audit the original inventories
and use the original H11 source files. The disk test supports
`H12_WORK` and `H12_IDENT` for that extended audit.
The extended disk audit also checks for exact duplicates among the 462
masked H10 and H11 histories and the 256 new projected queries.

* `source/` is identical to H11. Use the other two families for each
  held-out family. Maze and Acoustic share the acoustic-excluded fold.
* `queries/` stores masked histories and ordered IDs. Each x array has
  shape 64×5×20×20. The native central half on each axis is masked
  before pooling. The central 10×10 is always zero. Only the simulator
  may access entire histories. Models receive permitted observations
  and their coordinates.
* `labels/` stores scorer-only responses and ordered IDs. Each y array
  has shape 64×2×100, in row-major order over the central 10×10.
  Isolate this directory from model and policy code. Seal all predictions
  before scoring. The audit reads only the label manifest.
* Keep `selection.json`, `lineage.json`, group IDs, storage partitions,
  parameter names and filenames out of model inputs. Lineage records
  retain the canonical URLs, byte offsets, lengths and SHA-256 hashes.

## SHA-256

| File | Digest |
|---|---|
| h11_hashes.json | bcd56b24d7a50362c073513b3b2d1b7bb6b164c84a48cb53ccaaf1f879774ffe |
| selection.json | db40be466cee3817f05631c606a30098101c37bc49d6d8c6135916604c27d5c4 |
| source/manifest.json | fcae41b58adff477be1736e8ffa7e1956098e5e8263bb9c4f380b96e504db72d |
| queries/manifest.json | f114fc44af496161f493839b69fdec0dacedbe30621a498c37adf878139df7e2 |
| labels/manifest.json | 8f7598165c844af03a4935f340d23c3593ab246fb4e419c6e2b589cf673f0b9c |
| lineage.json | d7fbbc395b0896ae5222dd568e18a9bdc21a865ef65a8458d4fe2a2e9544ac4e |
