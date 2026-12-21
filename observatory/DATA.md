# H10 data and held-out sampling

The four panels contain 256 new trajectory identifiers, 64 per panel.
H10 preserves the H9 forecast times, variable and grid. Three folds each use
the other two source families, with 192 training and 48 validation trajectories
per source. Maze uses the Acoustic-excluded fold. All four benchmark families
were familiar during development. This is a fresh trajectory test and a
within-acoustics geometry transfer check. It cannot establish transfer to
previously unknown equations.

| Panel | Variable | History | Response | Prior IDs excluded | Test origin | Sampling blocks |
|---|---|---|---|---:|---|---:|
| [Acoustic](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_inclusions) | pressure | 46–50 | 51–52 | 1,392 | train | 64 |
| [RB](https://huggingface.co/datasets/polymathic-ai/rayleigh_benard) | buoyancy | 96–100 | 101–102 | 1,400 | train | 18 |
| [CFD](https://darus.uni-stuttgart.de/api/access/datafile/164690) | pressure | 6–10 | 11–12 | 2,096 | train | 64 |
| [Maze](https://huggingface.co/datasets/polymathic-ai/acoustic_scattering_maze) | pressure | 50–54 | 55–56 | 128 | test | 64 |

Frame indices are zero based. CFD comes from PDEBench. The other three
panels use The Well, Polymathic AI, CC BY 4.0. The archive pins and
field names are recorded in [ranges.json](ranges.json). Respect the original
data licenses and cite the data providers. The sparse observation and blind
prediction task uses our own protocol. The three explicitly labeled train
partitions supply custom held-out trajectories. No official benchmark score
is implied.

## Selection before fetching the new windows

[Data preparation](data.py) verifies 13 earlier inventories for Acoustic,
RB and CFD. It keeps the Evolve source train/val files unchanged and
reproduces H9 test IDs before computing the next disjoint IDs. The stable
evolve-v1 ordering and official split priority continue from H9. The RB
selection uses round robin over remaining Rayleigh and Prandtl combinations,
skips the original excluded conditions and exhausted groups, and draws 64
of 78 eligible trajectories. Sampling by condition must keep all trajectories
of each of the 18 represented combinations together. Other panels use one
block per trajectory. Maze hashes remaining indices with maze-h10-v1 after
excluding all H8 and H9 test IDs and interleaves the two file chunks. These
are storage chunks with no physical grouping claim.

The selection JSON was written before downloading H10 windows. The code
checks the pinned digest on subsequent builds. Native clips must have
distinct hashes, disjoint from prior recorded windows. The standard H9
75-readout vectors must also be distinct from each other and from
compatible older archives. These tests cannot exclude hidden common
initialization families or repeated nuisance conditions.

| File | SHA-256 |
|---|---|
| selection.json | 36d5b1edd082d03b010fa720d66fcab802bba3620a1accbf17878309e87c7a6e |
| source/manifest.json | fcae41b58adff477be1736e8ffa7e1956098e5e8263bb9c4f380b96e504db72d |
| queries/manifest.json | 780b44b990c2bff3faca86adbfcf12fa877a4aea78042313473f897d87d704e0 |
| labels/manifest.json | 2f96de7df63826dda1b7eb529b8ede71075e7c7915e6bf85077759f406661dae |

## Observation boundary

Before exporting any model inputs, native windows are pooled over disjoint
rectangles on a 20×20 grid in index space. These are not physically
area-weighted means for a nonuniform coordinate axis. The pooling boundaries
match the central half exactly. The export is checked against masking the
native interior *before* pooling. The original cells of the five past frames
in the hidden 10×10 square never enter source or query arrays.

* The source folder has train and val NPZ files with x shaped N×5×20×20,
  y shaped N×2×100 and group identifiers. The historical center is zero.
  The fixed-layout readings and labels match the H9 development data.
* The query folder has four test NPZ files with x and group only. It is a
  bank of candidate exterior readings for the measurement simulator. Select
  15 preassigned exterior sites and keep the same sites over five frames
  before normalization or inference. Models receive only those 75 scalar
  readings plus the selected coordinates. Group and block metadata serve
  auditing and scoring only. No test-dependent layout fitting is permitted.
* The labels folder holds only y and group arrays for the scorer. Keep it
  separate from training and inference until predictions have been sealed.
  The private folder includes unmasked windows for provenance checks and
  must stay out of the model environment. The public datasets are available
  independently of this separation. This is a procedural blind evaluation.
* Every stage manifest maps a complete filename to its ordered group and
  block lists, count, task and export digest. The y array is in row-major
  order over both coordinates 5 through 14 inclusive. The deepest 4×4
  subset uses coordinates 8 through 11 inclusive.

## Reproduction

Run from the repository root. Use Python with NumPy, requests and h5py.
The frozen [range inventory](ranges.json) allows an independent rebuild
without local copies of earlier archives. It contains public metadata and
hashes only. The full rebuild fetches about 1,309 MiB of native ranges
before retries, validates all 976 hashes and checks the three stage manifests.
The source-only flag restricts downloads to training and validation. Always
use a directory separate from the training process. Transfer just the
required stage at each step.

~~~sh
python -Bu -m observatory.replay PATH_TO_NEW_EXPORT --workers 8
H10_DATA=PATH_TO_NEW_EXPORT python -B -m unittest observatory.test_data -v
~~~

The archival audit can instead use the original work directory with the
Evolve, Chronos, H1–H9 and Maze files and the older ident/external archive.
It regenerates the sampling inventory from the earlier ledgers and fetches
only the 256 new windows. This was the path used to build H10.

~~~sh
python -Bu -m observatory.data DEST --work WORK --ident IDENT_EXTERNAL
~~~

Existing outputs are accepted only when identical. Keep the clean rebuild
and archival audit in separate directories. The training and inference
programs do not need access to the full historical archives.
